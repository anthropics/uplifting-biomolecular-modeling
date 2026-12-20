# Run BoltzGen pipeline steps from steps.yaml in one process, seeding step i from seed + i.
#
# Usage: bg_inproc.py <run_dir> <seed> [step1,step2,...]
import os, sys, time, json, random, atexit, datetime, signal, importlib.util

# Lightning reruns this script for extra GPUs, so enable optimizations there too.
rank = int(os.environ.get("LOCAL_RANK", 0)) if __name__ == "__main__" else 0
if rank and "BOLTZGEN_OPT_KERNELS" in os.environ:
    from boltzgen_opt import census, enable, stack

    os.environ[stack.ENV_HANDOVER] = "1"
    enable(census.parse_payload(os.environ[stack.ENV_KERNELS])["mode"], strict=True)
import numpy as np, torch, yaml
import pytorch_lightning as pl

out_dir, seed = sys.argv[1], int(sys.argv[2])
only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
import boltzgen as _bg

main_py = os.path.join(os.path.dirname(_bg.__file__), "resources", "main.py")
spec = importlib.util.spec_from_file_location("bg_main", main_py)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
with open(os.path.join(out_dir, "steps.yaml")) as fh:
    steps = yaml.safe_load(fh)["steps"]
times = {}
# Startup torch settings, restored around each step as if each step ran in a fresh process.
_STOCK_STATE = dict(
    matmul=torch.get_float32_matmul_precision(),
    cudnn_tf32=torch.backends.cudnn.allow_tf32,
    cublas_tf32=torch.backends.cuda.matmul.allow_tf32,
    cudnn_benchmark=torch.backends.cudnn.benchmark,
    cudnn_det=torch.backends.cudnn.deterministic,
    grad=torch.is_grad_enabled(),
)


def _restore_stock_state():
    torch.set_float32_matmul_precision(_STOCK_STATE["matmul"])
    torch.backends.cudnn.allow_tf32 = _STOCK_STATE["cudnn_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = _STOCK_STATE["cublas_tf32"]
    torch.backends.cudnn.benchmark = _STOCK_STATE["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = _STOCK_STATE["cudnn_det"]
    torch.set_grad_enabled(_STOCK_STATE["grad"])
    try:
        torch.clear_autocast_cache()
    except Exception:
        pass


def _end_other_processes():
    torch.distributed.destroy_process_group()
    if rank:
        sys.exit()
    # Clear these so Lightning can start new GPU processes on a free port.
    for name in ("LOCAL_RANK", "MASTER_PORT"):
        os.environ.pop(name, None)


def _exit_now():
    signal.alarm(120)  # Force exit if flushing pending writes hangs.
    try:
        if "hl_levers" in sys.modules:
            sys.modules["hl_levers"].report_lines()  # Also flushes queued writes.
    finally:
        os._exit(1)


def _predict(trainer, *args, _inner=pl.Trainer.predict, **kwargs):
    # The GPU count can change between steps because BoltzGen uses at most one GPU per batch.
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() != trainer.world_size:
        _end_other_processes()
    # Without this, bg_hook's timers would take memory on the first GPU.
    if rank and trainer.strategy.root_device.type == "cuda":
        torch.cuda.set_device(trainer.strategy.root_device)
    if trainer.world_size > 1:  # Let SIGTERM end each GPU's process at once, or one can be left waiting for the others.
        trainer._signal_connector.register_signal_handlers = lambda: None
    try:
        return _inner(trainer, *args, **kwargs)
    finally:
        # On failure, finish pending writes and skip other exit hooks, since Lightning's would hang
        # waiting on other GPUs.
        if trainer.world_size > 1:
            atexit.register(lambda: torch.distributed.is_initialized() and _exit_now())


pl.Trainer.predict = _predict
for i, s in enumerate(steps):
    if only and s["name"] not in only:
        continue
    # Processes that Lightning relaunches must not repeat earlier steps.
    sys.argv[3:] = [",".join(t["name"] for t in steps[i:] if not only or t["name"] in only)]
    _restore_stock_state()
    os.environ["BOLTZGEN_PIPELINE_STEP"] = s["name"]
    os.environ["BOLTZGEN_PIPELINE_PROGRESS"] = "Step %d/%d" % (i + 1, len(steps))
    step_seed = (seed + i) % 2**32
    if rank:  # Give each GPU its own seed, matching mode `off`.
        step_seed = random.Random(f"{step_seed} {rank}").randrange(2**32)
    pl.seed_everything(step_seed, workers=True)
    random.seed(step_seed)
    np.random.seed(step_seed % (2**32))
    torch.manual_seed(step_seed)
    t0 = time.time()
    m.main(os.path.join(out_dir, s["config_file"]), [])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times[s["name"]] = {"wall_s": round(time.time() - t0, 3), "seed": step_seed}
    try:
        import bg_graph_patch as g

        g.release()
    except Exception:
        pass
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    times[s["name"]]["matmul_precision_during_step"] = torch.get_float32_matmul_precision()
    _restore_stock_state()
    # Wait for other GPUs to finish writing this step's files. A barrier would time out after 30 minutes.
    if torch.distributed.is_initialized():
        store = torch.distributed.distributed_c10d._get_default_store()
        store.set(f"step {i} rank {torch.distributed.get_rank()}", "done")
        store.wait(
            [f"step {i} rank {r}" for r in range(torch.distributed.get_world_size())], datetime.timedelta(days=7)
        )
    print("inproc step %s wall_s=%.1f seed=%d" % (s["name"], times[s["name"]]["wall_s"], step_seed), flush=True)
if torch.distributed.is_initialized():
    _end_other_processes()
with open(os.path.join(out_dir, "inproc_times.json"), "w") as _file:
    json.dump(times, _file)
