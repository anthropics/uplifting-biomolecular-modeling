"""Run the AlphaFold 3 model process with the pair stack row-sharded over GPUs.

Used by `--mode big --n_gpu P` with P > 1. The trunk, model and head code it installs is transcribed
from alphafold3's source.
"""

import atexit
import importlib.util
import os
import sys
import time

PREFIX = "[af3-jax-opt]"
TAG = "af3-jax-opt"
LEVER_ID = "ROWPAIR"
EXIT_ROWPAIR_REFUSED = 5  # Exit code when row-sharded setup fails.
MEM_FRACTION_CEILINGS = {8: 0.90}  # Memory-fraction ceilings by GPU count that leave headroom for NCCL.
SCRIPT_MODULE = "af3_jax_runner_script"  # Loading the runner script under this name skips its `__main__` block.
_STATE = {
    "installed": False,
    "rmesh": None,
    "record": None,
    "gate": None,
    "t_install": None,
    "exit_line_done": False,
    "schedule": None,
}
KERNEL_OPS = ("triatt", "trimul")
KERNELS = {op: {"kernel": None, "reason": None, "served": 0, "fallback": 0, "stock": 0} for op in KERNEL_OPS}


def kernel_word(op: str, module) -> str:
    """Name the kernel configured for `op` on this module instance."""
    if op == "triatt":
        return (
            "af3_attention:"
            f"{getattr(getattr(module, 'global_config', None), 'flash_attention_implementation', None) or 'unknown'}"
        )
    if op == "trimul":
        return (
            "tokamax_glu+xla_einsum"
            if getattr(getattr(module, "config", None), "use_glu_kernel", False)
            else "xla_einsum"
        )
    raise ValueError(f"kernel_word: op must be one of {KERNEL_OPS}, not {op!r}")


def count_call(op: str, module, act, sharded: bool, census=None) -> None:
    """Count a traced call of `op` as sharded or unsharded."""
    c = (census if census is not None else KERNELS)[op]
    if not sharded:
        c["stock"] += 1
        return
    from opt_core.mem.rowpair_jax import triatt as _ta

    ok, why = _ta.kernel_gate(int(act.shape[0]), int(act.shape[1]), None)
    c["kernel"], c["reason"] = kernel_word(op, module), why
    c["served" if ok else "fallback"] += 1


def install_kernel_census(modules, in_sharded_region) -> list:
    """Wrap the pair ops' __call__ to count traced calls, returning the patched class names."""
    done = []
    for op, cls_name in (("triatt", "GridSelfAttention"), ("trimul", "TriangleMultiplication")):
        cls = getattr(modules, cls_name, None)
        inner = getattr(cls, "__call__", None) if cls is not None else None
        if inner is None or getattr(inner, "_rowpair_census", False):
            continue

        def shim(self, act, *args, __inner=inner, __op=op, **kwargs):
            count_call(__op, self, act, bool(in_sharded_region()))
            return __inner(self, act, *args, **kwargs)

        shim._rowpair_census = True
        shim.__wrapped__ = inner
        cls.__call__ = shim
        done.append(cls_name)
    return done


def kernel_evidence(census=None) -> dict:
    from opt_core.mem.rowpair_jax import triatt as _ta

    k = census if census is not None else KERNELS
    traced = [op for op in KERNEL_OPS if k[op]["served"] or k[op]["fallback"]]
    if not traced:
        fields = {"kernel": "unrecorded", "kernel_reason": "no_trace"}
    else:
        name = ",".join(f"{op}:{k[op]['kernel'] or 'untraced'}" for op in KERNEL_OPS)
        short = [f"{op}={k[op]['fallback']}" for op in KERNEL_OPS if k[op]["fallback"]]
        reasons = sorted({str(k[op]["reason"]) for op in traced if k[op]["reason"]})
        fields = dict(
            _ta.kernel_fields(
                name, True, "per_shard_fallback:" + ",".join(short) if short else ("+".join(reasons) or "unconstrained")
            )
        )
    for op in KERNEL_OPS:
        fields.update(
            {f"{op}_served": k[op]["served"], f"{op}_fallback": k[op]["fallback"], f"{op}_stock": k[op]["stock"]}
        )
    return fields


def _refuse(reason: str) -> None:
    sys.stdout.write(f"{PREFIX} ROWPAIR refused: {str(reason).strip()}\n")
    sys.stdout.flush()
    raise SystemExit(EXIT_ROWPAIR_REFUSED)


BUCKET_SITE = "alphafold3.model.pipeline.pipeline.calculate_bucket_size"


def padded_bucket_size(stock_fn, n_gpu: int, on_pad=None):
    """Wrap `calculate_bucket_size` to round the bucket up to a multiple of `n_gpu`."""
    from opt_core.mem.rowpair_jax import shard as _shard

    P = int(n_gpu)

    def calculate_bucket_size(num_tokens, buckets):
        stock = int(stock_fn(num_tokens, buckets))
        padded = int(_shard.pad_plan(stock, P)["n_padded"])
        if padded != stock and on_pad is not None:
            on_pad(int(num_tokens), stock, padded)
        return padded

    calculate_bucket_size.__wrapped__ = stock_fn
    calculate_bucket_size.n_gpu = P
    return calculate_bucket_size


def install_bucket_guard(n_gpu: int) -> str:
    import importlib

    modname, attr = BUCKET_SITE.rsplit(".", 1)
    try:
        mod = importlib.import_module(modname)
    except ImportError as e:
        _refuse(
            f"bucket guard: can't import {modname} ({type(e).__name__}), so inputs can't be padded to a "
            f"multiple of n_gpu={n_gpu}"
        )
    cur = getattr(mod, attr, None)
    if cur is None:
        _refuse(f"bucket guard: {BUCKET_SITE} not found, so inputs can't be padded for multiple GPUs")
    if getattr(cur, "n_gpu", None) == int(n_gpu):
        return "already"
    stock_fn = getattr(cur, "__wrapped__", cur)
    on_pad = lambda n, b, padded: print(
        f"{PREFIX} ROWPAIR pad tokens={n} stock_bucket={b} padded={padded} n_gpu={int(n_gpu)}", flush=True
    )
    setattr(mod, attr, padded_bucket_size(stock_fn, n_gpu, on_pad))
    print(f"{PREFIX} ROWPAIR bucket guard=installed site={BUCKET_SITE} n_gpu={int(n_gpu)}", flush=True)
    return "installed"


def headroom(rp_mesh, rmesh, refused_cls) -> dict:
    """Check NCCL memory headroom, printing a note rather than failing when over the ceiling."""
    try:
        return dict(rp_mesh.mem_fraction_gate(rmesh, MEM_FRACTION_CEILINGS))
    except refused_cls as e:
        words = str(getattr(e, "reason", None) or e).strip()
        n = int(getattr(rmesh, "n_gpu", 0) or 0)
        keys = sorted(int(k) for k in MEM_FRACTION_CEILINGS if int(k) <= n)
        try:
            frac = rmesh.pool_fraction()
        except Exception:  # noqa: BLE001
            frac = None
        rec = {"mem_fraction_ceiling": float(MEM_FRACTION_CEILINGS[keys[-1]]) if keys else "none",
               "xla_pool_fraction": "unavailable" if frac is None else float(f"{frac:.4f}"), "note": words}
        sys.stdout.write(f"{PREFIX} ROWPAIR NOTE mem_headroom: {words}; proceeding anyway, and may run out of memory\n")
        sys.stdout.flush()
        return rec


def install(n_gpu: int, cond_module=None, schedule: str = "ring", heads: str = "sharded", conf: str = "sharded"):
    """Build a mesh over `n_gpu` GPUs and install the row-sharding patches.

    Exits with EXIT_ROWPAIR_REFUSED if setup is rejected.
    """
    if _STATE["installed"]:
        return _STATE["record"]
    from opt_core.mem import ngpu
    from opt_core.mem import MemLeverRefused

    try:
        from opt_core.mem.rowpair_jax import alphafold3 as recipe, haiku as rp_hk, mesh as rp_mesh
    except ImportError as e:
        _refuse(
            f"producer_missing:{getattr(e, 'name', None) or 'opt_core.mem.rowpair_jax'} (needed on multiple GPUs. "
            "Reinstall opt_core with: pip install -e common/opt_core)"
        )
    P = ngpu.check_n_gpu(n_gpu)
    if P == 1:
        _refuse("n_gpu=1 (ROWPAIR needs two or more GPUs)")
    try:
        rmesh = rp_mesh.build(P, platform="gpu")
    except MemLeverRefused as e:
        _refuse(getattr(e, "reason", None) or str(e))
    except (ValueError, RuntimeError) as e:
        _refuse(f"{type(e).__name__}:{str(e).replace(' ', '_')[:300]}")
    gate = headroom(rp_mesh, rmesh, MemLeverRefused)
    try:
        patches = rp_hk.PatchSet("rowpair")
        record = recipe.install(rmesh, patches, heads=heads, conf=conf, cond_module=cond_module, schedule=schedule)
    except MemLeverRefused as e:
        _refuse(getattr(e, "reason", None) or str(e))
    except (ValueError, RuntimeError) as e:
        _refuse(f"{type(e).__name__}:{str(e).replace(' ', '_')[:300]}")
    install_bucket_guard(P)
    if "TriangleMultiplication.__call__" in (record.get("sites") or []):
        install_kernel_census(recipe.library()["modules"], recipe.in_sharded_region)
    _STATE.update(installed=True, rmesh=rmesh, record=record, gate=gate, t_install=time.time(), schedule=schedule)
    fields = dict(recipe.install_fields(record))
    words = " ".join(f"{k}={str(v).replace(' ', '_')}" for k, v in fields.items())
    print(
        f"{PREFIX} ROWPAIR installed n_gpu={P} sites={fields.get('n_sites')} {words} "
        f"schedule={record.get('schedule', schedule)} mem_fraction_ceiling={gate.get('mem_fraction_ceiling')} "
        f"xla_pool_fraction={gate.get('xla_pool_fraction')}",
        flush=True,
    )
    atexit.register(exit_line)
    return record


def exit_line() -> str:
    """Print the optimization's summary line once."""
    if _STATE["exit_line_done"] or not _STATE["installed"]:
        return ""
    from opt_core.mem.rowpair_jax import evidence as ev

    rmesh, record = _STATE["rmesh"], _STATE["record"]
    try:
        peaks = ev.device_peaks(rmesh)
    except Exception as e:  # noqa: BLE001
        from opt_core.oom import is_oom

        if is_oom(e):
            raise  # Let out-of-memory errors propagate.
        peaks = None
    try:
        kernel = kernel_evidence()
    except Exception as e:  # noqa: BLE001
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        kernel = {"kernel": "unrecorded", "kernel_reason": f"kernel_evidence_error:{type(e).__name__}"}
    _word = lambda v: str(v).replace(" ", "_")
    sites = [_word(x) for x in (record.get("sites") or [])]
    extra = {k: v for k, v in record.items() if k in ("heads", "conf", "diffusion", "hazards") and v is not None}
    if isinstance(extra.get("hazards"), (list, tuple)):
        extra["hazards"] = ",".join(_word(h) for h in extra["hazards"]) or "none"
    extra = {k: _word(v) for k, v in extra.items()}
    try:
        census = {k: v for k, v in kernel.items() if k not in ("kernel", "kernel_reason")}
        ln = ev.line(
            TAG,
            "on",
            rmesh.n_gpu,
            rmesh=rmesh,
            peaks=peaks,
            schedule=_STATE["schedule"],
            sites=sites if sites else "unrecorded",
            kernel=kernel["kernel"],
            kernel_reason=kernel["kernel_reason"],
            **extra,
            **(_STATE["gate"] or {}),
            **census,
        )
    except (TypeError, ValueError) as e:
        ln = (
            f"{PREFIX} LEVER name=rowpair state=skipped "
            f"reason=evidence_error:{type(e).__name__}:{str(e).replace(' ', '_')[:200]} "
            f"n_gpu={rmesh.n_gpu} sharding=rowpair"
        )
    print(ln, flush=True)
    _STATE["exit_line_done"] = True
    return ln


def patch_runner(mod) -> None:
    """Bind the runner script's ModelRunner to the mesh."""
    import functools
    from opt_core.mem.rowpair_jax import haiku as rp_hk, shard

    rmesh = _STATE["rmesh"]
    MR = getattr(mod, "ModelRunner", None)
    if MR is None or not hasattr(MR, "_jitted_apply") or not hasattr(MR, "run_inference"):
        _refuse(
            f"runner script {getattr(mod, '__file__', '?')} must define ModelRunner._jitted_apply and "
            "run_inference to run on multiple GPUs"
        )
    hk, model = mod.hk, mod.model

    def _jitted_apply(self):
        @hk.transform
        def forward_fn(batch):
            return model.Model(self._model_config)(batch)

        apply_fn = forward_fn.apply
        if not mod._NOJIT.value:
            apply_fn = rp_hk.jit_apply(apply_fn, rmesh)
        return apply_fn

    MR._jitted_apply = functools.cached_property(_jitted_apply)
    MR._jitted_apply.__set_name__(MR, "_jitted_apply")
    stock_run_inference = MR.run_inference
    jax = mod.jax

    def run_inference(self, featurised_example, rng_key):
        _orig = jax.device_put
        _target = shard.named(rmesh, shard.replicated_spec())

        def _put(x, device=None, *a, **k):  # Use the original device_put, since shard.put would re-enter this patch.
            return _orig(x, _target)

        jax.device_put = _put
        try:
            return stock_run_inference(self, featurised_example, rng_key)
        finally:
            jax.device_put = _orig

    MR.run_inference = run_inference
    print(
        f"{PREFIX} ROWPAIR runner bound: ModelRunner._jitted_apply=jit_apply(mesh) "
        f"run_inference=shard.put(replicated) script={os.path.basename(getattr(mod, '__file__', '?'))}",
        flush=True,
    )


def run_script(script: str, flags, n_gpu: int, cond_module=None, **install_kwargs) -> None:
    """Install row sharding, then run the runner script's main under absl.

    Does not return normally.
    """
    install(n_gpu, cond_module=cond_module, **install_kwargs)
    spec = importlib.util.spec_from_file_location(SCRIPT_MODULE, script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[SCRIPT_MODULE] = mod
    sys.argv = [script] + list(flags)
    spec.loader.exec_module(mod)
    patch_runner(mod)
    from absl import app

    app.run(mod.main)


def report() -> dict:
    rm = _STATE["rmesh"]
    return {
        "installed": _STATE["installed"],
        "n_gpu": getattr(rm, "n_gpu", None),
        "record": _STATE["record"],
        "gate": _STATE["gate"],
    }
