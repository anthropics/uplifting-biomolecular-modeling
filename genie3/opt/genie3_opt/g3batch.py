# Restates code from Genie 3's sampler.py, runner.py and data_module.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-16): runs the batches in its own loop,
# with this kit's optimizations.
"""Sample Genie 3 designs in batches of B.

Run from the Genie 3 checkout:

    python <genie3_opt>/g3batch.py --config <request.yaml> --outdir <out> --batch-size B [options]

Designs are grouped as in data_module.py GenieTestSampler. Noise and timesteps follow
sampler.py:98-110, ddim.py _step, so batching matches upstream's `generate` at the same batch size
with `generation.compile: false`. The optional sequence stage runs after the structure loop, as in
Sampler.sample. PDB files are written per batch, as in runner.py on_test_batch_end. Beam search and
predict_sidechain are rejected.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import sys
import time
from typing import Dict, Iterator, List, Optional, Tuple

from genie3_opt._core import reach

reach()  # Make opt_core importable when it sits next to the kit but is not installed.
from opt_core.precision import policy as P

PREFIX = "[genie3-opt]"
POLICY_FP32 = P.Policy(
    "genie3_stock_fp32", matmul="highest", note="PyTorch's default float32 precision, as in the original Genie 3"
)
POLICY_TF32 = P.FP32_TF32
EXIT_CAPACITY = 5  # Exit code when a batch is predicted not to fit in GPU memory.
CAPACITY_HEADROOM = 0.90  # Projected memory use may not exceed this fraction of total GPU memory.
STOCK_PAIR_BYTES = 4500  # Upstream's minimum bytes per token pair.
MAX_ELEMENTS = 2**32  # On a larger tensor, torch's layer_norm gives wrong results.
STOCK_CHUNK_ROWS = 4  # Upstream's chunk size for the pair transition.
# Overhead factors for extrapolating peak memory from one design to a batch.
CAPACITY_MULT = {"eager": 1.35, "graph": 2.0}


def probe_slice(bd: Dict, b: int) -> Dict:
    """Return the first design as a batch of one, dropping `_g3cap*` keys."""
    import torch

    out = {}
    for k, v in bd.items():
        if str(k).startswith("_g3cap"):
            continue
        out[k] = v[:1] if (torch.is_tensor(v) and v.dim() > 0 and int(v.shape[0]) == b and b > 1) else v
    return out


def probe_forward_gb(model, bd: Dict, b: int, s_vec, n_timestep: int) -> float:
    """Return the peak memory increase, in GB, of one eager batch-1 forward."""
    import torch

    b1 = probe_slice(bd, b)
    x1 = torch.zeros_like(b1["gt_atom_positions"])
    t1 = s_vec[:1] / n_timestep
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        out = model(batch=b1, xl=x1, t=t1)["xl"]
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del out, b1, x1, t1
    return max(0.0, (peak - base) / 2**30)


def capacity_regime(cuda_graphs: bool) -> str:
    return "graph" if cuda_graphs else "eager"


def under_mps() -> bool:
    enabled = ctypes.c_int()
    # 133 is CU_DEVICE_ATTRIBUTE_MPS_ENABLED, which older drivers lack.
    if ctypes.CDLL("libcuda.so.1").cuDeviceGetAttribute(ctypes.byref(enabled), 133, 0):
        return any(name.startswith("CUDA_MPS_") for name in os.environ)
    return bool(enabled.value)


def limited_by_mps(gpu) -> bool:
    """Return whether MPS limits this process to part of a Hopper GPU."""
    return gpu.major == 9 and gpu.multi_processor_count < (114 if "PCIe" in gpu.name else 132) and under_mps()


def device_resident_gb() -> Tuple[float, float]:
    """Return (resident GB, total GB) after releasing torch's cached blocks."""
    import torch

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free_b, total_b = torch.cuda.mem_get_info()
    # Under an MPS memory limit, count only this process's share of GPU memory.
    if "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT" in os.environ and under_mps():
        total_b = free_b + torch.cuda.memory_reserved()
    return (total_b - free_b) / 2**30, total_b / 2**30


def capacity_verdict(
    b: int, probe_gb: float, resident_gb: float, total_gb: float, regime: str, headroom: float = CAPACITY_HEADROOM
) -> Tuple[float, bool, Optional[int]]:
    """Return (GB needed, whether the batch fits, suggested smaller batch size or None)."""
    mult = CAPACITY_MULT[regime]
    need = float(resident_gb) + mult * b * float(probe_gb)
    budget = headroom * float(total_gb)
    fits = [
        x for x in (1, 2, 4, 8, 16, 32, 64, 128) if x < b and float(resident_gb) + mult * x * float(probe_gb) <= budget
    ]
    return need, need <= budget, (max(fits) if fits else None)


def evict_oldest_graph(cache) -> bool:
    if cache is None or not cache.store:
        return False
    k0 = next(iter(cache.store))
    lst = cache.store[k0]
    old = lst.pop(0)
    cache.n -= 1
    del old
    if not lst:
        del cache.store[k0]
    return True


def capacity_verdict_yielding(
    b: int, probe_gb: float, regime: str, cache, measure=None
) -> Tuple[float, bool, Optional[int], float, float, int]:
    """Evict cached graphs, oldest first, until capacity_verdict passes or none remain."""
    measure = measure or device_resident_gb
    resident_gb, total_gb = measure()
    need, fits, b_ok = capacity_verdict(b, probe_gb, resident_gb, total_gb, regime)
    evicted = 0
    while not fits and evict_oldest_graph(cache):
        evicted += 1
        gc.collect()
        resident_gb, total_gb = measure()
        need, fits, b_ok = capacity_verdict(b, probe_gb, resident_gb, total_gb, regime)
    return need, fits, b_ok, resident_gb, total_gb, evicted


def capacity_line(
    b: int,
    n_token: int,
    regime: str,
    probe_gb: float,
    need: float,
    resident_gb: float,
    total_gb: float,
    ok: bool,
    b_ok: Optional[int],
) -> str:
    advice = (
        ""
        if ok
        else (
            f"refused: set generation.dataset.batch_size to {b_ok} or less"
            if b_ok
            else "refused: this input doesn't fit in GPU memory at batch size 1"
        )
    )
    return (
        f"{PREFIX} CAPACITY batch={b} n_token={n_token} regime={regime} probe_gb={probe_gb:.2f} need_gb={need:.1f} "
        f"resident_gb={resident_gb:.1f} total_gb={total_gb:.1f} verdict={'ok' if ok else advice}"
    )


def kit_dirs():
    """Return the driver and g3cap directories, exiting if a file is missing."""
    from genie3_opt.registry import DRIVER, G3CAP, G3CAP_DRIVER, G3LEAN, KIT
    from genie3_opt.stack import kit_dir

    kitdrv = os.path.join(kit_dir(KIT), *os.path.dirname(DRIVER).split("/"))
    capdir = kit_dir(G3CAP)
    for p in (
        os.path.join(kitdrv, os.path.basename(DRIVER)),
        os.path.join(capdir, G3LEAN),
        os.path.join(capdir, G3CAP_DRIVER),
    ):
        if not os.path.isfile(p):
            raise SystemExit(f"g3batch.py: file not found: {p}")
    return kitdrv, capdir


def chunk_pair_transition_per_design(model, n_rows: int) -> int:
    """Set each PairTransition's chunk size to n_rows and return how many were set."""
    from genie3.generation.model.module.transition import PairTransition

    n = 0
    for m in model.modules():
        if isinstance(m, PairTransition):
            m.chunk_size = int(n_rows)
            n += 1
    return n


def n_designs_of(dm, limit=None) -> int:
    n = len(dm.dataset)
    return n if limit is None else min(int(limit), n)


def featurize_batches(dm, device, batch_size: int, limit=None) -> Iterator[Tuple[List[str], Dict, Dict]]:
    """Yield (names, device batch, CPU features) one batch at a time.

    Device features are prepared as in runner.py test_step.
    """
    import numpy as np
    import torch
    from genie3.generation.utils.feat_utils import prepare_tensor_features

    ds = dm.dataset
    n = n_designs_of(dm, limit)
    idx = np.arange(n)
    for i in range(0, n, batch_size):
        feats_np, names = ds[idx[i : i + batch_size]]
        raw = {k: torch.as_tensor(v).unsqueeze(0) for k, v in feats_np.items()}
        bd = prepare_tensor_features({k: v.to(device) for k, v in raw.items()}, reduce_dim=0)
        bd["_g3fast_cond_group_max"] = int(bd["cond_group"].max().item())
        yield [str(x) for x in names], bd, raw


def record_layouts(featurizer) -> List[str]:
    """Return a list that collects each layout (motif segments and scaffold lengths) that the featurizer samples."""
    layouts, create = [], featurizer.create_np_features_from_config

    def create_and_record(*args, **kwargs):
        result = create(*args, **kwargs)
        layouts.append(result[1].strip())
        return result

    featurizer.create_np_features_from_config = create_and_record
    return layouts


def step_vectors(tab, B: int, device) -> list:
    import torch

    return [torch.Tensor([s] * B).int().to(device) for s in tab.steps]


def write_batch(config, raw_cpu: Dict, names: List[str], xs, outdir: str, ai=None) -> None:
    from genie3.generation.runner.postprocess import postprocess

    outputs = {"xl": xs.detach().cpu()}
    if ai is not None:
        outputs["ai"] = ai.detach().cpu()
    postprocess(source=config.dataset.source, outputs=outputs, batch=(raw_cpu, [(n,) for n in names]), outdir=outdir)


def lever_line(ev: dict) -> str:
    return (
        f"{PREFIX} LEVER g3batch batch={ev.get('batch')} cuda_graphs={int(bool(ev.get('cuda_graphs')))} "
        f"hoist={int(bool(ev.get('hoist')))} reuse_graphs={ev.get('reuse_graphs')} "
        f"pt_chunk={ev.get('pt_chunk') or 'stock'} compile={ev.get('compile') or 'none'} "
        f"lean_pair={int(bool(ev.get('lean_pair')))} wide={int(bool(ev.get('wide')))} "
        f"alloc={ev.get('alloc') or 'default'} tf32={int(bool(ev.get('tf32')))} policy={ev.get('policy')} "
        f"graph_captures={ev.get('graph_captures')} graph_reuses={ev.get('graph_reuses')} "
        f"cache_hits={ev.get('cache_hits')} cache_misses={ev.get('cache_misses')} hoist_fills={ev.get('hoist_fills')} "
        f"hoist_anomalies={ev.get('hoist_anomalies')} patches={int(bool(ev.get('patches')))} "
        f"trimul={ev.get('trimul', 'stock')} batches={ev.get('batches_done')}/{ev.get('batches')} "
        f"finished={int(bool(ev.get('finished')))} capacity={'refused' if ev.get('capacity_refused') else 'ok'}"
    )


def main(argv=None) -> int:
    from genie3_opt import jitdirs, kernels as KK, trimul as KT
    from genie3_opt import sampling as SMP
    from genie3_opt.outputs import write_scaffold_info

    ap = argparse.ArgumentParser(
        prog="g3batch.py",
        description="Run Genie 3 generation in exact or fast mode. Usually started by 'genie3-opt design'.",
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--batch-size", type=int, default=8, help="Number of designs per batch.")
    ap.add_argument("--cuda-graphs", action="store_true", help="Run the denoiser as a CUDA graph.")
    ap.add_argument(
        "--hoist",
        action="store_true",
        help="Compute the pair features that don't depend on the timestep once per batch.",
    )
    ap.add_argument(
        "--reuse-graphs", type=int, default=0, help="Number of CUDA graphs to keep for later batches of the same shape."
    )
    ap.add_argument(
        "--pt-chunk",
        choices=("design",),
        default=None,
        help="Run the pair transition on one design at a time instead of 4 rows at a time.",
    )
    ap.add_argument(
        "--compile", action="store_true", help="Compile the denoiser with torch.compile (needs --cuda-graphs)."
    )
    ap.add_argument(
        "--lean-pair", action="store_true", help="Save memory by freeing pair tensors early and updating them in place."
    )
    ap.add_argument(
        "--wide-capture",
        action="store_true",
        help="Include the per-step pair features in the CUDA graph (needs --cuda-graphs, --hoist and --lean-pair).",
    )
    ap.add_argument(
        "--alloc",
        choices=("expandable",),
        default=None,
        help="Use expandable segments in PyTorch's allocator, and estimate memory use once per input shape.",
    )
    ap.add_argument("--tf32", action="store_true", help="Use TF32 matrix multiplications (lower precision).")
    ap.add_argument("--trimul", choices=KT.CHOICES, default=KT.DEFAULT, help="Triangle multiplication to use: stock (the original) or fpf (a fused, lower-precision kernel).")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--timings", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tag", default="run")
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="Accepted for compatibility with 'genie3 generate'. Progress is always printed.",
    )
    ap.add_argument("--shard-id", type=int, default=0, help="Zero-based index of the shard to generate (default: 0).")
    ap.add_argument(
        "--num-shards", type=int, default=1, help="Number of shards to split each problem's designs into (default: 1)."
    )
    args = ap.parse_args(argv)
    if args.batch_size < 1:
        raise SystemExit("g3batch.py: --batch-size must be >= 1")
    if args.reuse_graphs and not args.cuda_graphs:
        raise SystemExit("g3batch.py: --reuse-graphs needs --cuda-graphs")

    hits = P.tf32_override_env()
    if hits:
        raise SystemExit(f"g3batch.py: {P.tf32_override_refusal(hits)}")
    if args.compile:  # Set this early, since newer torch versions choose a shared folder during later imports.
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", jitdirs.inductor_cache_dir())
    kitdrv, capdir = kit_dirs()
    sys.path.insert(0, kitdrv)
    import g3fast as G  # noqa: E402
    import g3fast_patches  # noqa: E402

    sys.path.insert(0, capdir)
    import g3cap as C  # noqa: E402
    import g3lean as L  # noqa: E402
    import logging
    import torch

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")
    too_late = args.alloc == "expandable" and torch.cuda.is_initialized()
    if args.alloc == "expandable":  # Allocator settings are read at CUDA init, so set them first.
        conf = os.environ.get(
            "PYTORCH_CUDA_ALLOC_CONF", os.environ.get("PYTORCH_ALLOC_CONF", "") if torch.__version__ >= "2.10" else ""
        )
        if "expandable_segments" not in conf:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (conf + "," if conf else "") + "expandable_segments:True"
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    T: dict = {
        "argv": sys.argv[1:] if argv is None else list(argv),
        "driver": "g3batch",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "tag": args.tag,
    }
    ev: dict = {
        "batch": args.batch_size,
        "cuda_graphs": args.cuda_graphs,
        "hoist": args.hoist,
        "reuse_graphs": args.reuse_graphs,
        "pt_chunk": None,
        "compile": None,
        "lean_pair": 0,
        "wide": 0,
        "alloc": None,
        "tf32": args.tf32,
        "policy": None,
        "graph_captures": 0,
        "graph_reuses": 0,
        "graph_evictions": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "hoist_fills": 0,
        "hoist_anomalies": 0,
        "patches": False,
        "batches": None,
        "batches_done": 0,
        "finished": False,
        "trimul": args.trimul,
    }
    if args.alloc == "expandable":
        T["alloc"] = {"conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "probe": "once-per-shape"}
        ev["alloc"] = "expandable"
    t_all = time.perf_counter()
    rc = 0
    try:
        if not (args.num_shards >= 1 and 0 <= args.shard_id < args.num_shards):
            raise SystemExit(
                f"g3batch.py: --shard-id {args.shard_id} --num-shards {args.num_shards}: the shard index is 0 <= K < M"
            )
        if edits := G.edits() + ["code that starts CUDA early"] * too_late:
            T["refused"] = edits
            raise SystemExit(f"The exact and fast modes don't support {', '.join(edits)}.")
        exp, config, model, diffusion, sampler, dm, setup_s, seed = G.build_everything(
            args.config, dev, args.seed, args.outdir, shard_id=args.shard_id, num_shards=args.num_shards
        )
        if args.num_shards > 1:
            T["shard"] = f"{args.shard_id}/{args.num_shards}"
        beyond = [k for k in ("predict_sidechain",) if getattr(sampler, k, False)]
        if (
            getattr(sampler, "_beam_search", None) is not None
            or getattr(getattr(config, "inference", None), "search", None) is not None
        ):
            beyond.append("inference.search")
        beyond += G.refusals(model, sampler) + (G.patches() or ["a forward hook or patched layer"] * G.hooked(model))
        if beyond:
            T["refused"] = beyond  # design.py then runs the request in `off` mode, or tells the user to.
            raise SystemExit(f"The exact and fast modes don't support {', '.join(beyond)}.")
        if args.tf32 and limited_by_mps(torch.cuda.get_device_properties(dev)):
            T["inaccurate"] = (
                "an MPS limit, which can make fast mode's results wrong on this GPU (request a "
                "whole GPU to use fast mode)"
            )
            raise SystemExit(T["inaccurate"])  # design.py then runs the request in `exact` mode.
        predict_sequence = bool(getattr(sampler, "predict_sequence", False))
        T["predict_sequence"] = predict_sequence
        T["model_setup_s"] = round(setup_s, 3)
        T["seed"] = seed
        # Without --tf32, verify that upstream's fp32 matmul policy is active.
        if args.tf32:
            T["precision_policy"] = P.apply(POLICY_TF32, torch)
        else:
            T["precision_policy"] = P.expect(POLICY_FP32, torch)
        rb = P.live(torch)
        if bool(rb["matmul_tf32"]) is not bool(args.tf32):
            raise SystemExit(
                f"g3batch.py: expected TF32 to be {'on' if args.tf32 else 'off'}, but PyTorch reports "
                f"matmul_tf32={rb['matmul_tf32']} matmul={rb['matmul']}"
            )
        T["numerics_readback"] = rb
        T["tf32"] = bool(rb["matmul_tf32"])
        T["matmul_precision"] = rb["matmul"]
        ev["tf32"] = T["tf32"]
        ev["policy"] = T["precision_policy"]["policy"]
        g3fast_patches.apply(verbose=False)
        from genie3_opt.stack import kit_levers_applied, triton_fault

        markers = kit_levers_applied()
        T["patches"] = len(markers) == 2 and markers
        ev["patches"] = bool(T["patches"])
        if args.hoist:
            C.install_hoist()
            T["hoist"] = True
        if args.compile and not args.cuda_graphs:
            raise SystemExit("g3batch.py: --compile needs --cuda-graphs")
        if args.wide_capture and not (args.cuda_graphs and args.hoist and args.lean_pair):
            raise SystemExit("g3batch.py: --wide-capture needs --cuda-graphs, --hoist and --lean-pair")
        if args.trimul == "fpf":
            if why := triton_fault(capability := torch.cuda.get_device_capability(dev)):
                T["lost"], args.compile = ["L7", "L16"], False
            elif capability < (8, 0):
                T["lost"], why = ["L7"], "the fused triangle multiplication doesn't support this GPU"
            if why:
                args.trimul = ev["trimul"] = "stock"
                print(f"{PREFIX} WARNING: SPEED-UP OFF: {', '.join(T['lost'])}: {why}.", file=sys.stderr, flush=True)
        if args.lean_pair:
            n_lt = L.install_lt_release()
            n_tm = L.install_trimul_lean() if args.trimul == "stock" else 0
            T["lean_pair"] = {"lt_release": n_lt, "trimul_lean": n_tm}
            ev["lean_pair"] = 1
        if args.wide_capture:
            T["wide_capture"] = {"graphs": 0}
            ev["wide"] = 1
        if args.trimul == "fpf":  # Enable the fused TriMul kernel before the first capture so graphs record it.
            T["trimul_route"] = KT.enable()
        tab = G.StepTables(sampler, dev)
        T["sampler"] = {
            "n_timestep": tab.n_timestep,
            "n_sample_step": tab.n_sample_step,
            "step_size": tab.step_size,
            "eta": tab.eta,
            "noise_scale": tab.noise_scale,
            "direction_scale": tab.direction_scale,
        }
        B = int(args.batch_size)
        T["n_designs"] = n_designs_of(dm, args.limit)
        T["stock_batch"] = B
        n_batches = -(-T["n_designs"] // B)
        T["batches"] = n_batches
        ev["batches"] = n_batches
        T["n_token"] = []
        T["featurize_s"] = 0.0
        cache = C.GraphCache(int(args.reuse_graphs)) if args.cuda_graphs else None
        gen = torch.cuda.default_generators[dev.index or 0]
        svec_by_b: Dict[int, list] = {}
        probe_seen: Dict[tuple, float] = {}
        per_batch: List[dict] = []
        layouts = record_layouts(dm.dataset.featurizer) if config.dataset.source == "motif" else []
        write_s = 0.0
        n_checks = 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        peak_sofar = 0
        with torch.inference_mode():
            STATE0 = G.global_numerics_state()
            T["global_numerics_state"] = STATE0
            feed = featurize_batches(dm, dev, B, args.limit)
            for bi in range(n_batches):
                t_f = time.perf_counter()
                names, bd, raw = next(feed)
                T["featurize_s"] += time.perf_counter() - t_f
                T["n_token"].append(int(bd["token_mask"].shape[1]))
                b = int(bd["gt_atom_positions"].shape[0])
                n_tok = int(bd["token_mask"].shape[1])
                # On pre-Ampere GPUs, skip torch.compile above 90 tokens.
                if args.compile and T.get("lost") and n_tok > 90:
                    T["lost"], args.compile = ["L7", "L16"], False
                    print(
                        f"{PREFIX} WARNING: SPEED-UP OFF: L16: on GPUs older than the A100, "
                        "compiling stops above 90 tokens.",
                        file=sys.stderr,
                        flush=True,
                    )
                if args.pt_chunk == "design":  # Set the chunk size before capture, since a graph records it.
                    n_pt = chunk_pair_transition_per_design(model, n_tok)
                    rows = T.setdefault("pt_chunk", {"chunk": "design", "modules": n_pt, "rows": []})["rows"]
                    if n_tok not in rows:
                        rows.append(n_tok)
                    ev["pt_chunk"] = "design"
                if b not in svec_by_b:
                    svec_by_b[b] = step_vectors(tab, b, dev)
                t_b = time.perf_counter()
                t_p = t_b
                # The probe resets the peak counter, so track the peak here.
                peak_sofar = max(peak_sofar, torch.cuda.max_memory_allocated())
                saved = gen.get_state()
                psig = (C.feat_signature(bd), b) if args.alloc else None
                if psig is not None and psig in probe_seen:
                    probe_gb = probe_seen[psig]
                else:
                    # Probe only if one design could fit a graph, since the probe needs memory too.
                    probe_gb = n_tok**2 * STOCK_PAIR_BYTES / 2**30
                    if probed := capacity_verdict_yielding(1, probe_gb, "graph", cache)[1]:
                        probe_gb = probe_forward_gb(model, bd, b, svec_by_b[b][0], tab.n_timestep)
                        if psig is not None:
                            probe_seen[psig] = probe_gb
                torch.cuda.synchronize()
                gen.set_state(saved)
                if bi == 0 and probed and args.trimul == "fpf" and KT.word().startswith("fallback:"):
                    T["inaccurate"] = "a kernel that doesn't support this GPU or model (see design.log)"
                    raise SystemExit(T["inaccurate"])
                regime = capacity_regime(bool(args.cuda_graphs))
                need, fits, b_ok, resident_gb, total_gb, evicted = capacity_verdict_yielding(b, probe_gb, regime, cache)
                ev["graph_evictions"] += evicted
                # Without a graph, cached features or larger chunks, a batch needs no more memory than in upstream.
                hoist, pairs = args.hoist, b * (n_tok + model.pair_transform_net.n_global_token) ** 2
                if not fits and pairs < min(
                    MAX_ELEMENTS / model.pair_feature_net.linear_zi.out_features,
                    (total_gb - resident_gb) * 2**30 / STOCK_PAIR_BYTES,
                ):
                    ev["large_batches"] = ev.get("large_batches", 0) + 1
                    if ev["large_batches"] == 1:
                        print(
                            f"{PREFIX} WARNING: SPEED-UP OFF: Large batches run without most optimizations, to save "
                            "GPU memory." + (f" To keep them, try --batch_size {b_ok}." if b_ok else ""),
                            file=sys.stderr,
                            flush=True,
                        )
                    regime, fits, hoist = "eager", True, False
                    if args.pt_chunk == "design":
                        chunk_pair_transition_per_design(model, STOCK_CHUNK_ROWS)
                probe_s = time.perf_counter() - t_p
                T.setdefault("capacity", []).append(
                    {
                        "batch": b,
                        "n_token": n_tok,
                        "regime": regime,
                        "probe_gb": round(probe_gb, 3),
                        "need_gb": round(need, 2),
                        "resident_gb": round(resident_gb, 2),
                        "total_gb": round(total_gb, 1),
                        "fits": fits,
                        "probe_s": round(probe_s, 3),
                        "evicted_graphs": evicted,
                    }
                )
                T["probe_s"] = round(T.get("probe_s", 0.0) + probe_s, 3)
                print(
                    capacity_line(b, n_tok, regime, probe_gb, need, resident_gb, total_gb, fits, b_ok),
                    file=sys.stderr,
                    flush=True,
                )
                if not fits:
                    ev["capacity_refused"] = {
                        "batch": b,
                        "n_token": n_tok,
                        "regime": regime,
                        "probe_gb": round(probe_gb, 3),
                        "need_gb": round(need, 1),
                        "suggest_batch": b_ok,
                    }
                    raise SystemExit(EXIT_CAPACITY)
                SB = svec_by_b[b]
                mask = bd["gt_atom_mask"]
                if hoist:
                    bd["_g3cap_hoist"] = True
                hoist_pre = "_g3cap_static" in bd
                gd, how, sig = None, "eager", None
                if regime == "graph":
                    sig = C.feat_signature(bd)
                    gd = cache.take(sig)
                    if gd is None:
                        t_c = time.perf_counter()
                        # Save the RNG state, since graph capture registers the default generator.
                        saved = gen.get_state()
                        gd = G.GraphedDenoiser(
                            model,
                            bd,
                            tab.n_timestep,
                            pool=None,
                            compile=("inductor" if args.compile else None),
                            wide=bool(args.wide_capture),
                        )
                        if args.wide_capture:
                            T["wide_capture"]["graphs"] += 1
                        if args.compile:
                            T["compile"] = {"backend": "inductor", "shapes": ev["graph_captures"] + 1}
                            ev["compile"] = "inductor"
                        torch.cuda.synchronize()
                        gen.set_state(saved)
                        T.setdefault("graph_capture_s", []).append(round(time.perf_counter() - t_c, 3))
                        ev["graph_captures"] += 1
                        how = "capture"
                    else:
                        C.rebind_graph(gd, bd)
                        how = "reuse"
                live = gd.batch if gd is not None else bd
                if how == "reuse":
                    hoist_pre = hoist_pre or "_g3cap_static" in live
                # Reverse diffusion follows sampler.py:98-110 / ddim.py _step.
                xs = SMP.sample_batch(gd, model, bd, tab, SB, mask, G.ddim_math)
                ai, seq_s = None, 0.0
                if predict_sequence:  # Run upstream's sequence stage, Sampler._sample_sequence.
                    t_q = time.perf_counter()
                    # Copy the batch dict because _sample_sequence modifies it.
                    seq = {k: v for k, v in live.items() if not str(k).startswith("_g3cap")}
                    ai = sampler._sample_sequence(model, seq, xs)
                    del seq
                    torch.cuda.synchronize()
                    seq_s = time.perf_counter() - t_q
                hoist_how = "off"
                if hoist:
                    filled = "_g3cap_static" in live
                    hoist_how = "fill" if (filled and not hoist_pre) else ("stale" if hoist_pre else "miss")
                    ev["hoist_fills"] += int(hoist_how == "fill")
                    ev["hoist_anomalies"] += int(hoist_how != "fill")
                if gd is not None:
                    cache.give(sig, gd)
                    gd = None
                ev["graph_reuses"] += int(how == "reuse")
                torch.cuda.synchronize()
                wall = time.perf_counter() - t_b
                per_batch.append(
                    {
                        "names": names,
                        "n_token_pad": int(bd["token_mask"].shape[1]),
                        "n_token_real": [int(v) for v in bd["token_mask"].sum(dim=1).tolist()],
                        "wall_s": round(wall, 3),
                        "probe_s": round(probe_s, 3),
                        "graph": how,
                        "hoist": hoist_how,
                    }
                )
                G.assert_global_state(STATE0, f"after batch {bi + 1}")
                n_checks += 1
                t_w = time.perf_counter()
                write_batch(config, raw, names, xs, args.outdir, ai=ai)
                G.assert_global_state(STATE0, f"after writing batch {bi + 1}")
                dtw = time.perf_counter() - t_w
                write_s += dtw
                per_batch[-1]["write_s"] = round(dtw, 3)
                if predict_sequence:
                    per_batch[-1]["sequence_s"] = round(seq_s, 3)
                ev["batches_done"] = bi + 1
                print(
                    f"{PREFIX} BATCH {bi + 1}/{n_batches} designs={len(names)} "
                    f"n_token={int(bd['token_mask'].shape[1])} graph={how} hoist={hoist_how} wall_s={wall:.3f}",
                    flush=True,
                )
                bd.pop("_g3cap_static", None)
                del bd, raw, live, ai  # Drop references to this batch before the next batch's memory check.
            T["featurize_s"] = round(T["featurize_s"], 3)
            if ev["batches_done"] != n_batches or sum(len(p["names"]) for p in per_batch) != T["n_designs"]:
                raise SystemExit(
                    f"g3batch.py: the run is incomplete. Generated {ev['batches_done']}/{n_batches} batches and "
                    f"{sum(len(p['names']) for p in per_batch)}/{T['n_designs']} designs."
                )
            T["numerics_readback_end"] = P.live(torch)
        if len(layouts) == T["n_designs"]:  # Only motif runs record layouts, one per design.
            write_scaffold_info(args.outdir, dict(zip((name for p in per_batch for name in p["names"]), layouts)))
        if cache is not None:
            ev["cache_hits"], ev["cache_misses"] = cache.hits, cache.misses
            if args.reuse_graphs > 0:
                T["graph_cache"] = {
                    "capacity": cache.capacity,
                    "hits": cache.hits,
                    "misses": cache.misses,
                    "kept": cache.n,
                    "captures": ev["graph_captures"],
                    "evictions": ev["graph_evictions"],
                }
            cache.clear()
        T["per_batch"] = per_batch
        T["sampling_loop_s"] = round(sum(p["wall_s"] for p in per_batch), 3)
        T["s_per_design_sampling"] = round(T["sampling_loop_s"] / max(1, T["n_designs"]), 4)
        if len(per_batch) > 1:
            rest = per_batch[1:]
            T["s_per_design_steady"] = round(
                sum(p["wall_s"] for p in rest) / max(1, sum(len(p["names"]) for p in rest)), 4
            )
        T["write_s"] = round(write_s, 3)
        T["peak_mem_GB_sampling"] = round(max(peak_sofar, torch.cuda.max_memory_allocated()) / 2**30, 3)
        T["global_state_checks_passed"] = n_checks
        ev["finished"] = True
    finally:
        T["total_s"] = round(time.perf_counter() - t_all, 3)
        if T.get("n_designs"):
            T["s_per_design_total_inprocess"] = round(T["total_s"] / T["n_designs"], 4)
        T["trimul"] = KT.evidence()
        T["kernels"] = KK.census(T["trimul"], tf32=T.get("tf32"))
        T["lever"] = ev
        if args.timings:
            os.makedirs(os.path.dirname(os.path.abspath(args.timings)), exist_ok=True)
            json.dump(T, open(args.timings, "w"), indent=1, default=str)
        if args.trimul == "fpf":
            print(KT.lever_line(), file=sys.stderr, flush=True)
        print(KK.line(T["kernels"]), file=sys.stderr, flush=True)
        print(lever_line(ev), file=sys.stderr, flush=True)
    short = {k: v for k, v in T.items() if k not in ("per_batch", "n_token", "global_numerics_state")}
    print(json.dumps(short, indent=1, default=str))
    return rc


if __name__ == "__main__":
    sys.exit(main())
