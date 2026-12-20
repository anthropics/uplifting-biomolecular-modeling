"""Row-shard RF3's pair representation over one node's GPUs for `--mode big --n_gpu P`.

Each rank holds only its rows `z[r0:r1]` of the unbatched pair tensor `[I, I, 128]`.
`opt_core.mem.rowpair` implements the sharded operations and collectives. This module patches RF3's
modules to call them. Results are close to, but not bit-identical with, a one-GPU run.
"""

from __future__ import annotations

import functools
import math
import multiprocessing
import os
import signal
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import _core
from . import templ as _templ
from .scripts import ask_for_one_gpu

LEVER = "rowpair"
STRATEGY = "F7.tensor_parallel"
OUT_TOKEN = "out_dir="  # Hydra override that sets the output directory.
RANKS_SUFFIX = ".ranks"  # Directory suffix for rank logs and the scratch files of ranks > 0.
TP_NCCL_TIMEOUT_S = 1800.0
SAVE_TIMEOUT_S = 24 * 3600.0
ALIGN = 1  # Row alignment of the shard boundaries.
TRIATT_ROWS = 256  # Row chunk size for triangle attention and the pair transition.
TRIMUL_CHUNK = 256  # Column block size of the sharded triangle-multiplication contraction.
GRAPH_MODE_TP = "replay"  # Run the sampler eagerly with pregenerated random numbers.
TRIATT_KERNELS = ("torch", "flash_triattn", "cueq")
TP_TRIATT_KERNEL = "flash_triattn"  # Triangle-attention kernel per row block. ROWPAIR_TRIATT_CORE overrides it.
TRIMUL_KERNELS = ("torch", "fpf_v4")
TP_TRIMUL_KERNELS = "fpf_v4"  # Fused triangle-multiplication kernels. ROWPAIR_TRIMUL_KERNELS=torch disables them.
TP_KERNEL_MIN_TOKENS = 2048  # Token count below which the fused triangle kernels are not used.

# Each entry is (site, module, class, attribute, implementation, communication, numerics).
SITES: Tuple[Tuple[str, str, str, str, str, str, str], ...] = (
    (
        "entry",
        "rf3.model.RF3",
        "RF3WithConfidence",
        "forward",
        "broadcasts rank 0's input dict to every rank (bcast.sync_tensordict_from_rank0)",
        "broadcast",
        "bitwise (data movement)",
    ),
    (
        "entry_rf3",
        "rf3.model.RF3",
        "RF3",
        "forward",
        "the same entry sync for the confidence-free model class",
        "broadcast",
        "bitwise (data movement)",
    ),
    (
        "pair_init",
        "rf3.model.layers.pairformer_layers",
        "FeatureInitializer",
        "forward",
        "creates the pair representation directly as row shards, after broadcasting S_inputs and S_init from rank 0",
        "broadcast of S_inputs/S_init",
        "row-local",
    ),
    (
        "recycler",
        "rf3.model.RF3_structure",
        "Recycler",
        "forward",
        (
            "runs each recycle (template embedder, MSA module, 48 pairformer blocks) on row shards without "
            "gathering the pair representation"
        ),
        "ring / all-to-all / bias all-gather / row all-gather (pair stack), all-gather (PWA)",
        "band (tile schedule printed)",
    ),
    (
        "distogram",
        "rf3.model.RF3_structure",
        "DistogramHead",
        "forward",
        "computes the distogram logits per row shard without gathering them, because inference does not use them",
        "all-to-all",
        "row-local",
    ),
    (
        "conf_head",
        "rf3.model.layers.af3_auxiliary_heads",
        "ConfidenceHead",
        "forward",
        (
            "runs the confidence head on row shards and reduces PAE/PDE per row block, with the expected matrices "
            "copied to host memory on rank 0"
        ),
        "pair stack collectives + one T gather + host row gathers",
        "band",
    ),
    (
        "denoiser",
        "rf3.model.RF3_structure",
        "DiffusionModule",
        "forward",
        "broadcasts rank 0's denoiser input X_noisy_L to every rank at each step, so the ranks do not drift apart",
        "one broadcast of [D, L, 3] per step",
        "rank 0's state (no arithmetic)",
    ),
    (
        "diff_cond",
        "rf3.model.RF3_structure",
        "DiffusionConditioning",
        "forward_hoisted",
        "computes the diffusion pair conditioning on row shards once per sampling run",
        "none",
        "row-local",
    ),
    (
        "dit",
        "rf3.model.layers.af3_diffusion_transformer",
        "DiffusionTransformer",
        "forward",
        (
            "runs the diffusion transformer with local query rows and full keys and values, caching the "
            "bias rows per sampling run"
        ),
        "all-gather of the activation rows per block",
        "row-local",
    ),
    (
        "compile",
        "rf3.utils.predicted_error",
        "-",
        "compile_af3_style_confidence_outputs",
        "runs RF3's confidence output compilation on the expected PAE/PDE matrices in host memory on rank 0",
        "none",
        "verbatim",
    ),
    (
        "metric_ptm",
        "rf3.metrics.predicted_error",
        "ComputePTM",
        "compute",
        "computes pTM from the TM scores reduced per row block",
        "none",
        "verbatim",
    ),
    (
        "metric_iptm",
        "rf3.metrics.predicted_error",
        "ComputeIPTM",
        "compute",
        "computes ipTM the same way as metric_ptm, over the four interface masks",
        "none",
        "verbatim",
    ),
    (
        "noise_init",
        "rf3.diffusion_samplers.inference_sampler",
        "SampleDiffusion",
        "_get_initial_structure",
        "broadcasts rank 0's initial noise draw to every rank and checks that the ranks agree",
        "one broadcast + all-gather of 3 integers",
        "rank 0's draw (no arithmetic)",
    ),
    (
        "featurise",
        "foundry.inference_engines.base",
        "BaseInferenceEngine",
        "_construct_pipeline",
        (
            "runs featurization on rank 0 only, broadcasts the featurized example to the other ranks and checks that "
            "all ranks have identical features"
        ),
        "per input: one store rendezvous, one object broadcast, the feature broadcasts and one checksum all-reduce",
        "rank 0's features (data movement)",
    ),
    (
        "h2d",
        "lightning.fabric.fabric",
        "Fabric",
        "to_device",
        (
            "with ROWPAIR_MSA_HOST set, keeps the raw MSA stack in pinned host memory and moves each recycle's "
            "rows to the GPU when needed"
        ),
        "per-cycle chunked broadcast of [S, I, c] (rank0)",
        "bitwise (data movement; cast after select)",
    ),
    (
        "noise_predraw",
        "rf3.diffusion_samplers.inference_sampler",
        "SampleDiffusion",
        "_predraw",
        "broadcasts rank 0's pre-drawn random tensors for sampling to every rank and checks that the ranks agree",
        "one broadcast + all-gather of 3 integers per tensor",
        "rank 0's draws (no arithmetic)",
    ),
    (
        "templ_feats",
        "rf3.data.ground_truth_template",
        "-",
        "featurize_noised_ground_truth_as_template_distogram",
        (
            "builds the noised-template distogram feature from per-token values instead of dense [N, N] tensors, so "
            "the template embedder creates its pair rows directly"
        ),
        "none (the entry sync carries the precursors)",
        "bitwise (same rows as the dense feature)",
    ),
)
SEAMS = (  # Functions in this package that are replaced when n_gpu > 1.
    (
        "pair_windows",
        "rosettafold3_opt.levers",
        "PAIR_WINDOWS",
        "computes the atom encoder's token-pair window term from the conditioned row shard",
        "all-gather of the band [I, 2W+1, 16]",
        "row-local",
    ),
)
REPLICATED: Tuple[str, ...] = (
    (
        "the featurized example (computed on rank 0 and broadcast to the other ranks, except the raw MSA stack when "
        "ROWPAIR_MSA_HOST is set)"
    ),
    "S / S_inputs / S_init and the per-token features (S_inputs, S_init broadcast from rank 0 after the atom encoder)",
    "the MSA representation m [S, I, 64] (msa_m=replicated)",
    "the gathered triangle-attention bias [I, I, 4] per call",
    "atom tensors, the windowed atom pair and the atom transformer",
    "the diffusion activations a [D, I, 768] (query rows local, gathered per block) and the predicted coordinates",
)
CONFLICTS = {  # Some of the optimizations disabled when n_gpu > 1, with the reasons.
    "fpf_trimul": (
        "the FPF triangle-multiplication kernel needs whole tiles and cannot run on a row shard, so the row-sharded "
        "contraction runs instead"
    ),
    "fpf_res": "the fused residual epilogue is part of the FPF kernel",
    "graph": (
        f"a captured denoiser step would include the transformer's collectives, so RF3_CUDAGRAPH={GRAPH_MODE_TP} "
        "(eager replay of the same pre-drawn random tensors)"
    ),
    "dtk": (
        "the diffusion transformer's token attention runs row-sharded and never calls "
        "AttentionPairBiasDiffusion.forward, where the dtk kernel is used"
    ),
}


class RowpairUnavailable(RuntimeError):
    """Raised when n_gpu > 1 is requested but opt_core has no `mem.rowpair`."""


_RP: Dict[str, Any] = {}


def _rp(name: str = ""):
    """Import `opt_core.mem.rowpair[.name]` on first use."""
    key = "mem.rowpair" + ("." + name if name else "")
    mod = _RP.get(key)
    if mod is None:
        try:
            mod = _core.load(key)
        except (ImportError, AttributeError) as e:
            raise RowpairUnavailable(
                f"core_missing:opt_core.{key} (n_gpu > 1 requires a newer opt_core: {e})"
            ) from None
        _RP[key] = mod
    return mod


def _torch():
    return _rp("_torch").torch


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "").strip()
    try:
        return int(v) if v else int(default)
    except ValueError:
        return int(default)


def plan(n_gpu: int = 1, mode: Optional[str] = None) -> dict:
    """Describe the sharding plan for `n_gpu` without importing torch."""
    p = int(n_gpu)
    if p < 1:
        raise ValueError(f"n_gpu must be >= 1 (got {n_gpu!r})")
    keys = ("site", "module", "cls", "attr", "statement", "comm", "numerics")
    return {
        "lever": LEVER,
        "strategy": STRATEGY,
        "n_gpu": p,
        "sharding": "rowpair" if p > 1 else "none",
        "scheme": "rowpair" if p > 1 else "none",
        "reason": None,
        "mode": mode,
        "installs": [(f"{mod}.{attr}" if cls == "-" else f"{cls}.{attr}") for _, mod, cls, attr, _, _, _ in SITES]
        + [f"{mod}.{attr}" for _, mod, attr, _, _, _ in SEAMS]
        if p > 1
        else [],
        "sites": [dict(zip(keys, row)) for row in SITES]
        + [dict(zip(("site", "module", "attr", "statement", "comm", "numerics"), row)) for row in SEAMS],
        "replicated": list(REPLICATED),
        "conflicts": dict(CONFLICTS) if p > 1 else {},
        "numerics": "band (fast-mode numerics, not bit-identical to a single-GPU run)"
        if p > 1
        else "the mode's own (nothing installed)",
        "knobs": {
            "ROWPAIR_TRIATT_QROWS": "0 (one call per row batch)",
            "align": ALIGN,
            "triatt_rows": TRIATT_ROWS,
            "trimul_chunk": TRIMUL_CHUNK,
        },
    }


def rank_argv(argv: Sequence[str], rank: int, scratch_dir: str) -> List[str]:
    """Return the command line of `rank`, giving ranks > 0 a scratch output directory."""
    r = int(rank)
    out = list(argv)
    if r == 0:
        return out
    hits = [i for i, tok in enumerate(out) if isinstance(tok, str) and tok.startswith(OUT_TOKEN)]
    if len(hits) != 1:
        raise ValueError(
            f"rank_argv: expected exactly one {OUT_TOKEN!r} token in the child argv, found {len(hits)}: ranks "
            "> 0 need a scratch out_dir"
        )
    out[hits[0]] = OUT_TOKEN + os.path.join(scratch_dir, f"rank{r}")
    return out


def skip_as_rank0(module) -> None:
    """Make ranks > 0 skip the same inputs as rank 0."""
    read = module.prepare_inference_inputs_from_paths

    @functools.wraps(read)
    def same_inputs(inputs, existing_outputs_dir=None, *args, **kwargs):
        if existing_outputs_dir and not is_output_rank():
            existing_outputs_dir = os.path.dirname(existing_outputs_dir).removesuffix(RANKS_SUFFIX) or "."
        return read(inputs, existing_outputs_dir, *args, **kwargs)

    module.prepare_inference_inputs_from_paths = same_inputs


def save_on_rank0_only(module) -> None:
    """Save results on rank 0 only. The others wait, since the launcher stops every rank soon after one ends."""

    class DataLoader(module.DataLoader):
        def __iter__(self):
            for item in super().__iter__():
                key, status = f"saved/{CTX['item']}", "failed"
                try:
                    yield item
                    status = "ok"
                finally:  # Release the other ranks even if saving fails.
                    if is_output_rank():
                        _rp("dist").host_signal(key, status)
                if _rp("dist").host_wait(key, SAVE_TIMEOUT_S) != "ok":
                    return

    module.DataLoader = DataLoader
    if not is_output_rank():  # Other ranks' confidence scores are only placeholders.
        skip = module.RF3Output.dump = lambda *_, **__: None
        module.dump_ranking_scores = module.dump_top_ranked_outputs = module.dump_structures = skip


def ranks_dir(argv: Sequence[str]) -> str:
    """Return `<out_dir>.ranks` for the child command `argv`."""
    hits = [tok for tok in argv if isinstance(tok, str) and tok.startswith(OUT_TOKEN)]
    if len(hits) != 1:
        raise ValueError(f"ranks_dir: expected exactly one {OUT_TOKEN!r} token in the child argv, found {len(hits)}")
    return hits[0][len(OUT_TOKEN) :] + RANKS_SUFFIX


def launch_argv(cmd: Sequence[str], env: Dict[str, str], n_gpu: int):
    """Return `(run_ranks, kwargs)` that launch `n_gpu` rank processes."""
    p = int(n_gpu)
    if p <= 1:
        raise ValueError(f"launch_argv: requires n_gpu > 1, got n_gpu={n_gpu}")
    rd = ranks_dir(cmd)
    return run_ranks, {
        "n_gpu": p,
        "argv_of": functools.partial(_rank_argv_of, list(cmd), rd),
        "env": dict(env),
        "log_dir": rd,
    }


def _rank_argv_of(argv: Sequence[str], rd: str, r: int) -> List[str]:
    return rank_argv(argv, r, rd)


def run_ranks(
    *,
    n_gpu: int,
    argv_of: Callable[[int], Sequence[str]],
    env: Dict[str, str],
    log_dir: str,
    stdout=None,
    timeout: Optional[float] = None,
) -> int:
    """Start the rank processes and return 0 or the failing rank's exit code."""
    launch = _rp("launch")
    ev = _rp("evidence")
    sink = stdout if stdout is not None else sys.stderr

    def on_line(line: str) -> None:
        sink.write(line if line.endswith("\n") else line + "\n")
        sink.flush()

    os.makedirs(log_dir, exist_ok=True)
    try:
        launch.run_rank_processes(
            int(n_gpu),
            argv_of=argv_of,
            mode=_rp().MEMORY_MODE,
            env=dict(env, **{launch.ENV_TAG: _report_prefix()}),
            log_dir=log_dir,
            isolate_devices=True,
            nccl_timeout_s=TP_NCCL_TIMEOUT_S,
            run_timeout_s=timeout,
            on_line=on_line,
            what="rosettafold3 rank",
        )
        return 0
    except launch.RankFailed as e:
        on_line(ev.rank_failed_line(_report_prefix(), e))
        code = e.exitcode if isinstance(e.exitcode, int) and e.exitcode not in (0, None) else 1
        return int(code) if code > 0 else 128 - int(code)


def _report_prefix() -> str:
    try:
        from . import report as _report

        return str(_report.PREFIX).strip("[]")
    except Exception:  # noqa: BLE001
        return "rosettafold3-opt"


def is_output_rank() -> bool:
    return os.environ.get("ROWPAIR_RANK", "").strip() in ("", "0")


def env_world() -> int:
    return max(1, _env_int("ROWPAIR_WORLD", 1))


_LOCK = threading.Lock()
CTX: Dict[str, Any] = {
    "installed": False, "census": None, "n_gpu": 1, "rank": 0, "device": None, "patches": None, "layout": None,
    "calls": {}, "sync": {}, "stats": {}, "layouts": {}, "timing": {"trunk": [], "conf": [], "diffusion": []},
    "peaks": {}, "mem_trace": [], "errors": [], "absent_sites": [], "conflicts": {}, "cycle": 0, "fns": {}, "band": {},
    "f": None, "tm": [], "params_guarded": False, "pair_feats": {}, "nxn_census_done": False, "item": 0, "ckpt": None,
    "resume": None, "example_id": None, "trunk_n": None, "park_pool": None, "conf_plan": None, "n_samples": None,
    "msa_host": None, "zinit": None, "zinit_tensor": None,
}


def _count(site: str, kind: str = "sharded") -> None:
    c = CTX["calls"].setdefault(site, {"sharded": 0, "replicated": 0})
    c[kind] = int(c.get(kind, 0)) + 1


def _mem_mark(stage: str) -> None:
    """Record (stage, allocated GiB, peak GiB) for this rank."""
    torch = _torch()
    if not torch.cuda.is_available():
        return
    tr = CTX["mem_trace"]
    if len(tr) >= 64:
        return
    tr.append(
        (stage, round(torch.cuda.memory_allocated() / 2**30, 2), round(torch.cuda.max_memory_allocated() / 2**30, 2))
    )


def _peak_stage(trace) -> Optional[str]:
    best, last = None, -1.0
    for stage, _cur, mx in trace:
        if mx > last:
            best, last = stage, mx
    return best


def state() -> dict:
    """Return this rank's rowpair statistics as a JSON-serializable dict."""
    peaks = dict(CTX["peaks"])
    schedule = {}
    try:
        if CTX["installed"]:
            torch = _torch()
            if torch.cuda.is_available():
                peaks["self_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            schedule = dict(_rp("evidence").schedule_fields())
            apb = CTX.get("apb")
            if apb:
                schedule.update(
                    apb_core=apb["core"],
                    apb_core_src=apb["src"],
                    apb_served=int(apb["served"]),
                    apb_fallback=int(apb["fallback"]),
                    apb_fallback_by=",".join(f"{k}:{v}" for k, v in sorted(apb["by"].items())) or None,
                )
            if CTX.get("opm_row_bytes"):
                schedule["opm_row_bytes"] = int(CTX["opm_row_bytes"])
    except Exception as e:  # noqa: BLE001  # Statistics must not raise at exit.
        CTX["errors"].append(f"state: {type(e).__name__}: {e}")
    lay = CTX["layouts"].get("trunk") or {}
    stats = {}
    for k, st in CTX["stats"].items():
        stats[k] = {a: getattr(st, a, None) for a in ("passes", "slabs", "ring_steps", "tiles", "mode", "RA", "RB")}
    trunk = CTX["timing"]["trunk"]
    return {
        "lever": LEVER,
        "strategy": STRATEGY,
        "installed": bool(CTX["installed"]),
        "n_gpu": int(CTX["n_gpu"]),
        "rank": int(CTX["rank"]),
        "layout": (f"N={lay.get('N')},P={lay.get('P')},align={lay.get('align')}" if lay else None),
        "rows": (",".join(f"{int(a)}:{int(b)}" for a, b in lay["bounds"]) if lay and lay.get("bounds") else None),
        "peak_gib": peaks.get("self_gib"),
        "trunk_s": (round(sum(trunk) / len(trunk), 3) if trunk else None),
        "timing": {k: list(v) for k, v in CTX["timing"].items()},
        "absent_sites": list(CTX["absent_sites"]),
        "mem_trace": list(CTX["mem_trace"]),
        "peak_stage": _peak_stage(CTX["mem_trace"]),
        "sharding": "rowpair" if CTX["installed"] else "none",
        "device": CTX["device"],
        "patched": list(CTX["patches"].names()) if CTX["patches"] is not None else [],
        "layouts": dict(CTX["layouts"]),
        "calls": {k: dict(v) for k, v in CTX["calls"].items()},
        "sync": {k: dict(v) for k, v in CTX["sync"].items()},
        "conflicts": dict(CTX["conflicts"]),
        "replicated": list(REPLICATED),
        "trimul": stats,
        "schedule": schedule,
        "band": dict(CTX["band"]),
        "peaks": peaks,
        "errors": list(CTX["errors"]),
    }


def lever_fields() -> List[Tuple[str, object]]:
    """Return (name, value) status fields for this optimization."""
    st = state()
    if not st["installed"]:
        return [("n_gpu", st["n_gpu"]), ("sharding", "none")]
    ev = _rp("evidence")
    lay = CTX["layouts"].get("trunk") or {}
    pairs = list(ev.fields(st["n_gpu"]))
    pairs += [("N", lay.get("N")), ("P", lay.get("P")), ("R", lay.get("R")), ("row_bounds", st.get("rows"))]
    pairs += [(f"calls_{k}", f"{v['sharded']}s/{v['replicated']}r") for k, v in sorted(st["calls"].items())]
    pairs += [
        (f"sync_{k}", f"{v.get('synced', 0)}synced/{v.get('skipped', 0)}host") for k, v in sorted(st["sync"].items())
    ]
    pairs += [(k, "off:conflict:n_gpu") for k in sorted(st["conflicts"])]
    pairs += [(f"tp_{k}", w) for k, w in sorted(TP_KERNELS.items()) if w is not None]
    pairs += [("replicated", "s,s_inputs,m,tri_bias,atoms,a,x"), ("conf_finish", "row_blocks"), ("distogram", "rows")]
    pairs += list(st["schedule"].items())
    pairs += [
        ("peak_gib", st["peak_gib"]),
        ("peak_stage", st.get("peak_stage")),
        ("mem_trace", ";".join(f"{a}:{b}/{c}" for a, b, c in st.get("mem_trace") or []) or None),
    ]
    return pairs


def _interrupted(signum: int, _) -> None:
    """End this rank at once, since a normal exit can hang waiting for the other ranks."""
    for child in multiprocessing.active_children():
        child.kill()
    os._exit(128 + signum)


def install(
    rep: Optional[dict] = None,
    n_gpu: Optional[int] = None,
    classes: Optional[Dict[str, Any]] = None,
    *,
    init_group: bool = True,
) -> dict:
    """Set up the process group and patch RF3's modules with row-sharded versions.

    Call after the FlashPairformer and `big` optimizations are installed. Installs nothing when
    n_gpu == 1.
    """
    p = env_world() if n_gpu is None else int(n_gpu)
    census = {
        "lever": LEVER,
        "strategy": STRATEGY,
        "n_gpu": p,
        "sharding": "none",
        "scheme": "none",
        "installed": False,
        "patched": [],
        "rank": 0,
        "reason": "n_gpu:1" if p == 1 else None,
        "sites": [row[0] for row in SITES] + [row[0] for row in SEAMS] if p > 1 else [],
        "conflicts": dict(CONFLICTS) if p > 1 else {},
    }
    if p == 1:
        if rep is not None:
            rep["rowpair"] = census
        return census
    rp = _rp()
    with _LOCK:
        if CTX["installed"]:  # A second install is a no-op for the same P and an error otherwise.
            if int(CTX["n_gpu"]) != p:
                raise rp.RowpairRefused(
                    f"rowpair.install called again with n_gpu={p}, but it is already installed "
                    f"with n_gpu={CTX['n_gpu']}"
                )
            census = dict(CTX["census"], reinstall="skipped:already_installed")
            print(
                f"[{_report_prefix()}] ROWPAIR REINSTALL skipped=already_installed n_gpu={p}",
                file=sys.stderr,
                flush=True,
            )
            if rep is not None:
                rep["rowpair"] = census
            return census
        dist = _rp("dist")
        if init_group:
            world = env_world()
            if world != p:
                raise rp.RowpairRefused(
                    f"n_gpu={p} does not match ROWPAIR_WORLD={world}. Rank processes must be started by the "
                    "kit's launcher, not by hand."
                )
            if signal.getsignal(signal.SIGINT) is signal.default_int_handler:
                signal.signal(signal.SIGINT, _interrupted)
            P, rank, device = dist.init_from_env(device_index=_rp("launch").local_rank())
        else:
            P, rank = dist.world()
            device = "cpu"
        if int(P) != p:
            raise rp.RowpairRefused(f"process group size {P} does not match n_gpu={p}")
        patches = _core.load("mem.patchset").PatchSet(LEVER)
        try:
            _install_sites(patches, classes)
        except Exception:
            patches.restore()
            if init_group:
                dist.destroy()
            raise
        census.update(
            sharding="rowpair",
            scheme="rowpair",
            installed=True,
            patched=patches.names(),
            rank=int(rank),
            device=str(device),
            absent_sites=list(CTX["absent_sites"]),
        )
        CTX.update(
            installed=True,
            n_gpu=p,
            rank=int(rank),
            device=str(device),
            patches=patches,
            conflicts=dict(CONFLICTS),
            census=census,
        )
        if rep is not None:
            rep["rowpair"] = census
        return census


def uninstall(destroy_group: bool = True) -> List[str]:
    """Restore the patched methods and optionally destroy the process group."""
    with _LOCK:
        names = []
        if CTX["patches"] is not None:
            names = CTX["patches"].restore()
        if CTX["installed"] and destroy_group:
            _rp("dist").destroy()
        _release_zinit()
        CTX["msa_host"] = None
        CTX.pop("featurise_calls", None)
        CTX.update(
            installed=False,
            census=None,
            n_gpu=1,
            rank=0,
            device=None,
            patches=None,
            layout=None,
            fns={},
            band={},
            featurise_site=False,
        )
        _rp("dist").clear_layout_cache()
        return names


def _install_sites(patches, classes: Optional[Dict[str, Any]] = None) -> None:
    import importlib

    rp = _rp()
    objs: Dict[str, Any] = {}
    for site, modname, clsname, attr, _, _, _ in SITES:
        if classes is not None:
            objs[site] = classes.get(site)
            continue
        try:
            m = importlib.import_module(modname)
            objs[site] = m if clsname == "-" else getattr(m, clsname)
        except (ImportError, AttributeError) as e:
            raise rp.RowpairRefused(
                f"site {site}: failed to import {modname}.{clsname} ({type(e).__name__}: {e}). The required "
                "rf3 version provides it."
            ) from None
    for site, modname, attr, _, _, _ in SEAMS:
        if classes is not None:
            objs[site] = classes.get(site)
            continue
        try:
            objs[site] = importlib.import_module(modname)
        except ImportError as e:
            raise rp.RowpairRefused(f"{site}: failed to import {modname} ({e})") from None
    required = ("pair_init", "recycler")
    for site in required:
        if objs.get(site) is None:
            raise rp.RowpairRefused(f"site {site}: no class given (classes= must include at least {required})")
    Recycler = objs["recycler"]
    f = Recycler.forward
    owner = f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', '?')}"
    if classes is None and owner != "rf3.model.RF3_structure.Recycler.forward":
        raise rp.RowpairRefused(
            f"Recycler.forward has been replaced by {owner}. Optimizations that replace it, such as the FPF trunk "
            "graph `tg`, are not supported with n_gpu > 1."
        )
    # Use the eager sampler, since a captured CUDA graph would contain collectives.
    if classes is None:
        GF = sys.modules.get("rf3.graph_flags")
        if GF is None:
            raise rp.RowpairRefused(
                "rf3.graph_flags is not imported. n_gpu > 1 requires the kit's patched rf3 "
                "checkout (tree_state=patched)."
            )
        GF.set_mode(GRAPH_MODE_TP, safe_ops=bool(GF.GRAPH_SAFE_OPS), hoist=bool(GF.HOIST))
    for site in ("entry", "entry_rf3"):
        if objs.get(site) is not None:
            _wrap(patches, objs[site], "forward", site, _entry_forward)
    _wrap(patches, objs["pair_init"], "forward", "pair_init", _feature_init_forward)
    _wrap(patches, Recycler, "forward", "recycler", _recycler_forward)
    if objs.get("distogram") is not None:
        _wrap(patches, objs["distogram"], "forward", "distogram", _distogram_forward)
    if objs.get("conf_head") is not None:
        _wrap(patches, objs["conf_head"], "forward", "conf_head", _confidence_forward)
    if objs.get("diff_cond") is not None:
        if hasattr(objs["diff_cond"], "forward_hoisted"):
            _wrap(patches, objs["diff_cond"], "forward_hoisted", "diff_cond", _diff_cond_forward)
        _wrap(patches, objs["diff_cond"], "forward", "diff_cond", _diff_cond_forward)
    if objs.get("dit") is not None:
        _wrap(patches, objs["dit"], "forward", "dit", _dit_forward)
    if objs.get("denoiser") is not None:
        _wrap(patches, objs["denoiser"], "forward", "denoiser", _denoiser_forward)
    if objs.get("compile") is not None:
        PE = objs["compile"]
        stock = getattr(PE, "compile_af3_style_confidence_outputs")
        bound = functools.partial(_compile_expected, stock)
        functools.update_wrapper(bound, stock)
        patches.replace(PE, "compile_af3_style_confidence_outputs", bound)
        EN = sys.modules.get("rf3.inference_engines.rf3")
        if EN is not None and getattr(EN, "compile_af3_style_confidence_outputs", None) is stock:
            patches.replace(EN, "compile_af3_style_confidence_outputs", bound)
    if objs.get("templ_feats") is not None:
        GT = objs["templ_feats"]
        stock_feat = getattr(GT, _templ.FEATURIZER)
        bound_feat = functools.partial(_templ.distogram_condition_precursors, stock_feat)
        functools.update_wrapper(bound_feat, stock_feat)
        patches.replace(GT, _templ.FEATURIZER, bound_feat)
    for site, kind in (("metric_ptm", "ptm"), ("metric_iptm", "iptm")):
        if objs.get(site) is not None:
            _wrap(patches, objs[site], "compute", site, _tm_metrics(kind))
    CTX["featurise_site"] = objs.get("featurise") is not None
    if CTX["featurise_site"]:
        _wrap(patches, objs["featurise"], "_construct_pipeline", "featurise", _construct_pipeline_rank0)
    else:
        CTX["absent_sites"].append(
            "featurise:BaseInferenceEngine._construct_pipeline (not found, so every rank runs featurization: "
            "data_form=per_rank, and rank 0's features are synced at model entry)"
        )
        _rp("evidence").record_schedule(data_form=_rp("rankdata").check_data_form("per_rank"))
    if objs.get("h2d") is not None:
        _wrap(patches, objs["h2d"], "to_device", "h2d", _h2d_to_device)
    else:
        CTX["absent_sites"].append(
            "h2d:Fabric.to_device (not found, so ROWPAIR_MSA_HOST is not supported and fails at model entry)"
        )
    if objs.get("noise_init") is not None:
        _wrap(patches, objs["noise_init"], "_get_initial_structure", "noise_init", _noise_init_guard)
        if hasattr(objs["noise_init"], "_predraw"):
            _wrap(patches, objs["noise_init"], "_predraw", "noise_predraw", _predraw_guard)
        else:
            CTX["absent_sites"].append(
                "noise_predraw:_predraw (not found in the original sampler, only "
                "_get_initial_structure is synced across ranks)"
            )
    lv = objs.get("pair_windows")
    if lv is not None:
        if not hasattr(lv, "PAIR_WINDOWS"):
            raise rp.RowpairRefused(
                "levers.PAIR_WINDOWS not found: this checkout's levers.py is too old to support the token-pair window"
            )
        patches.replace(lv, "PAIR_WINDOWS", pair_windows_banded)


def _wrap(patches, cls, attr: str, site: str, sharded: Callable) -> None:
    """Replace `cls.<attr>` with a wrapper that calls `sharded(self, prev, ...)`."""
    prev = getattr(cls, attr)

    def bound(self, *args, **kwargs):
        return sharded(self, prev, *args, **kwargs)

    bound.__name__ = f"{getattr(cls, '__name__', 'obj')}_{attr}_rowpair"
    bound.__qualname__ = bound.__name__
    bound.__wrapped__ = prev
    patches.replace(cls, attr, bound)


def _layout_of(N: int):
    """Return this rank's row layout for pair size N, raising if it is not sharded."""
    dist = _rp("dist")
    lay = dist.ctx(int(N), align=ALIGN)
    dist.require_sharded(lay, "rosettafold3 rowpair")
    if "trunk" not in CTX["layouts"] or CTX["layouts"]["trunk"].get("N") != lay.N:
        CTX["layouts"]["trunk"] = {
            "N": lay.N,
            "P": lay.P,
            "R": lay.R,
            "r0": lay.r0,
            "r1": lay.r1,
            "align": lay.align,
            "bounds": list(lay.bounds),
        }
    CTX["layout"] = lay
    return lay


def _is_shard(z, lay) -> bool:
    return (
        lay is not None
        and z is not None
        and z.dim() == 3
        and int(z.shape[0]) == lay.R
        and int(z.shape[1]) == lay.N
        and lay.R != lay.N
    )


def _sync(tag: str, d: dict) -> dict:
    """Broadcast rank 0's device tensors in `d` to every rank and record counts."""
    census = _rp("bcast").sync_tensordict_from_rank0(d, tag=tag, strict=False)
    s = CTX["sync"].setdefault(tag, {"calls": 0, "synced": 0, "checked": 0, "skipped": 0, "realloc": 0})
    s["calls"] += 1
    for k in ("synced", "checked", "realloc"):
        s[k] += int(census.get(k, 0) or 0)
    s["skipped"] += len(census.get("skipped") or [])
    return d


# Keys of RF3's [N, N, ...] input features.
PAIR_INPUT_KEYS = (
    "token_bonds",
    "distogram_condition",
    "has_distogram_condition",
    "template_distogram",
    "template_unit_vector",
)


def _shard_pair_features(f: dict, lay) -> None:
    """Replace each [N, N, ...] pair input in `f` with this rank's rows [R, N, ...].

    Also shard pair tensors on this device that any other dict holds under `PAIR_INPUT_KEYS`.
    """
    import gc

    torch = _torch()
    N, r0, r1 = int(lay.N), int(lay.r0), int(lay.r1)

    def is_pair(v):
        return (
            isinstance(v, torch.Tensor)
            and v.dim() >= 2
            and int(v.shape[0]) == N
            and int(v.shape[1]) == N
            and (r1 - r0) < N
        )

    keys, freed, dev = [], 0, None
    for k in list(f.keys()):
        v = f[k]
        if isinstance(v, torch.Tensor) and dev is None:
            dev = v.device
        if not is_pair(v):
            continue
        rows = v[r0:r1].contiguous().clone()
        freed += (v.numel() - rows.numel()) * v.element_size()
        f[k] = rows
        keys.append(k)
        del v
    mine = {id(v) for v in f.values() if isinstance(v, torch.Tensor)}
    ekeys, efreed = [], 0
    for obj in gc.get_objects():
        if not is_pair(obj) or id(obj) in mine or (dev is not None and obj.device != dev):
            continue
        for ref in gc.get_referrers(obj):
            if not isinstance(ref, dict) or ref is f:
                continue
            for k in [k for k, v in list(ref.items()) if v is obj and k in PAIR_INPUT_KEYS]:
                rows = obj[r0:r1].contiguous().clone()
                efreed += (obj.numel() - rows.numel()) * obj.element_size()
                ref[k] = rows
                ekeys.append(str(k))
        del obj
    acc = CTX.setdefault("pair_feats", {})
    acc["keys"] = sorted(set(acc.get("keys", [])) | set(keys))
    acc["engine_keys"] = sorted(set(acc.get("engine_keys", [])) | set(ekeys))
    acc["gib"] = round(acc.get("gib", 0.0) + freed / 2**30, 3)
    acc["engine_gib"] = round(acc.get("engine_gib", 0.0) + efreed / 2**30, 3)
    _rp("evidence").record_schedule(
        entry_pair_feats=",".join(acc["keys"]) or "none",
        entry_pair_feats_gib=acc["gib"],
        engine_pair_feats=",".join(acc["engine_keys"]) or "none",
        engine_pair_feats_gib=acc["engine_gib"],
    )


def _nxn_whole_census(lay, device) -> None:
    """Record how many whole [N, N, ...] tensors are resident on this device."""
    import gc

    torch = _torch()
    N = int(lay.N)
    n, b, shapes = 0, 0, []
    for obj in gc.get_objects():
        if (
            isinstance(obj, torch.Tensor)
            and obj.dim() >= 2
            and int(obj.shape[0]) == N
            and int(obj.shape[1]) == N
            and obj.device == device
        ):
            n += 1
            b += obj.numel() * obj.element_size()
            shapes.append(f"{list(obj.shape)}:{str(obj.dtype).replace('torch.', '')}".replace(" ", ""))
    _rp("evidence").record_schedule(
        nxn_whole_resident=n,
        nxn_whole_resident_gib=round(b / 2**30, 3),
        nxn_whole_shapes=";".join(shapes[:6]) or "none",
    )


def _pf_rows(x, g0: int, g1: int, lay, device=None, row_dim: int = 0):
    """Return global pair rows [g0, g1) of a whole or row-sharded pair feature."""
    trunk = _rp("trunk")
    n0 = int(x.shape[row_dim])
    if n0 == int(lay.N):
        return trunk.feature_rows(x, g0, g1, device, row_dim=row_dim - x.dim() if row_dim >= 0 else row_dim)
    r0, r1 = int(lay.r0), int(lay.r1)
    if n0 != r1 - r0 or not (r0 <= g0 <= g1 <= r1):
        raise _rp().RowpairRefused(
            f"pair feature rows [{g0},{g1}) are outside this rank's shard [{r0},{r1}) (feature rows {n0}, N {lay.N})"
        )
    slab = x.narrow(row_dim, g0 - r0, g1 - g0)
    torch = _torch()
    return slab if device is None or slab.device == torch.device(device) else slab.to(device)


def _relpos_rows(rpe, f, g0: int, g1: int):
    """Compute RF3's `RelativePositionEncoding.forward` for global pair rows [g0, g1)."""
    torch = _torch()
    trunk = _rp("trunk")
    if len(f.get("cyclic_asym_ids", [])) > 0:
        raise _rp().RowpairRefused("cyclic chains (cyclic_asym_ids) are not supported with n_gpu > 1")
    same_chain = trunk.same_rows(f["asym_id"], g0, g1)
    same_res = trunk.same_rows(f["residue_index"], g0, g1)
    same_entity = trunk.same_rows(f["entity_id"], g0, g1)
    a_pos = trunk.relpos_onehot_rows(f["residue_index"], g0, g1, rpe.r_max, condition=same_chain, dtype=torch.int64)
    a_tok = trunk.relpos_onehot_rows(
        f["token_index"], g0, g1, rpe.r_max, condition=same_chain & same_res, dtype=torch.int64
    )
    a_chain = trunk.relpos_onehot_rows(f["sym_id"], g0, g1, rpe.s_max, condition=same_entity, dtype=torch.int64)
    feats = torch.cat([a_pos, a_tok, same_entity.unsqueeze(-1).to(torch.int64), a_chain], dim=-1).to(
        rpe.linear.weight.dtype
    )
    return rpe.linear(feats)


FEATS_WHAT = "feats"


def _feats_wire_key() -> str:
    return "feats." + MSA_STACK_KEY


def _feats_wire(example: dict) -> dict:
    """Return a shallow copy of the example with the MSA stack moved to the top level."""
    wire = dict(example)
    feats = wire.get("feats")
    if isinstance(feats, dict) and MSA_STACK_KEY in feats:
        feats = dict(feats)
        wire[_feats_wire_key()] = feats.pop(MSA_STACK_KEY)
        wire["feats"] = feats
    return wire


def _feats_unwire(wire: dict, skipped: dict) -> dict:
    """Restore the raw MSA stack under `feats`, or its placeholder if it was not sent."""
    example = dict(wire)
    key = _feats_wire_key()
    if key in skipped:
        _rp("msa_host").place_skipped(example, {key: skipped[key]}, row_dims={key: 0})
    if key in example:
        feats = dict(example.get("feats") or {})
        feats[MSA_STACK_KEY] = example.pop(key)
        example["feats"] = feats
    return example


def _item_id(args) -> Optional[str]:
    inp = args[0] if args else None
    eid = inp.get("example_id") if isinstance(inp, dict) else None
    return str(eid) if eid is not None else None


def _eq_word(rd, identical) -> Dict[str, str]:
    k, v = rd.agree_word(FEATS_WHAT, identical).split("=", 1)
    return {k: v}


def _feats_line(n: int, rank: int, item: Optional[str], words: Dict[str, object]) -> None:
    body = " ".join(f"{k}={v}" for k, v in words.items())
    # Use one write call so concurrent writers cannot split the line.
    sys.stderr.write(
        f"[{_report_prefix()}] FEATS item={n} rank={rank} example={item if item is not None else '-'} {body}\n"
    )
    sys.stderr.flush()


def _construct_pipeline_rank0(self, prev, *args, **kwargs):
    """Wrap `self.pipeline` so that rank 0 featurizes and other ranks receive its output."""
    out = prev(self, *args, **kwargs)
    if not CTX["installed"]:
        return out
    pipeline = getattr(self, "pipeline", None)
    if not callable(pipeline):
        raise _rp().RowpairRefused(
            f"featurise: BaseInferenceEngine._construct_pipeline set self.pipeline to {type(pipeline).__name__} with "
            "n_gpu > 1, expected a callable Transform pipeline"
        )
    if not getattr(pipeline, "_rowpair_rank0", False):
        self.pipeline = _features_from_rank0(pipeline)
    return out


def _features_from_rank0(pipeline: Callable) -> Callable:
    """Wrap `pipeline` so that every rank returns rank 0's featurized example.

    Raise if rank 0 fails, or if the feature hashes or example ids differ across ranks.
    """

    def features_from_rank0(*args, **kwargs):
        rd, ev = _rp("rankdata"), _rp("evidence")
        rank = int(_rp("dist").world()[1])
        book = CTX.setdefault("featurise_calls", {})
        # All ranks have the same call count, so use it as the rendezvous key.
        book[rank] = n = int(book.get(rank, 0)) + 1
        key = f"{FEATS_WHAT}/{n}"
        md = _msa_host_mode()
        skip = (_feats_wire_key(),) if md is not None else ()
        item = _item_id(args)
        ev.record_schedule(data_form=rd.check_data_form("rank0_bcast"))
        source = rank == 0
        if source:
            try:
                example = pipeline(*args, **kwargs)
            except Exception as exc:  # Receivers wait on this key, so send them the failure.
                rd.broadcast_features(None, key=key, status=rd.status_word(exc), what=FEATS_WHAT)
                # Not reached, since `broadcast_features` raises on a failed status. Kept so the
                # error cannot pass silently.
                raise
            wire = _feats_wire(example)
            fb = rd.broadcast_features(
                wire, key=key, status=rd.status_word(extra=item or ""), skip_keys=skip, what=FEATS_WHAT
            )
        else:
            fb = rd.broadcast_features(None, key=key, skip_keys=skip, what=FEATS_WHAT)
            wire = fb.feats
        _count("featurise", "sharded" if source else "replicated")
        dg = rd.digest_features(wire, exclude=tuple(fb.skipped))
        words = {
            "data_form": "rank0_bcast",
            f"{FEATS_WHAT}_digest": dg.digest[: rd.DIGEST_HEX],
            f"{FEATS_WHAT}_items": n,
            f"{FEATS_WHAT}_digest_excludes": ",".join(sorted(fb.skipped)) or "none",
            f"{FEATS_WHAT}_unhashed": ",".join(dg.unhashed) or "none",
        }
        try:
            same = rd.assert_ranks_agree(dg.digest, what=FEATS_WHAT, mode="refuse")
        except _rp().RowpairRefused:
            _feats_line(n, rank, item, dict(words, **_eq_word(rd, False)))
            raise
        words.update(_eq_word(rd, same))
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _feats_line(n, rank, item, words)
        ev.record_schedule(**words)
        if source:
            return example
        sent = str(fb.status or "").split(None, 1)
        sent_item = sent[1] if len(sent) > 1 else None
        if item is not None and sent_item is not None and sent_item != item:
            raise _rp().RowpairRefused(
                f"{FEATS_WHAT}_item_mismatch: rank {rank} has input {item!r} at featurization {n}, but "
                f"rank 0 sent {sent_item!r}"
            )
        example = _feats_unwire(wire, fb.skipped)
        if fb.skipped and md is not None:
            ev.record_schedule(msa_host_mode=md, msa_host_where=f"{MSA_STACK_KEY}:placeholder")
        return example

    features_from_rank0._rowpair_rank0 = True
    features_from_rank0.__wrapped__ = pipeline
    return features_from_rank0


MSA_STACK_KEY = "msa_stack"  # Raw MSA features [n_recycle, S, I, c], one subsample per recycle.
MSA_KEY = "msa"
MSA_TOKEN_DIM = 2  # Token dimension of `msa_stack`.


def _msa_host_mode():
    """Return the `ROWPAIR_MSA_HOST` mode: None, `all` or `rank0`."""
    return _rp("msa_host").host_mode()


def _is_pipeline_output(obj) -> bool:
    torch = _torch()
    feats = obj.get("feats") if isinstance(obj, dict) else None
    t = feats.get(MSA_STACK_KEY) if isinstance(feats, dict) else None
    return torch.is_tensor(t) and not t.is_cuda and t.dim() == 4


def _h2d_to_device(self, prev, obj, *args, **kwargs):
    """Keep the raw MSA stack on the host when `ROWPAIR_MSA_HOST` is set."""
    if (
        CTX["installed"]
        and isinstance(obj, dict)
        and isinstance(obj.get("feats"), dict)
        and obj.get("example_id") is not None
    ):
        CTX["example_id"] = str(obj["example_id"])
    md = _msa_host_mode() if CTX["installed"] else None
    if md is None or not _is_pipeline_output(obj):
        return prev(self, obj, *args, **kwargs)
    MH = _rp("msa_host")
    feats_in = obj["feats"]
    stack = feats_in.pop(MSA_STACK_KEY)
    try:
        out = prev(self, obj, *args, **kwargs)
    finally:
        feats_in[MSA_STACK_KEY] = stack
    feats = out["feats"] if isinstance(out, dict) and isinstance(out.get("feats"), dict) else None
    if feats is None:
        raise _rp().RowpairRefused(
            f"{MH.ENV_MSA_HOST}={md}: Fabric.to_device returned {type(out).__name__} without a 'feats' mapping, so "
            "the MSA placeholder cannot be placed"
        )
    held = {MSA_STACK_KEY: stack}
    if MH.where(stack) == "placeholder":
        facts = {"parked": [], "placeholders": [MSA_STACK_KEY]}
    else:
        facts = MH.park_features(
            held, (MSA_STACK_KEY,), mode=md, row_dims={MSA_STACK_KEY: 0}, log=_rp("dist").comm().verbose
        )
    # `stack` may be an empty placeholder, so look up its original n_recycle.
    shape = (MH.parked_rows(stack, 0),) + tuple(int(x) for x in stack.shape[1:])
    CTX["msa_host"] = {
        "mode": md,
        "feats": held,
        "shape": shape,
        "dtype": str(stack.dtype).replace("torch.", ""),
        "site": "h2d",
        "parked": list(facts.get("parked") or []),
        "placeholders": list(facts.get("placeholders") or []),
    }
    # [n_recycle, S, 0, c] host placeholder read by the model.
    feats[MSA_STACK_KEY] = MH.host_placeholder_of(shape, stack.dtype, MSA_TOKEN_DIM)
    del stack
    return out


def _msa_host_entry(f: dict, device, held: Optional[dict] = None) -> None:
    """Check at model entry that the MSA stack's host placement matches `ROWPAIR_MSA_HOST`, or raise."""
    torch = _torch()
    ev = _rp("evidence")
    md = _msa_host_mode()
    held = CTX.get("msa_host") if held is None else held
    if md is None:
        if held is not None:
            raise _rp().RowpairRefused(
                "an MSA stack is kept on the host, but ROWPAIR_MSA_HOST is off at model entry (the setting "
                "changed during an input)"
            )
        ev.record_schedule(msa_host="off")
        return
    MH = _rp("msa_host")
    t = f.get(MSA_STACK_KEY)
    is_placeholder = torch.is_tensor(t) and t.dim() == 4 and int(t.shape[MSA_TOKEN_DIM]) == 0
    if held is None or not is_placeholder:
        where = f"{tuple(t.shape)} on {t.device}" if torch.is_tensor(t) else type(t).__name__
        raise _rp().RowpairRefused(
            f"{MH.ENV_MSA_HOST}={md}, but the raw MSA stack reached the model as {where} "
            f"(held={held is not None}) because the Fabric.to_device hook did not run for this input. Unset "
            f"{MH.ENV_MSA_HOST} to keep the stack on the GPU."
        )
    if held["mode"] != md:
        raise _rp().RowpairRefused(
            f"{MH.ENV_MSA_HOST}={md} at model entry but {held['mode']} at Fabric.to_device. The mode must "
            "not change during an input."
        )
    n_rec, S, _, c = (int(x) for x in t.shape)
    hs = held["feats"][MSA_STACK_KEY]
    if int(hs.shape[1]) != S or int(hs.shape[3]) != c or (int(hs.shape[0]) not in (0, n_rec)):
        raise _rp().RowpairRefused(
            f"the held MSA stack {tuple(hs.shape)} and the model's placeholder {tuple(t.shape)} "
            "differ in n_recycle, S or c"
        )
    if md == "all":
        MH.sync_host_features_(held["feats"], (MSA_STACK_KEY,), device, src=0, mode=md)
    ev.record_schedule(
        msa_host=md,
        msa_host_site=held["site"],
        msa_host_stack="x".join(str(x) for x in held["shape"]) + ":" + held["dtype"],
    )


def _msa_rows(f: dict, S_inputs_I, lay):
    """Return this cycle's raw MSA rows [S, I, c] on the device, in the dtype of `f['msa']`."""
    held = CTX.get("msa_host")
    ph = f[MSA_KEY]
    if held is None:
        return ph
    MH = _rp("msa_host")
    torch = _torch()
    if not (torch.is_tensor(ph) and ph.dim() == 3 and int(ph.shape[1]) == 0):
        raise _rp().RowpairRefused(
            f"ROWPAIR_MSA_HOST={held['mode']}: f['msa'] is "
            f"{tuple(ph.shape) if torch.is_tensor(ph) else type(ph).__name__}, expected the cycle's "
            "zero-token placeholder [S, 0, c]"
        )
    i = int(CTX["cycle"])
    src = held["feats"][MSA_STACK_KEY]
    n_rec, S, c = int(held["shape"][0]), int(ph.shape[0]), int(ph.shape[2])
    if i >= n_rec:
        raise _rp().RowpairRefused(
            f"recycle index {i} >= the MSA stack's n_recycle {n_rec} (expected one Recycler.forward call per cycle)"
        )
    dev, dtype = S_inputs_I.device, ph.dtype

    def build():  # Select and cast on the host, then copy to the device.
        rows = src[i] if src.dtype == dtype else src[i].to(dtype=dtype)
        # Casting creates an unpinned tensor, so copy synchronously in that case.
        return rows.to(device=dev, non_blocking=(src.dtype == dtype)).contiguous()

    return MH.rows_to_device(
        build, shape=(S, int(lay.N), c), dtype=dtype, device=dev, mode=held["mode"], name=f"msa_rows.cycle{i}"
    )


def _entry_forward(self, prev, input, *args, **kwargs):
    """Replace every rank's model input with rank 0's, then run the model."""
    if not CTX["installed"]:
        return prev(self, input, *args, **kwargs)
    if self.training:
        raise _rp().RowpairRefused("training mode is not supported with n_gpu > 1 (inference only)")
    _count("entry")
    CTX["item"] += 1
    # Raise if the featurization hook is installed but never ran.
    if CTX.get("featurise_site") and not CTX["calls"].get("featurise"):
        raise _rp().RowpairRefused(
            "feats_site_unengaged: the rank-0 featurization hook (BaseInferenceEngine._construct_pipeline) did not "
            "run before the model was called, so the features did not come from rank 0"
        )
    if not CTX.get("params_guarded"):  # Check once per process that the weights match across ranks.
        torch = _torch()
        sums = torch.stack([p.detach().float().sum() for p in self.parameters()]).cpu()
        _rp("trunk").guard_replicated(sums, "entry.parameters")
        CTX["params_guarded"] = True
        from . import changes

        if changes.first_look(self):
            changes.warn_of_several_gpus()
    if os.environ.get("ROWPAIR_CKPT_DIR"):
        trunk = [p for name, p in self.named_parameters() if name.startswith(("feature_initializer.", "recycler."))]
        CTX["weights"] = "_weights-" + _rp("ckpt").feature_hash(_core.load("changes").sums(trunk))[:16]
    _sync("entry", input)
    if callable(kwargs.get("should_early_stop_fn")):
        kwargs = dict(kwargs, should_early_stop_fn=_replayed_early_stop(kwargs["should_early_stop_fn"]))
    elif len(args) >= 3 and callable(args[2]):
        args = tuple(args[:2]) + (_replayed_early_stop(args[2]),) + tuple(args[3:])
    f_in = input.get("f") if isinstance(input, dict) else None
    t_in = input.get("t") if isinstance(input, dict) else None
    # Number of diffusion samples, as in RF3.py:406.
    CTX["n_samples"] = int(t_in.shape[0]) if (_torch().is_tensor(t_in) and t_in.dim() >= 1) else None
    _conf_plan_close()
    if isinstance(f_in, dict) and MSA_STACK_KEY in f_in:
        _msa_host_entry(f_in, next(self.parameters()).device)
    if isinstance(f_in, dict) and ("token_bonds" in f_in or "asym_id" in f_in):
        n_tok = int((f_in["token_bonds"] if "token_bonds" in f_in else f_in["asym_id"]).shape[-1])
        _shard_pair_features(f_in, _layout_of(n_tok))
    CTX["mem_trace"] = []
    CTX["state_syncs"] = 0
    CTX["spread_A"] = 0.0
    _mem_mark("entry")
    CTX["cycle"] = 0
    CTX["f"] = input.get("f") if isinstance(input, dict) else None
    CTX["tm"] = []
    try:
        return prev(self, input, *args, **kwargs)
    finally:
        _release_zinit()
        _conf_plan_close()
        _ckpt_finalize()
        CTX["msa_host"] = None
        CTX["layout"] = None
        CTX["band"] = {}
        CTX["f"] = None


def _feature_init_forward(self, prev, f):
    """Run FeatureInitializer.forward, building only this rank's rows of the pair representation."""
    if not CTX["installed"]:
        return prev(self, f)
    trunk = _rp("trunk")
    _count("pair_init")
    S_inputs_I = self.input_feature_embedder(f)
    S_init_I = self.to_s_init(S_inputs_I)
    if S_inputs_I.dim() != 2:
        raise _rp().RowpairRefused(
            f"a batched trunk is not supported with n_gpu > 1 (S_inputs {tuple(S_inputs_I.shape)}, "
            "RF3 inference is unbatched)"
        )
    _sync("s_inputs", {"S_inputs_I": S_inputs_I, "S_init_I": S_init_I})
    lay = _layout_of(int(S_inputs_I.shape[0]))
    if not CTX.get("nxn_census_done"):
        CTX["nxn_census_done"] = True
        _nxn_whole_census(lay, S_inputs_I.device)
    zi = self.to_z_init_i(S_inputs_I)  # As in upstream, zi is indexed by column and zj by row.
    zj = self.to_z_init_j(S_inputs_I)
    rpe = self.relative_position_encoding
    bonds = f["token_bonds"]
    dev = zi.device

    def rows_fn(g0: int, g1: int):
        z = trunk.outer_sum_rows(zj, zi, g0, g1)
        z = z + _relpos_rows(rpe, f, g0, g1)
        z = z + self.process_token_bonds(_pf_rows(bonds, g0, g1, lay, dev).unsqueeze(-1).to(zi.dtype))
        return z

    Z_init = trunk.init_pair_shard(lay, rows_fn, zj, channels=3 * int(zj.shape[-1]) + _n_relpos(rpe))
    _park_zinit(Z_init)  # Offloading frees Z_init's storage but keeps its shape, dtype and device.
    _mem_mark("pair_init")
    return S_inputs_I, S_init_I, Z_init


def _park_zinit(z) -> None:
    """Offload the z_init shard to pinned host memory when ROWPAIR_PARK_ZINIT enables it."""
    _release_zinit()
    park = _rp("trunk").ShardPark(z, park=None, name="z_init", log=_rp("dist").comm().log, pool=_park_pool(z))
    CTX["zinit"], CTX["zinit_tensor"] = park, z
    words = park.census_words("park_z_init")
    _rp("evidence").record_schedule(**words)


def _park_pool(t):
    """Return the process's host memory pool, creating it on first use."""
    if CTX.get("park_pool") is None:
        CTX["park_pool"] = _rp("trunk").park_pool(pin=bool(t.is_cuda))
    return CTX["park_pool"]


def _zinit_source(Z_init_II):
    """Return the `ShardPark` holding `Z_init_II`, or the tensor itself if there is none.

    Raise if a different tensor was offloaded.
    """
    park = CTX.get("zinit")
    if park is not None and CTX.get("zinit_tensor") is Z_init_II:
        return park
    if park is not None and park.park:
        raise _rp().RowpairRefused(
            "Recycler.forward received a Z_init_II that is not this input's parked z_init shard (ROWPAIR_PARK_ZINIT=1)"
        )
    return Z_init_II


def _release_zinit() -> None:
    park = CTX.get("zinit")
    CTX["zinit"], CTX["zinit_tensor"] = None, None
    if park is not None:
        park.release()


def _trimul_fns(m, N: int):
    """Build `TriMulFns` for one RF3 `TriangleMultiplication`, fused when available."""
    torch = _torch()
    trimul = _rp("trimul")
    d = int(m.d_hidden)
    vanilla_scale = not (m.use_cuequivariance and _cueq_on())

    def proj(zb, mb, is_a):  # The output must keep zb's dtype, even under bf16 autocast.
        x = m.norm_in(zb)
        p = m.p_in(x)
        g = torch.sigmoid(m.g_in(x))
        if is_a:
            out = g[..., :d] * p[..., :d]
        else:
            out = g[..., d:] * p[..., d:]
            if vanilla_scale:
                out = out / float(N)
        if mb is not None:
            out = out * mb
        return out.to(zb.dtype)

    def out_fn(x):
        return m.p_out(m.norm_out(x)).to(x.dtype)

    def gate(zb):
        return torch.sigmoid(m.g_out(m.norm_in(zb))).to(zb.dtype)

    fns = trimul.TriMulFns(proj=proj, out=out_fn, gate=gate, C_h=d)
    fused = _tp_trimul_fused(m, fns, vanilla_scale)
    return fused if fused is not None else fns


def _cueq_on() -> bool:
    fd = sys.modules.get("foundry")
    return bool(getattr(fd, "SHOULD_USE_CUEQUIVARIANCE", False))


# Kernel name, or `torch:<reason>` after a fallback during setup.
TP_KERNELS: Dict[str, Optional[str]] = {"triatt": None, "trimul": None}
_TP_STATE: Dict[str, Any] = {"triatt_core": {}, "emitted": set()}


def _tp_core_module(name: str):
    """Load `opt_core.mem.rowpair.<name>`, or return None if it is unavailable."""
    try:
        mod = _core.load("mem.rowpair." + name)
    except Exception:  # noqa: BLE001
        return None
    if name == "triatt" and not hasattr(mod, "attention_core"):
        return None
    return mod


def _tp_emit_at_exit(kind: str, mod) -> None:
    if kind in _TP_STATE["emitted"]:
        return
    _TP_STATE["emitted"].add(kind)
    import atexit

    tag = _report_prefix()
    atexit.register(lambda: (mod.emit_core_line(tag) if kind == "triatt" else mod.emit_line(tag)))


def _tp_trimul_weights(m) -> Dict[str, Any]:
    D = int(m.d_hidden)
    return dict(
        ln_in_w=m.norm_in.weight.detach(),
        ln_in_b=m.norm_in.bias.detach(),
        w_ag=m.g_in.weight.detach()[:D],
        w_ap=m.p_in.weight.detach()[:D],
        w_bg=m.g_in.weight.detach()[D:],
        w_bp=m.p_in.weight.detach()[D:],
        ln_out_w=m.norm_out.weight.detach(),
        ln_out_b=m.norm_out.bias.detach(),
        w_o=m.p_out.weight.detach(),
        w_og=m.g_out.weight.detach(),
    )


def _tp_trimul_fused(m, stock_fns, vanilla_scale: bool):
    """Return opt_core's fused row-sharded TriMul fns, or None to use the torch fns.

    The fused kernels compute cuEquivariance's statement (no `1/N` on the b operand): RF3's vanilla
    route keeps the torch fns (`torch:vanilla_route`).
    """
    if TP_TRIMUL_KERNELS == "torch":
        return None
    if TP_TRIMUL_KERNELS not in TRIMUL_KERNELS:
        raise _rp().RowpairRefused(f"invalid TP_TRIMUL_KERNELS {TP_TRIMUL_KERNELS!r}, expected one of {TRIMUL_KERNELS}")
    RF = _tp_core_module("trimul_fused")
    if RF is None:
        TP_KERNELS["trimul"] = "torch:core_missing(opt_core.mem.rowpair.trimul_fused)"
        return None
    if vanilla_scale:
        TP_KERNELS["trimul"] = "torch:vanilla_route"
        return None
    if float(m.norm_in.eps) != float(m.norm_out.eps):
        TP_KERNELS["trimul"] = "torch:eps_mismatch"
        return None
    TP_KERNELS["trimul"] = TP_TRIMUL_KERNELS
    _tp_emit_at_exit("trimul", RF)
    return RF.fused_trimul_fns(
        _tp_trimul_weights(m),
        stock_fns,
        eps=float(m.norm_in.eps),
        cells=None,
        ledger=None,
        min_tokens=TP_KERNEL_MIN_TOKENS,
    )


def _tp_triatt_register(m, route_cueq: bool) -> Optional[str]:
    """Record the module's backend and scale, and return any mismatch with earlier modules."""
    st = _TP_STATE.setdefault("triatt_stock", {"cueq": bool(route_cueq), "scaling": {}})
    if st["cueq"] != bool(route_cueq):
        return "mixed_routes"
    D = int(m.to_q.weight.shape[0]) // int(m.h)
    if st["scaling"].setdefault(D, float(m.scaling)) != float(m.scaling):
        return "mixed_scaling"
    return None


def _tp_triatt_core(m=None, route_cueq: bool = False):
    """Return opt_core's row-block triangle attention, or None to use the module's own path."""
    if TP_TRIATT_KERNEL == "torch":
        return None
    if TP_TRIATT_KERNEL not in TRIATT_KERNELS:
        raise _rp().RowpairRefused(f"invalid TP_TRIATT_KERNEL {TP_TRIATT_KERNEL!r}, expected one of {TRIATT_KERNELS}")
    if m is not None:
        why = _tp_triatt_register(m, route_cueq)
        if why:
            TP_KERNELS["triatt"] = "torch:" + why
            return None
    cache = _TP_STATE["triatt_core"]
    if TP_TRIATT_KERNEL not in cache:
        RA = _tp_core_module("triatt")
        if RA is None:
            TP_KERNELS["triatt"] = "torch:core_missing(opt_core.mem.rowpair.triatt.attention_core)"
            cache[TP_TRIATT_KERNEL] = None
        else:
            TP_KERNELS["triatt"] = TP_TRIATT_KERNEL
            cache[TP_TRIATT_KERNEL] = RA.attention_core(
                _triatt_stock_core,
                kernel=TP_TRIATT_KERNEL,
                min_tokens=TP_KERNEL_MIN_TOKENS,
                ledger=None,
                scale=None,
                layout="bnhsd",
                mask_from="none",
                tri_bias="bias0",
            )
            _tp_emit_at_exit("triatt", RA)
    return cache[TP_TRIATT_KERNEL]


def _triatt_qkv(m, pair):
    """Return q, k, v as `[B, r, H, N, D]` views of the projections. q is unscaled."""
    B, r, N = int(pair.shape[0]), int(pair.shape[1]), int(pair.shape[2])
    query = m.to_q(pair).reshape(B, r, N, m.h, -1)
    key = m.to_k(pair).reshape(B, r, N, m.h, -1)
    value = m.to_v(pair).reshape(B, r, N, m.h, -1)
    return query.permute(0, 1, 3, 2, 4), key.permute(0, 1, 3, 2, 4), value.permute(0, 1, 3, 2, 4)


def _triatt_bias_view(bias):
    return bias.permute(0, 3, 1, 2).unsqueeze(1)


MOST_BIAS = 2**31 - 1  # A larger attention bias is split by queries, to stay within 32-bit indexes.


def _triatt_stock_core(q, k, v, biases):
    """Compute fallback triangle attention for q, k, v of shape [B, r, H, N, D].

    This matches `TriangleAttention._forward_cuequivariance` when cuEquivariance is enabled, and
    repeats `_forward_vanilla`'s einsum otherwise.
    """
    st = _TP_STATE["triatt_stock"]
    scaling = st["scaling"][int(q.shape[-1])]
    if (size := biases[0].numel()) > MOST_BIAS:
        block = MOST_BIAS * q.shape[-2] // size // 8 * 4  # A multiple of 4, with room for the merged last block.
        return _rp("triatt").attend_query_blocks(_triatt_stock_core, q, k, v, biases, block)
    if st["cueq"]:
        bias = biases[0] if biases[0].dtype == q.dtype else biases[0].to(dtype=q.dtype)
        return _cuet().triangle_attention(q, k, v, bias=bias, scale=scaling)
    torch = _torch()
    query, key, value = q.permute(0, 1, 3, 2, 4), k.permute(0, 1, 3, 2, 4), v.permute(0, 1, 3, 2, 4)
    bias = biases[0].squeeze(1).permute(0, 2, 3, 1)
    r = int(query.shape[1])
    query = query * scaling
    attn = torch.einsum("bijhd,bikhd->bijkh", query, key)
    attn = attn + bias.unsqueeze(1).expand(-1, r, -1, -1, -1)
    attn = torch.nn.functional.softmax(attn, dim=-2)
    out = torch.einsum("bijkh,bikhd->bijhd", attn, value)
    return out.permute(0, 1, 3, 2, 4)


def _cuet():
    mod = sys.modules.get("cuequivariance_torch")
    if mod is None:
        import cuequivariance_torch as mod  # noqa: PLC0415
    return mod


def _triatt_rows(m, pair, bias, core):
    """Run triangle attention for a row batch through `core`, with the module's gate."""
    torch = _torch()
    B, r, N = int(pair.shape[0]), int(pair.shape[1]), int(pair.shape[2])
    gate = torch.sigmoid(m.to_g(pair))
    q, k, v = _triatt_qkv(m, pair)
    o = _rp("triatt").attend_query_blocks(core, q, k, v, (_triatt_bias_view(bias),), None)
    out = o.permute(0, 1, 3, 2, 4).reshape(B, r, N, -1)
    return gate * out


def _triatt_vanilla_rows(m, pair, bias):
    """Compute RF3's `TriangleAttention._forward_vanilla` for `r` query rows.

    Shapes: `pair` [1, r, N, C] after LayerNorm, `bias` [1, N, N, H]. Upstream's method requires a
    square input.
    """
    torch = _torch()
    B, r, N = int(pair.shape[0]), int(pair.shape[1]), int(pair.shape[2])
    gate = torch.sigmoid(m.to_g(pair))
    query = m.to_q(pair).reshape(B, r, N, m.h, -1)
    key = m.to_k(pair).reshape(B, r, N, m.h, -1)
    value = m.to_v(pair).reshape(B, r, N, m.h, -1)
    query = query * m.scaling
    attn = torch.einsum("bijhd,bikhd->bijkh", query, key)
    attn = attn + bias.unsqueeze(1).expand(-1, r, -1, -1, -1)
    attn = torch.nn.functional.softmax(attn, dim=-2)
    out = torch.einsum("bijkh,bikhd->bijhd", attn, value).reshape(B, r, N, -1)
    return gate * out


def _triatt_fns(m, starting: bool):
    """Build `TriAttFns` for one RF3 `TriangleAttention`.

    The ending node runs on rows of z^T, so its bias is transposed back to RF3's orientation.
    """
    triatt = _rp("triatt")
    route_cueq = bool(m.use_cuequivariance and _cueq_on())
    core = _tp_triatt_core(m, route_cueq)

    def attend(x_rows, mask_rows, tb_full, _blk):
        pair = x_rows.unsqueeze(0)
        bias = (tb_full if starting else tb_full.transpose(0, 1)).unsqueeze(0)
        if core is not None:
            out = _triatt_rows(m, pair, bias, core)
        elif route_cueq:
            out = m._forward_cuequivariance(pair, bias)
        else:
            out = _triatt_vanilla_rows(m, pair, bias)
        return m.to_out(out)[0]

    return triatt.TriAttFns(ln=m.norm, bias=m.to_b, attend=attend)


APB_CORES = ("sdpa", "torch")
TP_APB_CORE = "sdpa"  # Attention-pair-bias core: fused SDPA with bias, or RF3's einsum.


APB_LN_ROWS = 256  # Row chunk size for computing the pair bias.

TP_DIT_ROWS = "big"  # Attention backend for the diffusion transformer. ROWPAIR_DIT_ROWS overrides it.
DIT_ROWS_WORDS = ("big", "fast", "apb_attn", "sdpa", "sba", "naive", "engine")


def _dit_rows_word() -> str:
    w = (os.environ.get("ROWPAIR_DIT_ROWS") or TP_DIT_ROWS).strip()
    head = w.split(":", 1)[0]
    if head not in DIT_ROWS_WORDS:
        raise ValueError(
            f"invalid ROWPAIR_DIT_ROWS {w!r}, expected one of {DIT_ROWS_WORDS} (optionally followed by :variant)"
        )
    return w


DIT_BIAS_CACHE_POLICIES = ("fit", "core")
TP_DIT_BIAS_CACHE = "fit"  # Cache the DiT pair bias only if every rank has enough free memory.
DIT_CACHE_RESERVE_GIB = 1.0


def _dit_bias_cache_fit(*, n_blocks: int, H: int, lay, elt: int) -> Optional[bool]:
    """Return whether to cache the DiT pair bias, or None to let opt_core decide.

    Every rank must call this.
    """
    pol = (os.environ.get("ROWPAIR_DIT_BIAS_CACHE") or TP_DIT_BIAS_CACHE).strip().lower()
    pin = (os.environ.get("ROWPAIR_DIFF_BIAS_CACHE") or "auto").strip().lower()
    rec = _rp("evidence").record_schedule
    if pol not in DIT_BIAS_CACHE_POLICIES or pol == "core" or pin in ("0", "1", "on", "off"):
        rec(dit_cache_policy="core" if pol == "core" else (f"pin:{pin}" if pin != "auto" else f"unknown:{pol}"))
        return None
    free = _rp("dist").agreed_free_bytes()
    if free is None:
        rec(dit_cache_policy="fit:nocuda")
        return None
    cache = int(n_blocks) * int(H) * int(lay.Rmax) * int(lay.N) * int(elt)
    try:
        work_gb = float(os.environ.get("ROWPAIR_DIFF_WORK_GB") or 8.0)
    except ValueError:
        work_gb = 8.0
    reserve = int(2 * work_gb * 1e9 + DIT_CACHE_RESERVE_GIB * 2**30)
    fit = cache + reserve <= int(free)
    rec(
        dit_cache_policy="fit",
        dit_cache_gib=round(cache / 2**30, 2),
        dit_free_gib=round(int(free) / 2**30, 2),
        dit_cache_fit=int(fit),
    )
    return bool(fit)


def _apb_core_word() -> str:
    w = (os.environ.get("ROWPAIR_APB_CORE") or "").strip().lower()
    return w if w in APB_CORES else TP_APB_CORE


def _apb_fn(m):
    """Return a function that runs AttentionPairBiasPairformerDeepspeed on local query rows."""
    torch = _torch()
    if m.use_deepspeed_evo:
        raise _rp().RowpairRefused("use_deepspeed_evo attention is not supported with n_gpu > 1")
    word = _apb_core_word()
    cen = CTX.setdefault(
        "apb",
        {
            "core": word,
            "src": "env" if os.environ.get("ROWPAIR_APB_CORE") else "line",
            "served": 0,
            "fallback": 0,
            "by": {},
        },
    )
    sdpa = None
    if word == "sdpa":
        try:
            sdpa = _core.load("attn.sdpa_bias")
        except Exception as e:  # noqa: BLE001
            cen["by"][f"import:{type(e).__name__}"] = cen["by"].get(f"import:{type(e).__name__}", 0) + 1
            sdpa = None

    def stock_core(Q_IH, K_IH, V_IH, B_IIH):  # RF3's attention as in pairformer_layers.py, with Q prescaled.
        A_IIH = torch.softmax(torch.einsum("...ihd,...jhd->...ijh", Q_IH, K_IH) + B_IIH, dim=-2)
        return torch.einsum("...ijh,...jhc->...ihc", A_IIH, V_IH)

    def attn(q_src, kv_src, z_rows):
        lay = CTX["layout"]
        a_kv = m.ln_1(kv_src)
        if m.force_bfloat16 and a_kv.device.type != "mps":
            a_kv = a_kv.to(torch.bfloat16)
        a_q = a_kv[..., lay.r0 : lay.r1, :]
        Q_IH = m.to_q(a_q)
        K_IH = m.to_k(a_kv)
        V_IH = m.to_v(a_kv)
        G_IH = m.to_g(a_q)
        Q_IH = Q_IH / torch.sqrt(torch.tensor(m.c).to(Q_IH.device, Q_IH.dtype))

        def stock_bias():
            # Adding an fp32 zero promotes the [R, N, H] bias to fp32, as RF3 does.
            return m.to_b(m.ln_0(z_rows)) + torch.tensor([0.0], device=z_rows.device)[..., None]

        def bias_heads_first(dtype):  # Bias as [..., H, R, N], built in row chunks to save memory.
            lead_z = z_rows.dim() == 3
            R_, N_, H_ = int(z_rows.shape[-3]), int(z_rows.shape[-2]), int(m.to_b.out_features)
            shape = (1, H_, R_, N_) if lead_z else tuple(z_rows.shape[:-3]) + (H_, R_, N_)
            b = torch.empty(shape, dtype=dtype, device=z_rows.device)
            step = max(1, int(APB_LN_ROWS))
            for c0 in range(0, R_, step):
                c1 = min(R_, c0 + step)
                blk = m.to_b(m.ln_0(z_rows[..., c0:c1, :, :]))  # [.., rows, N, H]
                if lead_z:
                    b[0, :, c0:c1, :] = blk.movedim(-1, -3)
                else:
                    b[..., :, c0:c1, :] = blk.movedim(-1, -3)
                del blk
            return b

        A = None
        B_IIH = None
        if sdpa is not None:
            try:
                lead = Q_IH.dim() == 3
                q4, k4, v4 = (t[None] if lead else t for t in (Q_IH, K_IH, V_IH))
                b4 = bias_heads_first(Q_IH.dtype)
                A, _ev = sdpa.sdpa_bias(
                    q4.transpose(-3, -2),
                    k4.to(Q_IH.dtype).transpose(-3, -2),
                    v4.to(Q_IH.dtype).transpose(-3, -2),
                    b4,
                    None,
                    layout="bhld",
                    bias_layout="bhqk",
                    scale=1.0,
                    out_dtype=V_IH.dtype,
                )
                A = A.transpose(-3, -2)
                A = A[0] if lead else A
                cen["served"] += 1
                cen["ev"] = _ev
            except sdpa.Refused as e:
                cen["fallback"] += 1
                cen["by"][e.event] = cen["by"].get(e.event, 0) + 1
                A = None
        if A is None:
            if sdpa is None:
                cen["fallback"] += 1
                cen["by"]["core_torch" if word == "torch" else "unavailable"] = (
                    cen["by"].get("core_torch" if word == "torch" else "unavailable", 0) + 1
                )
            B_IIH = stock_bias()
            A = stock_core(Q_IH, K_IH, V_IH, B_IIH)
        A = (G_IH * A).flatten(start_dim=-2)
        return m.to_a(A)

    return attn


def _pair_block_fns(block, lay):
    """Build `PairBlockFns` for one `PairformerBlock`, cached per module."""
    key = ("pf", id(block), lay.N)
    fns = CTX["fns"].get(key)
    if fns is not None:
        return fns
    pairstack = _rp("pairstack")
    tr = _rp("transition")
    stats = CTX["stats"]
    apb = single = None
    if hasattr(block, "attention_pair_bias"):
        attn = _apb_fn(block.attention_pair_bias)
        apb = lambda s, z, l: s + tr.apb_local_queries(attn, s, z, l, gather=True)  # noqa: E731
        single = lambda s: s + block.s_transition(s)  # noqa: E731
    fns = pairstack.bind(
        trimul_out=_trimul_fns(block.tri_mul_outgoing, lay.N),
        trimul_in=_trimul_fns(block.tri_mul_incoming, lay.N),
        triatt_start=_triatt_fns(block.tri_attn_start, True),
        triatt_end=_triatt_fns(block.tri_attn_end, False),
        transition=lambda rows, mask_u: block.z_transition(rows),
        chunk=TRIATT_ROWS,
        apb=apb,
        single_transition=single,
        trimul_kw={"inplace_chunk": TRIMUL_CHUNK},
        stats=stats,
    )
    CTX["fns"][key] = fns
    return fns


def _msa_pair_fns(mm, lay):
    """Build `PairBlockFns` for the MSA module's pair block."""
    key = ("msa", id(mm), lay.N)
    fns = CTX["fns"].get(key)
    if fns is None:
        fns = _rp("pairstack").bind(
            trimul_out=_trimul_fns(mm.tri_mult_outgoing, lay.N),
            trimul_in=_trimul_fns(mm.tri_mult_incoming, lay.N),
            triatt_start=_triatt_fns(mm.tri_attn_start, True),
            triatt_end=_triatt_fns(mm.tri_attn_end, False),
            transition=lambda rows, mask_u: mm.pair_transition(rows),
            chunk=TRIATT_ROWS,
            trimul_kw={"inplace_chunk": TRIMUL_CHUNK},
            stats=CTX["stats"],
        )
        CTX["fns"][key] = fns
    return fns


def _pair_stack(blocks, z, lay, s=None):
    """Run RF3 Pairformer blocks on the row shard `z [R, N, C]`."""
    fns = [_pair_block_fns(b, lay) for b in blocks]
    z, s = _rp("pairstack").pair_stack_(fns, z, None, lay, s=s, transition_mask=False)
    return z, s


def _recycler_forward(self, prev, f, S_inputs_I, S_init_I, Z_init_II, S_I, Z_II):
    """Run one recycle on this rank's pair rows without gathering them."""
    lay = CTX["layout"]
    if not CTX["installed"] or not _is_shard(Z_init_II, lay):
        _count("recycler", "replicated")
        return prev(self, f, S_inputs_I, S_init_I, Z_init_II, S_I, Z_II)
    trunk = _rp("trunk")
    cycle = int(CTX["cycle"])
    if cycle == 0:
        _ckpt_begin(f, S_inputs_I, Z_init_II, lay)
    res = CTX.get("resume")
    if res is not None and (res["tag"] == _rp("ckpt").TRUNK_FINAL or cycle <= int(res["cycle"])):
        _count("recycler", "resumed")  # Resumed cycle: return the checkpointed state without computing.
        CTX["cycle"] += 1
        return res["s"], res["z_loc"]
    _count("recycler")
    t0 = time.time()
    try:
        trunk.guard_rng_replicated(
            f"trunk.rng.cycle{CTX['cycle']}", device=Z_init_II.device if Z_init_II.is_cuda else None
        )
    except _rp().RowpairRefused:
        raise
    except Exception as e:  # noqa: BLE001  # Record other RNG check errors, e.g. when generator state is unavailable.
        CTX["errors"].append(f"rng guard: {type(e).__name__}: {e}")
    z = trunk.recycle_shard_(Z_II, _zinit_source(Z_init_II), self.process_zh, lay)
    z = _template_rows(self.template_embedder, f, z, lay)
    _mem_mark(f"templ{CTX['cycle']}")
    z = _msa_module_rows(self.msa_module, f, z, S_inputs_I, lay)
    _mem_mark(f"msa{CTX['cycle']}")
    S_I = S_init_I + self.process_sh(S_I)
    z, S_I = _pair_stack(list(self.pairformer_stack), z, lay, s=S_I)
    _ckpt_save(cycle, lay, S_inputs_I, S_I, z)
    CTX["cycle"] += 1
    CTX["timing"]["trunk"].append(round(time.time() - t0, 3))
    _mem_mark(f"recycle{CTX['cycle']}")
    return S_I, z


def _templ_census(n_fill: int, n_tokens: int) -> dict:
    tf = CTX.setdefault("templ_feats", {"row_blocks": 0, "item": None, "items": 0, "real": 0, "fill_max": 0})
    if tf["item"] != CTX["item"]:
        tf.update(
            item=CTX["item"],
            items=tf["items"] + 1,
            real=tf["real"] + int(n_fill > 0),
            fill_max=max(tf["fill_max"], n_fill),
        )
    _rp("evidence").record_schedule(
        templ_form="row_born",
        templ_items=tf["items"],
        templ_real=f"{tf['real']}/{tf['items']}",
        templ_fill_max=tf["fill_max"],
        templ_tokens=n_tokens,
    )
    return tf


def _template_rows(te, f, z, lay):
    """Add the RF3TemplateEmbedder output to this rank's pair rows."""
    torch = _torch()
    templ = _rp("template")
    PL = sys.modules[type(te).__module__]
    pre = _templ.precursors_of(f)
    if pre is None:
        if any(k in f for k in _templ.DENSE):
            raise _rp().RowpairRefused(
                "the template distogram feature is dense with n_gpu > 1 because "
                f"{_templ.FEATURIZER_MODULE}.{_templ.FEATURIZER} was not replaced by the kit's per-token version"
            )
        raise _rp().RowpairRefused(
            "the feature dict contains neither the template distogram precursors "
            f"{list(_templ.PRECURSORS)} nor the dense feature"
        )
    host = {k: v.detach().to("cpu") for k, v in pre.items()}  # Build the template distogram on CPU to match upstream.
    scale = f["distogram_condition_noise_scale"]
    dev = z.device
    _count("template")
    tf = _templ_census(int(host["fill"].sum()), int(host["fill"].shape[0]))

    def unit_rows_fn(z_rows, slot, g):
        g0, g1 = g
        cond_rows, has_rows = _templ.distogram_condition_rows(
            host["centers"], host["fill"], host["molecule"], host["edges"], g0, g1
        )
        cond_rows, has_rows = cond_rows.to(dev), has_rows.to(dev)
        tf["row_blocks"] += 1
        _rp("evidence").record_schedule(templ_row_blocks=tf["row_blocks"])
        joint = (scale[None, :] ** 2 + scale[g0:g1, None] ** 2).sqrt()
        level = PL.af3_noise_scale_to_noise_level(joint)
        feats = torch.cat([cond_rows, has_rows.unsqueeze(-1), level.unsqueeze(-1)], dim=-1)
        feats = feats * has_rows.unsqueeze(-1)
        v = te.emb_pair(te.norm_pair_before_pairformer(z_rows)) + te.emb_templ(feats)
        return v.unsqueeze(0)

    def pair_stack_fn(u, mask_loc):
        v, _ = _pair_stack(list(te.pairformer), u[0], lay, s=None)
        return te.norm_after_pairformer(v).unsqueeze(0)

    def finish_fn(t):
        t0 = t.select(-4, 0)
        u = torch.zeros(t0.shape, device=t0.device) + t0  # Add to fp32 zeros, as upstream does.
        return te.agg_emb(torch.nn.functional.relu(u))

    return templ.template_embed_rows(
        z,
        lay,
        n_templ=1,
        c_t=int(te.c),
        unit_rows_fn=unit_rows_fn,
        pair_stack_fn=pair_stack_fn,
        finish_fn=finish_fn,
        mask_loc=None,
        add=True,
    )


PWA_CHUNK_GIB = 1.0  # Per-rank cap, in GiB, on temporary memory for one pair-weighted-averaging chunk.
PWA_CHUNK_MIN = 16


def _pwa_s_chunk(S: int, N: int, F: int) -> Optional[int]:
    """Return the number of sequences per pair-weighted-averaging chunk, or None for one chunk."""
    pin = (os.environ.get("ROWPAIR_PWA_S_CHUNK") or "").strip()
    if pin:
        v = int(pin)
        return None if v <= 0 else v
    per_seq = 3 * int(N) * int(F) * 2
    fit = int(PWA_CHUNK_GIB * 2**30) // max(1, per_seq)
    if fit >= S:
        return None
    return max(PWA_CHUNK_MIN, (fit // 8) * 8)


def _msa_module_rows(mm, f, z, S_inputs_I, lay):
    """Run MSAModule.forward on this rank's pair rows, with the MSA representation replicated."""
    torch = _torch()
    msa = _rp("msa")
    m = mm.msa_subsampler(_msa_rows(f, S_inputs_I, lay), S_inputs_I)
    _count("msa_module")
    opm_mod = mm.outer_product
    pwa = mm.msa_pair_weighted_averaging
    pair_fns = _msa_pair_fns(mm, lay)
    pairstack = _rp("pairstack")

    def opm(m_, z_):
        x = opm_mod.norm(m_)
        left = opm_mod.proj_left(x)
        right = opm_mod.proj_right(x) / float(m_.shape[0])

        def outer_fn(a_blk, b):
            rows = int(a_blk.shape[1])
            out = torch.einsum("sli,smj->lmij", a_blk, b).reshape(rows, int(b.shape[1]), -1)
            return opm_mod.proj_out(out)

        # Size row blocks by the einsum's temporary memory per row, not just the output.
        c_a, c_b, C_z_ = int(left.shape[-1]), int(right.shape[-1]), int(z_.shape[-1])
        per_row = int(lay.N) * (2 * c_a * c_b * int(left.element_size()) + 2 * C_z_ * int(z_.element_size()))
        CTX["opm_row_bytes"] = per_row
        return msa.opm_rows_budgeted(
            left, right, lay, outer_fn, C_z=C_z_, out=z_, add=True, row_dim=1, bytes_per_row=per_row
        )

    def msa_update(m_, z_):
        def prep_fn(z_rows, g0, g1):
            return pwa.to_bias(pwa.norm_pair(z_rows)).permute(2, 0, 1)

        bias_shard = msa.pwa_bias_rows(prep_fn, z_, lay)
        H, c = int(pwa.n_heads), int(pwa.weighted_average_channels)

        def values_fn(m_chunk):
            mn = pwa.norm_msa(m_chunk)
            v = pwa.to_v(mn).reshape(int(m_chunk.shape[0]), int(m_chunk.shape[1]), H, c)
            gate = torch.sigmoid(pwa.to_gate(mn))
            return (v, gate)

        def attend_fn(w, state, g0, g1):
            v, gate = state
            o = torch.einsum("ijh,sjhc->sihc", w, v)
            g_rows = gate[:, g0:g1]
            if pwa.separate_gate_for_every_channel:
                o = o.reshape(int(v.shape[0]), g1 - g0, -1) * g_rows
            else:
                o = (o * g_rows.unsqueeze(-1)).reshape(int(v.shape[0]), g1 - g0, -1)
            return o

        def softmax_fn(x):
            return torch.nn.functional.softmax(x.permute(1, 2, 0), dim=-2)

        s_chunk = _pwa_s_chunk(int(m_.shape[0]), int(lay.N), H * c)
        upd = msa.pwa_rows(
            m_,
            bias_shard,
            lay,
            values_fn=values_fn,
            attend_fn=attend_fn,
            out_fn=pwa.to_out,
            softmax_fn=softmax_fn,
            s_chunk=s_chunk,
        )
        m_ = m_ + upd
        m_ = m_ + msa.msa_transition_rows(lambda mt, t0, t1: mm.msa_transition(mt), m_, lay, shard_tokens=False)
        return m_

    def pair_block(z_):
        z_, _ = pairstack.pair_block_(pair_fns, z_, None, lay, s=None, transition_mask=False)
        return z_

    blocks = [
        {"opm": opm, "msa_update": msa_update, "pair_block": pair_block, "opm_first": True}
        for _ in range(int(mm.n_block))
    ]
    return msa.msa_module_sharded(m, z, lay, blocks)


def _distogram_forward(self, prev, Z_II):
    """Compute `predictor(Z + Z^T)` on this rank's rows, returning `[R, I, bins]` logits."""
    lay = CTX["layout"]
    if not CTX["installed"] or not _is_shard(Z_II, lay):
        _count("distogram", "replicated")
        return prev(self, Z_II)
    dist = _rp("dist")
    _count("distogram")
    _release_zinit()
    _ckpt_phase("diffusion")
    out = None
    for i0, i1, zT_blk in dist.transpose_blocks(Z_II, lay):
        y = self.predictor(Z_II[i0:i1] + zT_blk)
        if out is None:
            out = y.new_empty((lay.R,) + tuple(y.shape[1:]))
        out[i0:i1] = y
    _mem_mark("distogram")
    # Offload the trunk pair shard to host, if enabled, before diffusion sampling.
    _conf_plan_item(Z_II)["plan"].park_now()
    return out


def _confidence_forward(self, prev, S_inputs_I, S_trunk_I, Z_trunk_II, X_pred_L, seq, rep_atoms, frame_atom_idxs=None):
    """Run ConfidenceHead.forward for one diffusion sample on this rank's pair rows.

    The returned `pae_logits` and `pde_logits` hold expected errors on CPU, not logits. They are
    zero on ranks > 0, and None in the early-stop check (`X_pred_L=None`).
    """
    lay = CTX["layout"]
    if not CTX["installed"] or not _is_shard(Z_trunk_II, lay):
        _count("conf_head", "replicated")
        return prev(self, S_inputs_I, S_trunk_I, Z_trunk_II, X_pred_L, seq, rep_atoms, frame_atom_idxs)
    torch = _torch()
    _count("conf_head")
    t0 = time.time()
    f = CTX.get("f")
    if f is None or "asym_id" not in f:
        ask_for_one_gpu()
        raise _rp().RowpairRefused(
            "confidence head called with n_gpu > 1 without the model entry's feature dict (asym_id and is_ligand are "
            "needed for the TM scores)"
        )
    probe = X_pred_L is None
    if probe and _probe_replayed():  # Skip the early-stop check if the checkpointed run already passed it.
        _count("conf_probe", "replayed")
        return {"plddt_logits": None, "exp_resolved_logits": None, "pae_logits": None, "pde_logits": None}
    if not probe:
        X_pred_L = _rank_spread_then_sync("x_pred", X_pred_L)
        if CTX.get("conf_plan") is None:
            _ckpt_phase("confidence")
    from . import tp_conf
    import importlib

    MU = importlib.import_module("rf3.metrics.metric_utils") if "conf_fns" not in CTX["fns"] else None
    fns = CTX["fns"].get("conf_fns")
    if fns is None:
        AH = sys.modules[type(self).__module__]
        fns = tp_conf.RF3Fns(
            find_bin_midpoints=MU.find_bin_midpoints,
            unbin_logits=MU.unbin_logits,
            discretize_distance_matrix=AH.discretize_distance_matrix,
        )
        CTX["fns"]["conf_fns"] = fns
    blocks = list(self.pairformer)

    def pair_stack_fn(z_rows, S):
        if not probe and S.dim() == 2:  # Add the sample dimension to S to match upstream.
            S = S.unsqueeze(0)
        return _pair_stack(blocks, z_rows, lay, s=S)

    is_ligand = f["is_ligand"] if "is_ligand" in f else torch.zeros_like(f["asym_id"], dtype=torch.bool)
    n_pae, n_pde = int(self.predict_pae.out_features), int(self.predict_pde.out_features)
    st = _conf_plan(Z_trunk_II, probe)
    out = tp_conf.run_confidence_sharded(
        self,
        z_trunk_shard=Z_trunk_II,
        layout=lay,
        S_inputs_I=S_inputs_I,
        S_trunk_I=S_trunk_I,
        X_pred_L=X_pred_L,
        rep_atoms=rep_atoms,
        pair_stack_fn=pair_stack_fn,
        asym_id=f["asym_id"],
        is_ligand=is_ligand,
        rf3=fns,
        pae=(PAE_MAX, n_pae),
        pde=(PDE_MAX, n_pde),
        tm=(PAE_MAX, n_pae),
        plan=st["plan"],
        pass_index=st["i"],
        last_use=False if probe else None,
        moments=st["moments"],
    )
    _conf_plan_end(st, probe, out.pop("moments", None))
    I = int(lay.N)
    pae, pde = out.get("pae"), out.get("pde")
    if probe:
        _count("conf_probe")
    else:
        CTX["tm"].append(out.get("tm"))
        if pae is None:
            pae = torch.zeros((1, 1, 1), dtype=torch.float32).expand(1, I, I)
            pde = pae
    CTX["timing"]["conf"].append(round(time.time() - t0, 3))
    _mem_mark("conf_probe" if probe else "conf")
    return {
        "pae_logits": pae,
        "pde_logits": pde,
        "plddt_logits": out["plddt_logits"],
        "exp_resolved_logits": out["exp_resolved_logits"],
    }


PAE_MAX = 32.0  # Max value for PAE / PDE bins, from RF3's confidence-loss config.
PDE_MAX = 32.0


PRECISION_WORDS = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "float64": "fp64"}


def _precision_word(z) -> str:
    return PRECISION_WORDS.get(str(z.dtype).replace("torch.", ""), str(z.dtype).replace("torch.", ""))


def _ckpt_begin(f: dict, S_inputs_I, z, lay) -> None:
    """Set up trunk checkpointing for this example and resume from a compatible checkpoint.

    Checkpointing is off unless ROWPAIR_CKPT_DIR is set.
    """
    torch = _torch()
    ev = _rp("evidence")
    CTX["ckpt"], CTX["resume"] = None, None
    # Dim 0 of `msa_stack` is the recycle count, even when the MSA is offloaded.
    CTX["trunk_n"] = int(f["msa_stack"].shape[0]) if torch.is_tensor(f.get("msa_stack")) else None
    if not (os.environ.get("ROWPAIR_CKPT_DIR") or "").strip():
        ev.record_schedule(ckpt="off")
        return
    CK = _rp("ckpt")
    from . import fold as _fold

    seed = _fold.cmd_seed([str(a) for a in sys.argv])
    qid = CTX.get("example_id")
    if not qid:
        raise _rp().RowpairRefused(
            "ROWPAIR_CKPT_DIR is set but the input has no example_id, so the checkpoint directory "
            "<dir>/<example_id>_<weights>_<seed>/ cannot be named"
        )
    feats = {"f": {k: v for k, v in f.items() if k != "msa"}, "seed": seed}
    held = CTX.get("msa_host")
    if held is not None:
        feats["msa_host"] = held["feats"]
    ck = CK.TrunkCheckpointer(
        str(qid) + CTX.get("weights", ""),  # Each set of weights gets its own directory.
        "noseed" if seed is None else int(seed),
        int(lay.N),
        features=feats,
        precision=_precision_word(z) + CTX.get("weights", ""),  # Checked on resuming, in case it was swapped.
        dtype=z.dtype,
        log=_rp("dist").comm().log,
    )
    CTX["ckpt"] = ck
    ev.record_schedule(
        ckpt="on" if ck.enabled else "off",
        ckpt_query=str(ck.query),
        ckpt_every=int(ck.every),
        ckpt_n_recycle=CTX["trunk_n"] if CTX["trunk_n"] is not None else "unknown",
    )
    if not ck.enabled:
        return
    res = ck.try_resume(layout=lay, device=S_inputs_I.device, num_cycles=CTX["trunk_n"])
    if res is None:
        ev.record_schedule(ckpt_ff_cycles=0)
        return
    if res["tag"] == CK.TRUNK_FINAL:
        if res.get("s_input") is not None:
            S_inputs_I.copy_(res["s_input"])
        ff = CTX["trunk_n"] if CTX["trunk_n"] is not None else "all"
    else:
        ff = int(res["cycle"]) + 1
    CTX["resume"] = res
    ev.record_schedule(ckpt_ff_cycles=ff, ckpt_resume_probe="not_probed")
    _rp("dist").comm().log(f"[ckpt] Resuming from {res['tag']}: skipping {ff} recycle(s)")


def _ckpt_save(cycle: int, lay, S_inputs_I, S_I, z) -> None:
    """Save a trunk checkpoint every ROWPAIR_CKPT_EVERY recycles and after the last one."""
    ck = CTX.get("ckpt")
    if ck is None or not ck.enabled:
        return
    n = CTX.get("trunk_n")
    if n is not None and int(cycle) == int(n) - 1:
        ck.save_trunk_final(layout=lay, s_input=S_inputs_I, s=S_I, z_loc=z, cycle=int(cycle))
    else:
        ck.maybe_save_cycle(int(cycle), layout=lay, s=S_I, z_loc=z)


def _ckpt_phase(name: str) -> None:
    ck = CTX.get("ckpt")
    if ck is not None and ck.enabled:
        ck.phase(name)


def _ckpt_finalize() -> None:
    """Join any pending async checkpoint write and clear the item's checkpoint state."""
    ck = CTX.get("ckpt")
    CTX["ckpt"], CTX["resume"], CTX["example_id"], CTX["trunk_n"] = None, None, None, None
    if ck is not None:
        ck.finalize()


def _probe_replayed() -> bool:
    """Return whether the run resumed from a checkpoint saved after the early-stop check."""
    res = CTX.get("resume")
    if res is None:
        return False
    return res["tag"] == _rp("ckpt").TRUNK_FINAL or int(res["cycle"]) >= 1


def _replayed_early_stop(fn):
    @functools.wraps(fn)
    def should_early_stop(*args, **kwargs):
        ev = _rp("evidence")
        if _probe_replayed():
            ev.record_schedule(ckpt_resume_probe="replayed:continue")
            return False, {}
        if CTX.get("resume") is not None:
            ev.record_schedule(ckpt_resume_probe="cycle0_state")
        return fn(*args, **kwargs)

    return should_early_stop


def _conf_plan(z, probe: bool):
    """Return the plan for offloading the trunk pair shard during a confidence pass."""
    if probe:
        H = _rp("heads")
        return {
            "plan": H.ZTrunkPlan(z, passes=1, name="z_trunk.probe", log=_rp("dist").comm().log, pool=_park_pool(z)),
            "i": 0,
            "moments": None,
            "passes": 1,
            "probe": True,
        }
    return _conf_plan_item(z)


def _conf_plan_item(z) -> dict:
    """Return the offload plan for this example's trunk pair shard, creating it on first use."""
    st = CTX.get("conf_plan")
    if st is not None and st["plan"].z is not z:
        _conf_plan_close()
        st = None
    if st is None:
        D = CTX.get("n_samples")
        if D is None or int(D) < 1:
            ask_for_one_gpu()
            raise _rp().RowpairRefused(
                "n_gpu > 1 requires the number of diffusion samples (input['t'].shape[0]), but none "
                "was recorded at model entry"
            )
        H = _rp("heads")
        st = {
            "plan": H.ZTrunkPlan(z, passes=int(D), name="z_trunk", log=_rp("dist").comm().log, pool=_park_pool(z)),
            "i": 0,
            "moments": None,
            "passes": int(D),
            "probe": False,
        }
        CTX["conf_plan"] = st
    return st


def _ztrunk_source(z):
    """Return the host copy of the trunk pair shard if it is offloaded, else `z`.

    Raise if the shard is offloaded and `z` is a different tensor.
    """
    st = CTX.get("conf_plan")
    if st is None:
        return z
    if st["plan"].z is z:
        return st["plan"].source()
    src = st["plan"].source()
    if hasattr(src, "zrows"):
        raise _rp().RowpairRefused(
            f"the diffusion conditioning received a pair tensor {tuple(z.shape)} that is not the input's parked trunk "
            "shard (ROWPAIR_CONF_PARK_ZTRUNK). DiffusionConditioning.forward_hoisted must receive the shard itself."
        )
    return z


def _conf_plan_end(st: dict, probe: bool, moments) -> None:
    """End a confidence pass.

    If `probe` is true, copy an offloaded trunk shard back to the GPU for later recycles.
    """
    plan, i = st["plan"], int(st["i"])
    if st["moments"] is None:
        st["moments"] = moments
    plan.end(i, device_needed_next=bool(probe))
    if probe:
        _rp("evidence").record_schedule(conf_ztrunk_probe=str(plan.words[0]))
        return
    st["i"] = i + 1
    if st["i"] >= st["passes"]:
        CTX["conf_plan"] = None


def _conf_plan_close() -> None:
    st = CTX.get("conf_plan")
    CTX["conf_plan"] = None
    if st is not None:
        if int(st["i"]) < int(st["passes"]):
            _rp("evidence").record_schedule(conf_ztrunk_incomplete=f"{int(st['i'])}/{int(st['passes'])}")
        st["plan"].close()


def _compile_expected(prev, plddt_logits, pae_logits, pde_logits, *args, **kwargs):
    """Compile RF3's confidence outputs from the precomputed expected PAE and PDE."""
    if not CTX["installed"]:
        return prev(plddt_logits, pae_logits, pde_logits, *args, **kwargs)
    from . import tp_conf

    PE = sys.modules["rf3.utils.predicted_error"]
    _count("compile")
    return tp_conf.compile_on_expected(PE, plddt_logits, pae_logits, pde_logits, *args, compile_fn=prev, **kwargs)


def _tm_metrics(kind: str):
    def compute(self, prev, *args, **kwargs):
        if not CTX["installed"]:
            return prev(self, *args, **kwargs)
        from . import tp_conf

        tms = CTX["tm"]
        _count(f"metric_{kind}")
        if (
            _rp("launch").local_rank() != 0
            or not tms
            or any(t is None or any(v is None for v in t.values()) for t in tms)
        ):
            return {}
        return tp_conf.metrics_from_tm(tms)[kind]

    compute.__name__ = f"compute_{kind}"
    return compute


SPREAD_REFUSE_A = 1.0  # Raise if ranks' coordinates differ by more than this many Angstroms.


def _denoiser_forward(self, prev, X_noisy_L, *args, **kwargs):
    """Overwrite `X_noisy_L` with rank 0's copy, then run the denoiser."""
    if not CTX["installed"]:
        return prev(self, X_noisy_L, *args, **kwargs)
    _count("denoiser")
    mode = _sync_mode()
    synced = _rp("diffusion").sync_replicated(X_noisy_L.contiguous(), "diffusion_state", mode=mode)
    if synced is not X_noisy_L:  # Copy in place: the sampler's update step reads this same tensor.
        X_noisy_L.copy_(synced)
    CTX["state_syncs"] = CTX.get("state_syncs", 0) + 1
    _rp("evidence").record_schedule(
        diff_noise=("bcast_rank0_state" if mode == "bcast" else f"{mode}_state"),
        diff_state_syncs=CTX["state_syncs"],
        diff_state_inplace=1,
    )
    return prev(self, X_noisy_L, *args, **kwargs)


def _rank_spread_then_sync(tag: str, X):
    """Replace X with rank 0's copy, raising if ranks differ by more than SPREAD_REFUSE_A."""
    torch = _torch()
    _mem_mark("sampler")
    mine = X.detach().clone()
    _sync(tag, {"X": X})  # _sync updates X in place, so the clone above keeps this rank's copy.
    d = (torch.nan_to_num(mine.float()) - torch.nan_to_num(X.detach().float())).abs().max().reshape(1)
    _rp("dist").allreduce_(d, op="max")
    spread = float(d.item())
    CTX["spread_A"] = max(CTX.get("spread_A", 0.0), spread)
    _rp("evidence").record_schedule(diff_rank_spread_A=round(CTX["spread_A"], 6))
    if spread > SPREAD_REFUSE_A:
        raise _rp().RowpairRefused(
            f"diffusion samples differ across ranks by {spread:.3f} A at the sampler exit (limit {SPREAD_REFUSE_A} A)"
        )
    return X


def _diff_cond_forward(self, prev, t, f, S_inputs_I, S_trunk_I, Z_trunk_II):
    lay = CTX["layout"]
    if not CTX["installed"] or not _is_shard(Z_trunk_II, lay):
        _count("diff_cond", "replicated")
        return prev(self, t, f, S_inputs_I, S_trunk_I, Z_trunk_II)
    torch = _torch()
    diffusion = _rp("diffusion")
    GF = sys.modules.get("rf3.graph_flags")
    if (
        GF is None
        or not getattr(GF, "HOIST", False)
        or getattr(GF, "HOIST_CACHE", None) is None
        or getattr(prev, "__name__", "") != "forward_hoisted"
    ):
        raise _rp().RowpairRefused(
            "diffusion conditioning with n_gpu > 1 requires RF3_HOIST=1 and must be called through "
            "forward_hoisted during sampling"
        )
    _count("diff_cond")
    rpe = self.relative_position_encoding

    def embed_fn(z_rows, g0, g1):
        zr = z_rows.float() if z_rows.dtype in (torch.float16, torch.bfloat16) else z_rows
        x = torch.cat([zr, _relpos_rows(rpe, f, g0, g1).to(zr.dtype)], dim=-1)
        return self.to_zii(x)

    transitions = [(lambda x_rows, g0, g1, b=b: self.transition_1[b](x_rows)) for b in range(2)]

    def _pair():
        t0 = time.time()
        # Budget 4 bytes per element because embed_fn upcasts to fp32.
        rows = diffusion.DiffusionSchedule.decide(
            lay,
            c_z=int(Z_trunk_II.shape[-1]),
            c_in=int(Z_trunk_II.shape[-1]) + int(rpe.linear.out_features),
            c_cond=int(self.to_zii[-1].out_features)
            if hasattr(self.to_zii, "__getitem__")
            else int(Z_trunk_II.shape[-1]),
            H=16,
            S=1,
            n_blocks=24,
            c_pair=16,
            elt=4,
            record=False,
        ).cond_rows
        src = _ztrunk_source(Z_trunk_II)
        row0 = src.zrows(0, 1) if hasattr(src, "zrows") else Z_trunk_II[0:1]
        probe = embed_fn(row0, lay.r0, lay.r0 + 1)  # Run one row to get the output dtype under autocast.
        out = probe.new_empty((lay.R, lay.N, int(probe.shape[-1])))
        del probe, row0
        z = diffusion.pair_cond_rows(
            embed_fn, src, lay, c_out=int(out.shape[-1]), transitions=transitions, rows=rows, out=out
        )
        CTX["timing"]["diffusion"].append(round(time.time() - t0, 3))
        _mem_mark("diff_cond")
        return z

    GF.hoist_get((id(self), "Z_II"), _pair)  # Cache the result under the key that forward_hoisted reads.
    return prev(self, t, f, S_inputs_I, S_trunk_I, Z_trunk_II)


def _n_relpos(rpe) -> int:
    return 2 * (2 * int(rpe.r_max) + 2) + 1 + (2 * int(rpe.s_max) + 2)


def _dit_fns(block, stock_q_rows=None):
    """Build the row-sharded diffusion transformer functions for one RF3 block."""
    torch = _torch()
    diffusion = _rp("diffusion")
    apb = block.attention_pair_bias
    ctb = block.conditioned_transition_block
    if apb.use_deepspeed_evo:
        raise _rp().RowpairRefused("use_deepspeed_evo attention is not supported with n_gpu > 1")
    H, c = int(apb.n_head), int(apb.c)

    def norm(a, s):
        x = apb.ada_ln_1(a, s)
        if apb.force_bfloat16 and x.device.type != "mps":
            x = x.to(torch.bfloat16)
        return x

    def kv(x):
        K = apb.to_k(x)
        if apb.kq_norm:
            K = apb.key_layer_norm(K.reshape(-1, H * c)).reshape(K.shape)
        return (K, apb.to_v(x))

    def attn_engine(x_q, kv_, bias_q, g):  # Repeats RF3's attention code for one query block.
        K, V = kv_
        Q = apb.to_q(x_q)
        if apb.kq_norm:
            Q = apb.query_layer_norm(Q.reshape(-1, H * c)).reshape(Q.shape)
        G = apb.to_g(x_q)
        Q = Q / math.sqrt(c)
        B = bias_q.movedim(-3, -1)  # [*, H, q, N] -> [*, q, N, H]
        A = torch.softmax(torch.einsum("...ihd,...jhd->...ijh", Q, K) + B, dim=-2)
        o = torch.einsum("...ijh,...jhc->...ihc", A, V)
        o = (G * o).flatten(start_dim=-2)
        return apb.to_a(o)

    rows_word = _dit_rows_word()
    attn = attn_engine
    kv_engine = kv
    if rows_word != "engine" and hasattr(diffusion, "dit_attention_rows"):

        def kv(x):
            K, V = kv_engine(x)
            return diffusion.DitKV(
                diffusion.cast16(K.movedim(-2, -3)), diffusion.cast16(V.movedim(-2, -3)), None, (K, V)
            )

        def q_fn(x_q):  # Queries are scaled here, so the attention call uses scale=1.0.
            Q = apb.to_q(x_q)
            if apb.kq_norm:
                Q = apb.query_layer_norm(Q.reshape(-1, H * c)).reshape(Q.shape)
            return (Q / math.sqrt(c)).movedim(-2, -3)

        def out_fn(o, x_q):
            G = apb.to_g(x_q)
            return apb.to_a((G * o.reshape(*o.shape[:-1], H, c)).flatten(start_dim=-2))

        attn = diffusion.dit_attention_rows(
            q_fn=q_fn,
            out_fn=out_fn,
            stock_fn=attn_engine,
            num_heads=H,
            core_word=rows_word,
            scale=1.0,
            kind="dit",
            stock_q_rows=stock_q_rows,
        )

    def update(a, o_rows, s, rr):
        r0, r1 = rr
        a_r = a[..., r0:r1, :]
        s_r = s[..., r0:r1, :]
        b = apb.linear_output_project(s_r) * o_rows
        if block.no_residual_connection_between_attention_and_transition:
            return a_r + b + ctb(a_r, s_r)
        a_r = a_r + b
        return a_r + ctb(a_r, s_r)

    def bias(z_rows):
        return apb.to_b(apb.ln_0(z_rows))

    if hasattr(diffusion, "DitBias"):
        bias_into = diffusion.DitBias(
            engine=bias,
            ln_weight=getattr(apb.ln_0, "weight", None),
            ln_bias=getattr(apb.ln_0, "bias", None),
            weight=apb.to_b.weight,
            linear_bias=getattr(apb.to_b, "bias", None),
            eps=float(getattr(apb.ln_0, "eps", 1e-5)),
        )
        return diffusion.DiTBlockFns(norm=norm, kv=kv, attn=attn, update=update, bias=bias, bias_into=bias_into)
    return diffusion.DiTBlockFns(norm=norm, kv=kv, attn=attn, update=update, bias=bias)


def _dit_forward(self, prev, A_I, S_I, Z_II, Beta_II):
    """Run the token-level diffusion transformer on the row-sharded pair conditioning."""
    lay = CTX["layout"]
    if not CTX["installed"] or Beta_II is not None or not _is_shard(Z_II, lay):
        return prev(self, A_I, S_I, Z_II, Beta_II)
    diffusion = _rp("diffusion")
    GF = sys.modules.get("rf3.graph_flags")
    _count("dit")
    apb0 = self.blocks[0].attention_pair_bias

    def _sched():
        fit = _dit_bias_cache_fit(n_blocks=len(self.blocks), H=int(apb0.n_head), lay=lay, elt=int(Z_II.element_size()))
        S_ = int(A_I.shape[-3]) if A_I.dim() >= 3 else 1
        extra = {}
        if _dit_rows_word() != "engine" and hasattr(diffusion, "dit_rows_core"):
            attn_core, _sel, _why = diffusion.dit_rows_core(
                _dit_rows_word(),
                dtype=_torch().bfloat16,
                heads=int(apb0.n_head),
                head_dim=int(apb0.c),
                samples=S_,
                kind="dit",
                device=A_I.device,
            )
            extra["attn_core"] = attn_core
        # Budget 4 bytes per element because softmax and LayerNorm outputs are fp32.
        return diffusion.DiffusionSchedule.decide(
            lay,
            c_z=int(Z_II.shape[-1]),
            c_in=int(Z_II.shape[-1]),
            c_cond=int(Z_II.shape[-1]),
            H=int(apb0.n_head),
            S=S_,
            n_blocks=len(self.blocks),
            c_pair=16,
            elt=4,
            bias_cache=fit,
            **extra,
        )

    hoisting = GF is not None and getattr(GF, "HOIST_CACHE", None) is not None
    sched = GF.hoist_get((id(self), "rowpair_schedule"), _sched) if hoisting else _sched()
    cache = (
        GF.hoist_get((id(self), "rowpair_bias_cache"), lambda: diffusion.PairBiasCache(enabled=sched.bias_cache))
        if hoisting
        else None
    )
    key = ("dit", id(self))
    fns = CTX["fns"].get(key)
    if fns is None:  # `q_rows_stock` is the chunk size for the torch attention fallback.
        fns = [_dit_fns(b, sched.q_rows_stock if sched.attn_core else None) for b in self.blocks]
        CTX["fns"][key] = fns
    return diffusion.diffusion_transformer_sharded(fns, A_I, S_I, Z_II, lay, schedule=sched, bias_cache=cache)


def pair_windows_banded(process_z: Callable, Z_II, tq, tk):
    """Gather token-pair features for the atom encoder's windows from the sharded pair tensor."""
    lay = CTX["layout"]
    from . import levers as _levers

    if not CTX["installed"] or not _is_shard(Z_II, lay):
        return _levers.pair_windows_dense(process_z, Z_II, tq, tk)
    torch = _torch()
    diffusion = _rp("diffusion")
    _count("pair_windows")
    key = ("plan", tuple(tq.shape), lay.N)
    plan = CTX["band"].get(key)
    if plan is None:
        valid = torch.ones(tuple(tq.shape) + (int(tk.shape[-1]),), dtype=torch.bool, device=tq.device).unsqueeze(0)
        plan = diffusion.band_plan(tq.unsqueeze(0), tk.unsqueeze(0), valid, lay.N, max_w=None)
        CTX["band"][key] = plan
        CTX["band"]["W"] = int(getattr(plan, "W", -1))
    band, extras = diffusion.pair_band_rows(process_z, Z_II, lay, plan)
    return diffusion.band_lookup(band, extras, plan)[0]


NOISE_SYNC = "bcast"  # Broadcast rank 0's replicated tensors, then check that all ranks agree.


def _sync_mode() -> str:
    _rp("evidence").record_schedule(noise_sync=NOISE_SYNC)
    return NOISE_SYNC


def _noise_init_guard(self, prev, *args, **kwargs):
    """Sample the initial structure and broadcast it from rank 0."""
    out = prev(self, *args, **kwargs)
    if CTX["installed"]:
        _count("noise_init")
        out = _rp("diffusion").sync_replicated(out, "diffusion_noise_init", mode=_sync_mode())
    return out


def _predraw_guard(self, prev, *args, **kwargs):
    """Replace the sampler's pre-drawn random tensors with rank 0's on every rank."""
    out = prev(self, *args, **kwargs)
    if CTX["installed"]:
        _count("noise_predraw")
        torch = _torch()
        sync = _rp("diffusion").sync_replicated
        if isinstance(out, dict):
            for k in list(out):
                if isinstance(out[k], torch.Tensor):
                    out[k] = sync(out[k], f"diffusion_step_draws.{k}", mode=_sync_mode())
        elif isinstance(out, list):
            for k, v in enumerate(out):
                if isinstance(v, torch.Tensor):
                    out[k] = sync(v, f"diffusion_step_draws.{k}", mode=_sync_mode())
        elif isinstance(out, tuple):
            out = tuple(
                sync(v, f"diffusion_step_draws.{k}", mode=_sync_mode()) if isinstance(v, torch.Tensor) else v
                for k, v in enumerate(out)
            )
        elif isinstance(out, torch.Tensor):
            out = sync(out, "diffusion_step_draws", mode=_sync_mode())
        else:
            raise _rp().RowpairRefused(
                f"the sampler's pre-draw returned {type(out).__name__} with n_gpu > 1, expected a "
                "dict, list, tuple or Tensor"
            )
    return out
