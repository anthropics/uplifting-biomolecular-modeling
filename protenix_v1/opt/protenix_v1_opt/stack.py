"""Activate an optimization mode on upstream's Protenix inference runner.

`activate(mode)` runs once per process. It checks the environment, loads kernels from opt_core, and
wraps `InferenceRunner` so the mode's optimizations are applied once the model is built.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import gc
import importlib
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

from opt_core import changes
from opt_core import gates as G
from opt_core import lost as LOST
from opt_core import stock_proof as SP
from opt_core.mem.torch_alloc import custom_allocator
from opt_core.oom import is_oom

from . import ActivationError, __version__
from . import kit as K
from . import big as BIG
from . import fallback as FALLBACK
from . import fused_norm as FUSED_NORM
from . import modes as M
from . import ngpu as NGPU
from . import phase as PHASE
from . import remote_msa as REMOTE_MSA
from . import report as R
from . import rowpair as ROWPAIR
from . import same_names as SAME_NAMES
from . import templates as TEMPLATES

PREFIX = R.PREFIX
ENV_MODE = "PROTENIX_V1_OPT"
ENV_DET = "PROTENIX_V1_OPT_DET"
# Equivalent of --allow-partial for runs activated by environment variable.
ENV_ALLOW_PARTIAL = "PROTENIX_V1_OPT_ALLOW_PARTIAL"
PACKAGE_ENV = (ENV_MODE, ENV_DET, ENV_ALLOW_PARTIAL, K.ENV_KIT, NGPU.ENV_N_GPU, K.WEIGHTS_MEMO_ENV)
PINS_RELPATH = os.path.join("stock", "PINS.json")
RUNNER_MODULE = "runner.inference"
RUNNER_CLASS = "InferenceRunner"
MODEL_MODULE = "protenix.model.protenix"
MODEL_CLASS = "Protenix"

_REPORT: Optional[dict] = None
_LEVERS = None
_RUNNERS = {"built": 0, "wrapped": False, "hook_registered": False}
_ITEMS: List[dict] = []


def pins(reload: bool = False) -> dict:
    global _PINS
    if reload or "_PINS" not in globals():
        with open(os.path.join(K.tree_home(), PINS_RELPATH), "r", encoding="utf-8") as fh:
            _PINS = json.load(fh)
    return _PINS


dist_version = G.dist_version


def upstream_versions() -> Dict[str, Optional[str]]:
    return {
        k: dist_version(k)
        for k in ("protenix", "torch", "triton", "cuequivariance-torch", "cuequivariance-ops-torch-cu12", "deepspeed")
    }


def _gpu_must_wait() -> bool:
    """Return whether to leave CUDA unstarted, since a program may choose its GPU or fork before building a runner."""
    if REMOTE_MSA.server_gate._command or _RUNNERS.get("building") or not (torch := sys.modules.get("torch")):
        return False
    return not torch.cuda.is_initialized() and torch.cuda.device_count() > 0 and bool(_unstarted_gpu().get("cc"))


@functools.cache
def _unstarted_gpu() -> dict:
    return G.nvidia_smi_probe()


def torch_gpu_info() -> Optional[dict]:
    try:
        import torch
    except Exception as e:
        return {"error": f"torch: {e!r}"}
    if _gpu_must_wait():
        name, sm = _unstarted_gpu()["name"], _unstarted_gpu()["cc"]
    elif torch.cuda.is_available():
        name, sm = torch.cuda.get_device_name(0), "%d.%d" % torch.cuda.get_device_capability(0)
    else:
        return None
    return {
        "name": name,
        "sm": sm,
        "count": torch.cuda.device_count(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


def supported_class(gpu: Optional[dict]) -> Optional[str]:
    """Return the supported GPU class in PINS.json that matches `gpu`, or None."""
    if not gpu or "sm" not in gpu:
        return None
    table = pins()["supported_gpus"]
    for name, spec in table.items():  # Match by name first, since H100 and H200 share compute capability 9.0.
        if name in (gpu.get("name") or "") and spec["compute_capability"] == gpu["sm"]:
            return name
    for name, spec in table.items():
        if spec["compute_capability"] == gpu["sm"]:
            return name
    return None


def model_instances() -> int:
    mod = sys.modules.get(MODEL_MODULE)
    if mod is None:
        return 0
    cls = getattr(mod, MODEL_CLASS, None)
    if cls is None:
        return 0
    return sum(1 for o in gc.get_objects() if isinstance(o, cls))


def stock_env_violations(environ=None) -> List[str]:
    """Return names in `environ` that must be absent when running upstream."""
    environ = os.environ if environ is None else environ
    return SP.forbidden(environ, pins()["stock_environment"]["must_be_absent_prefixes"])


def status() -> dict:
    unused = _RUNNERS.get("without_levers") or _RUNNERS.get("custom") or _ITEMS and not _watched("served")
    lost = {"without_levers": True} if unused else {}
    return (
        dict(_REPORT, **lost)
        if _REPORT is not None
        else {"active": False, "armed": False, "reason": "enable() has not run"}
    )


def _base(mode: str, trigger: Optional[str], det: bool, allow_partial: bool) -> dict:
    return {
        "active": False,
        "armed": False,
        "mode": mode,
        "package_version": __version__,
        "trigger": trigger,
        "det": bool(det),
        "allow_partial": bool(allow_partial),
        "partial": [],
        "partial_reason": None,
        "n_gpu": 1,
        "sharding": NGPU.NG.SHARDING_NONE,
        "protenix_version": dist_version("protenix"),
        "versions": upstream_versions(),
        "kit": K.kit_home(),
    }


def _refuse(rep: dict, reason: str, strict: bool, **fields) -> dict:
    global _REPORT
    rep = dict(rep, active=False, armed=False, reason=reason, **fields)
    R.log(R.not_active_line(reason))
    _REPORT = rep
    if strict:
        raise ActivationError(reason)
    return rep


def gate_records(res: M.Resolution, det: bool, refresh_weights: bool = False) -> List[G.Gate]:
    """Run every activation check in order and return the records."""

    def stock_version() -> G.Gate:
        want, pkg = pins()["stock"]["version"], pins()["stock"]["package"]
        have = dist_version(pkg)
        ok = have == want
        return G.Gate(
            "stock_version",
            ok,
            None if ok else f"protenix version {want} is required (stock/PINS.json), found {have!r}",
            {"package": pkg, "pinned": want, "found": have},
        )

    def kit_files() -> G.Gate:
        try:
            chk = K.check_files()
        except Exception as e:
            return G.Gate("kit_files", False, f"failed to check kit files: {e!r}")
        return G.Gate(
            "kit_files",
            chk["ok"],
            None
            if chk["ok"]
            else f"kit files not found: {chk['missing']} (required: {chk['required']}, kit directory: {K.kit_home()})",
            {k: chk[k] for k in ("required", "missing", "files")},
        )

    def gpu_class() -> G.Gate:
        gpu = torch_gpu_info()
        if gpu is None or "error" in gpu:
            return G.Gate(
                "gpu",
                False,
                f"no CUDA GPU visible to torch ({gpu['error'] if gpu else 'torch.cuda.is_available() is False'})",
                {"gpu": gpu},
            )
        cls = supported_class(gpu)
        if cls is None:  # Untested GPUs are allowed, with a note in the log.
            ccs = sorted({spec["compute_capability"] for spec in pins()["supported_gpus"].values()})
            R.log(
                R.note_line(
                    f"GPU {gpu['name']} (sm {gpu['sm']}) has not been tested (known GPUs: "
                    f"{sorted(pins()['supported_gpus'])}, compute capabilities {ccs}). Optimizations without a kernel "
                    "for this GPU fall back to the original Protenix code"
                )
            )
            return G.Gate("gpu", True, None, {"gpu": gpu, "class": None, "untested": True})
        if cls not in (gpu.get("name") or ""):
            R.log(
                R.note_line(
                    f"GPU {gpu['name']} (sm {gpu['sm']}) is treated as {cls}, which has the same compute capability"
                )
            )
        return G.Gate("gpu", True, None, {"gpu": gpu, "class": cls})

    def no_model_yet() -> G.Gate:
        n = model_instances()
        return G.Gate(
            "no_model_yet",
            not n,
            None
            if not n
            else f"{n} Protenix model instance(s) already exist. enable() must be called before the model is created",
            {"instances": n},
        )

    def no_runner_yet() -> G.Gate:
        return G.Gate(
            "no_runner_yet",
            not _RUNNERS["built"],
            None if not _RUNNERS["built"] else "an InferenceRunner was already built in this process",
        )

    def frozen_weights() -> G.Gate:
        try:
            w = K.frozen_weights_check(refresh=refresh_weights)
        except K.FrozenWeightsError as e:
            return G.Gate("frozen_weights", False, f"model weights check failed: {e}")
        return G.Gate(
            "frozen_weights",
            True,
            None,
            {
                "root": w["root"],
                "weights": w["weights"],
                "sha256": w["sha256"],
                "cached_utc": w["cached_utc"],
                "pinned": w["pinned"],
                "checkpoint_bytes": w["checkpoint_bytes"],
                "caches": sorted(w["caches"]),
            },
        )

    def det_precedes_model() -> G.Gate:
        from . import det as D

        late = D.STOCK_MODULE in sys.modules and D.installed() is None
        return G.Gate(
            "det",
            not late,
            None
            if not late
            else (
                f"det: {D.STOCK_MODULE} is already imported. Deterministic mode must be enabled before the "
                "model package is imported"
            ),
        )

    return G.run_gates([stock_version, frozen_weights, kit_files, gpu_class, no_model_yet, no_runner_yet] + ([det_precedes_model] if det else []))


def gates(res: M.Resolution, det: bool, refresh_weights: bool = False) -> List[str]:
    """Return the reason for each failed check, or an empty list."""
    return [g.reason or f"{g.name} check failed" for g in gate_records(res, det, refresh_weights) if not g.ok]


ROUTED_KERNELS = (
    # Kernels loaded from opt_core rather than the kit directory.
    "flash_triattn",
    "fpf_triatt_pro",
    "fpf_triatt_epi",
    "fpf_triatt_k2b",
    "fpf_transition",
    "lnl_fused",
)


def route_kernels(kit: Optional[str] = None) -> dict:
    """Make the kernel imports resolve to opt_core and check each before it is imported."""
    from opt_core import kernels as KR
    from opt_core.attn import pair_fused as PF

    kit = kit or K.kit_home()
    for name in ROUTED_KERNELS:
        KR.route(name)
    exp = dict(PF.carried_exports(list(ROUTED_KERNELS)))
    os.environ.update(exp)
    routed = {}
    for name in ROUTED_KERNELS:
        g = KR.route_check(name)
        if not g.ok:
            raise ActivationError(g.reason)
        routed[name] = {
            "resolved": g.details["resolved"],
            "core_copy": g.details["core_copy"],
            "runtime_imports": g.details["runtime_imports"],
        }
    return {"routed": routed, "exports": exp}


def _put_kit_on_path() -> List[str]:
    added = []
    for p in reversed(K.kit_sys_paths()):
        if p not in sys.path:
            sys.path.insert(0, p)
            added.append(p)
    return list(reversed(added))


def _import_levers():
    global _LEVERS
    mod = importlib.import_module(K.LEVERS_MODULE)
    want = os.path.realpath(K.levers_file())
    have = os.path.realpath(getattr(mod, "__file__", "") or "")
    if have != want:
        raise ActivationError(f"{K.LEVERS_MODULE} imported from {have}, expected the bundled copy at {want}")
    _LEVERS = mod
    return mod


def _export_gate(value: Optional[int], env_name: str, what: str, environ=None) -> Optional[dict]:
    """Export a mode's size threshold unless the environment already sets it."""
    environ = os.environ if environ is None else environ
    if value is None:
        return None
    given = environ.get(env_name)
    if given is None or not str(given).strip():
        environ[env_name] = str(int(value))
        return {"mode": int(value), "exported": int(value), "source": "mode"}
    try:
        return {"mode": int(value), "exported": int(str(given).strip()), "source": "environment"}
    except ValueError:
        raise ActivationError(f"{env_name} ({what}) must be an integer, got {given!r} (default for this mode: {value})")


def export_triattn_floor(res: M.Resolution, environ=None) -> Optional[dict]:
    """Export the mode's minimum token count for flash triangle attention, if any."""
    return _export_gate(
        res.triattn_floor, K.TRIATTN_FLOOR_ENV, "minimum token count for flash triangle attention", environ
    )


def item_record(data) -> dict:
    """Return the sizes of a `predict` input, as logged in runner/inference.py:470-474."""
    out = {"item": (data.get("sample_name") if isinstance(data, dict) else None)}
    for k in ("N_token", "N_atom", "N_msa", "N_asym"):
        v = data.get(k) if isinstance(data, dict) else None
        try:
            out[k] = int(v.item()) if hasattr(v, "item") else (int(v) if v is not None else None)
        except Exception:
            out[k] = None
    return out


def items() -> List[dict]:
    return list(_ITEMS)


def item_featurisation_failed(data, message: str, stage: str = "featurisation") -> dict:
    """Record an item that failed outside `predict`, usually in featurization."""
    rec = dict(
        item_record(data if isinstance(data, dict) else {}),
        failed=f"{stage}: {' '.join(str(message or '').split())[:200]}",
    )
    if stage == "outside_the_model" and _ITEMS and _ITEMS[-1].get("item") == rec["item"]:
        _ITEMS.pop()
    _ITEMS.append(rec)
    R.log(R.item_failed_line(rec))
    return rec


def items_census() -> dict:
    """Count items as ok, failed or open (started but not finished)."""
    its = items()
    failed = [i for i in its if i.get("failed")]
    ok = [i for i in its if i.get("ok")]
    return {
        "total": len(its),
        "ok": len(ok),
        "failed": len(failed),
        "open": len(its) - len(ok) - len(failed),
        "failed_items": [f"{i.get('item') or '?'}:{(i.get('failed') or '').split(':')[0]}" for i in failed],
    }


def _sampler_loop():
    return (getattr(_LEVERS, "SG", {}).get("handles") or {}).get("sampler")


def _warn_of_lost_levers(res: M.Resolution) -> None:
    """Warn about failed optimizations without waiting for the end of the run."""
    if (loop := _sampler_loop()) and loop.stats["eager_steps"] > _RUNNERS.get("eager_steps", 0):
        _RUNNERS["eager_steps"] = loop.stats["eager_steps"]
        loop.release()
        if failed := [event for event in loop.stats["events"] if event["event"] == "sampler_capture_failed"]:
            LOST.go_on(PREFIX, res.mode, {"sg": failed[0]["error"]})
            loop.max_tokens = 1  # Later folds use the upstream sampler.
        elif _REPORT is not None:
            # Unlike upstream's, this denoiser drew random numbers, so the model may have been modified.
            _REPORT["may_be_changed"] = True
    if ROWPAIR.is_rank_process() and (cause := ROWPAIR.EV.schedule().get("triatt_core_tier_off")):
        LOST.go_on(PREFIX, res.mode, {"its fastest triangle attention kernel": cause})
        ROWPAIR.EV.record_schedule(triatt_core_tier_off="")  # The next input may use another kernel.
    if _LEVERS is not None:
        R.log_lost(res.mode, R.kit_evidence(kit_lever_summary(), res.trimul, res.levers, _ITEMS[-1:]))


def _may_lose_levers() -> bool:
    """Return whether the optimizations may be undone if they fail to start."""
    return (
        # watch.py must be there to notice any changes that user code makes to the model.
        not _RUNNERS.get("may_be_changed")
        # A fallback would lose the lazy-init recheck's result, which is part of the optimizations' report.
        and os.environ.get("PTX_LAZY_INIT") != "recheck"
    )


def _watched(fact: str) -> bool:
    """Return an entry of watch.CALLS, or True if the model is not watched."""
    return not _RUNNERS.get("guarded") or sys.modules[f"{__package__}.watch"].CALLS[fact]


def _free_levers_memory() -> None:
    getattr(_LEVERS, "TRIMUL_CACHE", {}).clear()
    if loop := _sampler_loop():
        loop.release()


def _go_on_without_levers(mode: str, cause: Exception) -> bool:
    global _LEVERS
    if switch := _RUNNERS.pop("switch", None):
        switch(False)
    if not FALLBACK.upstream_norm_works():
        return False
    LOST.go_on(PREFIX, mode, {f"{'all' if BIG.rowpair_world() == 1 else 'most'} of its GPU kernels": cause})
    _free_levers_memory()
    _LEVERS, _RUNNERS["without_levers"] = None, True
    return True


def _or_without_levers(run, mode: str, can_repeat=lambda: True, features=()):
    """Call `run`, and retry without the optimizations if one fails, or if they may have used up the memory."""
    if "switch" not in _RUNNERS:
        return run()
    rewind = FALLBACK.rewinder()
    try:
        return run()
    except Exception as error:
        if LOST.from_a_signal(error):  # Such as a program's time limit.
            raise
        unbuildable = FALLBACK.kernel_failed(error)
        # Never run a program's hooks or patches twice.
        repeatable = can_repeat() and _watched("plain")
        may_be_ours = mode != BIG.MODE if is_oom(error) else FALLBACK.raised_in(error, K.kit_home())
        worth_it = "switch" in _RUNNERS and (unbuildable or may_be_ours and repeatable)
        if worth_it:
            LOST.raise_if_from_a_signal(error)  # Triton's compiler wraps such an error in its own.
        # Check upstream's LayerNorm before undoing, since later inputs still run if this input fails.
        if not (worth_it and FALLBACK.upstream_norm_works()):
            raise
        if unbuildable and not (_go_on_without_levers(mode, error) and repeatable):
            raise
        lost = {f"its GPU kernels, in a step that raised {type(error).__name__}": str(error).partition("\n")[0]}
    rewind()
    if unbuildable:
        return run()
    (switch := _RUNNERS.pop("switch"))(False)
    try:
        _free_levers_memory()
        if "bond_mask" in features:  # Only training reads it, and its memory helps make up for our packed weights.
            features["bond_mask"] = features["bond_mask"].cpu()
        gc.collect(), sys.modules["torch"].cuda.empty_cache()
        made = run()
    finally:
        switch(True)
        _RUNNERS["switch"] = switch
    LOST.go_on(PREFIX, mode, lost)
    return made


def _apply_to_runner(runner, res: M.Resolution, custom: bool = False) -> Tuple[dict, List[str], Optional[str]]:
    """Apply the mode's optimizations to the runner's model and report any not applied."""
    global _LEVERS
    LV = _LEVERS
    model = runner.model
    model.eval()
    recorded = FALLBACK.recorder(model) if hasattr(model, "modules") and _may_lose_levers() else None

    def norm() -> dict:
        return getattr(LV, "SG", {}).get("fastln") or {}

    def patches() -> list:  # Don't undo the fused LayerNorm if it passed its checks.
        return [
            patch for patch in recorded() if not (norm().get("installed") and patch[1] == "fast_layer_norm_cuda_v2")
        ]

    try:
        if LV is None:
            raise _RUNNERS["import_error"]
        LV.bind_model(model)
        cfg, error = LV.apply(res.arm), None
    except Exception as failure:
        # Raise instead of falling back if the kit's and upstream's LayerNorm disagree, since upstream's may be wrong.
        disagree = not norm().get("installed") and any(
            words in str(norm()) for words in ("equality check failed", "not bitwise equal")
        )
        if disagree or not recorded or LOST.from_a_signal(failure):
            raise
        error = failure
    if recorded and ROWPAIR.on_any_rank(error is not None):  # Ranks must run identical code.
        error = error or RuntimeError("they failed to start on another GPU")
        _RUNNERS["switch"] = FALLBACK.switcher(patches())
        if not _go_on_without_levers(res.mode, error):
            raise error
        fused = getattr(sys.modules["protenix.model.triangular.layers"], "fastln_is_installed", False)
        _RUNNERS["default_stream_only"] = fused and "sg" in res.levers and not norm().get("installed")
        return {}, [], None
    if recorded and custom:  # Keep only the fused LayerNorm, which unlike upstream's works on any stream.
        FALLBACK.switcher(patches())(False)
        _LEVERS = None
        return {}, [], None

    def retrying(stage):
        @functools.wraps(stage)
        def call(*a, **kw):
            return _or_without_levers(lambda: stage(*a, **kw), res.mode, features=kw.get("input_feature_dict", ()))

        return call

    if recorded and BIG.rowpair_world() == 1:
        _RUNNERS["patches"] = patches()
        # Retry these stages alone, since upstream has removed some input features by then.
        for name in filter(functools.partial(hasattr, type(model)), ("sample_diffusion", "run_confidence_head")):
            setattr(type(model), name, retrying(getattr(type(model), name)))
    if (res.graph_cap or {}).get("source") == "environment" and (loop := _sampler_loop()):
        loop.max_tokens = res.graph_cap["cap"]  # Also apply the user's token cap to inputs not sized at start-up.
    _, all_levers = K.lever_grammar()
    extra = [lv for lv in all_levers if lv not in res.levers and bool(cfg.get(lv))]
    # Raise rather than run with optimizations that this mode excludes.
    if cfg.get("trimul") not in (res.trimul, "stock") or extra:
        raise ActivationError(
            f"the kit applied {cfg} for configuration {res.arm!r}: expected trimul={res.trimul!r}, got "
            f"{cfg.get('trimul')!r}. Optimizations enabled that the mode excludes: {extra}"
        )
    missing = ([res.trimul] if cfg.get("trimul") != res.trimul else []) + [
        lv for lv in res.levers if not bool(cfg.get(lv))
    ]
    reason = None if not missing else f"the kit applied {cfg} for configuration {res.arm!r}: " + ", ".join(f"expected {k}={res.trimul if k == res.trimul else True!r}, got {cfg.get('trimul' if k == res.trimul else k)!r}" for k in missing)
    return cfg, missing, reason


def kit_lever_summary() -> dict:
    """Return the kit's optimization config and counters as JSON-safe data."""
    if _LEVERS is None:
        return {}
    try:
        d = _LEVERS.describe()
        out = {
            "cfg": d.get("cfg"),
            "counts": d.get("counts"),
            "sampler": d.get("sampler"),
            "fpf_trimul_v4": d.get("fpf_trimul_v4"),
            "card_rows": d.get("card_rows") or {},
            "gates": d.get("gates") or {},
            "keep_pool": d.get("keep_pool"),
            "templ": d.get("templ"),
            "summary_hostidx": d.get("summary_hostidx"),
            "apb": d.get("apb"),
            "dit_attn_exact": d.get("dit_attn_exact"),
            "ditfast": d.get("ditfast"),
            "lazy_init": d.get("lazy_init"),
            "trunk2": d.get("trunk2"),
        }
        ft = sys.modules.get("flash_triattn")
        if ft is not None and hasattr(ft, "fast_launch_stats"):
            out["flash_triattn_launch"] = {
                k: v for k, v in ft.fast_launch_stats().items() if k not in ("kernel_info", "last_kernel_info")
            }
        return json.loads(json.dumps(out, default=str))
    except Exception as e:
        return {"error": repr(e)}


def gpu_peak() -> dict:
    """Return peak GPU 0 memory in MiB, or {} if not available."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available() or custom_allocator():
        return {}
    pk = PHASE.process_peak()
    alloc = max(int(pk.get("alloc") or 0), int(torch.cuda.max_memory_allocated(0)))
    res = max(int(pk.get("reserved") or 0), int(torch.cuda.max_memory_reserved(0)))
    return {"peak_allocated_mib": alloc // 2**20, "peak_reserved_mib": res // 2**20}


def refresh_levers() -> dict:
    """Update the report with counters and peak memory after the run."""
    global _REPORT
    if _REPORT is not None and _REPORT.get("active"):
        _REPORT = dict(
            _REPORT,
            levers=kit_lever_summary(),
            items=items(),
            items_census=items_census(),
            gpu=dict(_REPORT.get("gpu") or {}, **gpu_peak()),
            templates=TEMPLATES.tally(),
            rowpair=ROWPAIR.record(),
            big=BIG.fields(),
        )
    return status()


def _hook_exit_record() -> Optional[dict]:
    """Log the exit summary when activated by environment variable.

    Does not change upstream's exit code.
    """
    rep = refresh_levers()
    if not rep.get("active"):
        return None
    res = M.resolve(rep["mode"])
    v = R.verdict(rep, res.trimul, res.levers, bool(rep.get("allow_partial")), run_ok=False)
    # A program need not call `predict` at all.
    unjudged = not (rep.get("items") or REMOTE_MSA.server_gate._command)
    if unjudged and (_LEVERS is None or not R.in_doubt(v["evidence"])):
        return R.log_lost(rep["mode"], v["evidence"])
    R.log_exit_lines(v, rep)
    if v["partial"] and not (v["allow_partial"] or v.get("lost") or v.get("items_failed")):
        R.log(
            f"{PREFIX} EXIT when the kit is enabled through the environment variable, the exit code is that of the "
            "original Protenix command. Use `pred` for an exit code that also checks the optimizations."
        )
    R.log(R.exit_line(rep["mode"], "stock", rep.get("n_gpu", 1)))
    return v


# Attention packages that upstream imports lazily.
STOCK_ATTENTION_MODULES = ("cuequivariance_torch", "cuequivariance_ops_torch")


def _preload_stock_attention() -> dict:
    """Import upstream's attention packages at start-up rather than during the first item."""
    import time

    t0 = time.time()
    facts = dict(BIG.preload_stock_attention())
    extra = []
    if facts.get("preloaded"):
        for name in STOCK_ATTENTION_MODULES[1:]:
            try:
                importlib.import_module(name)
                extra.append(name)
            except Exception as e:  # noqa: BLE001
                facts[f"{name}"] = f"absent:{type(e).__name__}"
    t1 = time.time()
    facts.update(
        modules=",".join([facts.get("package") or STOCK_ATTENTION_MODULES[0]] + extra)
        if facts.get("preloaded")
        else "-",
        total_s=round(t1 - t0, 1),
        t0=f"{t0:.1f}",
        t1=f"{t1:.1f}",
    )
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        R.log(f"{PREFIX} NOTE stock_attention_preload " + " ".join(f"{k}={v}" for k, v in facts.items()))
    try:
        import opt_core

        words = opt_core.warm_imports(origin="protenix_v1")
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            R.log(
                f"{PREFIX} NOTE core_warm_imports "
                + (" ".join(f"{k}={v}" for k, v in words.items()) if isinstance(words, dict) else str(words))
            )
    except AttributeError:
        R.log(f"{PREFIX} NOTE core_warm_imports not available in this version of opt_core")
    except Exception as e:  # noqa: BLE001
        R.log(f"{PREFIX} NOTE core_warm_imports error={type(e).__name__}")
    return facts


def stock_knobs_of(configs) -> dict:
    """Return upstream's kernel and dtype settings as parsed into its configs."""

    def get(name):
        try:
            v = configs.get(name) if hasattr(configs, "get") else getattr(configs, name, None)
        except Exception:  # noqa: BLE001
            v = getattr(configs, name, None)
        return None if v is None else str(v)

    if configs is None:
        return {}
    return {
        "triatt_kernel": get("triangle_attention"),
        "trimul_kernel": get("triangle_multiplicative"),
        "dtype": get("dtype"),
    }


def _finite(prediction) -> bool:
    prediction = prediction if isinstance(prediction, dict) else {}
    numbers = [
        prediction.get("coordinate"),
        *(
            scores.get(name)
            for scores in prediction.get("summary_confidence") or ()
            for name in ("plddt", "gpde", "ranking_score")
        ),
    ]
    return all(x.isfinite().all() for x in numbers if hasattr(x, "isfinite"))


def _avoid_fused_norm() -> None:
    # Upstream's fused LayerNorm fails silently on these GPUs, so use torch's LayerNorm.
    if float((torch_gpu_info() or {}).get("sm") or 0) >= 11:
        os.environ["LAYERNORM_TYPE"] = "torch"
        # The layers module may have read LAYERNORM_TYPE already, so also turn off its fused LayerNorm flag.
        if layers := sys.modules.get("protenix.model.triangular.layers"):
            layers.fastln_is_installed = False


def _try_fused_norm() -> None:
    """Fall back to torch LayerNorm if upstream's fused LayerNorm fails its check.

    On compute capability 10.x, upstream's fused LayerNorm can fail silently and give wrong results.
    """
    layers, gpu = sys.modules.get("protenix.model.triangular.layers"), torch_gpu_info() or {}
    if gpu.get("sm", "").startswith("10.") and layers and layers.fastln_is_installed:
        if not FUSED_NORM.runs(int(os.environ.get("LOCAL_RANK", 0)) % gpu["count"]):
            os.environ["LAYERNORM_TYPE"], layers.fastln_is_installed = "torch", False


def _wrap_runner(res: M.Resolution) -> None:
    if _RUNNERS["wrapped"]:
        return
    mod = importlib.import_module(RUNNER_MODULE)
    cls = getattr(mod, RUNNER_CLASS)
    SAME_NAMES.install(mod)
    if not (waited := _gpu_must_wait()):
        _try_fused_norm()
    can_lose = BIG.rowpair_world() == 1 and _may_lose_levers()
    rewritten = can_lose and (BIG._STATE.get("edited") or K.replaced_code_edited(res.levers))
    if "lazy_init" in res.levers and not rewritten:
        try:  # If this fails, lazy_init is reported as not applied.
            _put_kit_on_path()
            import ptx1_lazy_init as LZ

            mode = "recheck" if os.environ.get("PTX_LAZY_INIT", "") == "recheck" else "1"
            LZ.install(cls, mode=mode, log=R.log, own_code=not REMOTE_MSA.server_gate._command or K.runner_edited())
        except Exception as e:  # noqa: BLE001
            R.log(f"{PREFIX} NOTE lazy_init not installed: {e!r}"[:300])
    if res.mode != "exact" and (infer_predict := getattr(mod, "infer_predict", None)):

        def one_file(runner, configs):
            # Recreate the error directory, since upstream deletes it when empty.
            os.makedirs(runner.error_dir, exist_ok=True)
            return infer_predict(runner, configs)

        for name in (RUNNER_MODULE, "runner.batch_inference"):
            if getattr(sys.modules.get(name), "infer_predict", None) is infer_predict:
                sys.modules[name].infer_predict = one_file
    if not waited:
        _preload_stock_attention()
    if res.mode != "exact":
        from opt_core import few_tokens, ion_entries

        ion_entries.install("protenix", R.TAG)
        few_tokens.install("protenix", R.TAG)
        if hasattr(dumper := sys.modules.get("runner.dumper"), "save_structure_cif"):
            from . import strays

            dumper.save_structure_cif = strays.mending(dumper.save_structure_cif)
    orig = cls.__init__

    def __init__(self, *a, _orig=orig, **kw):
        global _REPORT
        nonlocal rewritten
        # Reinstall the patches that block remote MSA searches, in case a user's import hook bypassed them.
        for refusal in REMOTE_MSA.AT_IMPORT:
            refusal.install()
        configs, lazy = a[0] if a else kw.get("configs"), sys.modules.get("ptx1_lazy_init")
        if not REMOTE_MSA.server_gate._command:
            # Recheck the weights in case the caller chose a different checkpoint.
            with contextlib.suppress(AttributeError, K.FrozenWeightsError):
                K.frozen_weights_check(
                    argv=["--model_name", configs.model_name, "--load_checkpoint_dir", str(configs.load_checkpoint_dir)]
                )
        # Allow a second, unoptimized runner only if watch.py restricts the optimizations to the first model.
        if _RUNNERS.get("guarded"):
            R.log(
                f"{PREFIX} NOTE only the first runner in a process is optimized, and it stays on the GPU. This runner "
                "is slower and may need more memory. Reuse the first runner if you can"
            )
            _orig(self, *a, **kw)
            if lazy:
                lazy.fill_unset(self)
            return
        if _RUNNERS["built"]:
            raise ActivationError(
                "cannot create a second InferenceRunner in one process. The kit supports one model per "
                "process. Start a new process."
            )
        _RUNNERS["building"] = True
        if waited:
            _avoid_fused_norm()
            _try_fused_norm()
            _preload_stock_attention()
        if res.memory_preset and BIG._rec() is None:  # Set up the allocator before the weights are loaded.
            import torch
            from protenix.utils.distributed import DIST_WRAPPER

            # Under torchrun, keep the other ranks off GPU 0. A card of -1 selects nothing.
            card = DIST_WRAPPER.local_rank if 0 < DIST_WRAPPER.local_rank < torch.cuda.device_count() else -1
            with torch.cuda.device(card), contextlib.suppress(BIG.BigError):  # BIG.apply reports this error.
                BIG.arm(res, allow_partial=bool(status().get("allow_partial")), opt_out=BIG.route_opt_out(status()))
            rewritten = rewritten or can_lose and BIG._STATE.get("edited")
        # With several GPUs, avoid fp16, since the multi-GPU code would use it even where upstream keeps fp32.
        if getattr(configs, "dtype", None) == "fp16" and BIG.rowpair_world() > 1:
            R.log(
                f"{PREFIX} NOTE with --n_gpu above 1, --dtype fp16 runs as fp32. The default, bf16, is much "
                "faster and needs less memory"
            )
            configs.dtype = "fp32"
        if getattr(configs, "dtype", None) == "fp32" and BIG.rowpair_world() > 1:
            from . import tp

            # Disable the fused triangle multiplication in fp32, since it rounds to bfloat16.
            tp.tp_kernels()["RF"] = None
            tp.C("EV").record_schedule(tp_trimul="rowpair_torch")
        _orig(self, *a, **kw)
        if lazy:
            lazy.fill_unset(self)
        _RUNNERS["built"] += 1
        rep = dict(_REPORT or {}, stock_knobs=stock_knobs_of(getattr(self, "configs", None)))
        with contextlib.suppress(AttributeError):
            rep["little_work"] = self.configs.model.N_cycle < 1 or self.configs.sample_diffusion.N_step < 2
        edited = K.model_edited() or K.runner_edited()
        cfg, partial, why = None, [], None
        watching = None
        program = not REMOTE_MSA.server_gate._command
        if program and hasattr(getattr(self, "model", None), "diffusion_module"):
            from . import watch

            watching = watch.begin(self.model)
        _RUNNERS["custom"] = custom = rewritten or bool(watching and watching.custom)
        if rewritten:
            LOST.go_on(PREFIX, res.mode, {"all of its GPU kernels": "they could ignore the edits to Protenix's files"})
        if edited and (res.memory_preset or not rewritten):
            R.log(
                f"{PREFIX} WARNING: Protenix's model or runner files were edited, and the optimizations may ignore "
                "those edits. Use mode off to be sure that they apply."
            )
        # Whether the optimizations could miss a change to the model.
        _RUNNERS["may_be_changed"] = rep["may_be_changed"] = not custom and (edited or program and not watching)
        try:
            cfg, partial, why = _apply_to_runner(self, res, custom)
            if partial and rep["may_be_changed"] and not rep.get("allow_partial"):
                raise ActivationError(R.partial_exit_reason(partial, why))
        except Exception as e:  # Do not run a model that may be partly patched.
            reason = (
                f"the kit failed to apply configuration {res.arm!r}: {e}"
                if not isinstance(e, ActivationError)
                else str(e)
            )
            fields = {"partial": partial, "partial_reason": why} if isinstance(e, ActivationError) and partial else {}
            try:
                _refuse(rep, reason, strict=True, **fields)
            except ActivationError:
                if rep.get("trigger"):  # When activated by environment variable, exit instead of raising.
                    sys.exit(R.EXIT_NOT_ACTIVE)
                raise
        try:
            memory = BIG.apply(self, res) if res.memory_preset else None
        except ActivationError as e:
            try:
                _refuse(rep, str(e), strict=True)
            except ActivationError:
                if rep.get("trigger"):
                    sys.exit(R.EXIT_NOT_ACTIVE)
                raise
        if watching:
            watching()
            _RUNNERS["guarded"] = True
            # In `big` mode, `predict` is tied to this runner, so a copy of the runner must not get it.
            ours, theirs = vars(self).pop("predict", None), type(self).predict
            type(self).predict = G.in_turn(
                lambda runner, *a, **kw: ours(*a, **kw) if ours and runner is self else theirs(runner, *a, **kw)
            )
        if res.mode != "exact":
            from opt_core import clashes

            clashes.install(R.TAG, "protenix.metrics.clash:Clash.get_chain_pair_violations", "ptx1_summary_host:_clash")
        if patches := _RUNNERS.pop("patches", None):
            _RUNNERS["switch"], _RUNNERS["model"] = FALLBACK.switcher(patches), self.model
        rep = dict(
            rep,
            active=True,
            armed=True,
            cfg=cfg,
            partial=partial,
            partial_reason=why,
            levers=kit_lever_summary(),
            gpu=torch_gpu_info(),
            memory=memory,
            big=BIG.fields(),
        )
        _REPORT = rep
        if (
            rep.get("partial")
            or rep.get("levers_ablated")
            or (rep.get("n_gpu") or 1) > 1
            or os.environ.get("MODEL_OPT_VERBOSE") == "1"
        ):
            R.log_activation(rep)
        else:
            R.log(f"{R.PREFIX} Running with --mode {rep.get('mode')}.")
        if (memory and "triangle_multiplicative" in memory["applied"]) or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            if memory:
                R.log_memory(rep)
        LOST.go_on(PREFIX, res.mode, dict.fromkeys(partial, "it was not in place when the model was built"))
        if partial and rep.get("allow_partial"):
            R.log(R.partial_allowed_line(partial, why))
        if rep.get("trigger") and not _RUNNERS["hook_registered"]:
            atexit.register(_hook_exit_record)
            _RUNNERS["hook_registered"] = True

    __init__.__wrapped__ = orig
    cls.__init__ = __init__
    if res.mode != "exact":
        from opt_core import like_ions

        like_ions.install("protenix", R.TAG)
    PHASE.install(PREFIX, log=R.log)
    orig_predict = cls.predict
    stock = not changes.foreign(orig_predict, "runner", __package__)

    def predict(self, data, *a, _orig=orig_predict, **kw):
        # Record each item's sizes and outcome around upstream's predict.
        _ITEMS.append(item_record(data))
        try:
            if _RUNNERS.get("default_stream_only") and not FALLBACK.on_default_stream():
                raise RuntimeError(
                    "the kit's LayerNorm could not start, and Protenix's is only correct on the default CUDA stream"
                )
            if loop := _sampler_loop():
                loop.release_for(_ITEMS[-1]["N_token"] or 0)
            TEMPLATES.check_item(getattr(self, "configs", None), data)
            data = ROWPAIR.host_side_inputs(data, getattr(self, "configs", None))
            features = set(data["input_feature_dict"]) if "switch" in _RUNNERS else None
            out = _or_without_levers(
                lambda: _orig(self, data, *a, **kw),
                res.mode,
                lambda: stock and self.model is _RUNNERS["model"] and features <= set(data["input_feature_dict"]),
            )
        except SystemExit:
            raise
        except BaseException as e:  # Upstream logs item errors and continues, so record the item as failed.
            _ITEMS[-1]["failed"] = f"{type(e).__name__}: {str(e)[:200]}"
            R.log(R.item_failed_line(_ITEMS[-1]))
            if ROWPAIR.is_rank_process() and isinstance(e, Exception):
                os.makedirs(self.error_dir, exist_ok=True)  # Upstream may delete the error directory.
                ROWPAIR.end_of_fold(failed=True)
            if (
                _RUNNERS.get("without_levers")
                and REMOTE_MSA.server_gate._command
                and status().get("trigger")
                and isinstance(e, Exception)
                and not any(item.get("ok") for item in _ITEMS)
            ):
                sys.exit(R.EXIT_FAIL)  # Upstream would exit with status 0 without any predictions.
            raise
        ROWPAIR.is_rank_process() and ROWPAIR.end_of_fold(failed=False)
        if _finite(out):
            _ITEMS[-1]["ok"] = True
        else:
            _ITEMS[-1]["failed"] = "NotFinite: predicted coordinates or scores are not finite"
            R.log(R.item_failed_line(_ITEMS[-1]))
        _warn_of_lost_levers(res)
        return out

    predict.__wrapped__ = orig_predict
    cls.predict = predict
    _RUNNERS["wrapped"] = True


def activate(
    mode: str,
    strict: bool = False,
    trigger: Optional[str] = None,
    det: bool = False,
    allow_partial: Optional[bool] = None,
    n_gpu=None,
) -> dict:
    global _REPORT
    if _REPORT is not None:
        return dict(_REPORT)
    FUSED_NORM.guard()  # Also runs in `off` mode and when activation fails.
    allow = bool(allow_partial)
    try:
        m = M.check_mode(mode)
    except ValueError as e:
        return _refuse(_base(str(mode), trigger, det, allow), str(e), strict)
    rep = _base(m, trigger, det, allow)
    try:
        p = NGPU.effective(n_gpu)
        rep.update(NGPU.record(p))
        NGPU.admit(p, m)
    except ValueError as e:
        return _refuse(rep, f"n_gpu: {e}", strict)
    except NGPU.NG.NGpuRefused as e:
        return _refuse(rep, str(e.reason), strict)
    if p > 1 and not ROWPAIR.is_rank_process():
        return _refuse(
            rep,
            f"n_gpu={p}: the mode can only be enabled inside the rank processes that `pred --n_gpu {p}` launches, not "
            "in the launching process",
            strict,
        )
    if m == "off":
        from . import ablation as A

        if A.requested():
            return _refuse(rep, A.off_refusal(A.requested()), strict)
        _REPORT = dict(
            rep,
            active=False,
            armed=False,
            reason=(
                "mode off applies no optimizations, only a check of the fused LayerNorm (to run the original "
                "Protenix, use `pred --mode off`)"
            ),
        )
        return dict(_REPORT)
    try:
        if p > 1 and m == BIG.MODE:
            rep["ngpu_regime"] = {
                k: {"value": v, "source": src} for k, (v, src) in NGPU.large_input_regime(os.environ).items()
            }
        res = M.resolve(m)
    except Exception as e:
        return _refuse(rep, f"mode {m}: {e}", strict)
    rep.update(
        arm=res.arm,
        line=res.line,
        tier=res.tier,
        levers_requested=list(res.levers),
        levers_ablated=list(res.ablated),
        mode_arm=res.mode_arm,
        levers_capped=list(res.capped),
        graph_cap=res.graph_cap,
    )
    reasons = gates(res, det)
    if reasons:
        return _refuse(rep, "; ".join(reasons), strict)
    _avoid_fused_norm()
    if det:
        from . import det as D

        try:
            rep["det_report"] = D.install()
        except Exception as e:
            return _refuse(rep, f"det: {e}", strict)
    # Set up the `big` memory settings, including the allocator, before upstream's runner is built.
    if res.mode == BIG.MODE and not _gpu_must_wait():  # Otherwise, building the runner does this.
        try:
            rep["big"] = BIG.arm(res, allow_partial=allow, opt_out=BIG.route_opt_out(rep))
        except BIG.BigError as e:
            return _refuse(rep, f"big: {e}", strict)
    try:
        rep["kernels"] = route_kernels()
    except ActivationError as e:
        return _refuse(rep, str(e), strict)
    except Exception as e:
        return _refuse(rep, f"failed to set up the kernels: {e!r}", strict)
    rep["triattn_floor"] = export_triattn_floor(res)
    rep["sys_path_added"] = _put_kit_on_path()
    try:
        _import_levers()
    except ActivationError as e:
        return _refuse(rep, str(e), strict)
    except Exception as e:
        if not _may_lose_levers() or LOST.from_a_signal(e):
            return _refuse(rep, f"failed to import {K.LEVERS_MODULE}: {e!r}", strict)
        _RUNNERS["import_error"] = e
    try:
        TEMPLATES.install()
        rep["template_guard"] = "installed"
    except Exception as e:
        return _refuse(rep, f"failed to install the template guard: {e!r}", strict)
    if p > 1 and float((torch_gpu_info() or {}).get("sm") or 8) < 8:
        LOST.go_on(PREFIX, m, {"its multi-GPU triangle kernels": "they need an A100 or a newer GPU"})
        for name in ("ROWPAIR_TRIATT_CORE", "ROWPAIR_TRIMUL_KERNELS"):
            os.environ.setdefault(name, "torch")
    if p > 1:  # Multi-GPU setup imports the model package, so it runs after the determinism setup.
        try:
            st = ROWPAIR.init_rank()
            if int(st.get("P") or 0) != p:
                return _refuse(rep, NGPU.mismatch_reason(p, st.get("P")), strict)
            ROWPAIR.install(det=bool(det), on_item_error=item_featurisation_failed)
            rep["rowpair"] = ROWPAIR.record()
            rep["gpu_rank"] = st.get("rank")
        except Exception as e:
            return _refuse(rep, f"rowpair: {e!r}", strict)
    _REPORT = dict(rep, armed=True, active=False)
    try:
        _wrap_runner(res)
    except Exception as e:
        return _refuse(rep, f"failed to wrap {RUNNER_MODULE}.{RUNNER_CLASS}: {e!r}", strict)
    why = REMOTE_MSA.install(os.environ, at_import=True)
    if why:
        # Always raise if remote MSA searches could not be blocked.
        return _refuse(rep, why, True)
    if REMOTE_MSA.search_asked(os.environ):
        # Defer the MSA step patch until import, since upstream reads its settings on import.
        from opt_core.autoload import patch_attr_at_import

        def failed(name, why):
            R.log(f"{PREFIX} ERROR: task {name!r}: {why}")
            item_featurisation_failed({"sample_name": name}, "MSA search failed")

        patch_attr_at_import(
            *REMOTE_MSA.MSA_STEP,
            lambda theirs: REMOTE_MSA.watched(theirs, res.mode != "exact", failed),
            tag=R.TAG,
            name="remote_msa",
        )
    rep = dict(_REPORT, gpu=torch_gpu_info())
    _REPORT = rep
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        R.log_armed(rep)
    elif not REMOTE_MSA.server_gate._command:
        R.log(R.note_line("only a model built by runner.inference.InferenceRunner is optimized"))
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        R.log_kernels(rep)
    return dict(rep)
