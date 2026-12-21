"""Activate a Protenix mode: check versions, export its environment and apply optimizations.

The environment is exported before this package initializes CUDA, so that the allocator settings can
take effect.
"""

import contextlib
import importlib
import importlib.metadata
import io
import json
import os
import runpy
import sys
from typing import Dict, List, Optional, Tuple

from . import ActivationError, __version__
from . import _core  # noqa: F401  # Makes opt_core importable.
from . import runner_hooks as _runner_hooks
from . import templates as _templates
from . import sampler_fuse as _sampler_fuse
from . import tp
from .modes import ARM, MODES, BIG_BASE, big_levers, readme_row, resolve, nvidia_smi_compute_cap
from .registry import LEVERS, BLK2_LEVERS, NO_BLK2_CELLS, NOT_IN_ROW, STOCK_TRIATT, TRIATT_STATEMENT_LEVERS, in_row
from .kits import CORE_SERVED_KERNELS, CORE_RELEASED_KERNELS, CORE_KERNELS_DIR
from . import report as _report
from . import ablation as _ablation
from . import apb_levers as _apb
from . import sampler_levers as _sl
from . import sampler_poison_aside as _poison_aside
from . import route_preload as _route_preload
from opt_core import gates as _core_gates, home as _home, instances as _instances, kernels as _kernels

ENV_MODE, ENV_FORCE = "PROTENIX_OPT", "PROTENIX_OPT_FORCE"
ENV_HOME = "PROTENIX_OPT_HOME"
ALLOC_CONF = "PYTORCH_CUDA_ALLOC_CONF"  # Read by torch when CUDA is initialized.
SUPPORTED_CC = {"9.0", "10.0", "8.0", "10.3"}  # Compute capabilities of supported GPUs. Not enforced.
LOG = _report.PREFIX
DIRECT_APPLY_SIGNATURE = "trunk-II levers applied (direct)"
HOOK_APPLY_SIGNATURE = "trunk-II levers applied:"
SITECUSTOMIZE_RELPATH = os.path.join("src", "sitecustomize.py")
GRAPHED_PY = os.path.join("infopt_graphs", "protenix", "graphed.py")
MODEL_MODULE = "protenix.model.protenix"
MODEL_CLASS = "Protenix"
PAIRFORMER_MODULE = "protenix.model.modules.pairformer"
KIT_CLASS_DIRNAMES = ("forward",)
# Same list as stock/PINS.json.
DEFAULT_STOCK_ENV_ABSENT = ("PTX_", "FPF_", "INFOPT_", "PF_", "PROTENIX_OPT", "CUEQ_TRITON_CACHE_DIR")

_REPORT: Optional[dict] = None
_ACTIVATING = False
KERNEL_ROUTES = tuple(CORE_RELEASED_KERNELS) + CORE_SERVED_KERNELS
KERNEL_EXPORTS = {
    "fpf_triatt_k2b": lambda fpf_home: {"cells": os.path.join(CORE_KERNELS_DIR, "fpf_triatt_k2b", "K2B_CELLS.json")}
}
CALLER_EXPORTS = ("PF_TRIATTN_TABLE",)  # The caller's value, if set, takes precedence.
GPU_KEYS = ("name", "sm", "cc", "probe")


def opt_home() -> str:
    """Return the opt directory from PROTENIX_OPT_HOME or MODEL_OPT, else the directory containing this package."""
    for var, cand in (
        (ENV_HOME, os.environ.get(ENV_HOME)),
        # MODEL_OPT is ignored if it points to another kit.
        ("MODEL_OPT", _home.opt_home(__file__) if os.environ.get("MODEL_OPT") else None),
    ):
        if not cand:
            continue
        if os.path.isfile(os.path.join(cand, "forward", "flashpairformer", "env.sh")):
            return os.path.abspath(cand)
        raise FileNotFoundError(
            f"{var}={os.environ[var]} does not contain the kit (expected "
            f"{os.path.join(cand, 'forward', 'flashpairformer', 'env.sh')})"
        )
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tree_home() -> str:
    """Return the kit's root directory, protenix_v2/."""
    return os.path.dirname(opt_home())


def kit_home() -> str:
    return os.path.join(opt_home(), "forward", "flashpairformer")


def pins_path() -> str:
    return os.path.join(tree_home(), "stock", "PINS.json")


def pins() -> dict:
    """Load stock/PINS.json, the pinned upstream versions and checksums."""
    with open(pins_path()) as fh:
        return json.load(fh)


def protenix_pin() -> str:
    return pins()["protenix_version"]


def stock_env_absent(p: Optional[dict] = None) -> Tuple[str, ...]:
    """Return environment variable prefixes that must be unset when running upstream."""
    p = p if p is not None else pins()
    spec = list((p.get("stock_environment") or {}).get("must_be_absent_prefixes") or DEFAULT_STOCK_ENV_ABSENT)
    for own in (ENV_MODE, "PTX_"):
        if not any(own.startswith(s) for s in spec):
            spec.append(own)
    return tuple(spec)


def kit_class_dirs() -> List[str]:
    return [os.path.join(opt_home(), d) for d in KIT_CLASS_DIRNAMES]


def kit_sys_path(
    pythonpath: Optional[List[str]] = None, fpf_home: Optional[str] = None, mode: str = "exact"
) -> List[str]:
    """Return the sys.path entries for a mode, in env.sh's PYTHONPATH order."""
    if mode == "off":
        return []
    h = fpf_home or kit_home()
    if pythonpath is None:
        pythonpath = env_sh_pythonpath(h)
    out = []
    for p in list(pythonpath):
        if p not in out:
            out.append(p)
    return out


def graphed_py(entries: List[str]) -> Optional[str]:
    """Return the graphed.py that `import infopt_graphs.protenix.graphed` would load."""
    for e in entries:
        if os.path.isfile(os.path.join(e, "infopt_graphs", "__init__.py")):
            p = os.path.join(e, GRAPHED_PY)
            return p if os.path.isfile(p) else None
    return None


def env_sh_pythonpath(fpf_home: Optional[str] = None) -> List[str]:
    """Return the PYTHONPATH entries that env.sh exports, in order."""
    h = fpf_home or kit_home()
    return resolve(
        "exact", {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "")}, h, probe_gpu=False
    ).pythonpath


def _install_sys_path(entries: List[str]) -> None:
    """Put entries at the front of sys.path, after the script directory."""
    script_dir = (
        sys.path[0]
        if sys.path and sys.path[0] in ("", os.getcwd(), os.path.dirname(os.path.abspath(sys.argv[0] or "")))
        else None
    )
    _home.place_on_sys_path(entries, after=script_dir)


def protenix_version() -> Optional[str]:
    return _core_gates.dist_version("protenix")


def version_gate(force: bool = False) -> Tuple[bool, Optional[str], Optional[str]]:
    """Check that the installed protenix matches the pinned version.

    Returns (ok, version, reason). With `force`, a mismatch only prints a warning.
    """
    pin = protenix_pin()
    v = protenix_version()
    if v == pin:
        return True, v, None
    reason = (
        f"protenix is not installed (this kit requires version {pin})"
        if v is None
        else f"protenix=={v} is installed, but this kit requires version {pin}"
    )
    if force:
        sys.stderr.write(
            f"{LOG} WARNING: {reason}. Continuing because {ENV_FORCE}=1 overrides the version check. The "
            "optimizations are untested on this installation.\n"
        )
        return True, v, reason
    return False, v, reason


def gpu_probe_smi() -> dict:
    """Probe the GPU with nvidia-smi, without initializing CUDA."""
    return _core_gates.nvidia_smi_probe(keys=GPU_KEYS)


def _choose_layer_norm(mode: str) -> None:
    """Use PyTorch LayerNorm below compute capability 8, and on 11 or newer.

    Upstream's fused LayerNorm may fail silently on these GPUs.
    """
    if (major := str(gpu_probe_smi()["cc"]).partition(".")[0]).isdigit() and not 8 <= int(major) < 11:
        if os.environ.get("LAYERNORM_TYPE") != "torch":
            os.environ["LAYERNORM_TYPE"] = "torch"
            sys.stderr.write(
                f"{LOG} NOTE the fused LayerNorm may not run on this GPU, so LAYERNORM_TYPE=torch is set\n"
            )
        # Disable ln_core too, because it relies on the fused LayerNorm.
        if mode in ("fast", "big") and "ln_core" not in (off := _ablation.requested(os.environ)):
            os.environ[_ablation.ENV] = ",".join([*off, "ln_core"])


def gpu_info() -> dict:
    """Probe the GPU with torch. This initializes CUDA, so export the environment first."""
    return _core_gates.torch_gpu_probe(keys=GPU_KEYS)


def kit_version() -> Optional[str]:
    from . import kits

    return kits.labels()["flashpairformer"]


def cells(sm: Optional[str], fpf_home: Optional[str] = None) -> dict:
    """Summarize CELLS.json and K2B_CELLS.json entries for one GPU architecture."""
    h = fpf_home or kit_home()
    out: dict = {"sm": sm, "cells_json": os.path.join(h, "CELLS.json")}
    try:
        with open(out["cells_json"]) as _fh:
            c = json.load(_fh)
    except Exception as e:
        out["error"] = repr(e)
        return out
    tag = f"'{sm}'"
    out["blk2_arch"] = list(c.get("blk2_arch", []))
    out["blk2"] = sm in out["blk2_arch"]
    out["triatt_stock"] = sm in c.get("blk2_triatt_stock_arch", [])
    out["small_m_stock_rows"] = int((c.get("small_m_stock_rows") or {}).get(sm, 0) or 0) if sm else 0
    for sec in ("prologue", "epilogue", "t1_fused"):
        out[sec] = sorted(k for k in c.get(sec, {}) if sm and tag in k)
    out["smalln_trimul_exact_below"] = c.get("smalln_trimul_exact_below", {})
    out["by_triton"] = sorted(c.get("by_triton", {}))
    k2b = os.path.join(CORE_KERNELS_DIR, "fpf_triatt_k2b", "K2B_CELLS.json")
    try:
        with open(k2b) as _fh:
            k = json.load(_fh)
        cc = f"{sm[2:-1]}.{sm[-1]}" if sm and sm.startswith("sm") and len(sm) >= 4 else None
        out["k2b"] = {"by_cc": sorted(k.get("by_cc", {})), "this_cc": (k.get("by_cc", {}) or {}).get(cc)}
    except Exception as e:
        out["k2b"] = {"error": repr(e)}
    return out


# Optimization -> (prefix of its status string, substrings that show it is enabled).
MARKERS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "t1_fused_transition": ("T1:", ("T1:",)),
    "nomask": ("NM:", ("NM:1",)),
    "blk2_block_path": ("BLK", ("BLK:2(",)),
    "pwa_zcache": ("PWAZ:", ("PWAZ:",)),
    "ln_core": ("LNCORE:", ("LNCORE:on(",)),
    "blk2_chunked_exact": ("BLK", ("chunked=1)",)),
    "blk2_chunked_k2b": ("BLK", ("chunked=k2b)",)),
    "k2b_flash_triattention": ("BLK", ("BLK:2(pro+K2B", "BLK:2(pro+PROVIDER(k2b")),
    "triattn_native": ("BLK", ("BLK:2(pro+PROVIDER(ptx_native_core:attn",)),
    "deadskip": ("DEADSKIP:", ("DEADSKIP:hooked",)),
    "stackgraph": ("v02:GRAPH:", ("v02:GRAPH:",)),
    "trimul_core_exact": ("FPF:", ("FPF:enabled(",)),
    "trimul_core": ("FPF:", ("FPF:enabled(",)),
    "smalln_size_gate": ("FPF:", ("FPF:enabled(",)),
    "template_dedupe": ("TEMPL_DEDUPE:", ("TEMPL_DEDUPE:",)),
    "sampler_graph": ("SAMPLER:", ("SAMPLER:hook",)),
    "lazy_init": ("LAZY_INIT:", ("LAZY_INIT:1",)),
    "guard_lift": ("GUARD_LIFT:", ("GUARD_LIFT:1",)),
    "sampler_admit": ("SAMPLER:", ("SAMPLER:hook",)),
    "pred_release": ("PRED_RELEASE:", ("PRED_RELEASE:armed", "PRED_RELEASE:patched")),
    "sampler_fuse": (_sampler_fuse.MARK, (_sampler_fuse.MARK,)),
    "keep_pool": ("KEEP_POOL:", ("KEEP_POOL:on(",)),
    "summary_hostidx": ("SUMHOST:", ("SUMHOST:on(",)),
    "pf_attn": ("PF_ATTN:", ("PF_ATTN:",)),
    "opm_fused": ("OPM_FUSED:", ("OPM_FUSED:",)),
    "pwa_fused": ("PWA_FUSED:", ("PWA_FUSED:",)),
    "cond_dedupe": ("CONDDEDUPE:", ("CONDDEDUPE:",)),
    "dit_fused": ("DITFAST:", ("DITFAST:",)),
    "dit_lowp": ("DITLOWP:", ("DITLOWP:",)),
    "atom_fused": ("ATOMFAST:", ("ATOMFAST:",)),
    "atom_attn_exact": ("ATOMATTNEXACT:", ("ATOMATTNEXACT:",)),
    "triatt_prologue_cuda": ("PROCUDA:", ("PROCUDA:on(",)),
    "transition_core_exact": ("TRCORE:", ("TRCORE:on(word=exact",)),
    "triatt_exact": ("TRIATT_EXACT:", ("TRIATT_EXACT:on(",)),
    "transition_core": ("TRCORE:", ("TRCORE:on(word=fast", "TRCORE:on(word=big")),
    "dit_attn_exact": ("DITATTN:", ("DITATTN:on(",)),
    "dit_attn": (_apb.MARKS["dit_attn"], (_apb.MARKS["dit_attn"],)),
    "dit_attn_fp16": (_apb.MARKS["dit_attn_fp16"], (_apb.MARKS["dit_attn_fp16"],)),
    "atom_attn": (_apb.MARKS["atom_attn"], (_apb.MARKS["atom_attn"],)),
    "drop_bond_mask": ("MEM:drop_bond_mask", ("MEM:drop_bond_mask(",)),
    "cond_chunk": ("MEM:cond_chunk", ("MEM:cond_chunk(",)),
    "apb_bias_chunk": ("MEM:apb_bias_chunk", ("MEM:apb_bias_chunk(",)),
    "cache_release": ("MEM:cache_release", ("MEM:cache_release(",)),
    "relp_lazy": ("MEM:relp_lazy", ("MEM:relp_lazy(",)),
    "msa_zfree": ("MEM:msa_zfree", ("MEM:msa_zfree(",)),
    "diffcache_free": ("MEM:diffcache_free", ("MEM:diffcache_free(",)),
}
# Module that must be imported for the optimization to count as applied.
MODULE_PROOF = {
    "trimul_core_exact": "ptx_trimul_routes",
    "trimul_core": "ptx_trimul_routes",
    "smalln_size_gate": "fpf_smalln",
}
BAD = ("unavailable(", "refused(", "inactive", "FAILED", "skipped(")


NOT_APPLIED = "not in the kit's list of applied optimizations"


def why_not_applied(name: str, environ) -> str:
    return next(
        (f"turned off by {switch}=0" for switch in LEVERS[name].env_keys if environ.get(switch) == "0"), NOT_APPLIED
    )


def _classify(
    mode: str,
    applied: List[str],
    environ,
    notes: Optional[List[str]] = None,
    row=None,
    row_key: str = "other",
    sm: Optional[str] = None,
) -> Tuple[List[str], List[str], List[str], dict]:
    """Split the mode's optimizations into applied, fallback and skipped on this GPU."""
    on, fb, skipped, why = [], [], [], {}
    cuda_early = any("CUDA was initialised before" in n for n in (notes or []))
    row_levers = _row_levers(mode, environ)
    blk2_here = cells(sm).get("blk2") if sm else None
    triatt_stock = bool(sm) and bool(cells(sm).get("triatt_stock"))
    for name in row_levers:
        lv = LEVERS[name]
        if name in BLK2_LEVERS and blk2_here is False:
            fb.append(name)
            why[name] = (
                f"{NO_BLK2_CELLS} for gpu_arch={sm} (CELLS.json blk2_arch): the block optimization is "
                "not supported on this GPU"
            )
            continue
        repl = [
            r for r in lv.replaced_by if r in row_levers and (not LEVERS[r].row_dependent or in_row(LEVERS[r], row))
        ]
        if repl:
            skipped.append(name)
            why[name] = f"{NOT_IN_ROW}{row_key} (replaced by {','.join(repl)} in this configuration)"
            continue
        other_norm = (environ.get("LAYERNORM_TYPE") or "fast_layernorm") != "fast_layernorm"
        if (
            name in ("mk_pf", "triatt_prologue_cuda")
            and (mode, sm) == ("exact", "sm90")
            and not in_row(lv, row)
            and (other_norm or row_key == "9.0|*")
        ):
            skipped.append(name)
            why[name] = _report.NEEDS_FUSED_NORM if other_norm else _report.NEEDS_TESTED_TRITON
            continue
        if lv.row_dependent and not in_row(lv, row):
            skipped.append(name)
            why[name] = f"{NOT_IN_ROW}{row_key} (its kernels have no tuned configuration for this environment)"
            continue
        if triatt_stock and name in TRIATT_STATEMENT_LEVERS:
            skipped.append(name)
            why[name] = (
                f"{STOCK_TRIATT}{sm} (CELLS.json has no triangle attention prologue or epilogue configuration for "
                "this GPU architecture, but the in-block transition is still used)"
            )
            continue
        if name == "sampler_fuse" and environ.get(lv.env_keys[0]) == "0":
            skipped.append(name)
            why[name] = f"off by flag {lv.env_keys[0]}=0"
            continue
        if lv.probe == "env":
            if name == "fastln_prebuilt":
                if environ.get("INFOPT_FASTLN_PREBUILT"):
                    on.append(name)
                else:
                    fb.append(name)
                    why[name] = (
                        "no $FPF_HOME/third_party/fastln_prebuilt*/manifest.json matches torch "
                        f"{_core_gates.dist_version('torch')}"
                    )
            elif name == "xl_policy" and cuda_early:
                fb.append(name)
                why[name] = "PYTORCH_CUDA_ALLOC_CONF has no effect because it was set after CUDA was initialized"
            elif all(environ.get(k) for k in lv.env_keys):
                on.append(name)
            else:
                fb.append(name)
                why[name] = "environment variable not set: " + ",".join(k for k in lv.env_keys if not environ.get(k))
            continue
        family, good_marks = MARKERS[name]
        family_hits = [a for a in applied if a.startswith(family)]
        good = [
            a
            for a in family_hits
            if any(m.casefold() in a.casefold() for m in good_marks) and not any(b in a for b in BAD)
        ]
        proof = MODULE_PROOF.get(name)
        if good and proof and proof not in sys.modules:
            fb.append(name)
            why[name] = f"{proof} not loaded ({good[0]})"
        elif good:
            on.append(name)
        else:
            fb.append(name)
            why[name] = family_hits[0] if family_hits else why_not_applied(name, environ)
    return on, fb, skipped, why


def _row_levers_full(mode: str, environ=None) -> List[str]:
    """Return all optimizations in `mode`."""
    return big_levers() if mode == "big" else MODES[mode]


def _row_levers(mode: str, environ=None) -> List[str]:
    """Return the optimizations of `mode`, minus any disabled by MODEL_OPT_LEVERS_OFF."""
    environ = os.environ if environ is None else environ
    off = _ablation.requested(environ)
    return [n for n in _row_levers_full(mode, environ) if n not in off]


# Optimization -> (key of its end-of-run record, module whose report() returns it).
LATE_RECORDS: Dict[str, Tuple[str, str]] = {
    "sampler_graph": ("clisampler", "fpf_clisampler.clisampler"),
    "sampler_graph_cache_policy": ("clisampler", "fpf_clisampler.clisampler"),
    "sampler_admit": ("clisampler", "fpf_clisampler.clisampler"),
    "sampler_reach": ("clisampler", "fpf_clisampler.clisampler"),
    "sampler_prep": ("clisampler", "fpf_clisampler.clisampler"),
    "stackgraph": ("stackgraph", "fpf_stackgraph.stackgraph"),
}


def private_report_dir(environ=None) -> Optional[str]:
    """Return the directory of PTX_LEVER_REPORT, creating it with mode 0700 if absent.

    If the directory is unusable, owned by another user, or writable by others, unset
    PTX_LEVER_REPORT and return None.
    """
    import stat

    env = os.environ if environ is None else environ
    path = env.get("PTX_LEVER_REPORT")
    if not path:
        return None
    d = os.path.dirname(os.path.abspath(path))
    try:
        if not os.path.lexists(d):
            os.makedirs(os.path.dirname(d), exist_ok=True)
            with contextlib.suppress(FileExistsError):  # Another process may create it concurrently.
                os.mkdir(d, 0o700)
        st = os.lstat(d)
        why = None
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            why = "is a symbolic link or not a directory"
        elif st.st_uid != os.geteuid():
            why = f"belongs to uid {st.st_uid}, not to this process (uid {os.geteuid()})"
        elif st.st_mode & 0o022:
            why = f"is writable by group or other (mode {stat.S_IMODE(st.st_mode):04o})"
    except OSError as e:
        why = f"cannot be created ({e.strerror})"
    if why is None:
        return d
    print(
        f"[protenix-opt] Cannot use {d} as the optimization report directory: it {why}. "
        "Set PTX_LEVER_REPORT to a file in a directory that only you can write to.",
        file=sys.stderr,
        flush=True,
    )
    env.pop("PTX_LEVER_REPORT", None)
    return None


def late_records(lever_report: Optional[str] = None, pid: Optional[int] = None) -> Dict[str, dict]:
    """Return the kit's end-of-run records for the optimizations in LATE_RECORDS."""
    out: Dict[str, dict] = {}
    merged = _report.read_lever_report(lever_report, pid) if lever_report else None
    for key, modname in sorted(set(LATE_RECORDS.values())):
        if merged and isinstance(merged.get(key), dict):
            out[key] = dict(merged[key])
        m = sys.modules.get(modname)
        if m is not None and callable(getattr(m, "report", None)):
            try:
                out[key] = dict(m.report())
            except Exception as e:  # noqa: BLE001
                out[key] = {"report_error": repr(e)}
    return out


SERVED: Dict[str, str] = {
    "k2b_flash_triattention": (
        "Compares the number of K2B and cuEquivariance triangle attention calls at or above the K2B size threshold."
    ),
    "pf_attn": "Checks that every call was either handled or skipped because of its dtype (dtype_fp32 or dtype_fp16).",
    "opm_fused": (
        "Checks that every call was either handled or skipped because of its dtype (dtype_fp32 or dtype_fp16)."
    ),
    "pwa_fused": (
        "Checks that every call was either handled or skipped because of its dtype (dtype_fp32 or dtype_fp16)."
    ),
    "atom_attn_exact": "Checks that every call was either handled or skipped for a known reason (cublas_route_*).",
}
GATED_SERVED: Tuple[str, ...] = ("pf_attn", "opm_fused", "pwa_fused", "atom_attn_exact")


def served_census() -> Dict[str, Tuple[Optional[bool], str]]:
    """Return {name: (ok, detail)} from the kit's call counters without raising.

    `ok` is False if a kernel handled none of its eligible calls, and None if nothing ran or
    counters are unreadable.
    """
    out: Dict[str, Tuple[Optional[bool], str]] = {}
    try:
        L = sys.modules.get("ptx_trunk2_levers")
        S = sys.modules.get("fpf_smalln")
        if L is not None:
            st = getattr(L, "_STATS", {}) or {}
            xl = getattr(L, "_XL_MEM", {}) or {}
            cnt = (getattr(S, "COUNTS", None) or {}) if S is not None else {}
            k2b = int(cnt.get("att_k2b_calls", 0) or 0) + int(st.get("blk_att_k2b_routed", 0) or 0)
            cueq = (
                int(cnt.get("att_cueq_calls", 0) or 0)
                + int(xl.get("lean_cueq_chunks", 0) or 0)
                + int(st.get("blk_att_chunked_cueq_instead_of_k2b", 0) or 0)
            )
            stmts = int(st.get("blk2_tri_calls", 0) or 0) + int(st.get("blk2_tri_chunked_calls", 0) or 0)
            gate = int(getattr(S, "K2B_MIN_TOKENS", 0) or 0) if S is not None else 0
            nmax = int(xl.get("max_ntok", 0) or 0)
            detail = (
                f"att_k2b={k2b} att_cueq={cueq} tri_stmts={stmts} max_ntok={nmax} gate={gate} "
                f"lean_k2b_chunks={xl.get('lean_k2b_chunks', '-')} lean_cueq_chunks={xl.get('lean_cueq_chunks', '-')}"
            )
            if stmts == 0 or (nmax and nmax < gate):
                out["k2b_flash_triattention"] = (
                    None,
                    "no triangle attention call ran within the K2B size range: " + detail,
                )
            else:
                out["k2b_flash_triattention"] = (k2b > 0, detail)
    except Exception as e:  # noqa: BLE001
        out["k2b_flash_triattention"] = (None, f"could not read call counts: {e!r}"[:160])
    for unit in (_apb, _sl):
        try:
            out.update(unit.gate_census())
        except Exception as e:  # noqa: BLE001
            for name in GATED_SERVED:
                out.setdefault(name, (None, f"could not read call counts: {e!r}"[:160]))
    return out


def kernel_census(rep: dict) -> dict:
    for name, k in (rep.get("kernels") or {}).items():
        k["imported_from"] = getattr(sys.modules.get(name), "__file__", None)
    return rep


def reconcile(rep: dict, records: Dict[str, dict]) -> dict:
    """Update the activation report from the kit's end-of-run records and counters."""
    r = dict(rep)
    kernel_census(r)  # Refresh kernel import paths, since some kernels are first imported lazily after activation.
    if "guard_lift" in (r.get("levers_applied") or []):
        r["runner_hooks"] = _runner_hooks.state()
        if not r["runner_hooks"]["patched"]:
            r.setdefault("levers_fallback", []).append("guard_lift")
            r["levers_applied"] = [x for x in r["levers_applied"] if x != "guard_lift"]
            r.setdefault("fallback_reasons", {})["guard_lift"] = (
                "runner.inference was never imported in this process: the hook was not applied"
            )
    r["templates"] = _templates.state()
    if "sampler_fuse" in (r.get("levers_applied") or []):
        r["sampler_fuse"] = _sampler_fuse.state()
        if not r["sampler_fuse"]["patched"]:
            r.setdefault("levers_fallback", []).append("sampler_fuse")
            r["levers_applied"] = [x for x in r["levers_applied"] if x != "sampler_fuse"]
            r.setdefault("fallback_reasons", {})["sampler_fuse"] = (
                f"{_sampler_fuse.TARGET} was never imported in this process: the kernels were not installed"
            )
    if any(l in (r.get("levers_applied") or []) for l in _apb.LEVERS):
        r["apb_levers"] = _apb.state()
        for lever in _apb.KERNEL_LEVERS:
            if lever in r["levers_applied"] and not r["apb_levers"]["patched"]:
                r.setdefault("levers_fallback", []).append(lever)
                r["levers_applied"] = [x for x in r["levers_applied"] if x != lever]
                r.setdefault("fallback_reasons", {})[lever] = (
                    "runner.inference was never imported in this process: the kernels were not installed"
                )
            elif (
                lever in r["levers_applied"]
                and lever in _apb.KERNEL_LEVERS
                and r["apb_levers"]["models"]
                and not r["apb_levers"][lever]["installed_on"]
            ):
                r.setdefault("levers_fallback", []).append(lever)
                r["levers_applied"] = [x for x in r["levers_applied"] if x != lever]
                r.setdefault("fallback_reasons", {})[lever] = (
                    f"a runner was created, but {lever} was not installed on any module"
                    + (f": {r['apb_levers'][lever]['error']}" if r["apb_levers"][lever].get("error") else "")
                )
        for prec, kernel in _apb.PRECISION.items():
            if prec in r["levers_applied"] and kernel in (r.get("levers_fallback") or []):
                r["levers_fallback"].append(prec)
                r["levers_applied"] = [x for x in r["levers_applied"] if x != prec]
                r.setdefault("fallback_reasons", {})[prec] = (
                    f"depends on {kernel}: {r['fallback_reasons'].get(kernel, kernel + ' fell back')}"
                )
            elif prec in r["levers_applied"] and r["apb_levers"]["models"] and not r["apb_levers"][prec]["engaged"]:
                r.setdefault("levers_fallback", []).append(prec)
                r["levers_applied"] = [x for x in r["levers_applied"] if x != prec]
                r.setdefault("fallback_reasons", {})[prec] = (
                    f"a runner was created, but {kernel} did not enable fp16 operands"
                )
    if any(l in (r.get("levers_applied") or []) for l in _sl.LEVERS):
        r["sampler_levers"] = _sl.state()
        for lever in _sl.KERNEL_LEVERS:
            if lever in r["levers_applied"] and not r["sampler_levers"]["patched"]:
                r.setdefault("levers_fallback", []).append(lever)
                r["levers_applied"] = [x for x in r["levers_applied"] if x != lever]
                r.setdefault("fallback_reasons", {})[lever] = (
                    "runner.inference was never imported in this process: the optimization was not installed"
                )
            elif (
                lever in r["levers_applied"]
                and r["sampler_levers"]["models"]
                and not r["sampler_levers"][lever]["installed_on"]
            ):
                r.setdefault("levers_fallback", []).append(lever)
                r["levers_applied"] = [x for x in r["levers_applied"] if x != lever]
                r.setdefault("fallback_reasons", {})[lever] = (
                    f"a runner was created, but {lever} was not installed at any call site"
                    + (f": {r['sampler_levers'][lever]['error']}" if r["sampler_levers"][lever].get("error") else "")
                )
        for prec, kernel in _sl.PRECISION.items():
            if prec in r["levers_applied"] and kernel in (r.get("levers_fallback") or []):
                r["levers_fallback"].append(prec)
                r["levers_applied"] = [x for x in r["levers_applied"] if x != prec]
                r.setdefault("fallback_reasons", {})[prec] = (
                    f"depends on {kernel}: {r['fallback_reasons'].get(kernel, kernel + ' fell back')}"
                )
            elif (
                prec in r["levers_applied"]
                and r["sampler_levers"]["models"]
                and not r["sampler_levers"][prec]["engaged"]
            ):
                r.setdefault("levers_fallback", []).append(prec)
                r["levers_applied"] = [x for x in r["levers_applied"] if x != prec]
                r.setdefault("fallback_reasons", {})[prec] = (
                    f"a runner was created, but {kernel} did not enable the {r['sampler_levers'][prec]['word']} option"
                )
    if "pred_release" in (r.get("levers_applied") or []):
        from . import pred_release as _pred_release

        r["pred_release"] = _pred_release.state()
    on, fb = list(r.get("levers_applied") or []), list(r.get("levers_fallback") or [])
    why = dict(r.get("fallback_reasons") or {})
    moves: Dict[str, str] = {}
    served = served_census()
    for name, (ok, detail) in served.items():
        if name in on and ok is False:
            on.remove(name)
            fb.append(name)
            why[name] = f"enabled but handled 0 calls: {detail}"
            moves[name] = "applied -> fallback (census)"
    asides = {
        name: dict(t["aside"])
        for unit_state in (r.get("apb_levers") or {}, r.get("sampler_levers") or {})
        for name, t in ((n, (v or {}).get("gate")) for n, v in unit_state.items() if isinstance(v, dict))
        if isinstance(t, dict) and t.get("aside")
    }
    sg = (records.get("clisampler") or {}).get("sampler")
    sg = sg.get("aside") if isinstance(sg, dict) else None
    if isinstance(sg, dict) and any(sg.values()):
        asides["sampler_graph"] = {str(k): int(v) for k, v in sg.items() if v}
    if asides:
        r["asides"] = asides
    for name, (key, _) in LATE_RECORDS.items():
        rec = records.get(key)
        if not rec or "installed" not in rec:
            continue
        reason = f"{key}: installed={rec.get('installed')}" + (f" — {rec['why']}" if rec.get("why") else "")
        if name in on and rec["installed"] is False:
            on.remove(name)
            fb.append(name)
            why[name] = reason
            moves[name] = "applied -> fallback"
        elif name in fb and rec["installed"] is True:
            fb.remove(name)
            why.pop(name, None)
            on.append(name)
            moves[name] = "fallback -> applied"
        if (
            name == "sampler_admit"
            and name in on
            and (not isinstance(rec.get("policy"), dict) or rec.get("policy_err"))
        ):
            on.remove(name)
            fb.append(name)
            moves[name] = "applied -> fallback"
            why[name] = f"{key}: policy={rec.get('policy_err') or 'absent'}"
        if name == "sampler_reach" and name in on and not str(rec.get("reach") or "off").startswith("on("):
            on.remove(name)
            fb.append(name)
            moves[name] = "applied -> fallback"
            why[name] = f"{key}: reach={rec.get('reach') or 'absent'}"
        if name == "sampler_prep" and name in on:
            word = str(rec.get("prep") or "off").split(";")[0].strip()
            if word != SAMPLER_PREP_PARTS or str(rec.get("prep_poison") or "").split(";")[0].strip() == "failed":
                on.remove(name)
                fb.append(name)
                moves[name] = "applied -> fallback"
                why[name] = f"{key}: prep={word} (expected {SAMPLER_PREP_PARTS})" + (
                    f" prep_poison={rec.get('prep_poison')}" if rec.get("prep_poison") else ""
                )
    gates = {
        key: {f: rec.get(f) for f in fields if f in rec}
        for key, fields in GATE_FIELDS.items()
        for rec in [records.get(key)]
        if rec and rec.get("installed") is True
    }
    r.update(
        levers_applied=on,
        levers_fallback=fb,
        levers_unavailable=list(fb),
        partial=bool(fb),
        fallback_reasons=why,
        gates=gates,
        reconciled={
            "records": sorted(records),
            "moves": moves,
            "record_errors": {k: v["report_error"] for k, v in records.items() if "report_error" in v},
        },
    )
    if r.get("mode") == "big":
        from . import big as _big

        r = _big.reconcile(r)
    return r


# Must match infopt_graphs.protenix.sampler_prep.PARTS, joined by '+'.
SAMPLER_PREP_PARTS = "rot_async+keycheck+warmup1+poison_once+pool_chain+stepvec"

GATE_FIELDS: Dict[str, Tuple[str, ...]] = {  # Fields of each end-of-run record to report under `gates`.
    "stackgraph": (
        "captures", "replays", "eager", "eager_ineligible", "refused", "oom_skips", "evicted", "max_tok", "max_sig",
    ),
    "clisampler": ("max_tokens", "graph", "hoist", "sampler", "prep", "prep_poison", "prep_stats", "reach", "policy"),
}


def _kit_sitecustomize_present() -> Optional[str]:
    sc = sys.modules.get("sitecustomize")
    f = getattr(sc, "__file__", None) if sc is not None else None
    if f and os.path.realpath(f) == os.path.realpath(os.path.join(kit_home(), SITECUSTOMIZE_RELPATH)):
        return f
    return None


class _Tee(io.TextIOBase):
    def __init__(self, real):
        self.real, self.buf = real, io.StringIO()

    def write(self, s):
        self.buf.write(s)
        if HOOK_APPLY_SIGNATURE in s and os.environ.get("MODEL_OPT_VERBOSE") != "1":
            return len(s)
        return self.real.write(s)

    def flush(self):
        self.real.flush()


def _run_kit_sitecustomize(fpf_home: str) -> str:
    """Run the kit's sitecustomize.py and return what it printed to stderr.

    Temporarily unset PTX_LAZY_INIT so the model isn't imported before the import hook exists.
    """
    path = os.path.join(fpf_home, SITECUSTOMIZE_RELPATH)
    masked = os.environ.pop("PTX_LAZY_INIT", None)
    tee = _Tee(sys.stderr)
    real = sys.stderr
    sys.stderr = tee
    try:
        runpy.run_path(path, run_name="protenix_opt_kit_sitecustomize")
        importlib.import_module("protenix.model.modules.pairformer")  # Ensure the kit's meta-path hook has fired.
    finally:
        sys.stderr = real
        if masked is not None:
            os.environ["PTX_LAZY_INIT"] = masked
    return tee.buf.getvalue()


def _applied_markers() -> List[str]:
    out: List[str] = []
    lev = sys.modules.get("ptx_trunk2_levers")
    st = getattr(lev, "_STATS", {}) if lev is not None else {}
    out += [str(a) for a in st.get("applied", [])]
    v02 = sys.modules.get("ptx_fpf_v02")
    for a in getattr(v02, "STATS", {}).get("applied", []) if v02 is not None else []:
        a = str(a)
        if ("v02:" + a) not in out and a not in out:
            out.append("v02:" + a)
    fpf = st.get("fpf")
    if isinstance(fpf, dict):
        out.append("FPF:enabled(" + ",".join(str(x) for x in fpf.get("enabled", [])) + ")")
    return out


def _own_levers(mode: str, environ=None) -> bool:
    """Return whether guard_lift is enabled, raising on invalid settings."""
    lift = _runner_hooks.guard_lift_from_env(environ)
    if lift and "guard_lift" not in _row_levers(mode, environ):
        raise ActivationError(
            f"{','.join(LEVERS['guard_lift'].env_keys)} is set, but the guard_lift optimization is not "
            f"available in {mode} mode"
        )
    return lift


def _sampler_fuse_on(mode: str, environ=None) -> bool:
    """Return whether PTX_SAMPLER_FUSE enables sampler_fuse, raising on invalid settings."""
    env = os.environ if environ is None else environ
    if not _sampler_fuse.from_env(env):
        return False
    if "sampler_fuse" in _row_levers(mode, env):
        return True
    if "sampler_fuse" in _row_levers_full(mode, env):
        return False
    raise ActivationError(
        f"{_sampler_fuse.ENV} is set, but the sampler_fuse optimization is not available in {mode} mode"
    )


def _apb_levers_on(mode: str, environ=None) -> List[str]:
    """Return the enabled optimizations from apb_levers for `mode`, raising on invalid settings."""
    env = os.environ if environ is None else environ
    on: List[str] = []
    for lever in _apb.LEVERS:
        if not _apb.from_env(lever, env):
            continue
        if lever in _row_levers(mode, env):
            on.append(lever)
        elif lever not in _row_levers_full(mode, env):
            raise ActivationError(
                f"{_apb.ENVS[lever]} is set, but the {lever} optimization is not available in {mode} mode"
            )
    try:
        _apb.check_requires(on)
    except RuntimeError as e:
        raise ActivationError(str(e)) from e
    return on


def _sampler_levers_on(mode: str, environ=None) -> List[str]:
    """Return the enabled optimizations from sampler_levers for `mode`, raising on invalid settings."""
    env = os.environ if environ is None else environ
    on: List[str] = []
    for lever in _sl.LEVERS:
        try:
            want = _sl.from_env(lever, env)
        except ValueError as e:
            raise ActivationError(str(e)) from e
        if not want:
            continue
        if lever in _row_levers(mode, env):
            on.append(lever)
        elif lever not in _row_levers_full(mode, env):
            raise ActivationError(
                f"{_sl.ENVS[lever]} is set, but the {lever} optimization is not available in {mode} mode"
            )
    try:
        _sl.check_requires(on)
    except RuntimeError as e:
        raise ActivationError(str(e)) from e
    return on


class CannotStart(ActivationError):
    """Raised when optimizations cannot be loaded."""


def _apply(fpf_home: str, mode: str, base: Optional[str] = None) -> Tuple[List[str], dict]:
    """Run the kit's sitecustomize and install this package's hooks.

    Return (applied markers, details).
    """
    detail: dict = {}
    lev = sys.modules.get("ptx_trunk2_levers")
    if lev is not None and getattr(lev, "_STATS", {}).get("applied"):
        raise ActivationError(
            "ptx_trunk2_levers.apply_from_env() already ran in this process: " + str(lev._STATS["applied"])
        )
    if "protenix.model.modules.pairformer" in sys.modules:
        raise ActivationError(
            "protenix.model.modules.pairformer was imported before activation. Enable the mode before importing the "
            "Protenix model modules"
        )
    detail["warm_imports"] = warm_imports()
    err = _run_kit_sitecustomize(fpf_home)
    detail["sitecustomize_stderr"] = err
    if DIRECT_APPLY_SIGNATURE in err:
        raise ActivationError(
            "the kit's sitecustomize applied the optimizations without its import hook "
            f"('{DIRECT_APPLY_SIGNATURE}'), so fpf.enable_from_env() did not run"
        )
    applied = _applied_markers()
    if not applied:
        raise CannotStart(
            "the kit's sitecustomize did not apply any optimizations (stderr: " + err[-600:].strip() + ")"
        )
    if HOOK_APPLY_SIGNATURE not in err:
        raise ActivationError(
            "the expected line '" + HOOK_APPLY_SIGNATURE + "' is missing from the sitecustomize output"
        )
    # Import the TriMul modules now so _classify() finds them in sys.modules.
    detail["route_preload"] = _route_preload.preload(os.environ)
    if os.environ.get("PTX_LAZY_INIT", "0") == "1":  # Lazy init imports the model, so install it after the import hook.
        with contextlib.redirect_stdout(sys.stderr):
            try:
                import ptx_lazy_init

                applied.append(f"LAZY_INIT:{ptx_lazy_init.install()}")
            except Exception as e:
                applied.append(f"LAZY_INIT:unavailable({e!r})")
    # Later patches need runner.inference imported.
    with contextlib.redirect_stdout(sys.stderr), contextlib.suppress(Exception):
        importlib.import_module("runner.inference")
    lift = _own_levers(mode)
    applied.append(_templates.install())
    if lift:
        applied.extend(_runner_hooks.install(lift))
    if os.environ.get("PTX_PRED_RELEASE", "0") == "1":
        from . import pred_release as _pred_release

        applied.append(_pred_release.install())
    if _sampler_fuse_on(mode):
        applied.append(_sampler_fuse.install())
    apb = _apb_levers_on(mode)
    if apb:
        applied.extend(_apb.install(apb))
    sl = _sampler_levers_on(mode)
    if sl:
        applied.extend(_sl.install(sl))
    if mode == "big":
        from . import big as _big

        applied.extend(_big.activate(base or BIG_BASE, os.environ))
    if os.environ.get("PTX_TEMPL_DEDUPE", "0") == "1":
        applied.append(
            "TEMPL_DEDUPE:" + os.environ["PTX_TEMPL_DEDUPE"]
            if "ptx_addon_levers" in sys.modules
            else "TEMPL_DEDUPE:unavailable(ptx_addon_levers not imported by sitecustomize)"
        )
    if os.environ.get("PTX_SAMPLER_GRAPH", "0") not in ("", "0") or os.environ.get("PTX_SAMPLER_HOIST", "0") not in (
        "",
        "0",
    ):
        if "fpf_clisampler" in sys.modules:
            applied.append("SAMPLER:hook")
            detail["sampler_poison_aside"] = _poison_aside.install()
        else:
            applied.append("SAMPLER:unavailable(fpf_clisampler not imported by sitecustomize)")
    lev = sys.modules.get("ptx_trunk2_levers")
    if lev is not None:
        detail["trunk2"] = {k: v for k, v in getattr(lev, "_STATS", {}).items() if k not in ("applied", "fpf_calls")}
    return applied, detail


WARM_MIN_CORE = "0.5.66.0"  # Minimum opt_core version for warm_imports().
WARM_LINE = "WARM imports:"
# Torch first: libcue_ops.so links libnvrtc, which torch loads.
WARM_LIBRARIES = ("torch", "cuequivariance_ops_torch", "cuequivariance_torch")


def warm_imports(stream=None) -> dict:
    """Import torch and cuEquivariance early to avoid slow lazy imports later."""
    stream = stream or sys.stderr
    import opt_core

    fn = getattr(opt_core, "warm_imports", None)
    if fn is None:
        have = getattr(opt_core, "__version__", "?")
        rep = {"unavailable": f"opt_core {have} < {WARM_MIN_CORE}"}
        stream.write(
            f"{LOG} {WARM_LINE} unavailable(opt_core {have} < {WARM_MIN_CORE}: no warm_imports). The libraries will "
            "be imported on first use.\n"
        )
        stream.flush()
        return rep
    try:
        rep = dict(fn(libraries=WARM_LIBRARIES, origin="protenix_opt"))
    except TypeError:
        have = getattr(opt_core, "__version__", "?")
        rep = {"unavailable": f"opt_core {have}: warm_imports without libraries="}
        stream.write(
            f"{LOG} {WARM_LINE} unavailable(opt_core {have}: warm_imports without libraries=). The libraries will be "
            "imported on first use.\n"
        )
        stream.flush()
        return rep
    words = " ".join(f"{k}={v:.3f}s" if isinstance(v, float) else f"{k}={v}" for k, v in rep.items())
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        stream.write(f"{LOG} {WARM_LINE} {words or 'nothing to import'}\n")
        stream.flush()
    return rep


def status() -> dict:
    if _REPORT is None:
        return {"active": False, "reason": "protenix_opt.enable() has not been called in this process"}
    return dict(_REPORT)


def activate(
    mode: str, strict: bool = False, trigger: Optional[str] = None, dry_run: bool = False, det: Optional[bool] = None
) -> dict:
    """Apply a mode once per process and return the activation report.

    With `strict`, raise ActivationError when activation is rejected. With `dry_run`, resolve and
    check the mode without applying it.
    """
    global _REPORT
    mode = (mode or "").strip().lower()
    if os.environ.get(tp.ENV_NGPU) not in (None, ""):  # Multi-GPU runs are launched by run.sh, not in this process.
        try:
            n = tp.n_gpu_from_env()
        except tp.TpError as e:
            return _refuse_line(mode, strict, reason=str(e))
        why = tp.refusal(mode, n)
        if why:
            return _refuse_line(mode, strict, reason=why)
        if tp.line_selected(mode, n):
            return _refuse_line(mode, strict)
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {sorted(MODES)}")
    _choose_layer_norm(mode)
    if dry_run:
        return _dry_run(mode, strict, det)
    if _REPORT is not None and (_REPORT.get("active") or _REPORT.get("apply_failed")):
        if _REPORT.get("mode") == mode:
            return dict(_REPORT)
        r = dict(_REPORT)
        r["reason"] = f"already active as mode={_REPORT.get('mode')} (restart the process to change the mode)"
        if strict:
            raise ActivationError(r["reason"])
        return r
    if _ACTIVATING:  # Imports made while applying optimizations can call back here.
        return {"active": False, "mode": mode, "reason": "activation in progress (re-entrant call ignored)"}
    _disarm_autoload()
    return _activate_locked(mode, strict, trigger, det)


def _ablation_refusal(mode: str, names: List[str]) -> str:
    try:
        _ablation.validate(mode, names)
    except _ablation.AblationError as e:
        return str(e)
    return f"{_ablation.ENV}={','.join(names)} is not supported (mode={mode})"


def _refuse_line(mode: str, strict: bool, reason: Optional[str] = None) -> dict:
    """Reject activation because of the requested GPU count."""
    global _REPORT
    reason = reason or (
        f"{tp.ENV_NGPU}={os.environ.get(tp.ENV_NGPU)} selects the multi-GPU configuration ({tp.LINE}) of {mode} mode, "
        f"which cannot run in this process. Use `run.sh pred --mode {mode} {tp.FLAG_NGPU} P` with P > 1 (each rank "
        f"uses {tp.BASE_MODE} as its base mode)"
    )
    _REPORT = {
        "mode": mode,
        "active": False,
        "refused": True,
        "reason": reason,
        "levers_applied": [],
        "levers_fallback": [],
        "protenix_version": protenix_version(),
        "package_version": __version__,
    }
    _report.log_activation(_REPORT)
    _REPORT["logged"] = True
    if strict:
        raise ActivationError(reason)
    return dict(_REPORT)


def _disarm_autoload() -> None:
    """Disarm autoload so optimization imports cannot trigger a second activation."""
    from . import _autoload

    _autoload.disarm()


def _activate_locked(mode: str, strict: bool, trigger: Optional[str], det: Optional[bool] = None) -> dict:
    global _ACTIVATING
    _ACTIVATING = True
    argv, sys.argv = sys.argv, sys.argv or [""]  # Activation uses runpy, which fails if sys.argv is empty.
    try:
        return _activate_body(mode, strict, trigger, det)
    finally:
        _ACTIVATING = False
        if not argv:
            sys.argv = argv


def _base(mode: str, trigger: Optional[str] = None) -> dict:
    from . import kits

    try:
        lab = kits.labels()
    except FileNotFoundError:
        lab = {"flashpairformer": None}
    return {
        "active": False,
        "mode": mode,
        "levers_applied": [],
        "levers_fallback": [],
        "gpu": {"name": None, "sm": None},
        "protenix_version": protenix_version(),
        "package_version": __version__,
        "kit_version": lab["flashpairformer"],
        "trigger": trigger,
        "target_gpu": os.environ.get("MODEL_OPT_TARGET_GPU") or None,
        "gate_overrides": {ENV_FORCE: os.environ[ENV_FORCE]} if os.environ.get(ENV_FORCE) == "1" else {},
    }


def register_instance_counter() -> dict:
    """Count Protenix model instances from now on by wrapping the constructor."""
    return _instances.register_instance_counter(MODEL_MODULE, MODEL_CLASS)


def instance_check() -> dict:
    """Return how many Protenix model objects exist and how they were counted."""
    return _instances.instance_check(MODEL_MODULE, MODEL_CLASS)


def late_activation_gate() -> Optional[str]:
    """Return why activation is too late, or None if it may proceed."""
    lev = sys.modules.get("ptx_trunk2_levers")
    applied = getattr(lev, "_STATS", {}).get("applied") if lev is not None else None
    if applied:
        return (
            f"optimizations were already applied in this process ({', '.join(map(str, applied))[:200]}). Call "
            "enable() before the kit activates itself"
        )
    chk = instance_check()
    if chk["n"]:
        return (
            f"a Protenix model instance already exists in this process ({chk['n']} found, method: {chk['method']}). "
            "Enable the mode before creating the model"
        )
    if PAIRFORMER_MODULE in sys.modules:
        return (
            f"{PAIRFORMER_MODULE} was imported before activation. Enable the mode right after `import protenix.model` "
            f"at the latest, before importing {MODEL_MODULE} or runner.inference"
        )
    return None


def _route_kernels(fpf_home: str) -> dict:
    """Redirect kernel imports to opt_core's copies, export their settings and check them."""
    out = {}
    for name in KERNEL_ROUTES:
        _kernels.route(name)
        exp = _kernels.exports(name, **(KERNEL_EXPORTS[name](fpf_home) if name in KERNEL_EXPORTS else {}))
        exp = {k: (os.environ[k] if (k in CALLER_EXPORTS and os.environ.get(k)) else v) for k, v in exp.items()}
        os.environ.update(exp)
        g = _kernels.route_check(name)
        d = g.details
        out[name] = {
            "ok": g.ok,
            "resolved": d.get("resolved"),
            "core_copy": d.get("core_copy"),
            "routed": d.get("routed"),
            "already_imported": d.get("already_imported"),
            "exports": exp,
            "runtime_imports": d.get("runtime_imports"),
            "reason": g.reason,
        }
    return out


def _gates(base: dict) -> Optional[str]:
    """Run the pre-activation checks and return an error message, or None."""
    try:
        fpf_home = kit_home()
    except FileNotFoundError as e:
        return str(e)
    if not os.path.isfile(os.path.join(fpf_home, "env.sh")):
        return f"kit directory not found at {fpf_home} (install the package editable from protenix_v2/opt)"
    if not os.path.isfile(pins_path()):
        return f"version requirements file not found: {pins_path()}"
    force = os.environ.get(ENV_FORCE, "") == "1"
    ok, ver, why = version_gate(force)
    base["protenix_version"] = ver
    if not ok:
        return why
    facts = _core.gate()
    base["core"] = {
        "ok": True,
        "pinned": facts["pinned"],
        "imported": {k: facts["installed"].get(k) for k in ("version", "root")},
    }
    g = gpu_probe_smi()
    base["gpu"] = {"name": g["name"], "sm": g["sm"], "cc": g["cc"], "probe": g.get("probe")}
    base["_cc"] = g["cc"]
    if g["sm"] is None and not force:
        return (
            f"no CUDA device visible ({g.get('probe')}). The optimizations require an NVIDIA GPU. Set "
            f"{ENV_FORCE}=1 to apply them anyway"
        )
    if g["sm"] is None:
        sys.stderr.write(
            f"{LOG} WARNING: No CUDA device is visible. Applying the optimizations anyway "
            f"because {ENV_FORCE}=1 is set.\n"
        )
    base["gpu_supported"] = g["cc"] in SUPPORTED_CC
    if base["target_gpu"] and g["name"] and base["target_gpu"].lower() not in g["name"].lower():
        base.setdefault("notes", []).append(
            f"MODEL_OPT_TARGET_GPU={base['target_gpu']} in this configuration does not match the "
            f"detected GPU ({g['name']})"
        )
    return None


def _dry_run(mode: str, strict: bool, det: Optional[bool] = None) -> dict:
    from . import det as _det

    base = _base(mode)
    base["dry_run"] = True
    base["det"] = _det.is_det() if det is None else bool(det)
    abl = _ablation.requested(os.environ)
    if mode == "off":
        try:
            sc = _kit_sitecustomize_present()
        except FileNotFoundError:
            sc = None
        if abl:
            rep = dict(base, refused=True, reason=_ablation_refusal(mode, abl))
            _report.log_activation(rep)
            rep["logged"] = True
            if strict:
                raise ActivationError(rep["reason"])
            return rep
        if sc:
            rep = dict(
                base,
                activated_by="sitecustomize",
                refused=True,
                reason=(
                    f"cannot run the original Protenix (mode off) because the kit's sitecustomize ({sc}, enabled by "
                    "env.sh) is active in this process"
                ),
            )
        else:
            rep = dict(
                base, reason="mode off: original Protenix (no environment variables set, no optimizations applied)"
            )
        _report.log_activation(rep)
        rep["logged"] = True
        if sc and strict:
            raise ActivationError(rep["reason"])
        return rep
    why = _gates(base)
    cc = base.pop("_cc", None)
    if why:
        rep = dict(base, reason=why)
        _report.log_activation(rep)
        rep["logged"] = True
        if strict:
            raise ActivationError(why)
        return rep
    try:
        res = resolve(mode, os.environ, kit_home(), compute_cap=cc)
    except ValueError as e:
        rep = dict(base, reason=str(e))
        _report.log_activation(rep)
        rep["logged"] = True
        if strict:
            raise ActivationError(str(e))
        return rep
    except Exception as e:
        rep = dict(base, reason=f"env.sh could not be sourced: {e!r}")
        _report.log_activation(rep)
        rep["logged"] = True
        if strict:
            raise ActivationError(rep["reason"])
        return rep
    if abl:
        try:
            _ablation.validate(mode, abl, row=readme_row(res.kernel_key, mode, res.base), row_key=res.row_key)
        except _ablation.AblationError as e:
            rep = dict(base, refused=True, reason=str(e))
            _report.log_activation(rep)
            rep["logged"] = True
            if strict:
                raise ActivationError(str(e))
            return rep
        pre_off = _ablation.pre_switches(abl, res.row)
        restore = _ablation.restored_words(abl, res.row)
        if pre_off:
            res = resolve(mode, os.environ, kit_home(), compute_cap=cc, skip_pre=pre_off, pre_override=restore)
        base["levers_ablated"] = list(abl)
        base["ablated_switches"] = _ablation.apply(res, abl, resourced=pre_off, restored=restore)
        base["ablation_restored"] = dict(restore)
    final = res.final(os.environ)
    # A dry run applies nothing, so missing markers don't count as fallbacks.
    _on, _fb, skipped, why = _classify(
        mode, [], final, notes=res.notes, row=res.row, row_key=res.row_key, sm=base["gpu"].get("sm")
    )
    unavailable = [n for n in _fb if LEVERS[n].probe == "env" or why.get(n, "").startswith(NO_BLK2_CELLS)]
    planned = [n for n in _row_levers(mode, final) if n not in unavailable and n not in skipped]
    entries = kit_sys_path(res.pythonpath, mode=mode)
    rep = dict(
        base,
        levers_applied=planned,
        levers_fallback=unavailable,
        levers_not_in_arm=skipped,
        partial=bool(unavailable),
        levers_unavailable=unavailable,
        fallback_reasons={n: why[n] for n in unavailable + skipped},
        row_key=res.row_key,
        base=res.base,
        pre_exports=res.pre_exports,
        env=res.exports,
        unset=res.unsets,
        extras=res.extras,
        prebuilt=final.get("INFOPT_FASTLN_PREBUILT"),
        kernel_key=res.kernel_key,
        kit_spec=res.kit_spec,
        notes=base.get("notes", []) + res.notes,
        sys_path=entries,
        graphed_py=graphed_py(entries),
        cells=cells(base["gpu"]["sm"]),
        reason="dry run: configuration resolved and checked, nothing applied",
        env_final_size=len(final),
    )
    _report.log_activation(rep)
    rep["logged"] = True
    return rep


OTHER_TRITON = "on this GPU, the mk_pf kernel matches the original Protenix only with Triton 3.7"


def why_inexact(mode: str) -> Optional[str]:
    """Return why exact mode may differ from upstream, or None."""
    if mode != "exact":
        return None
    mk_pf, blockfuse = (getattr(sys.modules.get(name), "_STATE", {}) for name in ("fpf_mkpf", "blockfuse_xl"))
    if mk_pf.get("installed") and mk_pf["cells"].get("ln_arith") != "welford":
        return OTHER_TRITON
    if (mk_pf.get("installed") or blockfuse.get("installed")) and os.environ.get("LAYERNORM_TYPE", "fast_layernorm") != "fast_layernorm":
        return "on this GPU, exact mode needs LAYERNORM_TYPE=fast_layernorm"
    return None


def patch_runner(mode: str) -> None:
    """Install the fixes that need runner.inference, if it is already imported."""
    if inference := sys.modules.get("runner.inference"):
        from . import same_names

        same_names.install(inference)
        if mode != "exact" and "runner.dumper" in sys.modules:
            from . import strays

            strays.install(inference)


def install_fixes(mode: str) -> None:
    """Install the mode's checks and fixes for upstream bugs."""
    from . import remote_msa

    remote_msa.install(mode)
    if os.environ.get("LAYERNORM_TYPE", "fast_layernorm") != "fast_layernorm":
        from opt_core.mem.torch_hostpair import LayerNormGuard

        LayerNormGuard().install()
    if mode != "exact":
        from opt_core import clashes, few_tokens, ion_entries, like_ions

        clashes.install(
            _report.TAG, "protenix.metrics.clash:Clash.get_chain_pair_violations", "protenix_ptx_summary_host:_clash"
        )
        ion_entries.install("protenix", _report.TAG)
        few_tokens.install("protenix", _report.TAG)
        like_ions.install("protenix", _report.TAG)
    patch_runner(mode)


def _activate_body(mode: str, strict: bool, trigger: Optional[str], det: Optional[bool] = None) -> dict:
    from . import det as _det

    global _REPORT
    base = _base(mode, trigger)
    base["det"] = _det.is_det() if det is None else bool(det)
    try:
        sc = _kit_sitecustomize_present()
    except FileNotFoundError:
        sc = None
    abl = _ablation.requested(os.environ)
    if mode == "off":
        if sc:
            reason = (
                f"cannot run the original Protenix (mode off) because the kit's sitecustomize ({sc}, enabled by "
                "env.sh) is active in this process"
            )
            _REPORT = dict(base, activated_by="sitecustomize", refused=True, reason=reason)
            _report.log_activation(_REPORT)
            _REPORT["logged"] = True
            if strict:
                raise ActivationError(reason)
            return dict(_REPORT)
        if abl:
            reason = _ablation_refusal(mode, abl)
            _REPORT = dict(base, refused=True, reason=reason)
            _report.log_activation(_REPORT)
            _REPORT["logged"] = True
            if strict:
                raise ActivationError(reason)
            return dict(_REPORT)
        _REPORT = dict(
            base, reason="mode off: original Protenix (no environment variables set, no optimizations applied)"
        )
        return dict(_REPORT)

    def refuse(reason: str) -> dict:
        global _REPORT
        base.pop("_cc", None)
        _REPORT = dict(base, reason=reason)
        _report.log_activation(_REPORT)
        _REPORT["logged"] = True
        if strict:
            raise ActivationError(reason)
        return dict(_REPORT)

    if sc:  # Never apply optimizations twice.
        if abl:
            return refuse(
                f"{_ablation.ENV}={','.join(abl)} cannot take effect because the kit's sitecustomize ({sc}, "
                "enabled by env.sh) already applied the optimizations at Python startup. Optimizations can "
                "be disabled only when the mode is set through run.sh, the console entry point or the "
                "PROTENIX_OPT environment variable"
            )
        _REPORT = dict(
            base,
            activated_by="sitecustomize",
            reason=(
                f"the kit's sitecustomize ({sc}, enabled by env.sh) is already active in this process, so "
                "protenix_opt applied nothing"
            ),
        )
        _report.log_activation(_REPORT)
        _REPORT["logged"] = True
        return dict(_REPORT)
    why = _gates(base)
    if why:
        return refuse(why)
    chk = register_instance_counter()
    late = late_activation_gate()
    if late:
        return refuse("too late to enable the mode: " + late)
    cc = base.pop("_cc", None)
    fpf_home = kit_home()
    try:
        res = resolve(mode, os.environ, fpf_home, compute_cap=cc)
    except ValueError as e:
        return refuse(str(e))
    except Exception as e:
        return refuse(f"env.sh could not be sourced: {e!r}")
    if abl:  # Validate MODEL_OPT_LEVERS_OFF, then drop those optimizations' variables before exporting.
        try:
            _ablation.validate(mode, abl, row=readme_row(res.kernel_key, mode, res.base), row_key=res.row_key)
        except _ablation.AblationError as e:
            return refuse(str(e))
        pre_off = _ablation.pre_switches(abl, res.row)
        restore = _ablation.restored_words(abl, res.row)
        if pre_off:  # env.sh reads these variables, so source it again without them.
            res = resolve(mode, os.environ, fpf_home, compute_cap=cc, skip_pre=pre_off, pre_override=restore)
        base["levers_ablated"] = list(abl)
        base["ablated_switches"] = _ablation.apply(res, abl, resourced=pre_off, restored=restore)
        base["ablation_restored"] = dict(restore)
    notes = list(base.get("notes", [])) + res.notes
    if chk["method"] == "gc":
        notes.append(f"{MODEL_CLASS} instances are counted by a gc scan: the class could not be wrapped")
    # These modules read environment variables at import time.
    for m in ("ptx_trunk2_levers", "ptx_fpf_v02", "fpf_smalln"):
        if m in sys.modules:
            notes.append(
                f"{m} was imported before activation, so its import-time settings still come "
                "from the earlier environment"
            )
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and getattr(getattr(torch_mod, "cuda", None), "is_initialized", lambda: False)():
        want = res.exports.get(ALLOC_CONF)
        have = os.environ.get(ALLOC_CONF)
        if have and (want is None or have == want):
            notes.append(
                f"{ALLOC_CONF}={have} was set by the launching process before CUDA initialization, so the "
                "allocator policy is in effect"
            )
        else:
            notes.append(f"CUDA was initialised before activation: {ALLOC_CONF} cannot take effect in this process")
    for k in res.unsets:
        os.environ.pop(k, None)
    os.environ.update(res.exports)
    private_report_dir(os.environ)  # Create or validate the report directory.
    os.environ[ENV_MODE] = mode  # Subprocesses autoload the same mode.
    os.environ["FPF_HOME"] = fpf_home
    entries = kit_sys_path(res.pythonpath, fpf_home, mode=mode)
    if os.environ.get("CUEQ_TRITON_TUNING"):
        notes.append(
            "CUEQ_TRITON_TUNING is set, but the tuned tile cache must be used for lookups only. Unset this variable"
        )
    _install_sys_path(entries)
    kern = _route_kernels(fpf_home)  # Must run before the kernels in KERNEL_ROUTES are imported.
    base["kernels"] = kern
    if [n for n, k in kern.items() if not k["ok"]]:
        return refuse("; ".join(k["reason"] for k in kern.values() if not k["ok"]))
    _report.register_exit_tally()  # Register before the kit's exit hook, since atexit runs in LIFO order.
    try:
        applied, detail = _apply(fpf_home, mode, res.base)
    except Exception as e:
        # Configuration errors are not marked cannot_start, because a wrong setting must stop the run.
        _REPORT = dict(
            base,
            apply_failed=True,
            reason=f"failed to apply optimizations: {e!r}",
            env=res.exports,
            notes=notes,
            cannot_start=isinstance(e, CannotStart) or not isinstance(e, (ActivationError, ValueError)),
        )
        _report.log_activation(_REPORT)
        _REPORT["logged"] = True
        raise
    try:
        g = gpu_info()
        cur = base.get("gpu") or {}
        base["gpu"] = {
            "name": cur.get("name") or g["name"],
            "sm": cur.get("sm") or g["sm"],
            "cc": cur.get("cc") or g["cc"],
            "probe": cur.get("probe") if cur.get("name") else g["probe"],
            "torch": {"name": g["name"], "sm": g["sm"], "cc": g["cc"]},
        }
        cc = cc or g["cc"]
        if cur.get("cc") and g["cc"] and cur["cc"] != g["cc"]:
            notes.append(
                f"GPU detection mismatch: {cur.get('probe')} reports {cur.get('name')} (compute capability "
                f"{cur['cc']}), but torch reports {g['name']} (compute capability {g['cc']})"
            )
    except Exception as e:
        notes.append(f"torch GPU probe failed: {e!r}")
    kernel_census(base)
    if abl:  # Reject the run if an ablated optimization was applied anyway.
        leaked = _ablation.leaks(abl, applied, os.environ)
        if leaked:
            return refuse(
                f"{_ablation.ENV}={','.join(abl)} did not disable these optimizations: "
                + "; ".join(f"{n}: {ev}" for n, ev in leaked.items())
                + " (still reported as enabled)"
            )
    install_fixes(mode)
    # If the cause is the Triton version, `pred` restarts without optimizations, so its results won't differ.
    if (cause := why_inexact(mode)) and (cause != OTHER_TRITON or _report.exit_gate() == _report.EXIT_GATE_ENV):
        print(
            f"{LOG} WARNING: this run's results may differ slightly from the original Protenix's. Cause: {cause}.",
            file=sys.stderr,
            flush=True,
        )
    on, fb, skipped, why = _classify(
        mode, applied, os.environ, notes, row=res.row, row_key=res.row_key, sm=base["gpu"].get("sm")
    )
    _REPORT = dict(
        base,
        active=True,
        levers_applied=on,
        levers_fallback=fb,
        levers_not_in_arm=skipped,
        fallback_reasons=why,
        graphed_py=graphed_py(entries),
        partial=bool(fb),
        levers_unavailable=list(fb),
        row_key=res.row_key,
        base=res.base,
        pre_exports=res.pre_exports,
        applied_markers=applied,
        env=res.exports,
        unset=res.unsets,
        extras=res.extras,
        prebuilt=os.environ.get("INFOPT_FASTLN_PREBUILT"),
        kernel_key=res.kernel_key,
        kit_spec=res.kit_spec,
        notes=notes,
        sys_path=entries,
        cells=cells(base["gpu"]["sm"], fpf_home),
        detail=detail,
    )
    _report.log_activation(_REPORT)
    _REPORT["logged"] = True
    return dict(_REPORT)
