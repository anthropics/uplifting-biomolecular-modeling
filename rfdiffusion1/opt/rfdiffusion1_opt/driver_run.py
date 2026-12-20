"""Run an RFdiffusion driver script with `hydra.compose` patched and optimizations enabled.

Usage:
    python -m rfdiffusion1_opt.driver_run [--fixed K=V] [--cases CASES] [--log LOG] [--compose K=V] script [args...]
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import runpy
import sys
import tempfile
from typing import Dict, List, Optional, Sequence

from . import pdbio
from .modes import DRIVER_FIXED, UPSTREAM_DEFAULTS
from .registry import KIT_SE3, SE3FAST_ENV, SE3FAST_MODE

STARTNUM_KEY = "inference.design_startnum"
TAG = "[rfdiffusion1-opt]"
PREFIX_KEY = "inference.output_prefix"
CORE_KERNELS = {"rfd_layernorm": "K2"}


STARTNUM_TOKEN = "startnum_compose"


def case_startnums(cases_path: Optional[str]) -> Dict[str, Optional[str]]:
    """Map each case's absolute output prefix to its startnum value, or None."""
    if not cases_path:
        return {}
    with open(cases_path, encoding="utf-8") as fh:
        rows = json.load(fh)
    out: Dict[str, Optional[str]] = {}
    for c in rows:
        tok = c[STARTNUM_TOKEN] if STARTNUM_TOKEN in c else str(int(c.get("startnum", 0)))
        out[os.path.abspath(c["prefix"])] = None if tok is None else str(tok)
    return out


def case_of(overrides: Sequence[str], startnums: Dict[str, Optional[str]]) -> Optional[str]:
    for o in overrides or []:
        k, _, v = str(o).partition("=")
        if k == PREFIX_KEY:
            p = os.path.abspath(v)
            return p if p in startnums else None
    return None


def merge_overrides(
    overrides: Optional[Sequence[str]],
    preset_ov: Sequence[str],
    startnum: Optional[str],
    fixed: Optional[Sequence[str]] = None,
    extra: Optional[Sequence[str]] = None,
) -> dict:
    """Append `preset_ov`, `startnum` and `extra`, dropping the overrides they replace."""
    extra = [str(e) for e in (extra or [])]
    fixed_keys = set(DRIVER_FIXED if fixed is None else fixed) | {e.split("=", 1)[0] for e in extra}
    if startnum is not None:
        fixed_keys.add(STARTNUM_KEY)
    kept, dropped = [], []
    for o in overrides or []:
        (dropped if str(o).split("=", 1)[0] in fixed_keys else kept).append(str(o))
    appended = list(preset_ov) + ([f"{STARTNUM_KEY}={startnum}"] if startnum is not None else []) + extra
    return {"overrides": kept + appended, "dropped": dropped, "appended": appended}


def fixed_overrides(fixed: Optional[Sequence[str]] = None) -> List[str]:
    """Return DRIVER_FIXED overrides, filling missing keys with upstream's defaults."""
    given = {str(f).split("=", 1)[0]: str(f) for f in (fixed or [])}
    unknown = [k for k in given if k not in DRIVER_FIXED]
    if unknown:
        raise SystemExit(f"driver_run: --fixed takes {' / '.join(DRIVER_FIXED)} only, got {unknown}")
    return [given.get(k, f"{k}={UPSTREAM_DEFAULTS[k]}") for k in DRIVER_FIXED]


def install(
    fixed: Optional[Sequence[str]] = None,
    cases_path: Optional[str] = None,
    log_path: Optional[str] = None,
    extra: Optional[Sequence[str]] = None,
) -> List[str]:
    """Patch `hydra.compose` to replace or add overrides in the configs the driver composes."""
    import hydra

    preset_ov = fixed_overrides(fixed)
    startnums = case_startnums(cases_path)
    typed = {}
    if cases_path:
        with open(cases_path, encoding="utf-8") as fh:
            typed = {os.path.abspath(c["prefix"]): c for c in json.load(fh) if "overrides" in c}
    original = hydra.compose

    def compose(config_name=None, overrides=None, *args, **kwargs):
        case = case_of(overrides or [], startnums)
        if case in typed:
            from . import upstream_args

            conf = original(config_name, typed[case]["overrides"], *args, **kwargs)
            if why := upstream_args.refused_config(
                upstream_args.parse(typed[case]["overrides"]), conf, typed[case].get("packed", False)
            ):
                _refuse(f"this mode does not support {'; '.join(why)}. Use --mode off to run the original RFdiffusion.")
            in_order = conf.scaffoldguided.get("systematic") or conf.inference.get("deterministic")
            if conf.scaffoldguided.get("scaffoldguided") and not in_order:
                print(f"{TAG} The scaffolds are drawn independently, so a restart won't repeat them.")
            if conf.inference.get("empty_cache_per_design"):
                print(
                    f"{TAG} WARNING: this mode ignores inference.empty_cache_per_design, which "
                    "only affects memory use.",
                    flush=True,
                )
            if conf.logging.get("inputs"):
                print(
                    f"{TAG} WARNING: this mode may not save the files that logging.inputs asks for. To "
                    "get them, use --mode off.",
                    flush=True,
                )
            return conf
        m = merge_overrides(overrides, preset_ov, startnums.get(case) if case is not None else None, extra=extra)
        if log_path:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps({"case": case, "fixed": preset_ov, "dropped": m["dropped"], "appended": m["appended"]})
                    + "\n"
                )
        return original(config_name, m["overrides"], *args, **kwargs)

    compose.__wrapped__ = original  # type: ignore[attr-defined]
    hydra.compose = compose
    return preset_ov


def _refuse(fact: str) -> None:
    print(f"{TAG} REFUSED: {fact}", flush=True)
    raise SystemExit(3)


def route_core_kernels() -> Dict[str, str]:
    """Redirect imports of the modules in CORE_KERNELS to opt_core's copies."""
    from opt_core import kernels

    routes = {}
    for name, lever in CORE_KERNELS.items():
        routes[name] = kernels.route(name)
        gate = kernels.route_check(name)
        if not gate.ok:
            _refuse(f"kernel {name} (lever {lever}): {gate.reason}")
    return routes


def arm_se3fast(value: Optional[str], addon_dir: Optional[str] = None) -> Optional[dict]:
    """Enable the Triton SE(3) optimization, or exit if it would fall back."""
    if value is None or not str(value).strip() or str(value).strip() == "0":
        return None
    value = str(value).strip().lower()
    if value != SE3FAST_MODE:
        _refuse(f"{SE3FAST_ENV} must be {SE3FAST_MODE!r}, got {value!r}")
    if addon_dir is None:
        from .stack import kit_dir

        addon_dir = kit_dir(KIT_SE3)
    if not os.path.isfile(os.path.join(addon_dir, "rfd_se3fast", "__init__.py")):
        _refuse(f"rfd_se3fast/ was not found in {addon_dir}")
    if addon_dir not in sys.path:
        sys.path.insert(0, addon_dir)
    try:
        import triton  # noqa: F401
    except ImportError as e:
        _refuse(f"fast mode needs Triton, which could not be imported ({e!r}). Use --mode exact.")
    import rfd_se3fast  # noqa: E402

    st = rfd_se3fast.apply(mode=value)
    if not st.get("applied") or st.get("fallback_reason") or not st.get("triton"):
        _refuse(f"the Triton SE(3) layer could not be enabled ({st}). Use --mode exact.")
    import atexit

    def _final() -> None:
        s = rfd_se3fast.stats()
        print(
            f"{TAG} SE3FAST_FINAL "
            + " ".join(f"{k}={s.get(k)}" for k in ("mode", "n_calls", "n_full", "n_topk", "triton", "fallback_reason")),
            flush=True,
        )
        if s.get("fallback_reason"):
            print(f"{TAG} REFUSED: the Triton SE(3) layer was not used: {s.get('fallback_reason')}", flush=True)

    atexit.register(_final)
    return st


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rfdiffusion1_opt.driver_run")
    ap.add_argument("--fixed", action="append", default=[], metavar="KEY=VALUE", help=f"a value for one of {', '.join(DRIVER_FIXED)}")
    ap.add_argument("--cases", default=None, help="JSON file that lists the targets")
    ap.add_argument("--log", default=None, help="file in which to log changes to the Hydra overrides")
    ap.add_argument("--compose", action="append", default=[], metavar="KEY=VALUE", help="an extra Hydra override (can be repeated)")
    ap.add_argument("script")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    os.environ.pop("PYTHONSAFEPATH", None)  # Let child scripts import modules from their own directory.
    tempfile.tempdir = os.environ.get("KIT_TMPDIR", tempfile.tempdir)
    if "torch" in sys.modules:  # A startup hook imported it, which mode `off` refuses.
        os.environ["KIT_OFF_REFUSES"] = "1"
    a = ap.parse_args(argv)
    install(a.fixed, a.cases, a.log, a.compose)
    route_core_kernels()
    arm_se3fast(os.environ.get(SE3FAST_ENV))
    io1 = pdbio.arm(os.environ.get(pdbio.ENV))
    script = os.path.abspath(a.script)
    sys.path.insert(0, os.path.dirname(script))
    sys.argv = [script] + list(a.args)
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        if io1 is not None:
            print(f"{TAG} {pdbio.final_line()}", flush=True)
    if io1 is not None and pdbio.stats()["n_mismatch"]:  # Fail the run if pdbio's output differed from upstream's.
        print(
            f"{TAG} REFUSED: the faster PDB writer differed from the original for {pdbio.stats()['mismatches']}",
            flush=True,
        )
        return 5
    return 0


if __name__ == "__main__":
    faulthandler.enable()  # Log where a compiler aborts.
    sys.exit(main())
