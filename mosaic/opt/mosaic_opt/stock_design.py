"""Run the design driver for mode `off` after checking that the environment is clean.

Before JAX loads, reject forbidden environment variables, already loaded upstream modules, a
`mosaic/fast` directory on sys.path, and an installed `mosaic/fast` with no `__init__.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import time

from . import TAG  # Importing the package root loads no other kit or opt_core code.

PREFIX = f"[{TAG} stock]"
OBSERVER_MODULES = ("mosaic.fast.fastload (fingerprint)", "mosaic.fast.numstate (snapshot/diff)")


STOCK_LAYOUT = "the pinned stack without the kit's lever files"


def install_layout(fc: dict) -> str:
    """Describe the install layout found by `installed_fast_check`."""
    if not fc.get("installed"):
        return f"{STOCK_LAYOUT} (no mosaic/fast/ installed: the driver's observers import the kit's own files)"
    if fc.get("clean"):
        return (
            f"the pinned stack with the kit's lever files at {fc.get('path')} (placed by run.sh "
            "install; not the stock install)"
        )
    return (
        f"mosaic/fast/ at {fc.get('path')} is missing kit files "
        f"({', '.join(k for k, v in (fc.get('files') or {}).items() if v == 'absent')}"
        f"{' +' + ','.join(fc['extra']) if fc.get('extra') else ''})"
    )


def env_proof(pins: dict, environ=None, modules=None, path=None, kit_dir=None) -> dict:
    """Check that the environment is clean for an upstream run, and record the install layout."""
    environ = os.environ if environ is None else environ
    modules = sys.modules if modules is None else modules
    path = sys.path if path is None else path
    se = pins.get("stock_environment") or {}
    prefixes, exceptions = list(se.get("must_be_absent_prefixes") or []), list(se.get("allowed_exceptions") or [])
    present = sorted(k for k in environ if any(k.startswith(p) for p in prefixes) and k not in exceptions)
    unset_bad = sorted(k for k in (se.get("must_be_unset_every_arm") or []) if environ.get(k))
    loaded = sorted(
        m
        for m in modules
        if m == "mosaic"
        or m.startswith("mosaic.")
        or m.startswith("joltz")
        or m.startswith("boltz")
        or m == "jax"
        or m.startswith("jax.")
    )
    on_path = sorted(p for p in path if p and os.path.basename(os.path.normpath(p)) == "fast" and "mosaic" in p)
    fc = None
    if kit_dir:
        from .stack import installed_fast_check

        fc = installed_fast_check(kit_dir)
    return {
        "env_prefixes_must_be_absent": prefixes,
        "env_allowed_exceptions": exceptions,
        "env_present_forbidden": present,
        "env_precision_must_be_unset": list(se.get("must_be_unset_every_arm") or []),
        "env_precision_set": unset_bad,
        "kit_modules_loaded_before_call": loaded,
        "mosaic_fast_on_sys_path": on_path,
        "mosaic_fast_installed": fc,
        "install_layout": install_layout(fc) if fc is not None else "not checked (no kit directory given)",
        "stock_install": (not fc.get("installed")) if fc is not None else None,
        "kit_code_on_this_path": ["tools/public_design_run.py (the driver)", *OBSERVER_MODULES],
        "clean": not present and not unset_bad and not loaded and not on_path and (fc is None or fc["clean"]),
        "reads": list(se.get("reads") or []),
        "values": {k: environ.get(k) for k in (se.get("reads") or []) + exceptions if k in environ},
    }


def env_line(proof: dict) -> str:
    fc = proof.get("mosaic_fast_installed")
    if fc is None:
        fast = "unchecked"
    elif not fc.get("installed"):
        fast = "not-installed"
    else:
        fast = f"{'kit-bytes' if fc.get('clean') else 'ABSENT'}@{fc.get('path')}"
    return (
        f"{PREFIX} ENV-CLEAN {'ok' if proof['clean'] else 'FAIL'}: "
        f"absent={','.join(proof['env_prefixes_must_be_absent'])} "
        f"present_forbidden={','.join(proof['env_present_forbidden']) or 'none'} "
        f"kit_modules_loaded={','.join(proof['kit_modules_loaded_before_call']) or 'none'} "
        f"kit_code_on_path=driver+{len(OBSERVER_MODULES)}_observers mosaic.fast={fast} "
        f"stock_install={proof.get('stock_install')}"
    )


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="python -s -m mosaic_opt.stock_design")
    ap.add_argument("--driver", required=True, help="the kit driver (tools/public_design_run.py)")
    ap.add_argument("--pins", required=True, help="stock/PINS.json")
    ap.add_argument("driver_args", nargs=argparse.REMAINDER, help="the driver's own arguments (after --)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    with open(a.pins, "r", encoding="utf-8") as fh:
        pins = json.load(fh)
    kit_dir = os.path.dirname(os.path.dirname(os.path.abspath(a.driver)))
    proof = env_proof(pins, kit_dir=kit_dir)
    proof.update(
        driver=a.driver, argv=list(a.driver_args), started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    )
    if not proof["clean"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(env_line(proof), file=sys.stderr, flush=True)

    if not proof["clean"]:
        print(f"{PREFIX} REFUSED: mode off needs a clean environment. See the line above.", file=sys.stderr, flush=True)
        return 3
    args = [x for x in a.driver_args if x != "--"] if a.driver_args[:1] == ["--"] else list(a.driver_args)
    os.chdir(os.path.dirname(os.path.abspath(a.driver)))
    sys.argv = [a.driver] + args
    rc = 0
    try:
        runpy.run_path(a.driver, run_name="__main__")
    except SystemExit as e:
        rc = int(e.code or 0) if isinstance(e.code, int) or e.code is None else 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
