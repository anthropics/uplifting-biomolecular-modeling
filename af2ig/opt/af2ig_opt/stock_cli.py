"""Check that the environment is clean, then exec predict_pdb.py to run the upstream model.

    python -I -m af2ig_opt.stock_cli --pins PINS.json --det 0 --python PY --driver predict_pdb.py -- ARGS
"""

from __future__ import annotations

import argparse
import json
import os
import site
import sys
from typing import List, Tuple

from opt_core import stock_proof as _core_proof

PREFIX = "[af2ig-opt stock]"
# Flags that enable optimizations.
FORBIDDEN_FLAGS = (
    "-fast", "-precompile", "-host_outputs", "-device_params", "-sort_by_length", "-flash_attn", "-trimul_chunk",
    "-subbatch", "-fused_triattn", "-opm_reassoc", "-fused_trimul", "-tmpl_pointwise_sub", "-program_cache",
    "-prefetch", "-overlap_output",
)
ALLOWED_MODULES = ("af2ig_opt", "af2ig_opt.stock_cli")
EXIT_REFUSED = 3


def stock_environment(pins: dict) -> Tuple[List[str], List[str], List[str]]:
    """Return (must_be_absent_prefixes, recipe_exceptions, pass_through) from the pins JSON."""
    se = pins["stock_environment"]
    return list(se["must_be_absent_prefixes"]), list(se["recipe_exceptions"]), list(se["pass_through"])


def forbidden(tokens) -> List[str]:
    """Return tokens matching a forbidden flag, including abbreviations and -flag=value."""
    return [
        a
        for a in tokens
        if len(head := a.split("=")[0]) > 1 and head != "-h" and any(f.startswith(head) for f in FORBIDDEN_FLAGS)
    ]


def tree_sys_path(tree_dirs: List[str]) -> List[str]:
    """Return sys.path entries inside any of `tree_dirs`, other than site-packages."""
    hits = []
    for e in sys.path:
        if not e or not os.path.exists(e) or e in site.getsitepackages():
            continue
        ae = os.path.abspath(e)
        if any(ae == d or ae.startswith(d + os.sep) for d in tree_dirs):
            hits.append(e)
    return hits


def package_modules_loaded() -> List[str]:
    return sorted(m for m in sys.modules if m == "af2ig_opt" or m.startswith("af2ig_opt."))


def proof(pins: dict, det: int, python: str, argv_exec: List[str], tree_dirs: List[str]) -> dict:
    prefixes, exceptions, _ = stock_environment(pins)
    present = sorted(k for k in os.environ if any(k.startswith(p) for p in prefixes))
    recipe = {k: os.environ.get(k) for k in exceptions}
    loaded = package_modules_loaded()
    beyond = [m for m in loaded if m not in ALLOWED_MODULES]
    on_path = tree_sys_path(tree_dirs)
    lever_flags = forbidden(argv_exec)
    core = _core_proof.env_proof(
        env_absent=prefixes, kit_dirs=[d for d in tree_dirs[1:]], module_prefixes=("af2ig_opt.",)
    )
    return {
        "forbidden_present": present,
        "recipe": recipe,
        "det": det,
        "tree_on_sys_path": on_path,
        "package_modules_loaded": loaded,
        "package_modules_beyond_allowed": beyond,
        "lever_flags_in_argv": lever_flags,
        "python": python,
        "argv_exec": argv_exec,
        "pid": os.getpid(),
        "core": core,
        "ok": not present and not beyond and not on_path and not lever_flags and bool(core["ok"]),
    }


def census_line(P: dict) -> str:
    """Format the one-line clean-environment report."""
    core = P["core"]
    return (
        f"{PREFIX} ENV-CLEAN ok: {_core_proof.clean_sentence(core)} "
        f"autoload={','.join(core['autoload_armed']) or 'none'} "
        f"package_modules={','.join(P['package_modules_loaded']) or 'none'} det={P['det']}"
    )


def refusal_line(P: dict) -> str:
    """Format the error line for a failed environment check."""
    return (
        f"{PREFIX} NOT STOCK: mode off needs a clean process, so nothing ran. Found: "
        f"{_core_proof.violations_sentence(P['core'])}; af2ig_opt modules {P['package_modules_beyond_allowed']}, kit "
        f"folders on sys.path {P['tree_on_sys_path']}, optimization flags {P['lever_flags_in_argv']}"
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="af2ig_opt.stock_cli")
    ap.add_argument("--pins", required=True)
    ap.add_argument("--det", type=int, default=0)
    ap.add_argument("--python", required=True)
    ap.add_argument("--driver", required=True)
    ap.add_argument("driver_args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    args = a.driver_args[1:] if a.driver_args[:1] == ["--"] else a.driver_args
    with open(a.pins, encoding="utf-8") as fh:
        pins = json.load(fh)
    tree = os.path.dirname(os.path.dirname(os.path.abspath(a.pins)))
    kit_dir = os.path.abspath(os.environ.get("AF2IG_OPT_KIT") or os.path.join(tree, pins["kit"]["dir"]))
    argv_exec = [a.python, "-I", "-u", a.driver] + list(args)
    P = proof(pins, a.det, a.python, argv_exec, [os.path.abspath(tree), kit_dir])
    if not P["ok"]:
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"[af2ig-opt] stock_cli REFUSED: forbidden={P['forbidden_present']} "
                f"tree_on_sys_path={P['tree_on_sys_path']} "
                f"core_proof={_core_proof.violations_sentence(P['core']) if not P['core']['ok'] else 'ok'} "
                f"package_modules_beyond_allowed={P['package_modules_beyond_allowed']} "
                f"lever_flags_in_argv={P['lever_flags_in_argv']}",
                file=sys.stderr,
                flush=True,
            )
        print(refusal_line(P), file=sys.stderr, flush=True)
        return EXIT_REFUSED
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(census_line(P), file=sys.stderr)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(a.python, argv_exec)
    return 1  # not reached


if __name__ == "__main__":
    sys.exit(main())
