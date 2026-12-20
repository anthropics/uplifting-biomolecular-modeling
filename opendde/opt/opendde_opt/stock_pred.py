"""Run upstream's OpenDDE CLI without the kit's optimizations (mode `off`).

Before importing opendde, check for optimization code and forbidden environment variables, and write
the results as JSON.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Iterable, List, Optional

from opt_core import stock_proof as _proof

from . import lncensus as _lncensus
from . import phase as _phase
from . import search as _search
from . import userfiles as _userfiles
from . import settings as _settings

PREFIX = "[opendde-opt stock]"
EXIT_NOT_STOCK = 3
EXIT_KERNELS = _lncensus.EXIT_KERNELS
KIT_MODULE_PREFIXES = ("odde_", "fpf_", "fpf", "sitecustomize_chained", "odde_arm_t")
STOCK_ENTRY = ("runner.cli", "opendde_cli")
PROG = "opendde"


def kit_modules_loaded(kit_dirs: Iterable[str], modules=None) -> List[str]:
    """Return loaded kit modules, matched by package name or by file location."""
    return _proof.kit_modules_loaded(kit_dirs, KIT_MODULE_PREFIXES, sys.modules if modules is None else modules)


def env_proof(
    env_absent: Iterable[str],
    kit_dirs: Iterable[str],
    env_reads: Iterable[str] = (),
    environ=None,
    modules=None,
    path=None,
    meta_path=None,
) -> dict:
    """Check this process for optimization code and forbidden environment variables."""
    environ = os.environ if environ is None else environ
    modules = sys.modules if modules is None else modules
    proof = _proof.env_proof(
        env_absent=env_absent,
        kit_dirs=kit_dirs,
        module_prefixes=KIT_MODULE_PREFIXES,
        environ=environ,
        modules=modules,
        path=path,
        meta_path=meta_path,
    )
    chained = sorted(
        m for m in modules if m.startswith("sitecustomize_chained") or m.startswith("sitecustomize_opendde_opt")
    )
    proof.update(
        {
            "kit_sitecustomize_chained": chained,
            "reads": {k: "(an address)" if "://" in environ.get(k, "") else environ.get(k) for k in env_reads},
            "cublas_workspace_config": environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "ok": bool(proof["ok"]) and not chained,
        }
    )
    return proof


def run(argv: Optional[List[str]] = None) -> int:
    import argparse

    own, stock = _proof.split_argv(list(sys.argv[1:] if argv is None else argv))
    ap = argparse.ArgumentParser(
        prog="python -m opendde_opt.stock_pred",
        description="Run the original OpenDDE command line in a verified clean environment.",
    )
    ap.add_argument(
        "--proof-json", required=True, help="Path of the JSON file where the environment check result is written."
    )
    ap.add_argument(
        "--env-absent", required=True, help="Comma-separated prefixes of environment variables that must not be set."
    )
    ap.add_argument(
        "--env-reads",
        default="",
        help="Comma-separated environment variables read by the original code, recorded with their values.",
    )
    ap.add_argument(
        "--kit-dirs",
        default="",
        help=f"Kit directories, separated by {os.pathsep}. None may be on sys.path or contain a loaded module.",
    )
    a = ap.parse_args(own)
    env_absent = [s for s in a.env_absent.split(",") if s]
    env_reads = [s for s in a.env_reads.split(",") if s]
    kit_dirs = [d for d in a.kit_dirs.split(os.pathsep) if d]
    proof = env_proof(env_absent, kit_dirs, env_reads)
    proof["stock_argv"] = list(stock)
    _proof.write_proof(a.proof_json, proof)  # Write the check results before the upstream call and again after it.
    if not proof["ok"]:
        print(
            f"{PREFIX} NOT STOCK: environment check failed, nothing was run (forbidden variables "
            f"{proof['forbidden_present']}, kit modules {proof['kit_modules_loaded']}, kit directories on sys.path "
            f"{proof['kit_dirs_on_path']}, autoload {proof['autoload_armed']}, kit sitecustomize "
            f"{proof['kit_sitecustomize']} {proof['kit_sitecustomize_chained']}, torch already imported "
            f"{proof['torch_loaded_before_proof']})",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_NOT_STOCK
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"{PREFIX} ENV-CLEAN ok: absent={','.join(env_absent)} kit_modules=none kit_dirs=none autoload=none "
            f"no_user_site={proof['no_user_site']} reads={json.dumps(proof['reads'], sort_keys=True)}",
            file=sys.stderr,
            flush=True,
        )
    _settings.apply_stock_env()  # Set the default LAYERNORM_TYPE in case this module is run directly.
    try:
        ln = _lncensus.census(strict=True)
    except _lncensus.NotLoaded as e:
        print(f"{PREFIX} NOT STOCK: {e}", file=sys.stderr, flush=True)
        return EXIT_NOT_STOCK
    from . import modes as _modes

    route = _modes.route_word(None, None)
    try:
        _lncensus.arm(route, _modes.kernel_expectations(None, ln_requested=_settings.ln_requested(), knobs=_settings.stock_knobs(_settings.stated_in(stock))),
                      tag=PREFIX, strict=True, layernorm=ln)
    except _lncensus.KernelsRefused as e:
        proof["kernels"] = _lncensus.record()
        _proof.write_proof(a.proof_json, proof)
        print(
            f"{PREFIX} KERNELS check failed, the original OpenDDE was not run: {' '.join(e.problems)}",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_KERNELS
    import importlib

    try:
        entry = getattr(importlib.import_module(STOCK_ENTRY[0]), STOCK_ENTRY[1])
    except Exception as e:  # noqa: BLE001
        print(
            f"{PREFIX} cannot import the original opendde command line ({STOCK_ENTRY[0]}.{STOCK_ENTRY[1]}: "
            f"{type(e).__name__}: {e})",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_NOT_STOCK
    _search.stop_at_a_failed_search()
    _search.send_only_what_was_announced()
    _phase.on_runner_module(_userfiles.keep)
    _phase.install()
    rc = 0
    try:
        entry.main(args=list(stock), prog_name=PROG, standalone_mode=True)
    except SystemExit as e:  # Raised when the CLI exits or a kernel check fails during runner initialization.
        code = e.code
        rc = 0 if code is None else (code if isinstance(code, int) else 1)
    finally:
        rc = _lncensus.finish(rc)
        proof["kernels"] = _lncensus.record()
        proof["kit_modules_loaded_after"] = kit_modules_loaded(kit_dirs)
        try:
            import importlib.metadata as md

            proof["opendde_version"] = md.version("opendde")
        except Exception:  # noqa: BLE001
            proof["opendde_version"] = None
        _proof.write_proof(a.proof_json, proof)
        if proof["kit_modules_loaded_after"]:
            print(
                f"{PREFIX} kit modules were loaded while the original OpenDDE was running: "
                f"{proof['kit_modules_loaded_after']}",
                file=sys.stderr,
                flush=True,
            )
    return rc


def main(argv: Optional[List[str]] = None) -> int:
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
