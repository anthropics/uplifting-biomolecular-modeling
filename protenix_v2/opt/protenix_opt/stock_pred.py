"""Run upstream Protenix for mode `off` in a verified clean subprocess.

Before importing Protenix, the process checks its environment and exits 3 if the check fails.

Do not import optimization modules here.
"""

from __future__ import annotations

import os
import sys
from typing import Iterable, List, Optional

from . import _core  # noqa: F401  # Makes opt_core importable, so keep this before the opt_core import.
from . import phase_timing
from opt_core import stock_proof as _proof

PREFIX = "[protenix-opt stock]"
EXIT_NOT_STOCK = 3  # Same value as the package's EXIT_NOT_ACTIVE.
KIT_MODULE_PREFIXES = (  # Entries match whole top-level module names, not partial prefixes.
    "infopt_graphs", "fpf", "fpf_clisampler", "fpf_cueq_pad8exact", "fpf_pad8exact", "fpf_smalln", "fpf_stackgraph",
    "fpf_trimul_exact", "fpf_trunkgraph", "ptx_addon_levers", "ptx_drop_bond_mask", "ptx_fpf_v02",
    "ptx_lazy_init", "ptx_msa_adapt", "ptx_tp", "ptx_trunk2_levers",
)
STOCK_ENTRY = ("runner.batch_inference", "protenix_cli")


def kit_modules_loaded(kit_dirs: Iterable[str], modules=None) -> List[str]:
    return _proof.kit_modules_loaded(kit_dirs, KIT_MODULE_PREFIXES, modules)


def env_proof(
    env_absent: Iterable[str],
    kit_dirs: Iterable[str],
    environ=None,
    modules=None,
    path=None,
    meta_path=None,
    det_exception: Optional[dict] = None,
) -> dict:
    """Check this process for kit code and forbidden environment variables."""
    return _proof.env_proof(
        env_absent=env_absent,
        kit_dirs=kit_dirs,
        module_prefixes=KIT_MODULE_PREFIXES,
        environ=environ,
        modules=modules,
        path=path,
        meta_path=meta_path,
        det_exception=det_exception,
    )


LEVER_MODULE = "ptx_trunk2_levers"


def after_call_check(kit_dirs: Iterable[str], det_exception: Optional[dict] = None, modules=None) -> dict:
    if det_exception:  # Ignore the deterministic scatter modules, which load from the kit's directory.
        modules = {
            name: m
            for name, m in dict(sys.modules if modules is None else modules).items()
            if name not in ("protenix.utils.scatter_utils", "protenix.utils.det_segment_reduce")
        }
    r = _proof.after_call_check(
        kit_dirs, KIT_MODULE_PREFIXES, lever_modules=(LEVER_MODULE,), det_exception=det_exception, modules=modules
    )
    return {
        "kit_modules_loaded_after": r["kit_modules_loaded_after"],
        "lever_module_imported": LEVER_MODULE in r["lever_modules_imported"],
        "after_ok": r["after_ok"],
    }


def run(argv: Optional[List[str]] = None) -> int:
    a, stock = _proof.parse_stock_argv(
        list(sys.argv[1:] if argv is None else argv), prog="python -s -m protenix_opt.stock_pred"
    )
    env_absent, kit_dirs, det_exception = a.env_absent, a.kit_dirs, a.det_exception
    proof = env_proof(env_absent, kit_dirs, det_exception=det_exception)
    proof["stock_argv"] = list(stock)

    def write_proof() -> None:
        _proof.write_proof(a.proof_json, proof)

    write_proof()
    if not proof["ok"]:
        if det_exception:
            print(
                f"{PREFIX} NOT STOCK (environment does not match the --det 1 settings): "
                + "; ".join(proof["det_exception"]["deviations"]),
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"{PREFIX} NOT STOCK: off mode requires a clean environment. Disallowed environment variables: "
                f"{proof['forbidden_present']}, kit modules loaded: {proof['kit_modules_loaded']}, kit directories on "
                f"sys.path: {proof['kit_dirs_on_path']}, autoload: {proof['autoload_armed']}, kit sitecustomize: "
                f"{proof['kit_sitecustomize']}, torch already imported: {proof['torch_loaded_before_proof']}",
                file=sys.stderr,
                flush=True,
            )
        return EXIT_NOT_STOCK
    if det_exception:
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"{PREFIX} ENV-CLEAN ok with the --det 1 settings: "
                f"{' '.join(f'{k}={v}' for k, v in det_exception['env'].items())} "
                f"PYTHONPATH={os.pathsep.join(det_exception['pythonpath'])} "
                f"sitecustomize={proof['kit_sitecustomize']} kit_modules=sitecustomize autoload=none "
                f"no_user_site={proof['no_user_site']}",
                file=sys.stderr,
                flush=True,
            )
    else:
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"{PREFIX} ENV-CLEAN ok: absent={','.join(env_absent)} kit_modules=none kit_dirs=none autoload=none "
                f"no_user_site={proof['no_user_site']}",
                file=sys.stderr,
                flush=True,
            )
    import importlib

    try:
        entry = getattr(importlib.import_module(STOCK_ENTRY[0]), STOCK_ENTRY[1])
    except Exception as e:  # noqa: BLE001
        print(
            f"{PREFIX} Failed to import the Protenix CLI ({STOCK_ENTRY[0]}.{STOCK_ENTRY[1]}: {type(e).__name__}: {e})",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_NOT_STOCK
    from . import remote_msa, runner_hooks, same_names

    remote_msa.install("off")
    runner_hooks.install_failure_record()  # This only reads upstream's log.
    if inference := sys.modules.get("runner.inference"):
        same_names.install(inference)
    rc = 0
    phase_timing.install()  # Time upstream's per-item phases without changing any values.
    try:
        entry.main(args=list(stock), prog_name="protenix", standalone_mode=True)
    except SystemExit as e:
        code = e.code
        rc = 0 if code is None else (code if isinstance(code, int) else 1)
    finally:
        proof.update(after_call_check(kit_dirs, det_exception), failures=runner_hooks.failures())
        write_proof()
        if not proof["after_ok"]:
            print(
                f"{PREFIX} KIT MODULES LOADED while running the original Protenix: {proof['kit_modules_loaded_after']}"
                + (f" (optimization module {LEVER_MODULE} imported)" if proof["lever_module_imported"] else ""),
                file=sys.stderr,
                flush=True,
            )
    return rc


def main(argv: Optional[List[str]] = None) -> int:
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
