"""Run upstream `run_openfold predict` for mode `off`, checking that no optimizations load.

The check runs before openfold3 is imported and again after prediction. It writes its result to
`--proof-json` and exits with code 3 on failure.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from .report import PREFIX, exit_code

EXIT_NOT_STOCK = 3
STOCK_ENTRY = ("openfold3.run_openfold", "cli")  # Entry point of the `run_openfold` console script.


def _has(args: List[str], *names: str) -> bool:
    return any(a == n or a.startswith(n + "=") for a in args for n in names)


def effective_eval_kernel_flags(runner_yaml: str, ckpt: Optional[str]) -> dict:
    """Return the eval kernel flags that `predict` would build from this runner yaml."""
    from openfold3.core.config import config_utils
    from openfold3.entry_points.validator import InferenceExperimentConfig
    from openfold3.projects.of3_all_atom.project_entry import OF3ProjectEntry

    args = config_utils.load_yaml(runner_yaml)
    if ckpt:
        args["inference_ckpt_path"] = ckpt
    cfg = InferenceExperimentConfig(**args)
    mc = OF3ProjectEntry().get_model_config_with_update(cfg.model_update)
    ev = mc.settings.memory.eval
    return {
        k: bool(ev[k])
        for k in ("use_deepspeed_evo_attention", "use_cueq_triangle_kernels", "use_triton_triangle_kernels", "use_lma")
    }


LIGHTNING_DEFAULT_PRECISION = "32-true"


def effective_precision(runner_yaml: str) -> str:
    """Return the Lightning precision that the upstream run will use."""
    import yaml

    with open(runner_yaml, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    p = (doc.get("pl_trainer_args") or {}).get("precision")
    return (
        str(p)
        if p is not None
        else f"{LIGHTNING_DEFAULT_PRECISION} (Lightning default: the runner yaml sets no pl_trainer_args.precision)"
    )


def run(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    own, stock = (argv[: argv.index("--")], argv[argv.index("--") + 1 :]) if "--" in argv else (argv, [])
    ap = argparse.ArgumentParser(
        prog="openfold3_opt.stock_pred",
        description="Run the original run_openfold predict command in a verified clean process.",
    )
    ap.add_argument("--proof-json", required=True)
    ap.add_argument(
        "--env-absent", default="", help="Comma-separated prefixes of environment variable names that must not be set."
    )
    ap.add_argument(
        "--kit-dirs",
        default="",
        help=f"Kit directories, separated by {os.pathsep}. None may be on sys.path or contain a loaded module.",
    )
    ap.add_argument("--home", required=True, help="Path to the openfold3/ directory. Set by the parent process.")
    ap.add_argument("--det", default="0")
    ap.add_argument(
        "--upstream-fix",
        default="",
        help="Comma-separated IDs of fixes to the original code to apply before the run. Default: none.",
    )
    a = ap.parse_args(own)
    from . import det as _det
    from . import env as _env
    from . import modes

    home = a.home
    env_absent = [s for s in a.env_absent.split(",") if s]
    kit_dirs = [d for d in a.kit_dirs.split(os.pathsep) if d]
    # Drop `--det` variables inherited from rank 0.
    if "LOCAL_RANK" in os.environ:
        for name in _det.ENV:
            os.environ.pop(name, None)
    proof = _env.env_proof(env_absent, kit_dirs, home=home)
    proof["stock_argv"] = list(stock)
    proof["det"] = _det.level(a.det)
    fix_ids = [s for s in a.upstream_fix.split(",") if s.strip()]
    proof["upstream_fix"] = []
    os.makedirs(os.path.dirname(os.path.abspath(a.proof_json)), exist_ok=True)

    def write_proof() -> None:
        with open(a.proof_json, "w", encoding="utf-8") as fh:
            json.dump(proof, fh, indent=1, default=str)
            fh.write("\n")

    write_proof()
    if not proof["ok"]:
        print(
            f"{PREFIX} NOT STOCK: the environment is not clean. Forbidden variables {proof['forbidden_present']}, kit "
            f"modules loaded {proof['kit_modules_loaded']}, kit directories on sys.path {proof['kit_dirs_on_path']}, "
            f"kit import hooks {proof['kit_hooks_installed']}, autoload enabled {proof['autoload_armed']}, core "
            f"modules loaded {proof['core_modules_loaded']}, torch loaded before the check "
            f"{proof['torch_loaded_before_proof']}, openfold3 loaded before the check "
            f"{proof['openfold3_loaded_before_proof']}",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_NOT_STOCK
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"{PREFIX} ENV-CLEAN ok: absent={','.join(env_absent)} kit_modules=none kit_dirs=none kit_hooks=none "
            f"autoload=none no_user_site={proof['no_user_site']}",
            file=sys.stderr,
            flush=True,
        )
    # Use the caller's runner yaml and checkpoint, else the default yaml and `OPENFOLD3_CKPT`.
    if not _has(stock, "--runner-yaml", "--runner_yaml"):
        stock += ["--runner-yaml", os.path.join(home, modes.STOCK_YAML)]
    if not _has(
        stock, "--inference-ckpt-path", "--inference_ckpt_path", "--inference-ckpt-name", "--inference_ckpt_name"
    ):
        # If no checkpoint is given, upstream may prompt to download one, so exit instead.
        if not os.environ.get("OPENFOLD3_CKPT"):
            proof["not_stock_after"] = "no checkpoint"
            write_proof()
            print(
                f"{PREFIX} NOT STOCK: no checkpoint given and OPENFOLD3_CKPT is not set. Pass "
                "--inference-ckpt-path or set OPENFOLD3_CKPT.",
                file=sys.stderr,
                flush=True,
            )
            return EXIT_NOT_STOCK
        stock += ["--inference-ckpt-path", os.environ["OPENFOLD3_CKPT"]]
    yml = next(
        (stock[i + 1] for i, x in enumerate(stock) if x in ("--runner-yaml", "--runner_yaml") and i + 1 < len(stock)),
        None,
    )
    ckpt = next(
        (
            stock[i + 1]
            for i, x in enumerate(stock)
            if x in ("--inference-ckpt-path", "--inference_ckpt_path") and i + 1 < len(stock)
        ),
        None,
    )
    from . import manifest as _manifest

    proof["runner_yaml"] = yml
    proof["runner_yaml_sha256"] = _manifest.sha256_file(yml, home=home) if yml else None
    proof["checkpoint"] = _manifest.checkpoint_info(ckpt, hash_it=False, home=home)
    # With `--det 1`, apply the deterministic settings, then check again for import hooks.
    if proof["det"] >= 1:
        proof["det_env"] = _det.apply_env(proof["det"], graphed=False)
        proof["det_carrier"] = _det.stock_arm_carrier(home)
        proof["kit_hooks_installed_after_carrier"] = _env.kit_hooks_installed()
        write_proof()
        if proof["kit_hooks_installed_after_carrier"]:
            print(
                f"{PREFIX} NOT STOCK: the deterministic setup installed a kit import hook "
                f"{proof['kit_hooks_installed_after_carrier']}",
                file=sys.stderr,
                flush=True,
            )
            return EXIT_NOT_STOCK
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"{PREFIX} Running the original code: run_openfold predict {' '.join(stock)} (runner yaml checksum "
            f"{(proof['runner_yaml_sha256'] or '-')[:8]}, det={proof['det']})",
            file=sys.stderr,
            flush=True,
        )
    else:
        print(f"{PREFIX} Running with --mode off.", file=sys.stderr, flush=True)
    import importlib

    try:
        entry = getattr(importlib.import_module(STOCK_ENTRY[0]), STOCK_ENTRY[1])
    except Exception as e:  # noqa: BLE001
        print(
            f"{PREFIX} Failed to import the original run_openfold CLI ({STOCK_ENTRY[0]}.{STOCK_ENTRY[1]}: "
            f"{type(e).__name__}: {e})",
            file=sys.stderr,
            flush=True,
        )
        proof["import_error"] = f"{type(e).__name__}: {e}"
        write_proof()
        return EXIT_NOT_STOCK
    # Import `_autoload` for its side effect, in case the .pth file did not.
    from . import _autoload, own_folders  # noqa: F401

    try:
        if yml:
            proof["effective_precision"] = effective_precision(yml)
            proof["effective_eval_kernel_flags"] = effective_eval_kernel_flags(yml, ckpt)
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(
                    f"{PREFIX} stock config: effective eval kernel flags "
                    f"{json.dumps(proof['effective_eval_kernel_flags'])} precision {proof['effective_precision']}",
                    file=sys.stderr,
                    flush=True,
                )
    except Exception as e:  # noqa: BLE001
        proof["effective_eval_kernel_flags"] = f"unresolved: {type(e).__name__}: {e}"
    flags = proof.get("effective_eval_kernel_flags")
    # Load the DS4Sci op now so that a missing op fails before the run.
    if isinstance(flags, dict) and flags.get("use_deepspeed_evo_attention"):
        from .stack import DS4SCI_NOT_LOADED, ds4sci_load

        ok, detail = ds4sci_load()
        proof["ds4sci_load"] = {"ok": ok, "detail": detail}
        if not ok:
            print(
                f"{PREFIX} NOT STOCK: {DS4SCI_NOT_LOADED}: {detail} (use_deepspeed_evo_attention is true in "
                "the runner yaml. Use an environment with the prebuilt evoformer_attn op, or run with --det "
                "1, which turns that kernel off.)",
                file=sys.stderr,
                flush=True,
            )
            write_proof()
            return EXIT_NOT_STOCK
        print(f"{PREFIX} DS4SCI evoformer_attn op loaded: {detail}", file=sys.stderr, flush=True)
    from .report import install_forward_timer

    proof["forward_timer"] = install_forward_timer("stock")  # Log per-item forward time without changing numerics.
    from . import own_answers

    own_answers.install_in_stock()
    own_folders.install_in_stock()
    from . import templ_devices, turing

    templ_devices.install_in_stock()
    turing.install_in_stock()
    if fix_ids:  # Install the requested upstream fixes after the environment check.
        from opt_core import upstream_fix as _upstream_fix
        from . import upstream_fix_registry

        try:
            proof["upstream_fix"] = upstream_fix_registry(home).apply(
                fix_ids, log=lambda words: print(f"{PREFIX} {words}", file=sys.stderr, flush=True)
            )
        except Exception as e:  # noqa: BLE001
            proof["upstream_fix_error"] = f"{type(e).__name__}: {e}"
            write_proof()
            print(
                f"{PREFIX} {_upstream_fix.NOT_APPLIED} (original code with --upstream-fix "
                f"{','.join(fix_ids)}): {type(e).__name__}: {e}",
                file=sys.stderr,
                flush=True,
            )
            return EXIT_NOT_STOCK
    write_proof()
    rc = 0
    try:
        entry.main(args=["predict"] + list(stock), prog_name="run_openfold", standalone_mode=True)
    except SystemExit as e:
        rc = exit_code(e)
    finally:
        # Check again that no kit code was loaded during the call.
        proof["kit_modules_loaded_after"] = _env.kit_modules_loaded(kit_dirs)
        proof["kit_hooks_installed_after"] = _env.kit_hooks_installed()
        # With `--upstream-fix`, also allow the `opt_core` module that it imports.
        proof["core_modules_loaded_after"] = _env.stock_proof.core_modules_loaded(
            allowed=_env.stock_proof.CORE_ALLOWED_WITH_UPSTREAM_FIX
            if fix_ids
            else _env.stock_proof.CORE_ALLOWED_IN_STOCK
        )
        out_dir = next(
            (stock[i + 1] for i, x in enumerate(stock) if x in ("--output-dir", "--output_dir") and i + 1 < len(stock)),
            None,
        )
        proof["n_cif"] = _manifest.count_structures(out_dir)
        from . import templ_census as _templ_census

        proof["templates_featurised"] = _templ_census.featurised()  # Filled and total template slots per query.
        proof["exit_code"] = rc
        proof["ok_after"] = not (
            proof["kit_modules_loaded_after"]
            or proof["kit_hooks_installed_after"]
            or proof["core_modules_loaded_after"]
        )
        if not proof["ok_after"]:
            proof["ok"] = False
            proof["not_stock_after"] = (
                f"kit code was loaded while the original code ran: modules {proof['kit_modules_loaded_after']}, hooks "
                f"{proof['kit_hooks_installed_after']}, core {proof['core_modules_loaded_after']}"
            )
        write_proof()
        if not proof["ok_after"]:
            print(f"{PREFIX} NOT STOCK: {proof['not_stock_after']}", file=sys.stderr, flush=True)
    if not proof["ok_after"]:
        return EXIT_NOT_STOCK
    return rc


def main(argv: Optional[List[str]] = None) -> int:
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
