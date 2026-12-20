"""Run upstream `run_openfold predict` in a process checked to be free of optimizations.

Writes a report to `--proof-json` before and after the call, and exits 3 if optimization code is
loaded at either point. Supplies a default runner yaml when none is given. The checkpoint path
defaults to `$OPENFOLD3_OB0_CKPT`.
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


def _interp_words(proof: dict) -> str:
    """Format interpreter details for the ENV-CLEAN log line."""
    it = proof.get("interpreter") or {}
    flags = ",".join(f"{k}={v}" for k, v in (it.get("sys_flags") or {}).items())
    pp = it.get("pythonpath_entries") or []
    mp = it.get("meta_path") or []
    return (
        f"sys.flags={flags} PYTHONPATH_entries={os.pathsep.join(pp) if pp else 'none'} "
        f"meta_path={','.join(mp) if mp else 'none'} modules_at_proof={len(it.get('module_census') or [])}"
    )


def effective_eval_kernel_flags(runner_yaml: str, ckpt: Optional[str]) -> dict:
    """Return the eval kernel flags as resolved by OpenFold3's own config code."""
    from openfold3.core.config import config_utils
    from openfold3.entry_points.validator import InferenceExperimentConfig
    from openfold3.projects.of3_all_atom.project_entry import OF3ProjectEntry

    args = config_utils.load_yaml(runner_yaml)
    if ckpt:
        args["inference_ckpt_path"] = ckpt
    cfg = InferenceExperimentConfig(**args)
    mc = OF3ProjectEntry().get_model_config_with_update(cfg.model_update)
    ev = mc.settings.memory.eval
    flags = {
        k: bool(ev[k])
        for k in (
            "use_deepspeed_evo_attention",
            "use_cueq_triangle_kernels",
            "use_triton_triangle_kernels",
            "use_lma",
            "tune_chunk_size",
        )
    }
    flags["chunk_size"] = ev["chunk_size"] if ev["chunk_size"] is None else int(ev["chunk_size"])
    off = ev["offload_inference"]
    flags["offload_inference"] = {
        k: (bool(off[k]) if k != "token_cutoff" else int(off[k]))
        for k in ("msa_module", "template_module", "confidence_heads", "token_cutoff")
        if k in off
    }
    return flags


LIGHTNING_DEFAULT_PRECISION = "32-true"


def effective_precision(runner_yaml: str) -> str:
    """Return the runner yaml's trainer precision, or Lightning's default."""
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
        prog="openfold3_ob0_opt.stock_pred",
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
    ap.add_argument("--home", required=True, help="Path to the openfold3_ob0/ directory. Set by the parent process.")
    ap.add_argument(
        "--det-env",
        default="",
        help=(
            "Comma-separated NAME=VALUE pairs exported by the deterministic setup. These are the only extra "
            "variables allowed in the clean environment."
        ),
    )
    ap.add_argument(
        "--det-path",
        default="",
        help=f"{os.pathsep}-separated directories that the deterministic setup adds to PYTHONPATH.",
    )
    ap.add_argument(
        "--upstream-fix",
        default="",
        help="Comma-separated IDs of fixes to the original code to apply before the run. Default: none.",
    )
    a = ap.parse_args(own)
    from . import env as _env
    from . import modes
    from opt_core import stock_proof as _proof

    home = a.home
    env_absent = [s for s in a.env_absent.split(",") if s]
    kit_dirs = [d for d in a.kit_dirs.split(os.pathsep) if d]
    det_exception = None
    if a.det_env or a.det_path:
        det_exception = {
            "env": dict(kv.split("=", 1) for kv in a.det_env.split(",") if kv),
            "pythonpath": [d for d in a.det_path.split(os.pathsep) if d],
        }
    proof = _env.env_proof(env_absent, kit_dirs, home=home, det_exception=det_exception)
    proof["stock_argv"] = list(stock)
    proof["det"] = 1 if det_exception else 0
    fix_ids = [s for s in a.upstream_fix.split(",") if s.strip()]
    proof["upstream_fix"] = []
    os.makedirs(os.path.dirname(os.path.abspath(a.proof_json)), exist_ok=True)

    def write_proof() -> None:
        with open(a.proof_json, "w", encoding="utf-8") as fh:
            json.dump(proof, fh, indent=1, default=str)
            fh.write("\n")

    write_proof()
    cache = proof["openfold_cache"]
    if not proof["ok"]:
        print(
            f"{PREFIX} NOT STOCK: {_proof.violations_sentence(proof)}. Kit import hooks: "
            f"{proof['kit_hooks_installed'] or 'none'}. Core modules loaded beyond {proof['core_modules_allowed']}: "
            f"{proof['core_modules_loaded'] or 'none'}. openfold3 loaded before the check: "
            f"{proof['openfold3_loaded_before_proof']}",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_NOT_STOCK
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        if det_exception:
            print(
                f"{PREFIX} ENV-CLEAN ok under the det exception: "
                f"{' '.join(f'{k}={v}' for k, v in det_exception['env'].items())} "
                f"PYTHONPATH={os.pathsep.join(det_exception['pythonpath'])} "
                f"sitecustomize={proof['kit_sitecustomize']} torch_loaded_by_sitecustomize="
                f"{proof['det_exception']['torch_loaded_by_sitecustomize']} kit_hooks=none autoload=none "
                f"no_user_site={proof['no_user_site']} openfold_cache={cache['dir']} "
                f"upstream_reads={json.dumps(proof['upstream_reads_present'])} {_interp_words(proof)}",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"{PREFIX} ENV-CLEAN ok: absent={','.join(env_absent)} kit_modules=none kit_dirs=none kit_hooks=none "
                f"autoload=none no_user_site={proof['no_user_site']} openfold_cache={cache['dir']} "
                f"upstream_reads={json.dumps(proof['upstream_reads_present'])} {_interp_words(proof)}",
                file=sys.stderr,
                flush=True,
            )
    if cache["user_runner_yml"]:
        print(
            f"{PREFIX} note: OpenFold3 will merge the user default runner.yml at {cache['user_runner_yml']} with the "
            "runner yaml, which takes precedence (OPENFOLD_CACHE "
            f"{'set' if cache['from_env'] else 'not set, using ~/.openfold3'})",
            file=sys.stderr,
            flush=True,
        )
    # Supply a default runner yaml, and require a checkpoint.
    if not _has(stock, "--runner-yaml", "--runner_yaml"):
        stock += ["--runner-yaml", os.path.join(home, modes.STOCK_DET_YAML if det_exception else modes.STOCK_YAML)]
    if not _has(
        stock, "--inference-ckpt-path", "--inference_ckpt_path", "--inference-ckpt-name", "--inference_ckpt_name"
    ):
        if not os.environ.get("OPENFOLD3_OB0_CKPT"):
            proof["not_stock_after"] = "no checkpoint"
            write_proof()
            print(
                f"{PREFIX} NOT STOCK: no checkpoint given and OPENFOLD3_OB0_CKPT is not set. Pass "
                "--inference-ckpt-path or --inference-ckpt-name, or set OPENFOLD3_OB0_CKPT.",
                file=sys.stderr,
                flush=True,
            )
            return EXIT_NOT_STOCK
        stock += ["--inference-ckpt-path", os.environ["OPENFOLD3_OB0_CKPT"]]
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
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"{PREFIX} Running the original code: run_openfold predict {' '.join(stock)} (runner yaml checksum "
            f"{(proof['runner_yaml_sha256'] or '-')[:8]}, det={proof['det']})",
            file=sys.stderr,
            flush=True,
        )
    else:
        print(f"{PREFIX} Running with --mode off.", file=sys.stderr, flush=True)
    # Import the `run_openfold` entry point.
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
    # Import `_autoload` for its side effects, in case the .pth file did not run it.
    from . import _autoload, own_folders  # noqa: F401

    try:
        if yml:
            proof["effective_precision"] = effective_precision(yml)
            proof["effective_eval_kernel_flags"] = effective_eval_kernel_flags(yml, ckpt)
            proof["use_tf32"] = next(
                (stock[i + 1] for i, x in enumerate(stock) if x == "--use_tf32" and i + 1 < len(stock)),
                "true (OpenFold3 default: torch.set_float32_matmul_precision('high'))",
            )
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(
                    f"{PREFIX} stock config: effective eval kernel flags "
                    f"{json.dumps(proof['effective_eval_kernel_flags'])} precision {proof['effective_precision']} "
                    f"use_tf32 {proof['use_tf32']}",
                    file=sys.stderr,
                    flush=True,
                )
    except Exception as e:  # noqa: BLE001
        proof["effective_eval_kernel_flags"] = f"unresolved: {type(e).__name__}: {e}"
    flags = proof.get("effective_eval_kernel_flags")
    # Fail early if DeepSpeed's DS4Sci evoformer op cannot be loaded.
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
    own_folders.install_in_stock()
    from . import templ_devices, turing

    templ_devices.install_in_stock()
    turing.install_in_stock()
    if fix_ids:  # Install requested upstream fixes after the environment check, before the model runs.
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
        # Recheck the loaded modules and import hooks.
        proof.update(_env.after_call(kit_dirs, det_exception, upstream_fix=bool(fix_ids)))
        out_dir = next(
            (stock[i + 1] for i, x in enumerate(stock) if x in ("--output-dir", "--output_dir") and i + 1 < len(stock)),
            None,
        )
        proof["n_cif"] = _manifest.count_structures(out_dir)
        from . import templ_census as _templ_census

        proof["templates_featurised"] = _templ_census.featurised()  # Template slot counts per item.
        proof["exit_code"] = rc
        proof["ok_after"] = bool(proof["after_ok"])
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
