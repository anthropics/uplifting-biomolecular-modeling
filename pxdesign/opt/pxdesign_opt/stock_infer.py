"""Run upstream PXDesign without the kit's optimizations, for mode `off`."""

from . import TAG, core_gate

core_gate()  # Check for a missing or mismatched opt_core before importing from it.

import argparse  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from typing import Optional  # noqa: E402

from opt_core import stock_proof  # noqa: E402

from . import det as _det  # noqa: E402
from . import infer_loop, options, outputs, stamps  # noqa: E402

PREFIX = f"[{TAG} stock]"
PROG = "python -m pxdesign_opt.stock_infer"
KIT_MODULE_PREFIXES = ("pxd_hoisting",)  # Must match registry.KIT_MODULE_PREFIXES, which is not imported here.
LEVER_MODULES = ("pxd_hoisting.hoist", "pxdesign_opt.stack")
ROUTES = {0: "cli", 1: "inprocess"}
EXIT_NOT_STOCK = 3  # Environment not clean, or a kit module was loaded. Must equal report.EXIT_NOT_ACTIVE.
EXIT_INCOMPLETE = 1  # Upstream succeeded but designs are missing. Must equal report.EXIT_FAIL.
CONSOLE_SCRIPT, CONSOLE_ENTRY = "pxdesign", "pxdesign.runner.cli:cli"


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n\n")[0])
    ap.add_argument("--tree", required=True, help="Path to the pxdesign/ directory, which contains stock/PINS.json.")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ckpt_dir", default=None, help=f"Checkpoint directory. Default: ${infer_loop.CKPT_ENV}.")
    options.add_arguments(ap)
    ap.add_argument(
        "--det",
        type=int,
        choices=_det.LEVELS,
        default=0,
        help=(
            "Determinism level. 0 runs the pxdesign console script (route cli), 1 runs deterministically in this "
            "process (route inprocess). Default: 0."
        ),
    )
    ap.add_argument("--proof-json", default=None)
    ap.add_argument(
        "--extra", nargs=argparse.REMAINDER, default=[], help="Additional arguments passed unchanged to pxdesign infer."
    )
    return ap


def parse_args(argv=None):
    return _parser().parse_args(argv)


def kit_dirs(tree: str) -> list:
    """Return the kit directories that an upstream-only run must not import from.

    Keep this list in sync with stack.kit_dirs().
    """
    return [os.path.join(tree, "opt", "forward")]


def proof_inputs(tree: str, pins: dict, det: int) -> dict:
    se = pins["stock_environment"]
    return {
        "env_absent": list(se["must_be_absent_prefixes"]),
        "kit_dirs": kit_dirs(tree),
        "module_prefixes": list(KIT_MODULE_PREFIXES),
        "det_exception": ({"env": dict(_det.RECIPE_ENV), "pythonpath": []} if det else None),
    }


def env_proof(tree: str, pins: dict, det: int, proof_path: Optional[str] = None) -> dict:
    """Exit if the kit's optimizations or settings are present, or torch is already imported.

    LAYERNORM_TYPE is upstream's own setting, so it is recorded but not checked.
    """
    inputs = proof_inputs(tree, pins, det)
    ln_found = os.environ.get(options.LAYERNORM_ENV)
    p = stock_proof.env_proof(**inputs)
    allowed = set(pins["stock_environment"].get("allowed_exceptions", []))
    recipe_var = list(_det.RECIPE_ENV)[0]
    env_bad = [k for k in p["forbidden_present"] if k not in allowed]
    if not det and recipe_var in os.environ:
        env_bad.append(f"{recipe_var} (set, but --det 0)")
    violations = {
        "env": env_bad,
        "modules": list(p["kit_modules_loaded"]) + list(p["core_modules_loaded"]),
        "sys_path": list(p["kit_dirs_on_path"]),
        "autoload_finder": bool(p["autoload_armed"]),
        "torch_loaded": bool(p["torch_loaded_before_proof"]),
        "kit_sitecustomize": p["kit_sitecustomize"],
        "det_exception": list((p.get("det_exception") or {}).get("deviations") or []),
    }
    proof = dict(
        p,
        forbidden_prefixes=inputs["env_absent"],
        allowed_exceptions=sorted(allowed),
        violations=violations,
        pxdesign_opt_env=os.environ.get("PXDESIGN_OPT"),
        layernorm_env=ln_found if ln_found not in (None, "") else stamps.ABSENT,
        env={
            k: os.environ.get(k)
            for k in (
                "LAYERNORM_TYPE",
                "PROTENIX_DATA_ROOT_DIR",
                "TORCH_EXTENSIONS_DIR",
                "CUDA_VISIBLE_DEVICES",
                "CUBLAS_WORKSPACE_CONFIG",
                infer_loop.CKPT_ENV,
                "PYTORCH_CUDA_ALLOC_CONF",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
                "NVIDIA_TF32_OVERRIDE",
            )
        },
    )
    proof["clean"] = not (
        env_bad
        or violations["modules"]
        or violations["sys_path"]
        or violations["autoload_finder"]
        or violations["torch_loaded"]
        or violations["kit_sitecustomize"]
        or violations["det_exception"]
    )
    if not proof["clean"]:
        print(
            f"{PREFIX} environment not clean: { {k: v for k, v in violations.items() if v} }",
            file=sys.stderr,
            flush=True,
        )
        if proof_path:
            stock_proof.write_proof(proof_path, dict(proof, det=int(det), exit_code=EXIT_NOT_STOCK))
        raise SystemExit(EXIT_NOT_STOCK)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        log(f"ENV-CLEAN {stock_proof.clean_sentence(p)} det={det}")
    return proof


def log(msg: str) -> None:
    stamps.emit(f"{PREFIX} {msg}")


def cli_child_command(argv, *, exe: Optional[str] = None) -> list:
    return [exe or CONSOLE_SCRIPT, "infer", *argv]


def cli_child_env(environ=None) -> dict:
    return dict(os.environ if environ is None else environ)


def chunk_in_effect(extra, pins: dict):
    """Return the diffusion chunk size that the upstream subprocess will use.

    The default follows upstream's configs/configs_base.py:60-62.
    """
    v = stamps.option_value(extra, "sample_diffusion_chunk_size")
    return v if v is not None else pins["cli_defaults"].get("sample_diffusion_chunk_size")


def run(a) -> int:
    t0 = time.perf_counter()
    tree = os.path.abspath(a.tree)
    pins = options.read_pins(os.path.join(tree, "stock", "PINS.json"))
    route = ROUTES[int(a.det)]
    pj = a.proof_json or os.path.join(a.out_dir, outputs.STOCK_PROOF_NAME)
    proof = env_proof(tree, pins, a.det, proof_path=pj)  # Must run before torch is imported.
    proof.update(det=int(a.det), route=route)
    ckpt_dir = a.ckpt_dir or os.environ.get(infer_loop.CKPT_ENV)
    # Check that the weights and CCD cache are present.
    proof["preflight"] = infer_loop.preflight(pins, ckpt_dir, a.out_dir, stamps.option_value(a.extra, "model_name"))
    st = options.from_args(a, pins=pins)
    # The console script applies its own defaults, which the user may have edited.
    counted = [] if "N_sample" in st.given else ["--N_sample", st.values["N_sample"]]  # The output check expects this.
    flags = (st.argv(), st.seeds_arg()) if a.det else (counted + options.given_argv(st), None)
    argv = infer_loop.upstream_argv(a.tasks, a.out_dir, ckpt_dir, *flags, a.extra)
    n_seeds = len(st.seeds) or 1  # Without --seeds, upstream derives one seed from the clock.
    proof.update(options=st.as_dict(), upstream_argv=argv, python=sys.version.split()[0])
    os.makedirs(a.out_dir, exist_ok=True)
    existed = outputs.dumped_pairs(a.out_dir)
    rc = 0
    sm = proof.setdefault("stamps", {})
    try:
        if route == "cli":
            exe = shutil.which(CONSOLE_SCRIPT)
            if not exe:
                print(
                    f"{PREFIX} the PXDesign console script `{CONSOLE_SCRIPT}` was not found on PATH "
                    f"(entry point {CONSOLE_ENTRY})",
                    file=sys.stderr,
                )
                return 2
            cmd = cli_child_command(argv, exe=exe)
            proof["command"] = cmd
            n_tasks, n_sample = outputs.n_tasks_of(a.tasks), int(st.values["N_sample"])
            chunk = chunk_in_effect(a.extra, pins)
            # The child picks its LayerNorm class from this environment at import, as in primitives.py:49-51.
            ln_kind, ln_class, ln_env = stamps.layernorm_of_env(os.environ)
            kernels = stamps.kernels_facts(
                layernorm_kind=ln_kind,
                ds4sci=stamps.truthy(
                    stamps.option_value(a.extra, "use_deepspeed_evo_attention")
                    or pins["cli_defaults"].get("use_deepspeed_evo_attention", False)
                ),
                source="caller_process",
            )
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                log(stamps.kernels(kernels))
            sm.update(
                batch=stamps.batch_facts(n_sample, chunk, n_tasks, n_seeds),
                layernorm={"kind": ln_kind, "class": ln_class, "source": "env", "env": ln_env},
                kernels=kernels,
            )
            log(f"exec {' '.join(cmd)}")
            from opt_core.process import sigterm_on_parent_exit

            rc = subprocess.call(cmd, env=cli_child_env(), preexec_fn=sigterm_on_parent_exit())
            proof["seeding"] = "upstream: seed_everything(seed, deterministic=False) (runner/inference.py:236)"
        else:
            _det.apply_env(a.det)
            res = infer_loop.run(argv, list(st.seeds), a.det, log=log)
            sm.update(infer_loop.split_stamps(res))
            proof["run"] = res
    except SystemExit as e:
        rc = int(e.code) if isinstance(e.code, int) else 1
        raise
    except BaseException as e:  # noqa: BLE001
        rc = 1
        proof["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        ln = sm.get("layernorm") or dict(
            zip(("kind", "class", "env"), stamps.layernorm_of_env(os.environ)), source="env"
        )
        proof.update(layernorm_class=ln["class"], layernorm_kind=ln["kind"], layernorm_source=ln["source"])
        proof.update(stock_proof.after_call_check(kit_dirs(tree), KIT_MODULE_PREFIXES, lever_modules=LEVER_MODULES))
        proof.update(
            exit_code=rc,
            wall_s=round(time.perf_counter() - t0, 2),
            outputs=outputs.summarize(
                a.out_dir,
                a.tasks,
                (proof.get("run") or {}).get("seeds") or list(st.seeds),
                int(st.values["N_sample"]),
                existed,
            ),
        )
        stock_proof.write_proof(pj, proof)
        o = proof["outputs"]
        if (
            rc
            or not o["complete"]
            or proof.get("kit_modules_loaded_after")
            or os.environ.get("MODEL_OPT_VERBOSE") == "1"
        ):
            log(
                f"{'DONE' if rc == 0 and o['complete'] else 'INCOMPLETE'} route={route} det={a.det} "
                f"designs={o['n_designs']}/{o['expected']} rc={rc} out_dir={a.out_dir} "
                f"kit_modules_after={','.join(proof.get('kit_modules_loaded_after') or []) or 'none'} "
                f"scope={o.get('scope')}"
            )
    if proof.get("kit_modules_loaded_after"):
        return rc or EXIT_NOT_STOCK
    return rc if proof["outputs"]["complete"] else (rc or EXIT_INCOMPLETE)


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
