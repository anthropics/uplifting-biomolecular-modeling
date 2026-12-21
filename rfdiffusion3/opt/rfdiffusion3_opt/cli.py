"""Run RFdiffusion3 design with optional optimizations.

Usage:
    python -m rfdiffusion3_opt {design,check,warm} [--mode exact|fast|off] ...

`design` passes upstream's key=value settings through unchanged and writes opt_manifest.json next to
the outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional

from . import __version__, det as _det, modes, registry, settings
from ._emit import emit, emit_status
from . import report
from .report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE, PREFIX

COMMANDS = ("design", "check", "warm")
# Design flags handled by this CLI rather than upstream.
DESIGN_FLAGS = ("--mode", "--ckpt", "--det", "--allow-partial")
DESIGN_USAGE = (
    "rfdiffusion3-opt design [--mode exact|fast|off] [--ckpt FILE] [--det 0|1] [--allow-partial] [--] inputs=FILE "
    "out_dir=DIR [KEY=VALUE ...]"
)
ENV_MODE = "RFDIFFUSION3_OPT"
ENV_CKPT = "RFD3_CKPT"
ENV_STOCK_PYTHON = "RFDIFFUSION3_STOCK_PYTHON"
PROOF_FILENAME = "stock_env_proof.json"


def _err(msg: str) -> None:
    emit(msg if msg.startswith(PREFIX) else f"{PREFIX} {msg}")


def resolve_mode_arg(mode_arg: Optional[str]) -> str:
    """Return the mode from --mode, RFDIFFUSION3_OPT or the package default."""
    try:
        return modes.mode_of(mode_arg, os.environ.get(ENV_MODE))
    except modes.ModeError as e:
        raise ValueError(str(e)) from None


def ckpt_of(arg: Optional[str]) -> Optional[str]:
    return (os.environ.get(ENV_CKPT) if arg is None else arg) or None


def allow_partial_of(a) -> bool:
    """Return True if `--allow-partial` is passed or enabled in the environment."""
    return bool(getattr(a, "allow_partial", False)) or report.allow_partial_env()


def _add_allow_partial(p, what: str) -> None:
    p.add_argument("--allow-partial", action="store_true", dest="allow_partial", help=what)


def _add_mode(p) -> None:
    p.add_argument(
        "--mode",
        choices=list(modes.MODES),
        default=None,
        metavar="|".join(modes.MODES),
        help=(
            "fast is the fastest, exact can reproduce the original's designs, and off runs the original code "
            f"(default: ${ENV_MODE}, or fast)"
        ),
    )


def split_design_line(tokens: List[str]):
    """Split design arguments into (kit_flags, upstream_tokens, error)."""
    kit: List[str] = []
    ups: List[str] = []
    value_flags = ("--mode", "--ckpt", "--det")
    i, n = 0, len(tokens)
    while i < n:
        t = str(tokens[i])
        if t == "--":
            ups.extend(str(x) for x in tokens[i + 1 :])
            break
        if t.startswith("-") and "=" not in t.lstrip("-").split("=")[0] and not t[1:2].isdigit():
            name, eq, val = t.partition("=")
            if name in value_flags:
                if eq:
                    kit.extend([name, val])
                else:
                    if i + 1 >= n:
                        return kit, ups, f"argument {name}: expected one argument"
                    kit.extend([name, str(tokens[i + 1])])
                    i += 1
            elif name in ("--allow-partial", "-h", "--help") and not eq:
                kit.append(name)
            else:
                return (
                    kit,
                    ups,
                    (
                        f"unrecognized arguments: {t}. The options are {', '.join(DESIGN_FLAGS)}. Pass RFdiffusion3 "
                        "settings as KEY=VALUE, such as seed=101."
                    ),
                )
        else:
            ups.append(t)
        i += 1
    return kit, ups, None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rfdiffusion3-opt", description="Faster inference for RFdiffusion3.")
    sub = ap.add_subparsers(dest="command", metavar="|".join(COMMANDS))

    p = sub.add_parser(
        "design",
        usage=DESIGN_USAGE,
        help="generate designs",
        description=(
            "Generate designs. KEY=VALUE settings, such as n_batches=2 or seed=101, are passed to "
            "'rfd3 design' unchanged, as is everything after --. A summary of the run "
            "(opt_manifest.json) is saved with the designs."
        ),
    )
    _add_mode(p)
    p.add_argument(
        "--ckpt", default=None, help=f"the checkpoint to load, the same as ckpt_path=FILE (default: ${ENV_CKPT})"
    )
    p.add_argument(
        "--det",
        type=int,
        default=int(os.environ.get(_det.ENV_LEVEL) == "1"),
        choices=list(_det.LEVELS),
        help=(
            "1 uses deterministic algorithms in any mode, for repeatable results with the same seed (default: "
            f"${_det.ENV_LEVEL}, or 0)"
        ),
    )
    _add_allow_partial(p, "no longer needed")

    p = sub.add_parser("check", help="check the GPU and the installed software, without loading the model")
    _add_mode(p)
    p.add_argument("--json", action="store_true", help="print the full report as JSON")
    _add_allow_partial(p, "no longer needed")

    p = sub.add_parser("warm", help="test that the model loads, without generating designs")
    _add_mode(p)
    p.add_argument("--ckpt", default=None, help=f"the checkpoint to load (default: ${ENV_CKPT})")
    p.add_argument("--json", action="store_true", help="print the full report as JSON")
    _add_allow_partial(p, "no longer needed")
    return ap


def stock_command(python: str, proof_json: str, line_args: List[str], det: int = 0) -> List[str]:
    return [
        python, "-P", "-m", "rfdiffusion3_opt.stock_design", "--proof-json", proof_json,
        "--det", str(int(det)), "--", "design",
    ] + line_args


def stock_env(environ: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Return the environment for mode `off`, without the kit's optimization variables."""
    from . import registry, stack

    env = stack.stock_python_env(environ)
    env.setdefault("MODEL_OPT", registry.tree_home())
    return env


def _design_off(a, line_args: List[str], pins: dict) -> int:
    from . import manifest, registry, stack

    python = stack.stock_python()
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=f".{PROOF_FILENAME}") as proof_file:
        cmd = stock_command(python, proof_file.name, line_args, det=a.det)
        _err(f"mode off: running the original RFdiffusion3 with {python}")
        emit_status(f"{PREFIX} design mode=off det={a.det} stock interpreter={python} command={' '.join(cmd[4:])}")
        proc = subprocess.run(cmd, env=stock_env())
        proof = json.loads(proof_file.read() or "null")
    rep = {
        "active": False,
        "mode": "off",
        "env": {},
        "env_line": "none",
        "stock_python": python,
        "package_version": __version__,
        "det": (proof or {}).get("det", {"level": a.det}),
        "levers_planned": [],
        "levers_applied": [],
        "levers_fallback": [],
        "levers_unavailable": [],
        "partial": False,
        "partial_reason": None,
        "allow_partial": allow_partial_of(a),
        "interpreter": {
            "label": "pristine" if (proof or {}).get("ok") else "not-proven",
            "detail": "opt_manifest.json stock_env_proof",
            "python": python,
        },
    }
    if a.out_dir:
        manifest.write(
            a.out_dir,
            rep,
            settings=_settings_block(a, line_args),
            command=["rfd3", "design"] + line_args,
            argv=sys.argv,
            exit_code=proc.returncode,
            checkpoint=a.ckpt,
            spec=a.spec,
            pins=pins,
            stock_env_proof=proof,
            kernels=((proof or {}).get("after") or {}).get("kernels"),
        )
    if proc.returncode == 3 and proof is not None and not proof.get("ok"):
        _err("NOT STOCK: " + "; ".join(proof.get("reasons") or []))
        return EXIT_NOT_ACTIVE
    return proc.returncode


def _design_kit(a, mode: str, line_args: List[str], pins: dict) -> int:
    from . import ActivationError, _autoload, census, manifest, stack

    allow_partial = allow_partial_of(a)
    _autoload.disarm()  # Disable autoload so that only this activation applies.
    try:
        stack.activate(mode, strict=True, trigger="design", allow_partial=allow_partial, argv=line_args, det=a.det)
    except ActivationError:
        return EXIT_NOT_ACTIVE
    hook = stack.applied_hook()
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
    # Lightning's per-GPU workers don't see --mode or --det, so pass them as environment variables.
    if "devices_per_node" in settings.kv_of(line_args):
        os.environ[ENV_MODE], os.environ[_det.ENV_LEVEL] = mode, str(a.det)
    from .stock_design import run_stock  # Same upstream entry point, rfd3.cli:app, as mode `off`.

    emit_status(f"{PREFIX} design mode={mode} det={a.det} command=rfd3 design {' '.join(line_args)}")
    rc = run_stock(["design"] + line_args)
    if rc == 0 and not census.observer().engine_seen and modes.KIT_HOIST_MODULE not in sys.modules:
        # Return early to avoid overwriting a previous run's opt_manifest.json.
        _err("design: nothing to do, so no model was loaded")
        return rc
    if hook is not None and hook.applied is None:
        stack.report_applied()  # Mark the activation as partial if rfd3.model.hoist was never imported.
    stack.report_graph()
    stack.report_fzt()
    stack.report_init_chunk()
    stack.report_gather()
    rc = census.finish(rc)  # Warn if expected kernels were missing or fell back.
    v = report.verdict(rc, stack.status(), allow_partial)
    if a.out_dir:
        manifest.write(
            a.out_dir,
            stack.status(),
            settings=_settings_block(a, line_args),
            command=["rfd3", "design"] + line_args,
            argv=sys.argv,
            exit_code=v["exit_code"],
            checkpoint=a.ckpt,
            spec=a.spec,
            pins=pins,
            kernels=census.record(),
        )
    # Print the partial-activation message unless the import hook already printed it.
    if v["status"] == "partial" and not (hook is not None and hook.partial):
        _err(report.partial_line(v["partial_reason"]))
    return v["exit_code"]


def _settings_block(a, line_args) -> dict:
    """Return the manifest's `settings`: upstream overrides and the chosen code path."""
    own_keys = (settings.INPUTS_KEY, settings.OUT_DIR_KEY, settings.CKPT_KEY)
    return {
        "values": {k: v for k, v in settings.kv_of(line_args).items() if k not in own_keys},
        "route": getattr(a, "route", None),
    }


def cmd_design(a) -> int:
    from . import stack

    try:
        mode = resolve_mode_arg(a.mode)
        res = modes.resolve(mode)
    except ValueError as e:
        _err(f"NOT ACTIVE: {e}")
        return EXIT_USAGE
    tokens = [str(t) for t in a.upstream]
    kv = settings.kv_of(tokens)
    named = kv.get(settings.CKPT_KEY)
    if named is not None:  # An explicit ckpt_path= wins, and --ckpt must match it.
        if a.ckpt and registry.absolute(a.ckpt) != registry.absolute(named):
            _err(f"design: --ckpt {a.ckpt} and {settings.CKPT_KEY}={named} are different paths. Pass only one of them.")
            return EXIT_USAGE
        a.ckpt = named
    else:
        ckpt = ckpt_of(a.ckpt)
        if not ckpt:
            _err(
                f"design: no checkpoint given. Set {ENV_CKPT}, or pass --ckpt FILE or {settings.CKPT_KEY}=FILE. To "
                "download it, run: bash run.sh install --weights DIR"
            )
            return EXIT_USAGE
        a.ckpt = ckpt
        tokens.append(f"{settings.CKPT_KEY}={registry.absolute(ckpt)}")
    a.out_dir = None if kv.get(settings.OUT_DIR_KEY) == "null" else kv.get(settings.OUT_DIR_KEY)
    if a.out_dir and a.out_dir[0] == a.out_dir[-1] in "'\"":
        a.out_dir = a.out_dir[1:-1]  # Hydra removes these quotes.
    a.spec = kv.get(settings.INPUTS_KEY)
    line_args = settings.line(tokens)[2:]
    stack.warn_if_shared()
    a.route = modes.route_of("off" if stack.line_refusal(line_args, res.mode) else res.mode, line_args).name
    pins = stack.pins()
    if res.mode == "off":
        return _design_off(a, line_args, pins)
    return _design_kit(a, res.mode, line_args, pins)


def _stock_python_check() -> Optional[dict]:
    """Run stock/check_pins.py in the upstream interpreter if it differs from this one."""
    from . import registry, stack

    python = stack.stock_python()
    if os.path.abspath(python) == os.path.abspath(sys.executable):
        return None
    r = subprocess.run(
        [python, "-P", os.path.join(registry.tree_home(), "stock", "check_pins.py"), "--expect", "pristine", "--json"],
        env=stock_env(),
        capture_output=True,
        text=True,
    )
    try:
        d = json.loads(r.stdout)
    except ValueError:
        d = {"error": (r.stdout + r.stderr)[-400:]}
    d["python"], d["exit_code"] = python, r.returncode
    return d


TRIAL = """
import importlib.util
if importlib.util.find_spec("torch"):
    import torch
    try:
        from apex.normalization.fused_layer_norm import FusedRMSNorm as Norm
    except ImportError:
        from torch.nn import RMSNorm as Norm
    if torch.cuda.is_available():
        x = torch.ones(2, 8, 1, device="cuda")
        Norm(8).cuda()(x @ x.mT).sum().item()
"""


def _trial_error(python: str, env: Dict[str, str]) -> Optional[str]:
    """On an untested kind of GPU, or without a C compiler, try a few of the model's operations. Return any error."""
    from . import stack

    gpu = stack.gpu_info()
    if gpu and not (str(gpu["compute_cap"]).startswith(("8.", "9.")) and shutil.which(os.environ.get("CC", "gcc"))):
        r = subprocess.run([python, "-P", "-c", TRIAL], env=env, capture_output=True, text=True)
        if r.returncode and "out of memory" not in r.stderr and "busy or unavailable" not in r.stderr:
            return "\n".join(r.stderr.strip().splitlines()[-8:]) or f"exit code {r.returncode}"


def cmd_check(a) -> int:
    from . import stack

    try:
        mode = resolve_mode_arg(a.mode)
    except ValueError as e:
        _err(f"NOT ACTIVE: {e}")
        return EXIT_USAGE
    rep = stack.activate(mode, dry_run=True)
    not_a_mode = "env" not in rep
    rep["allow_partial"] = allow_partial_of(a)
    if rep.get("mode") == "off" and not not_a_mode:
        sp = _stock_python_check()
        if sp is None:
            interp = rep.get("interpreter") or {}
            sp = {
                "python": sys.executable,
                "pristine": interp.get("label") == "pristine",
                "exit_code": 0 if (rep.get("pins") or {}).get("ok") else 3,
                "bad": (rep.get("pins") or {}).get("notes") or [],
                "detail": interp.get("detail"),
            }
        details = "" if sp["exit_code"] == 0 else " Details: " + "; ".join(sp.get("bad") or [sp.get("error", "?")])
        if sp.get("pristine"):
            _err(f"mode off: found an unpatched RFdiffusion3 for {sp['python']}.{details}")
        else:
            _err(
                f"mode off: couldn't find an unpatched RFdiffusion3 for {sp['python']}. Set RFDIFFUSION3_STOCK_PYTHON "
                f"to a Python that has one (see STOCK.md).{details}"
            )
        rep["stock_interpreter"] = sp
        rep["trial_error"] = _trial_error(sp["python"], stock_env())
    elif not not_a_mode and not rep.get("findings"):
        rep["trial_error"] = _trial_error(sys.executable, stack.strip_env())
    if rep.get("trial_error"):
        advice = " If apex lacks code for this GPU, uninstall it." * ("no kernel image" in rep["trial_error"])
        _err(f"NOT ACTIVE: a small test on the GPU failed.{advice}\n{rep['trial_error']}")
    if a.json:
        print(json.dumps(rep, indent=1, default=str))
    if not_a_mode:
        return EXIT_USAGE
    if rep.get("trial_error"):
        return EXIT_NOT_ACTIVE
    if rep.get("mode") == "off":
        sp = rep["stock_interpreter"]
        # Mode `off` requires an unmodified upstream install. Pin mismatches are only reported.
        return EXIT_OK if sp.get("pristine") else EXIT_NOT_ACTIVE
    return EXIT_OK if not rep.get("findings") else EXIT_NOT_ACTIVE


def cmd_warm(a) -> int:
    from . import stack, warm

    try:
        mode = resolve_mode_arg(a.mode)
        modes.resolve(mode)
    except ValueError as e:
        _err(f"NOT ACTIVE: {e}")
        return EXIT_USAGE
    ckpt = ckpt_of(a.ckpt)
    python = stack.stock_python() if mode == "off" else sys.executable
    allow_partial = allow_partial_of(a)
    res = warm.run(mode, ckpt or "", python=python, allow_partial=allow_partial)
    _err(warm.summary_line(res))
    if res.get("partial"):
        _err(report.partial_line(res.get("partial_reason")))
    if a.json:
        print(json.dumps(res, indent=1, default=str))
    if res.get("error") == "CheckpointMissing":
        return EXIT_USAGE
    if res.get("error") in ("NotActive", "NotStock"):
        return EXIT_NOT_ACTIVE
    return EXIT_OK if res["status"] == "PASS" else EXIT_FAIL


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "design":
        kit, upstream, err = split_design_line(argv[1:])
        if err:
            emit(f"usage: {DESIGN_USAGE}")
            emit(f"{ap.prog} design: error: {err}")
            return EXIT_USAGE
        a = ap.parse_args(["design"] + kit)
        a.upstream = upstream
        return cmd_design(a)
    if "--" in argv:
        _err(f"unexpected arguments after --: {argv[argv.index('--') + 1 :]}. Only the design command accepts them.")
        return EXIT_USAGE
    a = ap.parse_args(argv)
    if a.command is None:
        ap.print_help()
        return EXIT_USAGE
    return {"design": cmd_design, "check": cmd_check, "warm": cmd_warm}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
