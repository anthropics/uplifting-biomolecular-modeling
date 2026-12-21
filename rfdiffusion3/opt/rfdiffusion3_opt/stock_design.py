"""Run upstream's `rfd3 design` for mode `off`.

Before importing torch or rfd3, check that no kit environment variable, import hook or module is
active and that rfd3 is unpatched. Otherwise exit with code 3.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Iterable, List, Optional

from ._autoload import TAG
from ._emit import emit, emit_status
from .registry import check_pins_module as _check_pins, pins as _pins

PREFIX = f"[{TAG} stock]"
EXIT_NOT_STOCK = 3  # Matches the package's EXIT_NOT_ACTIVE.
KIT_MODULES = ("rfd3.model.hoist", "rfd3.model.cudagraph_sampler")  # Modules the kit adds to rfd3.
STOCK_ENTRY = ("rfd3.cli", "app")


def _finder_armed() -> bool:
    from opt_core.stock_proof import armed_finders

    return bool(armed_finders())


GATE_CORE_MODULES = ("opt_core.gates", "opt_core.modes", "opt_core.report")


def _core_extra(extra_allowed: Iterable[str] = ()) -> list:
    from opt_core.stock_proof import CORE_ALLOWED_IN_STOCK, core_modules_loaded

    return core_modules_loaded(allowed=tuple(CORE_ALLOWED_IN_STOCK) + tuple(extra_allowed))


def env_proof(environ=None, forbidden: Optional[Iterable[str]] = None, core_allowed: Iterable[str] = ()) -> dict:
    """Check, before torch or rfd3 is imported, that no kit code is active and rfd3 is unpatched."""
    environ = os.environ if environ is None else environ
    pins = _pins()
    # Kit variables listed in `must_be_absent` are forbidden. Upstream's are allowed and logged.
    names = list(forbidden) if forbidden is not None else list(pins["stock_environment"]["must_be_absent"])
    present = sorted(k for k in names if k in environ)
    upstream_env = {k: environ[k] for k in pins["stock_environment"].get("upstream_switches_unset", []) if k in environ}
    kit_loaded = sorted(m for m in sys.modules if m in KIT_MODULES)
    cp = _check_pins()
    notes, detail = cp.check(pins, "pristine")
    tree_ok = bool(detail.get("site")) and bool(detail.get("pristine"))
    proof = {
        "python": sys.executable,
        "python_version": ".".join(str(x) for x in sys.version_info[:3]),
        "forbidden_names_checked": names,
        "forbidden_present": present,
        "autoload_finder_armed": _finder_armed(),
        "kit_modules_loaded": kit_loaded,
        "core_modules_loaded": _core_extra(core_allowed),
        "torch_imported": "torch" in sys.modules,
        "rfd3_imported": any(m == "rfd3" or m.startswith("rfd3.") for m in sys.modules),
        "pins": {
            "notes": notes,
            "distribution": detail.get("distribution"),
            "site": detail.get("site"),
            "files": detail.get("files"),
            "pristine": detail.get("pristine"),
            "stack": detail.get("stack"),
            "pinned_stack": detail.get("pinned_stack"),
        },
        "rfdiffusion3_opt_env": environ.get("RFDIFFUSION3_OPT"),
        "upstream_env": upstream_env,
    }
    proof["ok"] = (
        not present
        and not proof["autoload_finder_armed"]
        and not kit_loaded
        and not proof["core_modules_loaded"]
        and not proof["torch_imported"]
        and tree_ok
    )
    reasons = []
    if present:
        reasons.append(f"these environment variables must be unset: {', '.join(present)}")
    if proof["autoload_finder_armed"]:
        reasons.append("a mode was already selected when Python started (check RFDIFFUSION3_OPT)")
    if kit_loaded:
        reasons.append(f"the kit's modules are already imported: {', '.join(kit_loaded)}")
    if proof["core_modules_loaded"]:
        reasons.append(f"opt_core modules are already imported: {', '.join(proof['core_modules_loaded'])}")
    if proof["torch_imported"]:
        reasons.append("torch was imported too early, possibly by a startup script")
    if not detail.get("site"):
        reasons.append("RFdiffusion3 (the rfd3 package) is not installed")
    elif not detail.get("pristine"):
        files = detail.get("files") or {}
        reasons.append(
            "RFdiffusion3 has been patched or modified: "
            + ", ".join(
                f"{k}={v}"
                for k, v in sorted(files.items())
                if k.startswith("rfd3/")
                and v != "stock"
                and not (v == "absent" and k in pins["kit_new_files_absent_in_stock"])
            )
        )
    proof["reasons"] = reasons
    return proof


def stock_line(proof: dict) -> str:
    """Return the summary line logged when the check passes."""
    d = proof["pins"]["distribution"] or {}
    ups = ",".join(f"{k}={v}" for k, v in sorted((proof.get("upstream_env") or {}).items())) or "none"
    det = (proof.get("det") or {}).get("level", 0)
    return (
        f"{PREFIX} STOCK rc-foundry={d.get('version')} tree=pristine python={proof['python']} "
        f"forbidden_absent={len(proof['forbidden_names_checked'])} upstream_env={ups} det={det}"
    )


def pins_note_lines(proof: dict) -> List[str]:
    return [f"{PREFIX} PINS {n}" for n in (proof.get("pins") or {}).get("notes") or []]


def not_stock_line(proof: dict) -> str:
    return (
        f"{PREFIX} NOT STOCK: "
        + "; ".join(proof["reasons"])
        + ". Set RFDIFFUSION3_STOCK_PYTHON to a Python that has an unpatched RFdiffusion3 (see STOCK.md)."
    )


def write_proof(path: str, proof: dict) -> None:
    # Fail if `path` is a symlink.
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(proof, indent=1, default=str) + "\n")


def run_stock(args: List[str]) -> int:
    """Run upstream's `rfd3` entry point with `args` and return its exit code."""
    import importlib

    mod = importlib.import_module(STOCK_ENTRY[0])
    app = getattr(mod, STOCK_ENTRY[1])
    sys.argv = ["rfd3"] + list(args)
    try:
        app()
    except SystemExit as e:
        code = e.code
        return 0 if code is None else (code if isinstance(code, int) else 1)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    from ._autoload import core_gate

    core_gate()  # Check opt_core's version before importing it.
    from . import det as _det

    argv = list(sys.argv[1:] if argv is None else argv)
    proof_json, det_level = None, _det.level_from_env()
    # Unset inherited determinism variables, which are set again after the env_proof() check.
    for name in _det.env_before_torch(det_level):
        os.environ.pop(name, None)
    if "--proof-json" in argv:
        i = argv.index("--proof-json")
        proof_json = argv[i + 1]
        del argv[i : i + 2]
    if "--det" in argv[: max(argv.index("--"), 0) if "--" in argv else len(argv)]:
        i = argv.index("--det")
        det_level = _det.level(argv[i + 1])
        del argv[i : i + 2]
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv or argv[0] != "design":
        emit(
            f"{PREFIX} usage: python -I -m rfdiffusion3_opt.stock_design [--proof-json <file>] [--det 0|1] -- "
            "design <rfd3 design arguments>"
        )
        return 2
    proof = env_proof()
    proof["det"] = {"level": det_level}
    if proof_json:
        write_proof(proof_json, proof)
    for note in pins_note_lines(proof):
        emit(note)
    if not proof["ok"]:
        emit(not_stock_line(proof))
        return EXIT_NOT_STOCK
    if det_level:
        os.environ[_det.ENV_LEVEL] = "1"  # Lightning launches other GPU processes without --det.
        # Apply deterministic settings after the check and before upstream is imported.
        proof["det"] = _det.apply(det_level)
        if proof_json:
            write_proof(proof_json, proof)
    emit_status(stock_line(proof))
    from . import census
    from .routes import route_of

    census.observe(route_of("off", argv[1:]).name, "off", argv[1:])
    rc = run_stock(argv)
    rc = census.finish(rc)  # Returns upstream's exit code unchanged.
    if proof_json:
        proof["after"] = {
            "exit_code": rc,
            "kit_modules_loaded": sorted(m for m in sys.modules if m in KIT_MODULES),
            "forbidden_present": sorted(k for k in proof["forbidden_names_checked"] if k in os.environ),
            "kernels": census.record(),
        }
        write_proof(proof_json, proof)
    return rc


if __name__ == "__main__":
    sys.exit(main())
