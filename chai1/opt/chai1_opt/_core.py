"""Locate opt_core and check that it meets this kit's pinned minimum version."""

import importlib.util
import os
import sys

PYPROJECT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml")

# opt_core modules that this package imports.
REQUIRED_PRODUCERS = (
    "opt_core.counters",
    "opt_core.gates",
    "opt_core.kernels.ln",
    "opt_core.kernels.triattn",
    "opt_core.lost",
    "opt_core.mem",
    "opt_core.mem.chunk",
    "opt_core.mem.ckpt",
    "opt_core.mem.compose",
    "opt_core.mem.ngpu",
    "opt_core.mem.record",
    "opt_core.mem.registry",
    "opt_core.mem.torch_alloc",
    "opt_core.modes",
    "opt_core.oom",
    "opt_core.precision.policy",
    "opt_core.process",
    "opt_core.report",
    "opt_core.servers",
    "opt_core.stock_proof",
    "opt_core.trimul",
)


def tree_core_dir() -> str:
    """Return the opt_core directory pinned in pyproject.toml."""
    ensure_importable()
    from opt_core.gates import core_pin

    return core_pin(PYPROJECT)["abs_path"]


def _pin_path_import_free() -> str:
    for ln in open(PYPROJECT, "r", encoding="utf-8"):
        if ln.strip().startswith("path") and "=" in ln:
            return os.path.normpath(
                os.path.join(os.path.dirname(PYPROJECT), ln.split("=", 1)[1].strip().strip('"').strip("'"))
            )
    raise ValueError(f"{PYPROJECT}: [tool.opt_core] path missing")


def ensure_importable() -> str:
    """Make opt_core importable, adding the path in pyproject.toml to sys.path if not installed."""
    if importlib.util.find_spec("opt_core") is not None:
        return "installed"
    d = _pin_path_import_free()
    if os.path.isdir(os.path.join(d, "opt_core")):
        if d not in sys.path:
            sys.path.append(d)
        importlib.invalidate_caches()
        if importlib.util.find_spec("opt_core") is not None:
            return f"tree:{d}"
    raise ImportError(
        f"opt_core is not installed and not found at the configured path {d} (install it with: pip install -e "
        "<checkout>/common/opt_core)"
    )


TAG = "chai1-opt"


def core_gate(stream=None) -> dict:
    """Check that opt_core meets the minimum version set in pyproject.toml."""
    try:
        ensure_importable()
    except ImportError:
        pass
    from ._core_gate import gate

    return gate(PYPROJECT, tag=TAG, stream=stream)


def entry_gate() -> dict:
    """Run the opt_core checks at the start of an entry point."""
    facts = core_gate()
    refusal = producers_refusal()
    if refusal is not None:
        sys.stderr.write(f"[{TAG}] NOT ACTIVE: {refusal}\n")
        sys.stderr.flush()
        raise SystemExit(3)
    return facts


def missing_producers() -> list:
    """Return required modules missing from opt_core, checked without importing it."""
    ensure_importable()
    spec = importlib.util.find_spec("opt_core")
    roots = list(spec.submodule_search_locations or []) if spec is not None else []
    if not roots:
        return list(REQUIRED_PRODUCERS)
    missing = []
    for name in REQUIRED_PRODUCERS:
        parts = name.split(".")[1:]
        found = False
        for root in roots:
            base = os.path.join(root, *parts) if parts else root
            if (parts and os.path.isfile(base + ".py")) or os.path.isfile(os.path.join(base, "__init__.py")):
                found = True
                break
        if not found:
            missing.append(name)
    return missing


def producers_refusal():
    try:
        missing = missing_producers()
    except ImportError as e:
        return f"reason=core_missing:opt_core ({e})"
    if not missing:
        return None
    spec = importlib.util.find_spec("opt_core")
    where = (list(spec.submodule_search_locations or [None]) or [None])[0] if spec is not None else None
    version = "?"
    try:
        for ln in open(os.path.join(where, "__init__.py"), "r", encoding="utf-8"):
            if ln.startswith("__version__"):
                version = ln.split("=", 1)[1].strip().strip('"').strip("'")
                break
    except (OSError, TypeError):
        pass
    return (
        f"reason=producer_missing:{','.join(missing)} (opt_core {version} at {where} is missing required modules and "
        "may be too old. Install the version required in opt/pyproject.toml [tool.opt_core]: pip install -e "
        "<checkout>/common/opt_core)"
    )
