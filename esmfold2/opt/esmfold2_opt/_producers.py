"""Check that the required opt_core modules are installed, without importing them."""

from __future__ import annotations

import os  # Keep imports light because this may run at interpreter start.
import sys

MIN_CORE = "0.5.18.1"
REQUIRED_PRODUCERS = (
    ("opt_core.autoload", "autoload.py"),
    ("opt_core.gates", "gates.py"),
    ("opt_core.home", "home.py"),
    ("opt_core.modes", "modes.py"),
    ("opt_core.report", "report.py"),
    ("opt_core.jit_cache", "jit_cache.py"),
    ("opt_core.kernels", os.path.join("kernels", "__init__.py")),
    ("opt_core.mem", os.path.join("mem", "__init__.py")),
    ("opt_core.mem.torch_alloc", os.path.join("mem", "torch_alloc.py")),
    ("opt_core.mem.graph_gate", os.path.join("mem", "graph_gate.py")),
    ("opt_core.mem.ngpu", os.path.join("mem", "ngpu.py")),
    ("opt_core.mem.patchset", os.path.join("mem", "patchset.py")),
    ("opt_core.mem.rowpair", os.path.join("mem", "rowpair", "__init__.py")),
    ("opt_core.mem.rowpair.launch", os.path.join("mem", "rowpair", "launch.py")),
    ("opt_core.mem.rowpair.evidence", os.path.join("mem", "rowpair", "evidence.py")),
    ("opt_core.mem.rowpair.rankdata", os.path.join("mem", "rowpair", "rankdata.py")),
    ("opt_core.arch", "arch.py"),
)
INSTALL_HINT = "pip install -e common/opt_core -e esmfold2/opt"
ENV_HOME = "ESMFOLD2_OPT_HOME"


def kit_anchor(default):
    h = os.environ.get(ENV_HOME)
    return os.path.join(h, "pyproject.toml") if h else default


def core_dir():
    mod = sys.modules.get("opt_core")
    if mod is not None:
        path = list(getattr(mod, "__path__", None) or [])
        return path[0] if path else None
    import importlib.util

    try:
        spec = importlib.util.find_spec("opt_core")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return list(spec.submodule_search_locations)[0]


def missing_producers():
    d = core_dir()
    if d is None:
        return ["opt_core"]
    return [name for name, rel in REQUIRED_PRODUCERS if not os.path.isfile(os.path.join(d, rel))]


def refusal():
    miss = missing_producers()
    if not miss:
        return None
    if miss == ["opt_core"]:
        return f"core_missing:opt_core (opt_core not found. Install it with: {INSTALL_HINT})"
    return (
        f"producer_missing:{','.join(miss)} (this package requires opt_core >= {MIN_CORE}, found {core_dir()}). "
        f"Install it with: {INSTALL_HINT}"
    )


def main() -> int:
    """Exit 3 if opt_core or a required module is missing."""
    why = refusal()
    if why:
        sys.stderr.write(f"[esmfold2-opt] NOT ACTIVE: {why}\n")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
