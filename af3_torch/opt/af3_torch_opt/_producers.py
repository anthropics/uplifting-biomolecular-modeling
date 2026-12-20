"""Check that the opt_core modules this package needs are installed.

Entry points call `refuse_if_missing`, so a missing opt_core module exits with code 3 instead of a
traceback. Import only the standard library here.
"""

import importlib
import importlib.util
import os
import sys

PREFIX = "[af3-torch-opt]"  # Must match `report.PREFIX`.
EXIT_NOT_ACTIVE = 3  # Must match opt_core.report.EXIT_NOT_ACTIVE.


def _pinned_core_version() -> str:
    """Return the opt_core version pinned in opt/pyproject.toml, or "?"."""
    try:
        with open(
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml"),
            encoding="utf-8",
        ) as f:
            text = f.read()
        block = text.split("[tool.opt_core]", 1)[1]
        for line in block.splitlines():
            if line.strip().startswith("version") and "=" in line:
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    except (OSError, IndexError):
        pass
    return "?"


MIN_CORE = _pinned_core_version()
CORE = "opt_core"
ENV_MODE = "AF3_TORCH_OPT"
REQUIRED_PRODUCERS = (  # Every opt_core module that this package imports.
    "opt_core",
    "opt_core.arch",
    "opt_core.cli",
    "opt_core.gates",
    "opt_core.home",
    "opt_core.kernels",
    "opt_core.modes",
    "opt_core.oom",
    "opt_core.process",
    "opt_core.report",
    "opt_core.shape_policy",
    "opt_core.stock_proof",
    "opt_core.mem",
    "opt_core.mem.ngpu",
    "opt_core.mem.torch_alloc",
    "opt_core.mem.rowpair",
    "opt_core.mem.rowpair.bcast",
    "opt_core.mem.rowpair.census",
    "opt_core.mem.rowpair.confidence",
    "opt_core.mem.rowpair.diffusion",
    "opt_core.mem.rowpair.dist",
    "opt_core.mem.rowpair.evidence",
    "opt_core.mem.rowpair.heads",
    "opt_core.mem.rowpair.launch",
    "opt_core.mem.rowpair.msa",
    "opt_core.mem.rowpair.pairstack",
    "opt_core.mem.rowpair.shard",
    "opt_core.mem.rowpair.template",
    "opt_core.mem.rowpair.transition",
    "opt_core.mem.rowpair.triatt",
    "opt_core.mem.rowpair.trimul",
    "opt_core.mem.rowpair.trimul_fused",
    "opt_core.mem.rowpair.trunk",
)


def _importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _core_present() -> bool:
    try:
        importlib.import_module(CORE)
        return True
    except Exception:  # noqa: BLE001
        return False


def missing_producers(names=REQUIRED_PRODUCERS) -> list:
    """Return the required modules that cannot be found."""
    if not _importable(CORE) or not _core_present():
        return [CORE]
    return [n for n in names if n != CORE and not _importable(n)]


def mode_word(argv=None, environ=None) -> str:
    """Return the mode from --mode, else $AF3_TORCH_OPT, else "none"."""
    argv = sys.argv if argv is None else list(argv)
    environ = os.environ if environ is None else environ
    mode = (environ.get(ENV_MODE) or "").strip() or None
    for i, a in enumerate(argv):
        if a == "--mode" and i + 1 < len(argv):
            mode = argv[i + 1]
        elif isinstance(a, str) and a.startswith("--mode="):
            mode = a.split("=", 1)[1]
    return mode if mode is not None else "none"


def refusal_line(missing, mode: str = "none") -> str:
    kind = "core_missing" if list(missing) == [CORE] else "producer_missing"
    return (
        f"{PREFIX} NOT ACTIVE mode={mode} reason={kind}:{','.join(missing)} — this package requires {CORE} >= "
        f"{MIN_CORE}. Install it from the af3_torch directory with: pip install -e ../common/{CORE} -e opt"
    )


def refuse_if_missing(stream=None, exit=sys.exit, argv=None, environ=None):
    missing = missing_producers()
    if missing:
        print(refusal_line(missing, mode_word(argv, environ)), file=stream or sys.stderr, flush=True)
        try:
            sys.stdout.flush()
        except Exception:  # noqa: BLE001
            pass
        exit(EXIT_NOT_ACTIVE)
    return None
