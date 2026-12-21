"""Check that opt_core and the opt_core modules this package imports are installed.

Entry points call `refuse_if_missing` before importing the rest of the package. Do not import
opt_core at module level, so the check can run without it.
"""

import importlib
import importlib.util
import sys

from ._core_gate import PIN_TABLE, find_pyproject, read_table

PREFIX = "[protenix-v1-opt]"  # Must match report.PREFIX.
EXIT_NOT_ACTIVE = 3  # Must match report.EXIT_NOT_ACTIVE.


def pinned_core_line(anchor=__file__):
    """Return the opt_core version pinned in opt/pyproject.toml, or None."""
    pp = find_pyproject(anchor)
    version = (read_table(pp, "tool." + PIN_TABLE) or {}).get("version") if pp else None
    return str(version) if version else None


MIN_CORE = pinned_core_line()
PIN_UNREADABLE = "(version unknown: no opt/pyproject.toml with [tool.opt_core] found)"
CORE = "opt_core"
REQUIRED_PRODUCERS = (
    "opt_core", "opt_core.attn", "opt_core.attn.pair_fused", "opt_core.cli", "opt_core.gates", "opt_core.home",
    "opt_core.kernels", "opt_core.oom", "opt_core.report", "opt_core.trimul", "opt_core.autoload", "opt_core.changes",
    "opt_core.process", "opt_core.lost", "opt_core.mem.torch_alloc", "opt_core.mem.budget", "opt_core.servers",
    "opt_core.stock_proof", "opt_core.mem", "opt_core.mem.ngpu", "opt_core.mem.rowpair", "opt_core.mem.rowpair.bcast",
    "opt_core.mem.rowpair.census", "opt_core.mem.rowpair.confidence", "opt_core.mem.rowpair.diffusion",
    "opt_core.mem.rowpair.dist", "opt_core.mem.rowpair.evidence", "opt_core.mem.rowpair.heads",
    "opt_core.mem.rowpair.launch", "opt_core.mem.rowpair.msa", "opt_core.mem.rowpair.msa_host",
    "opt_core.mem.rowpair.pairstack", "opt_core.mem.rowpair.rankdata", "opt_core.mem.rowpair.shard",
    "opt_core.mem.rowpair.template", "opt_core.mem.rowpair.transition", "opt_core.mem.rowpair.triatt",
    "opt_core.mem.rowpair.trimul", "opt_core.mem.rowpair.trimul_fused", "opt_core.mem.rowpair.trunk",
    "opt_core.weights_folder", "opt_core.like_ions", "opt_core.clashes", "opt_core.modes", "opt_core.mem.registry",
    "opt_core.mem.record", "opt_core.mem.compose", "opt_core.mem.chunk", "opt_core.mem.ckpt", "opt_core.mem.allocator",
    "opt_core.ion_entries", "opt_core.few_tokens", "opt_core.stray_atoms", "opt_core.jit_cache",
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
    except Exception:
        return False


def missing_producers(names=REQUIRED_PRODUCERS) -> list:
    if not _importable(CORE) or not _core_present():
        return [CORE]
    return [n for n in names if n != CORE and not _importable(n)]


def refusal_line(missing) -> str:
    kind = "core_missing" if list(missing) == [CORE] else "producer_missing"
    return (
        f"{PREFIX} NOT ACTIVE: reason={kind}:{','.join(missing)} (requires {CORE} >= {MIN_CORE or PIN_UNREADABLE}, "
        f"see opt/pyproject.toml [tool.{CORE}]. Install common/{CORE} from this release: pip install -e common/{CORE} "
        f"-e opt); exit {EXIT_NOT_ACTIVE}"
    )


def refuse_if_missing(stream=None, exit=sys.exit):
    missing = missing_producers()
    if missing:
        print(refusal_line(missing), file=stream or sys.stderr, flush=True)
        exit(EXIT_NOT_ACTIVE)
    return None


if __name__ == "__main__":
    from ._core_gate import gate

    gate(__file__, tag=PREFIX.strip("[]"))
    refuse_if_missing()
    sys.exit(0)
