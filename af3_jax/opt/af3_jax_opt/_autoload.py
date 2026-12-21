"""Startup hook that exits if alphafold3 is imported while AF3_JAX_OPT is set and not `off`.

AF3_JAX_OPT takes effect only through run.sh or af3-jax-opt. The hook also rejects unknown
AF3_JAX_* variables.
"""

from __future__ import annotations

import os
import sys

ENV_MODE = "AF3_JAX_OPT"
# Must match `stack.ENV_PREFIX` and `stack.DECLARED_ENV`.
# Duplicated here to avoid importing `stack` every time Python starts.
ENV_PREFIX = "AF3_JAX_"
DECLARED_ENV = (
    "AF3_JAX_OPT", "AF3_JAX_VARIANT", "AF3_JAX_OPT_HOME", "AF3_JAX_REPO", "AF3_JAX_PY", "AF3_JAX_PARAMS_ROOT",
    "AF3_JAX_CACHE_ROOT", "AF3_JAX_N_GPU", "AF3_JAX_DATTN", "AF3_JAX_TTR", "AF3_JAX_TRIATT_XLA", "AF3_JAX_SAMPLER_BF16",
    "AF3_JAX_ATOM_ATTN", "AF3_JAX_TRIMUL_CD", "AF3_JAX_LNP", "AF3_JAX_HOIST_LOGITS", "AF3_JAX_COND_SHARE",
    "AF3_JAX_ATOM_COND_HOIST",
)
TARGET = "alphafold3"
TAG = "af3-jax-opt"
PREFIX = f"[{TAG}]"  # Must match `report.PREFIX`.
EXIT_NOT_ACTIVE = 3
CORE_PACKAGE = "opt_core"
FINDER = None
_STATE = {"armed": False, "mode": None, "undeclared": [], "refusal": None, "core_missing": None}


def core_missing(exc: BaseException) -> str:
    name = getattr(exc, "name", None) or ""
    if isinstance(exc, ImportError) and (name.split(".")[0] == CORE_PACKAGE or (not name and CORE_PACKAGE in str(exc))):
        return name or CORE_PACKAGE
    return ""


def not_active_core_missing(module: str, mode=None) -> int:
    sys.stderr.write(
        f"{PREFIX} NOT ACTIVE mode={mode or '?'} reason=core_missing:{module} (can't import opt_core. Install it with: "
        "pip install -e common/opt_core -e af3_jax/opt); exit 3\n"
    )
    sys.stderr.flush()
    return EXIT_NOT_ACTIVE


def refusal_line(mode, undeclared, modes) -> str:
    """Return the NOT ACTIVE message explaining why this process exits."""
    if undeclared:
        why = f"unknown environment variable(s) {', '.join(undeclared)} (valid names: {', '.join(DECLARED_ENV)})"
    elif mode not in modes:
        why = f"{ENV_MODE}={mode!r} is not a valid mode ({'|'.join(modes)})"
    else:
        why = (
            f"{ENV_MODE}={mode} only works with 'run.sh pred' or 'af3-jax-opt pred'. Use one of those, or unset "
            f"{ENV_MODE} to run the original code"
        )
    return f"{PREFIX} NOT ACTIVE: {why}; exit 3"


class _RefusedFinder:
    def __init__(self, line):
        self.line = line

    def find_spec(self, name, path=None, target=None):  # noqa: D401
        if name == TARGET or name.startswith(TARGET + "."):
            try:
                sys.meta_path.remove(self)
            except ValueError:
                pass
            sys.stderr.write(self.line.rstrip("\n") + "\n")
            sys.stderr.flush()
            raise SystemExit(EXIT_NOT_ACTIVE)
        return None


class _CoreMissingFinder:
    def __init__(self, module, mode):
        self.module, self.mode = module, mode

    def find_spec(self, name, path=None, target=None):  # noqa: D401
        if name == TARGET or name.startswith(TARGET + "."):
            try:
                sys.meta_path.remove(self)
            except ValueError:
                pass
            raise SystemExit(not_active_core_missing(self.module, self.mode))
        return None


_mode = os.environ.get(ENV_MODE, "").strip()
_undeclared = sorted(k for k in os.environ if k.startswith(ENV_PREFIX) and k not in DECLARED_ENV)
if (_mode and _mode.lower() != "off") or _undeclared:
    _STATE.update(armed=True, mode=_mode or None, undeclared=_undeclared)
    import io as _io
    from ._core_gate import CoreGateRefused, gate as _gate  # Check the pinned opt_core before importing it.

    try:
        _STATE["core"] = _gate(__file__, tag=TAG, stream=_io.StringIO())
    except CoreGateRefused as _r:
        # Print the opt_core check failure only when alphafold3 is imported, not in unrelated processes.
        _STATE["core_refused"] = _r.line
        FINDER = _RefusedFinder(_r.line)
    else:
        try:
            from opt_core.autoload import AutoloadSpec, Finder
            from .modes import MODES
        except ImportError as _e:
            _STATE["core_missing"] = core_missing(_e) or getattr(_e, "name", None) or "?"
            FINDER = _CoreMissingFinder(_STATE["core_missing"], _mode or None)
        else:
            _STATE["refusal"] = refusal_line(_mode, _undeclared, MODES)
            FINDER = Finder(
                AutoloadSpec(
                    env=ENV_MODE,
                    package="af3_jax_opt",
                    tag=TAG,
                    triggers=(TARGET,),
                    modes=MODES,
                    exit_not_active=EXIT_NOT_ACTIVE,
                ),
                {"mode": _mode or None, "variant": None},
                refuse=_STATE["refusal"],
            )
    sys.meta_path.insert(0, FINDER)
