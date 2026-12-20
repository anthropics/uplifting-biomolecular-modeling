"""Enable parallel LLVM compilation of XLA GPU kernels to cut cold compile time.

The generated kernels are unchanged. Call `install()` before jax initializes its backends, since XLA
reads XLA_FLAGS only once.
"""

from __future__ import annotations

import functools
import os
import re
import sys
import threading
from typing import MutableMapping, Optional

from opt_core import gates as _gates
from opt_core import report as _report

from .names import TAG
from .report import status

LEVER = "parcompile"
NUMERICS = "exact"
IMPL = "xla_llvm_module_parallelism@kit"
XLA_FLAGS_VAR = "XLA_FLAGS"
FLAG_SPLIT = "--xla_gpu_enable_llvm_module_compilation_parallelism=true"
FLAG_THREADS = "--xla_gpu_force_compilation_parallelism={threads}"
MIN_THREADS, MAX_THREADS = 2, 16

_LOCK = threading.Lock()
_STATE: dict = {"installed": False, "info": None}


class ParcompileError(RuntimeError):
    """Raised when the flags cannot take effect in this process."""

    cannot_run = True


REFUSALS = (ParcompileError,)


CGROUP_ROOT = "/sys/fs/cgroup"
PROC_SELF_CGROUP = "/proc/self/cgroup"


def _cgroup_dirs(root: str = CGROUP_ROOT, proc: str = PROC_SELF_CGROUP) -> list:
    """Return candidate cgroup directories for this process, most specific first."""
    out = []
    try:
        with open(proc, encoding="utf-8") as fh:
            for ln in fh:
                parts = ln.strip().split(":", 2)
                if len(parts) != 3:
                    continue
                _, ctrls, path = parts
                rel = path.lstrip("/")
                if ctrls == "":
                    out.append(os.path.join(root, rel) if rel else root)
                elif "cpu" in ctrls.split(","):
                    base = os.path.join(root, "cpu")
                    out.append(os.path.join(base, rel) if rel else base)
                    base2 = os.path.join(root, ctrls)
                    out.append(os.path.join(base2, rel) if rel else base2)
    except OSError:
        pass
    out += [root, os.path.join(root, "cpu"), os.path.join(root, "cpu,cpuacct")]
    seen, dirs = set(), []
    for d in out:
        if d not in seen:
            seen.add(d)
            dirs.append(d)
    return dirs


def cgroup_cpu_quota(dirs: Optional[list] = None) -> Optional[int]:
    """Return the cgroup CPU quota in whole CPUs, or None if unlimited or unreadable."""
    import math  # noqa: PLC0415

    for d in _cgroup_dirs() if dirs is None else dirs:
        try:
            with open(os.path.join(d, "cpu.max"), encoding="utf-8") as fh:
                q, per = fh.read().split()[:2]
            if q == "max":
                return None
            if int(per) > 0:
                return max(1, math.ceil(int(q) / int(per)))
        except (OSError, ValueError):
            pass
        try:
            with open(os.path.join(d, "cpu.cfs_quota_us"), encoding="utf-8") as fh:
                q = int(fh.read().strip())
            with open(os.path.join(d, "cpu.cfs_period_us"), encoding="utf-8") as fh:
                per = int(fh.read().strip())
            if q <= 0:
                return None
            if per > 0:
                return max(1, math.ceil(q / per))
        except (OSError, ValueError):
            pass
    return None


def cpu_count() -> int:
    """Return how many CPUs this process may use, given affinity and cgroup quota."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = int(os.cpu_count() or 1)
    q = cgroup_cpu_quota()
    return max(1, min(n, q) if q else n)


def thread_count(cpus: Optional[int] = None) -> int:
    n = cpu_count() if cpus is None else int(cpus)
    return max(MIN_THREADS, min(MAX_THREADS, n))


def flags(threads: int) -> list:
    return [FLAG_SPLIT, FLAG_THREADS.format(threads=int(threads))]


def compose(current: Optional[str], threads: int) -> str:
    """Append the parallel-compilation flags to `current` XLA_FLAGS, skipping exact duplicates."""
    parts = [p for p in re.split(r"\s+", (current or "").strip()) if p]
    for f in flags(threads):
        if f not in parts:
            parts.append(f)
    return " ".join(parts)


def _backends_initialized() -> bool:
    try:
        from jax._src import xla_bridge as xb  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return False
    try:
        return bool(xb.backends_are_initialized())
    except AttributeError:
        return bool(getattr(xb, "_backends", {}))


def _or_in_one_piece(stock):
    """Wrap jax's XLA compile to retry serially if no suitable nvlink is found."""

    @functools.wraps(stock)
    def backend_compile(*arguments):
        if not _STATE.get("no_linker"):
            try:
                return stock(*arguments)
            except RuntimeError as error:
                if not re.search("Parallel compilation was requested|nvlink", str(error)):
                    raise
        options = next(x for x in arguments if hasattr(x, "env_option_overrides"))
        options.env_option_overrides = [
            *options.env_option_overrides,
            ("xla_gpu_enable_llvm_module_compilation_parallelism", False),
        ]
        compiled = stock(*arguments)
        if not _STATE.get("no_linker"):
            _STATE["no_linker"] = True
            _report.emit(
                f"[{TAG}] WARNING: XLA found no nvlink that matches its ptxas, so it compiles on one CPU. Install the "
                "CUDA toolkit of that version"
            )
        return compiled

    return backend_compile


def install(environ: Optional[MutableMapping[str, str]] = None, *, threads: Optional[int] = None) -> dict:
    """Append the flags to XLA_FLAGS before jax initializes its backends."""
    with _LOCK:
        if _STATE["installed"]:
            return dict(_STATE["info"])
        environ = os.environ if environ is None else environ
        if _backends_initialized():
            raise _gates.cannot_run(
                ParcompileError(f"{LEVER}: jax had already started. Turn the mode on before anything uses jax")
            )
        try:
            # Importing colabdesign overwrites XLA_FLAGS, so it must happen before we append.
            import colabdesign  # noqa: F401, PLC0415
        except Exception as e:  # noqa: BLE001
            raise _gates.cannot_run(ParcompileError(f"{LEVER}: colabdesign is not importable ({e!r})")) from e
        if _backends_initialized():
            raise _gates.cannot_run(
                ParcompileError(f"{LEVER}: importing colabdesign started jax before the compiler flags could be set")
            )
        kept = (
            environ.get(XLA_FLAGS_VAR, "")
            if environ is os.environ
            else environ.get(XLA_FLAGS_VAR, os.environ.get(XLA_FLAGS_VAR, ""))
        )
        n = thread_count() if threads is None else max(MIN_THREADS, int(threads))
        new = compose(kept, n)
        environ[XLA_FLAGS_VAR] = new
        if environ is not os.environ:
            os.environ[XLA_FLAGS_VAR] = new
        # The compile function's name depends on the jax version.
        for name in {"backend_compile", "backend_compile_and_load"} & set(
            dir(compiler := sys.modules.get("jax._src.compiler"))
        ):
            setattr(compiler, name, _or_in_one_piece(getattr(compiler, name)))
        info = {"threads": n, "cpus": cpu_count(), "flags": flags(n), "xla_flags_kept": kept, "xla_flags": new}
        _STATE.update(installed=True, info=info)
        info["line"] = status(line_of())
        _STATE["info"] = info
        return dict(info)


def installed() -> bool:
    return bool(_STATE["installed"])


def uninstall(environ: Optional[MutableMapping[str, str]] = None) -> None:
    """Restore XLA_FLAGS.

    If jax has already started, later compilations still use the flags.
    """
    with _LOCK:
        if not _STATE["installed"]:
            return
        environ = os.environ if environ is None else environ
        kept = (_STATE["info"] or {}).get("xla_flags_kept", "")
        for envm in {id(environ): environ, id(os.environ): os.environ}.values():
            if kept:
                envm[XLA_FLAGS_VAR] = kept
            else:
                envm.pop(XLA_FLAGS_VAR, None)
        _STATE.update(installed=False, info=None)


def off_line(reason: str) -> str:
    return _report.lever_line(TAG, LEVER, "off", reason=reason, impl=IMPL, origin="kit", numerics=NUMERICS)


def evidence() -> dict:
    info = _STATE["info"] or {}
    return {
        "installed": bool(_STATE["installed"]),
        **info,
        "xla_flags_now": os.environ.get(XLA_FLAGS_VAR, ""),
        "backends_initialized": _backends_initialized(),
    }


def line_of(ev: Optional[dict] = None) -> str:
    ev = evidence() if ev is None else ev
    if not ev.get("installed"):
        return _report.lever_line(TAG, LEVER, "off", impl=IMPL, origin="kit", numerics=NUMERICS)
    return _report.lever_line(
        TAG,
        LEVER,
        "on",
        impl=IMPL,
        origin="kit",
        numerics=NUMERICS,
        threads=ev["threads"],
        cpus=ev.get("cpus", "none"),
        flags=",".join(ev["flags"]),
        xla_flags_kept=_blank_free(ev["xla_flags_kept"]) or "none",
        source="install",
        pid=os.getpid(),
    )


def _blank_free(text) -> str:
    return re.sub(r"\s+", ",", str(text or "").strip())


def reset_for_tests() -> None:
    with _LOCK:
        _STATE.update(installed=False, info=None)
