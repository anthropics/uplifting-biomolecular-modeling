# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run kit subprocesses under a wall-clock timeout, and build their environments."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

REAPER_GRACE_S = 5.0
TERM_GRACE_S = 10.0
# Shorter grace period when forwarding SIGTERM, so children exit before this process is killed.
PASSED_ON_GRACE_S = 4.0


@dataclass
class RunResult:
    rc: int
    timed_out: bool
    wall_s: float
    log_path: Optional[str] = None
    error: Optional[str] = None
    reason: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.rc == 0 and not self.timed_out


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


_PROC = "/proc"


def _stat(pid) -> Optional[tuple]:
    try:
        with open(f"{_PROC}/{pid}/stat", "rb") as f:
            # Split at the last closing parenthesis, since the command name may contain spaces or parentheses.
            fields = f.read().rsplit(b")", 1)[1].split()
        return fields[0], int(fields[1]), int(fields[2]), int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _processes() -> dict:
    """Return {pid: stat} from /proc, or {} if /proc is missing or in another PID namespace."""
    try:
        if os.readlink(f"{_PROC}/self") != str(os.getpid()):
            return {}
        names = os.listdir(_PROC)
    except OSError:
        return {}
    return {int(n): s for n in names if n.isdigit() for s in [_stat(n)] if s is not None}


def _left_the_groups(procs: Sequence[subprocess.Popen]) -> dict:
    live = [proc for proc in procs if proc.returncode is None]
    stats = _processes() if live else {}
    children: dict = {}
    for pid, s in stats.items():
        children.setdefault(s[1], []).append(pid)
    left = {}
    for proc in live:
        found, todo = set(), [proc.pid]
        while todo:
            new = [p for p in children.get(todo.pop(), ()) if p not in found]
            found.update(new)
            todo += new
        left.update({p: (stats[p][3], stats[p][1]) for p in found if stats[p][2] != proc.pid})
    return left


def _signal_groups(procs: Sequence[subprocess.Popen], sig: int) -> None:
    reaped = [proc for proc in procs if proc.returncode is not None]
    for proc in procs:
        if proc.returncode is None:
            _signal_group(proc, sig)
    stats = _processes() if reaped else {}
    for proc in reaped:
        _signal_group(proc, sig, stats)


def _signal_group(proc: subprocess.Popen, sig: int, stats: Optional[dict] = None) -> None:
    """Signal the child's process group, unless the child exited and its pid may have been reused."""
    if proc.returncode is not None:
        stats = _processes() if stats is None else stats
        if not stats or proc.pid in stats:
            return
    if sig == signal.SIGKILL:
        _kill_group(proc)
        with contextlib.suppress(OSError):
            proc.kill()  # Also kill the child directly, since it may not lead a group.
        return
    try:
        os.killpg(proc.pid, sig)
    except OSError:
        pass


def _signal_one(pid: int, started: int, sig: int, group: bool = False) -> None:
    s = _stat(pid)
    if s is not None and s[3] == started:
        try:
            (os.killpg if group and s[2] == pid else os.kill)(pid, sig)
        except OSError:
            pass


def stop(procs: Iterable[subprocess.Popen], grace_s: Optional[float] = None) -> bool:
    """Send SIGTERM to the process groups led by `procs`, then SIGKILL after `grace_s`.

    Return True if all exited in time. The final wait has a timeout because SIGKILL cannot end a
    process in an uninterruptible system call.
    """
    procs = list(procs)
    if not procs:
        return True
    t_end = time.monotonic() + (TERM_GRACE_S if grace_s is None else grace_s)
    left: dict = {}
    orphans = set()
    try:
        # List descendants before signaling, while they can still be traced to the child.
        left.update(_left_the_groups(procs))
        _signal_groups(procs, signal.SIGTERM)
        groups = {proc.pid for proc in procs}
        while True:
            stats = _processes()
            mine = {p: s for p, s in stats.items() if p in left and s[3] == left[p][0] and s[0] != b"Z"}
            for p in [p for p, s in mine.items() if s[1] != left[p][1] and p not in orphans]:
                orphans.add(p)
                _signal_one(p, left[p][0], signal.SIGTERM)
            if (
                all([proc.poll() is not None for proc in procs])
                and not mine
                and not any(s[2] in groups and s[0] != b"Z" for s in stats.values())
            ):
                return True
            if time.monotonic() >= t_end:
                return False
            time.sleep(0.1)
    finally:
        try:
            left.update(_left_the_groups(procs))
        finally:
            _signal_groups(procs, signal.SIGKILL)
            for p, (started, _parent) in left.items():
                _signal_one(p, started, signal.SIGKILL, group=True)
            t_reaped = time.monotonic() + REAPER_GRACE_S
            for proc in procs:
                try:
                    proc.wait(timeout=max(0.0, t_reaped - time.monotonic()))
                except subprocess.TimeoutExpired:
                    pass


try:
    import ctypes

    _PRCTL = ctypes.CDLL(None).prctl
    _PRCTL.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
except (ImportError, OSError, AttributeError, TypeError):
    # Windows raises TypeError here.
    _PRCTL = None
_PR_SET_PDEATHSIG, _SIGTERM = 1, int(signal.SIGTERM)


def sigterm_on_parent_exit(sig: int = _SIGTERM) -> Optional[Callable[[], None]]:
    """Return a `preexec_fn` that signals the child when this process dies.

    Linux also sends the signal when the thread that started the child exits.
    """
    if _PRCTL is None:
        return None
    caller = os.getpid()

    def ask():  # Runs between fork and exec, so it must not import anything.
        _PRCTL(_PR_SET_PDEATHSIG, sig, 0, 0, 0)
        if os.getppid() != caller:  # The caller died before prctl took effect.
            os._exit(128 + _SIGTERM)

    return ask


class _Terminated(BaseException):
    """Raised on SIGTERM inside `passing_sigterm_on`."""


def passing_sigterm_on(run: Callable[[list], Any]) -> Any:
    """Call `run`, turning SIGTERM into an exception so children can be stopped before exit.

    This applies only in the main thread with the default SIGTERM handler.
    """
    told: list = []
    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
    ):
        return run(told)

    def on_term(_signum, _frame):
        told.append(True)
        # Swallow later SIGTERMs with a no-op handler, since children would inherit SIG_IGN.
        signal.signal(signal.SIGTERM, lambda *_: None)
        raise _Terminated()

    try:
        try:
            signal.signal(signal.SIGTERM, on_term)
            return run(told)
        finally:
            if not told:
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
    finally:
        if told:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)
            # Exit explicitly if SIGTERM did not kill this process, such as PID 1 in a container.
            os._exit(128 + _SIGTERM)


def wait_or_stop(wait: Callable[[], Any], procs: Sequence[subprocess.Popen]) -> Any:
    def run(told):
        try:
            return wait()
        finally:
            stop([proc for proc in procs if proc.poll() is None], PASSED_ON_GRACE_S if told else None)

    return passing_sigterm_on(run)


def call(cmd: Sequence[str], env: Optional[Mapping[str, str]] = None) -> int:
    # Send SIGINT if this process dies, since Lightning ignores SIGTERM while predicting and SIGKILL
    # would orphan data loader workers.
    # Fall back to SIGKILL if SIGINT is ignored, as in background jobs of a shell script.
    sig = signal.SIGKILL if signal.getsignal(signal.SIGINT) is signal.SIG_IGN else signal.SIGINT
    proc = subprocess.Popen(cmd, env=env, preexec_fn=sigterm_on_parent_exit(sig))
    return wait_or_stop(proc.wait, [proc])


def run_logged(
    cmd: Sequence[str],
    *,
    timeout_s: Optional[float] = None,
    on_line: Optional[Callable[[str], None]] = None,
    log_path: Optional[str] = None,
    what: str = "run",
    env: Optional[Mapping[str, str]] = None,
    cwd: Optional[str] = None,
    **popen_kw,
) -> RunResult:
    return passing_sigterm_on(
        lambda told: _run_logged(
            cmd,
            told=told,
            timeout_s=timeout_s,
            on_line=on_line,
            log_path=log_path,
            what=what,
            env=env,
            cwd=cwd,
            **popen_kw,
        )
    )


def _run_logged(cmd, *, told, timeout_s, on_line, log_path, what, env, cwd, **popen_kw) -> RunResult:
    t0 = time.monotonic()
    popen_kw.setdefault("preexec_fn", sigterm_on_parent_exit())
    log = open(log_path, "w", encoding="utf-8", buffering=1) if log_path else None
    takers = [take for take in (log and log.write, on_line) if take is not None]
    proc = reader = lost = None
    timed_out = ended = done = False

    def pump():
        nonlocal lost
        for line in proc.stdout:
            for take in takers:
                try:
                    take(line)
                except Exception as e:  # Keep reading, or the child blocks on a full pipe.
                    lost = lost or e

    try:
        proc = subprocess.Popen(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
            start_new_session=True,
            env=dict(env) if env is not None else None,
            cwd=cwd,
            **popen_kw,
        )
        reader = threading.Thread(target=pump, name="run_logged-transcript", daemon=True)
        reader.start()
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = ended = True
            stop([proc])
            # Never report rc 0 after a timeout.
            rc = -signal.SIGKILL if proc.returncode is None else proc.returncode or -signal.SIGTERM
        if not ended:
            reader.join()
        done = True
    finally:
        if not done and proc is not None:
            stop([proc], PASSED_ON_GRACE_S if told else None)
        if reader is not None and reader.ident is not None:
            reader.join(REAPER_GRACE_S)
        if proc is not None and not (reader is not None and reader.is_alive()):
            proc.stdout.close()  # Closing would block if the reader thread were still alive.
        if log is not None:
            try:
                log.close()
            except OSError as e:
                lost = lost or e
    if lost is not None:
        with contextlib.suppress(OSError):
            print(
                f"[opt_core] WARNING: failed to log or display some output of this run ({lost}). The run continued.",
                file=sys.stderr,
                flush=True,
            )
    wall = time.monotonic() - t0
    if timed_out:
        return RunResult(
            rc=rc,
            timed_out=True,
            wall_s=wall,
            log_path=log_path,
            error="Timeout",
            reason=f"{what} exceeded --timeout {timeout_s:g} s, process group killed after {wall:.1f} s",
        )
    return RunResult(rc=rc, timed_out=False, wall_s=wall, log_path=log_path)


def child_env(
    base: Optional[Mapping[str, str]] = None,
    *,
    strip_prefixes: Iterable[str] = (),
    strip_names: Iterable[str] = (),
    export: Optional[Mapping[str, str]] = None,
) -> dict:
    base = os.environ if base is None else base
    prefixes = tuple(strip_prefixes)
    names = set(strip_names)
    env = {k: v for k, v in base.items() if k not in names and not (prefixes and k.startswith(prefixes))}
    if export:
        env.update({k: str(v) for k, v in export.items()})
    return env


RC_TIMEOUT, RC_LAUNCH = -1, -2


def run_step(
    step: str,
    argv: Sequence[str],
    *,
    prefix: str,
    env: Optional[Mapping[str, str]] = None,
    log_path: Optional[str] = None,
    timeout_s: Optional[float] = None,
    cwd: Optional[str] = None,
    on_line: Optional[Callable[[str], None]] = None,
    stream=None,
) -> dict:
    from .report import emit, line

    emit(line(prefix, "COMMAND", step=step, argv=" ".join(str(a) for a in argv)), stream)
    t0 = time.monotonic()
    rec: dict = {"step": step, "argv": list(argv), "log": log_path}
    try:
        r = run_logged(list(argv), timeout_s=timeout_s, on_line=on_line, log_path=log_path, what=step, env=env, cwd=cwd)
        if r.timed_out:
            rec.update(rc=RC_TIMEOUT, error=f"timeout after {timeout_s:g}s", reason=r.reason)
        else:
            rec.update(rc=r.rc)
    except OSError as e:
        rec.update(rc=RC_LAUNCH, error=f"could not launch: {e}")
    rec["wall_s"] = round(time.monotonic() - t0, 3)
    rec["ok"] = rec["rc"] == 0
    emit(line(prefix, "STEP", step=step, rc=rec["rc"], wall_s=rec["wall_s"], log=log_path), stream)
    return rec
