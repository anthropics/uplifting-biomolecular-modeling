# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Warnings for a run that continues without some or all of its optimizations.

These functions only print, so a kit must still stop if its results could be wrong.
"""

import contextlib
import re
import signal
import sys
import traceback

_WARNED: set = set()
_LINES: list = []


def go_on(tag: str, mode: str, lost) -> None:
    """Warn that `mode` runs without the optimizations in `lost`, once per optimization."""
    by_cause: dict = {}
    for name, why in (lost if hasattr(lost, "items") else dict.fromkeys(lost or ())).items():
        if (tag, name) not in _WARNED:
            by_cause.setdefault(_one_line(why), []).append(str(name))
            if why:  # Without a cause, let a later call warn again with one.
                _WARNED.add((tag, name))
    for why, names in by_cause.items():
        _warn(tag, f"{mode} mode couldn't use these optimizations: {', '.join(names)}. Cause: {why}. {_effects(mode)}")


def as_off(tag: str, mode: str, why, *, loses_fixes: bool) -> None:
    text = f"using the original code (--mode off) instead of {mode} mode. Cause: {_one_line(why)}. {_effects(mode)}"
    if loses_fixes:
        text += f" It also lacks {mode} mode's fixes for bugs in the original code."
    _warn(tag, text)


def from_a_signal(error: BaseException) -> bool:
    """Return whether a signal handler raised `error`, as for a script's time limit. A fallback must not catch those."""
    if error.__traceback__ and "_from_a_signal" in vars(error):
        return True
    handlers = filter(callable, map(signal.getsignal, signal.valid_signals()))
    codes = {getattr(x, "__code__", None) for f in handlers for x in (getattr(f, "func", f), f.__call__)}
    return any(frame.f_code in codes for frame, _ in traceback.walk_tb(error.__traceback__))


def raise_if_from_a_signal(error: BaseException) -> None:
    """Raise a signal handler's own error, even if code within the failed call replaced it with `error`."""
    try:
        if from_a_signal(error):
            raise error
        inner, callers = error.__context__, dict(traceback.walk_stack(sys._getframe(1)))
        # An error that has reached a caller is from an earlier call.
        if inner is not None and not any(frame in callers for frame, _ in traceback.walk_tb(inner.__traceback__)):
            if from_a_signal(inner):
                error.__cause__ = None  # Otherwise each error would point to the other.
            raise_if_from_a_signal(inner)
    finally:
        error = inner = None  # Break a cycle that would keep the interrupted call's tensors alive.


class _TimeLimit(KeyboardInterrupt):
    """Stands in for a signal handler's error, which `except Exception` would catch."""

    def __init__(self, error: Exception):
        super().__init__()
        # Python ignores errors in a `__del__`. Move the traceback, so that `error` can't keep that object alive.
        self.__traceback__ = error.__traceback__
        vars(error.with_traceback(None))["_from_a_signal"] = True


def interruptible(function):
    """Wrap `function` so that no `except Exception` in it swallows a script's time limit. Call the result at once."""
    numbers = [signal.SIGUSR1, signal.SIGUSR2, signal.SIGXCPU]
    if signal.getitimer(signal.ITIMER_REAL)[0]:  # Only a running alarm, since `function` may set and catch its own.
        numbers.append(signal.SIGALRM)
    handlers = {number: signal.getsignal(number) for number in numbers if callable(signal.getsignal(number))}

    def call(*args, **kwargs):
        running, errors = True, []

        def relay(number, frame):
            try:
                handlers[number](number, frame)
            except Exception as error:
                if not running:
                    raise
                errors[:] = [error]
                raise _TimeLimit(error) from None

        try:
            with contextlib.suppress(ValueError):  # Only the main thread handles signals.
                for number in handlers:
                    signal.signal(number, relay)
            return function(*args, **kwargs)
        except _TimeLimit as limit:
            if not errors:  # An outer call has the error.
                raise
            errors[0].__traceback__ = limit.__traceback__
        finally:
            running = False
            for number, handler in handlers.items():
                if signal.getsignal(number) is relay:
                    signal.signal(number, handler)
            if errors:  # Give the script its own error.
                raise errors.pop()

    return call if handlers else function


def repeat() -> None:
    for line in _LINES:
        _print(line)


def _effects(mode: str) -> str:
    text = "This run may be slower"
    if mode == "big":
        text += " and need more GPU memory"
    if mode != "exact":
        text += f", and its results may differ from {mode} mode's usual ones, even with the same seed"
    return text + "."


def hide_secrets(text: str) -> str:
    """Remove common kinds of secrets from a message."""
    return re.sub(r"(?<=://)[^/\s]*@|(?<=Bearer )\S+|hf_[A-Za-z\d]{30,}|\?[\w-]+=\S*", "", text)


def _one_line(why) -> str:
    text = f"{type(why).__name__}: {why}" if isinstance(why, BaseException) else str(why or "")
    text = hide_secrets(re.sub(r"\x1b\[[\d;]*[A-Za-z]", "", text))  # Drop color codes.
    text = "".join(c for c in " ".join(text.split()) if c.isprintable()).rstrip(".: ") or "unknown"
    return text if len(text) <= 500 else f"{text[:250]} ... {text[-250:]}"


def _warn(tag: str, text: str) -> None:
    line = f"[{tag.strip('[] ')}] WARNING: {text}"
    if line not in _LINES:
        _LINES.append(line)
        _print(line)


def _print(line: str) -> None:
    with contextlib.suppress(AttributeError, OSError, ValueError):  # stderr may be missing or closed.
        sys.stderr.write(f"\n{line}\n")  # Start a new line, in case a progress bar is showing.
        sys.stderr.flush()
