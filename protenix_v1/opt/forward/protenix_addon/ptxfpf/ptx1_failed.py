# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Cache kernel failures so Triton does not retry a slow failed build each call."""

import re

from opt_core.lost import raise_if_from_a_signal
from opt_core.oom import is_oom

_ERRORS = {}
_TRANSIENT = re.compile("(?i)out.?of.?memory|alloc_failed|TimeoutError")
_FAILED_BUILD = re.compile("build_failed|failed_to_build|loadcheck_failed|refused_at_install")


def unless_failed(lever, kernel, x, /, *args, **kwargs):
    key = lever, kernel, x.shape[1:], x.dtype
    if _ERRORS and key in _ERRORS:
        raise _rebuilt(*_ERRORS[key])
    try:
        return kernel(x, *args, **kwargs)
    except Exception as error:
        text = f"{type(error).__name__}: {error}"
        # Don't cache rejected calls other than failed builds, since they may depend on the other arguments.
        if not (is_oom(error) or _TRANSIENT.search(text)) and (
            not text.startswith("Refus") or _FAILED_BUILD.search(text)
        ):
            raise_if_from_a_signal(error)  # A script's time limit is not a kernel failure.
            # Store the error's type and fields, since its traceback would keep tensors alive.
            _ERRORS[key] = type(error), error.args, dict(vars(error))
        raise


def _rebuilt(kind, args, fields):
    error = kind.__new__(kind)
    error.args = args
    vars(error).update(fields)
    return error
