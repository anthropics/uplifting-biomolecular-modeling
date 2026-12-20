# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""User warnings, each printed once and kept for result.json."""

import contextlib
import sys

said = []


def show(text):
    with contextlib.suppress(OSError):  # Ignore errors from a closed stderr so that the result is not lost.
        print(text, file=sys.stderr)


def say(text):
    if text not in said:
        said.append(text)
        show(f"Note: {text}")
