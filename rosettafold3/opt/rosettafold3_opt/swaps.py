# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Patch upstream functions as their modules load."""

from __future__ import annotations

import contextlib
import functools
import importlib.metadata
import sys
import threading
from typing import Callable, Optional

from . import _core

ONE_THREAD = threading.RLock()  # Held while an optimization patches global state.


@contextlib.contextmanager
def replaced(owner, name: str, value):
    with ONE_THREAD:
        before = vars(owner)[name]
        setattr(owner, name, value)
        try:
            yield
        finally:
            setattr(owner, name, before)


@contextlib.contextmanager
def hidden(owner, **instead):
    vars(owner).update(instead)
    try:
        yield
    finally:
        for name in instead:
            del vars(owner)[name]


def alone(function):
    def call(*args, **kwargs):
        with _core.load("gates").wait_for(ONE_THREAD):
            return function(*args, **kwargs)

    return call


def _version(package: str) -> Optional[str]:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


class Swaps:
    """Registry of patches that take the upstream function as first argument."""

    def __init__(self):
        self.table, self.done = {}, set()

    def __call__(self, module: str, path: str):
        def enter(new):
            self.table.setdefault(module, {})[path] = new
            return new

        return enter

    def install(self, replacements: dict, module) -> None:
        for path, new in replacements.items():
            *owners, name = path.split(".")
            owner = functools.reduce(getattr, owners, module)
            if (owner, name) not in self.done:
                self.done.add((owner, name))
                setattr(owner, name, self._bound(new, getattr(owner, name)))

    @staticmethod
    def _bound(new, stock):
        @functools.wraps(stock)
        def call(*args, **kwargs):
            return new(stock, *args, **kwargs)

        return call

    def enable(self) -> None:
        for module, replacements in self.table.items():
            self.install(replacements, importlib.import_module(module))

    def watch(self, rep: dict, install_watch: Callable) -> None:
        for module, replacements in self.table.items():
            if module in sys.modules:
                self.install(replacements, sys.modules[module])
            else:
                install_watch(module, functools.partial(self.install, replacements), rep)
