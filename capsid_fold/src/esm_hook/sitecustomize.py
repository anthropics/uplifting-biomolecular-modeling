# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Startup hook that installs the window sampler in ESMFold2."""

import sys
from importlib.machinery import PathFinder


class Finder:
    def find_spec(self, name, path, target=None):
        if name != "esm.models.esmfold2.processor" or not (spec := PathFinder.find_spec(name, path)):
            return None
        load = spec.loader.exec_module

        def load_and_install(module):
            load(module)
            from capsid_window import ef2

            ef2.install(module.ESMFold2InputBuilder)

        spec.loader.exec_module = load_and_install
        return spec


sys.meta_path.insert(0, Finder())
