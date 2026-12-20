# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Let Boltz fetch MSAs from ColabFold if every searched chain sets use_msa=True explicitly."""

import contextvars
import functools
import os
import threading

from opt_core import autoload, servers

from . import TAG

ASKED, _ONE_SEARCH = set(), threading.Lock()
HOSTS = contextvars.ContextVar("hosts", default=())  # Hosts that the current thread's search may contact.


def _noting(init):
    import inspect  # Imported here to avoid slowing every process's startup.

    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if "use_msa" not in inspect.signature(init).bind(self, *args, **kwargs).arguments:
            # Use a truthy sentinel so copies of this chain don't count as an explicit use_msa=True.
            object.__setattr__(self, "use_msa", "default")
        elif self.use_msa == True:
            ASKED.add(str(self.sequence).strip())

    return wrapper


def _allowing(compute_msa):
    @functools.wraps(compute_msa)
    def wrapper(data, *args, **kwargs):
        with _ONE_SEARCH:
            if os.environ.get(servers.ENV) or not ASKED.issuperset(data.values()):
                return compute_msa(data, *args, **kwargs)
            HOSTS.set(hosts := ["api.colabfold.com"])
            try:
                return compute_msa(data, *args, **kwargs)
            finally:
                hosts.clear()  # Clear in place, since tasks started during the search share this list.

    return wrapper


def install():
    autoload.patch_attr_at_import("mosaic.structure_prediction", "TargetChain.__init__", _noting, tag=TAG)
    autoload.patch_attr_at_import("boltz.main", "compute_msa", _allowing, tag=TAG)
