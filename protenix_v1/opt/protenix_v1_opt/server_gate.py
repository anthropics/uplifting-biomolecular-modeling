# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Block public MSA servers the user hasn't allowed."""

import os
import sys

from opt_core import servers

HOST_ENV = "MMSEQS_SERVICE_HOST_URL"
_announced = set()


def _host(environ) -> str:
    """Return only the server's hostname."""
    from urllib.parse import urlsplit

    try:
        url = urlsplit(environ.get(HOST_ENV) or "https://protenix-server.com")
        return "@" not in url.path + url.query + url.fragment and url.hostname or f"the address in {HOST_ENV}"
    except ValueError:
        return f"the address in {HOST_ENV}"


def announce(host: str) -> None:
    if host not in _announced:
        _announced.add(host)
        print(
            "[protenix-v1-opt] NOTE PROTENIX_REMOTE_MSA=1: any search for alignments sends your "
            f"protein sequences to {host}",
            file=sys.stderr,
            flush=True,
        )


servers.gate(
    "protenix-v1-opt",
    "Or provide an MSA file for each protein chain. To use a different search server, set --msa_server_mode colabfold "
    "and set MMSEQS_SERVICE_HOST_URL to its address. In that mode, Protenix predicts complexes without paired MSAs.",
    packages=["protenix"],
)

# PROTENIX_REMOTE_MSA unblocks public servers only in the CLI, since in other programs every child
# process would inherit the permission.
_command = bool(sys.argv) and (
    os.path.basename(sys.argv[0]) in ("protenix", "protenix-v1-opt")
    or " -m protenix_v1_opt " in " ".join(sys.orig_argv)
)
if _command and os.environ.get("PROTENIX_REMOTE_MSA", "").strip() == "1":
    announce(_host(os.environ))
    if "MMSEQS_SERVICE_HOST_URL" in os.environ:
        for _named in os.environ["MMSEQS_SERVICE_HOST_URL"].split("/")[2:3]:
            if _named.partition(":")[0] in servers.SEARCHES:
                servers.allow(_named)
    elif not any(word.rpartition("=")[2] in ("colabfold", "-mcolabfold") for word in sys.argv):
        servers.allow("protenix-server.com")
