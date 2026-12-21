# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Restrict access to public MSA and template servers.

Every process loads this module, so imports are lazy.
"""

import sys


def _chosen_server() -> list:
    import traceback
    from urllib.parse import urlsplit

    calls = (
        frame.f_locals
        for frame, _ in traceback.walk_stack(sys._getframe())
        if str(frame.f_globals.get("__name__")).startswith("chai_lab.")
    )
    return [
        urlsplit(call["msa_server_url"]).hostname
        for call in calls
        if "msa_server_url" in call and call.get("use_msa_server", True)
    ]


def gate() -> None:
    """Block public MSA and template servers unless the user opted in."""
    from opt_core import servers

    servers.gate(
        "chai1-opt",
        "Or run without templates. Use a new output directory when you run it again.",
        templates=["chai_lab"],
        chosen=_chosen_server,
    )
