# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Decide whether OpenFold3 kits may query the public MSA server."""

import os
import sys

from . import servers

PUBLIC, HOST = "api.colabfold.com", r"server_url\W+(?:https?://)?([\w.-]*)"
WAYS = (
    "Or, pass --use-msa-server to pred or run_openfold: true searches the public MSA server and fetches templates "
    "from the RCSB, false uses only the MSAs you provide. With pred, --use-templates false skips templates, unless "
    "your yaml turns them on."
)
# Set when a yaml names an MSA server other than the public one, for child processes whose merged yaml may omit it.
OWN_SERVER = "MODEL_OPT_OWN_SERVER"


def names_own_server(files, defaults=()) -> bool:
    """Return whether the yaml `files` name a non-public MSA server. If they name no server, check `defaults`."""
    import re
    from pathlib import Path

    hosts = lambda some: {
        x
        for file in filter(os.path.isfile, some)
        for x in re.findall(HOST, re.sub("#.*", "", Path(file).read_text(errors="replace")))
    }
    return bool((hosts(files) or hosts(defaults)) - {PUBLIC})


def gate(tag: str, *defaults: str) -> None:
    """Allow the public MSA server when the command line requests it and no yaml names another."""
    servers.gate(tag, WAYS, templates=["openfold3"])
    words = [part for word in sys.orig_argv for part in (word.split("=", 1) if word.startswith("--") else [word])]
    # Match flag prefixes, since `--runner-yaml` may be abbreviated on the command line.
    given = lambda flag: [value for word, value in zip(words, words[1:]) if word.replace("_", "-").startswith(flag)]
    aligning = any(
        word.endswith(("run_openfold", "run_openfold.py")) and verb == "align-msa-server"
        for word, verb in zip(words, words[1:])
    )
    said, files = (
        [value for word, value in zip(words, words[1:]) if word.replace("_", "-") == "--use-msa-server"][-1:]
        + ["true"] * aligning,
        given("--run") + given("--msa-computation-settings-yaml"),
    )
    # Resolve missing yaml paths against the kit directory, as `pred` does.
    absent = lambda x: not (os.path.lexists(x) or os.path.lexists(os.path.realpath(x)))
    if "pred" in words and any(map(absent, files)):
        from .home import tree_home

        package = tag.replace("-", "_")
        home = tree_home(sys.modules[package].__file__, env_home=package.upper() + "_HOME")
        files = [os.path.join(home, x) if absent(x) else x for x in files]
    # Require regular files, since pipes can be read only once.
    if (aligning or {"pred", "predict"} & {*words}) and all(map(os.path.isfile, files)):
        defaults += tuple(
            os.path.join(os.path.dirname(file), "runner.yml") for file in given("--ck") + given("--inference-ckpt-p")
        )
        if names_own_server(files, defaults):
            os.environ[OWN_SERVER] = "1"
        if said and {*map(str.lower, said)} <= {"true", "t", "yes", "y", "on", "1"} and OWN_SERVER not in os.environ:
            servers.allow(PUBLIC)
