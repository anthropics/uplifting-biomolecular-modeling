# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Reuse a saved MSA search only if it matches the sequences."""

import contextlib
import copy
import functools
import importlib
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

SERVER, SEARCH = "openfold3.core.data.tools.colabfold_msa_server", "query_colabfold_msa_server"


def _letters(sequences) -> list:
    return [
        re.sub("[^ACDEFGHIKLMNPQRSTVWY]", "X", one.upper())
        for one in ([sequences] if isinstance(sequences, str) else sequences)
    ]


@contextlib.contextmanager
def _apart(folder, search: str = "."):
    """Yield a new folder with a copy of the saved `search`, then move the results to `folder`."""
    if os.path.abspath(folder).startswith(os.path.abspath(f"{tempfile.gettempdir()}/own-search-")):
        yield Path(folder)  # The caller already made one.
        return
    with tempfile.TemporaryDirectory(prefix="own-search-") as top:
        own, saved = Path(top, "search"), Path(folder, search)
        (inside := own / search).mkdir(parents=True)
        earlier = [*saved.glob("[!.]*")]
        for file in earlier:
            with contextlib.suppress(OSError):
                shutil.copyfile(file, inside / file.name)
        try:
            yield own
        finally:
            if not earlier:  # Try to save the search in one step, so that no run finds only part of it.
                with contextlib.suppress(OSError), tempfile.TemporaryDirectory(dir=saved.parent) as beside:
                    shutil.copytree(inside, Path(beside, "search")).rename(saved)
            if earlier or any(saved.glob("[!.]*")):  # Don't replace a saved search, which the user may have edited.
                shutil.rmtree(inside)
            for file in [x for x in own.rglob("*") if x.is_file()]:
                (to := Path(folder, file.relative_to(own))).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(file, to, shutil.copyfile)


def _narrow(own: Path, wanted: list) -> bool:
    """Keep only `wanted` in the search in `own`, numbered as in a new search. Return whether that changed it."""
    texts = {file: file.read_text("latin-1") for file in own.iterdir() if file.suffix in (".a3m", ".m8")}
    searched = re.findall(r"\0>(\d+)\n(.*)", "\0" + texts.get(own / "uniref.a3m", ""))
    numbers = {_letters(sequence)[0]: number for number, sequence in searched}
    new = {numbers.get(one): str(number) for number, one in enumerate(wanted, 101)}
    if None in new or len(new) < len(wanted) or [*new] == [*new.values()]:
        return False
    for file, text in texts.items():
        end = "\n" if ".m8" in file.name else "\0"
        parts = (re.match(r"(?s)\s*(>?)(\d+)(.*)", part) for part in text.split(end))
        file.write_text("".join(x[1] + new[x[2]] + x[3] + end for x in parts if x and x[2] in new), "latin-1")
    return True


def afresh(search):
    @functools.wraps(search)
    def call(x, prefix, user_agent, use_templates=False, use_pairing=False, *args, **keywords):
        def answer_in(folder):
            return search(x, folder, user_agent, use_templates, use_pairing, *args, **keywords)

        usual = any(map(Path(prefix).match, ("raw/main", "raw/paired/*")))
        searched = Path(prefix, "pair.a3m" if use_pairing else "uniref.a3m").exists()
        # Template searches, and a script's first search in its own folder, must leave their files in `prefix`.
        if use_templates or not (usual or searched):
            return answer_in(prefix)
        with _apart(prefix) as own:
            msas = [*own.glob("*.a3m")]
            while any(own.iterdir()):
                # A saved search may have too few sequences, or be unreadable.
                with contextlib.suppress(Exception):
                    texts = answer_in(own)
                    found, wanted = _letters(text.split("\n")[1] for text in texts), _letters(x)
                    if found == wanted:
                        return texts
                    # Upstream orders paired chains differently between processes.
                    if use_pairing and sorted(found) == sorted(wanted):
                        return [texts[found.index(one)] for one in wanted]
                    if own == Path(prefix) and _narrow(own, wanted):  # The caller reads template hits in `prefix`.
                        continue
                if msas:  # Retry without the user's edits before sending anything.
                    print(
                        "[openfold3-opt] NOTE a saved MSA search is unreadable or for other sequences. Ignoring any "
                        "edits to it, and searching again if needed.",
                        file=sys.stderr,
                    )
                    while msas:
                        msas.pop().unlink()
                    continue
                shutil.rmtree(own)
                own.mkdir()
            return answer_in(own)

    return call


def own_hits(search_and_save):
    """Run the search in a temp directory so concurrent calls don't mix up template hits."""

    @functools.wraps(search_and_save)
    def call(runner):
        with _apart(runner.output_directory, "raw/main") as own:
            (runner := copy.copy(runner)).output_directory = own
            search_and_save(runner)

    return call


def install(tag: str) -> None:
    from opt_core import autoload

    autoload.patch_attr_at_import(SERVER, SEARCH, afresh, tag=tag, name="own_answers")
    autoload.patch_attr_at_import(
        SERVER, "ColabFoldQueryRunner.query_format_main", own_hits, tag=tag, name="own_answers"
    )


def install_in_stock() -> None:
    with contextlib.suppress(ModuleNotFoundError):
        server = importlib.import_module(SERVER)
        setattr(server, SEARCH, afresh(getattr(server, SEARCH)))
        server.ColabFoldQueryRunner.query_format_main = own_hits(server.ColabFoldQueryRunner.query_format_main)
