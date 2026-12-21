# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fall back to mode `off` when the installed fork is edited.

Other modes run their own copies of run_alphafold.py and of many of the fork's functions.
"""

import argparse
import ast
import hashlib
import os
import re
import tarfile
from pathlib import Path

from . import report, stack

ENV_KEEP = "MODEL_OPT_LEVERS_KEEP"
# Model files to check for edits, by mode.
NETWORK = r"/model/(model|model_config|(network|components)/\w+)\.py$"
REPLACED = {"exact": r"/model/network/modules\.py$", "fast": NETWORK, "big": NETWORK}
MEMORY_SETTINGS = "pair_attention_chunk_size", "pair_transition_shard_spec"
UPSTREAM_DIGEST = "05e753888fdc7e66"  # Hash of upstream's script and network files.


def _code(source: bytes):
    """Return a file's AST dump, ignoring docstrings, two memory settings and a bundled patch."""
    patch = Path(stack.tree_home(), "stock/patches/04_of3_empty_template_restype_gap.diff").read_bytes()
    added = b"\n".join(line[1:] for line in patch.splitlines() if line[:1] == b"+" and line[:3] != b"+++")
    try:
        tree = ast.parse(b"\n".join(source.splitlines()).replace(added, b""))
    except SyntaxError:
        return source
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and ast.unparse(node.target) in MEMORY_SETTINGS:
            node.value = None
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node) is not None:
            del node.body[0]
    return ast.dump(tree)


def _upstream_files():
    """Return upstream's script and network files by name, from its archive if stock/src is edited."""
    stock = Path(stack.tree_home(), "stock")
    names = (str(file.relative_to(stock / "src")) for file in stock.glob("src/src/alphafold3/model/**/*.py"))
    names = [stack.STOCK_SCRIPT, *sorted(name for name in names if re.search(NETWORK, name))]
    files = {name: file.read_bytes() for name in names if (file := stock / "src" / name).is_file()}
    if hashlib.sha256(b"".join(files.values())).hexdigest()[:16] != UPSTREAM_DIGEST:
        for path in stock.glob("alphafold3-*.tar.gz"):
            with tarfile.open(path) as archive:
                for member in archive:
                    if (name := member.name.partition("/")[2]) == stack.STOCK_SCRIPT or re.search(NETWORK, name):
                        files[name] = archive.extractfile(member).read()
    return files


def _edited(mode):
    package = Path(stack._site_dir() or Path(stack.repo_dir(), "src/alphafold3")).parent
    for name, theirs in _upstream_files().items():
        path = Path(stack.repo_dir(), name) if name == stack.STOCK_SCRIPT else package / name.removeprefix("src/")
        if (name == stack.STOCK_SCRIPT or re.search(REPLACED[mode], name)) and os.access(path, os.R_OK):
            if (mine := path.read_bytes()) != theirs and _code(mine) != _code(theirs):
                yield os.path.realpath(path)


def warning(mode):
    if mode in REPLACED and os.environ.get(ENV_KEEP) != "1" and (edited := ", ".join(_edited(mode))):
        return (
            f"{report.PREFIX} WARNING: the installed fork is edited, or another version: {edited}. Mode {mode} could "
            "ignore that, so mode off runs instead, on one GPU. It is slower and may need more GPU memory. "
            f"To use {mode} anyway, set {ENV_KEEP}=1."
        )


def for_mode_off(flags):
    kits_own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    kits_own.add_argument("--featurisation_workers", "--featurisation_prefetch")
    flags = [flag for flag in flags if not re.match("--(no)?output_writer(=|$)", flag)]
    # Without --cache_dir, mode `off` would cache inside the output directory.
    return [f"--cache_dir={stack.cache_root()}/edited", *kits_own.parse_known_args(flags)[1]]
