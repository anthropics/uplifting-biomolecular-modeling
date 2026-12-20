# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Detect edited ProteinMPNN scripts and code that patches ProteinMPNN."""

import ast
import contextlib
import glob
import hashlib
import importlib.machinery
import os
import re
import sys
from pathlib import Path

_PINNED = (
    "570c2ba017a19d2f6780243d1c804e8d74958c9327287304032f9b1e54c85380",
    "c851d6e7051e7745c39793fdd84aa55c6aa07cd07e4c9990d0854a09b4ff6589",
    "60b70e180a5d735b7d24788c3b2112d28ea6d748768506888d361aa514acb7ab",
)
UNCHECKED = (
    "The code in your ProteinMPNN clone is not verified and can run in either mode, so only use a "
    "clone from a source you trust"
)


def _digest(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(b"\n".join(filter(None, map(bytes.rstrip, fh)))).hexdigest()


def is_edited(path: str) -> bool:
    return _digest(path) not in _PINNED


def _run_at_start():
    pths = [
        Path(path)
        for folder in map(str, sys.path)
        if folder.endswith("-packages")
        for path in glob.glob(glob.escape(folder) + "/*.pth")
    ]
    other_kits = {path: path.name.rpartition("_")[0] for path in pths if path.name.endswith("_opt_autoload.pth")}
    left_out = {"__main__", "opt_core", __package__, *other_kits.values(), *getattr(sys, "stdlib_module_names", ())}
    names = list(sys.modules)  # sys.modules lists a module after the modules it imports.
    modules = [
        sys.modules[name]
        for name in reversed(names[: names.index("site")] if "site" in names else [])
        if name.partition(".")[0] not in left_out
    ]
    for path in [Path(str(getattr(module, "__file__", None))) for module in modules] + [
        path for path in pths if path not in other_kits
    ]:
        # Skip editable-install files, which list paths that model_hooks() could match by mistake.
        if path.suffix in (".py", ".pyc", ".pth") and not path.name.startswith("__editable__"):
            with contextlib.suppress(OSError):
                yield (
                    str(path),
                    b"\n".join(re.findall(rb"(?m)^import\s.*", path.read_bytes()))
                    if path.suffix == ".pth"
                    else path.read_bytes(),
                )


def site_hook():
    """Find a startup file that may patch torch or ProteinMPNN."""
    for path, code in _run_at_start():
        runs_other_files = path.endswith("customize.py") and re.search(rb"\b(exec|exec_module|run_path)\(", code)
        # Ignore docstring examples (>>>).
        if runs_other_files or any(re.findall(rb">>>.*|(\btorch\b|protein_mpnn)", code)):
            return path


def model_hooks() -> list:
    return [path for path, code in _run_at_start() if re.search(rb"protein_mpnn_(run|utils)", code)]


def _code(path: str) -> str:
    """Return normalized source without `weights_only` arguments, which don't affect results."""
    return re.sub(r", weights_only=(True|False)(?=[,)])", "", ast.unparse(ast.parse(Path(path).read_bytes())))


def _same_code(*paths: str) -> bool:
    try:
        return len(set(map(_digest, paths))) == 1 or len(set(map(_code, paths))) == 1
    except (OSError, SyntaxError, ValueError):
        return False


def edited_scripts(checkout: str, originals: str, parser_too: bool) -> list:
    names = ["protein_mpnn_run.py", "protein_mpnn_utils.py"] + ["helper_scripts/parse_multiple_chains.py"] * parser_too
    pairs = [(os.path.join(checkout, name), os.path.join(originals, name)) for name in names]
    folder = os.path.dirname(os.path.realpath(pairs[0][0]))
    # Also check the protein_mpnn_utils.py that the script actually imports, even through a symlink.
    if model := importlib.machinery.PathFinder.find_spec("protein_mpnn_utils", [folder]):
        pairs.append((str(model.origin), pairs[1][1]))
    return [
        path
        for path, original in dict(pairs).items()
        if os.path.isfile(path) and os.path.isfile(original) and (is_edited(original) or not _same_code(path, original))
    ]
