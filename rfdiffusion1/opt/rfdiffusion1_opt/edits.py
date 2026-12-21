# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Detect local edits to upstream files that the optimizations might bypass."""

import ast
import contextlib
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile

from . import modes, stack
from .report import PREFIX, emit

COMPARED = r"(scripts/run_inference|se3_transformer/(model/.*|runtime/utils)|rfdiffusion/(?!potentials/).*)\.py"
# Edits to these files and methods apply in every mode.
RUN_AS_WRITTEN = r"rfdiffusion/(contigs|diffusion|igso3|inference/symmetry|inference/utils|.*__init__)\.py"
METHODS_RUN_AS_WRITTEN = ("initialize", "load_checkpoint", "construct_contig", "construct_denoiser", "sample_init")


def code_of(source):
    """Return the AST dump without docstrings or `METHODS_RUN_AS_WRITTEN`, or None if unparsable."""

    def counts(statement):
        return not (
            getattr(statement, "name", None) in METHODS_RUN_AS_WRITTEN
            or isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
        )

    with contextlib.suppress(SyntaxError, ValueError):
        for node in ast.walk(tree := ast.parse(source)):
            if isinstance(getattr(node, "body", None), list):
                node.body = list(filter(counts, node.body))
        return ast.dump(tree)


def in_use(root, name):
    """Return the bytes of the run script or of the imported package file.

    Read through the import loader because the package may be installed as a zipped egg.
    """
    package, _, rest = name.partition("/")
    if package == "scripts":
        return pathlib.Path(root, name).read_bytes()
    spec = importlib.util.find_spec(package)
    return spec.loader.get_data(os.path.join(os.path.dirname(spec.origin), rest))


def edited_files(root):
    """Map each edited file to whether the optimizations could bypass its edit.

    A missing archive is ignored here because installation fails without it.
    """
    archive, edited = os.path.basename(stack.pins()["upstream"]["rfdiffusion"]["archive"]), {}
    with contextlib.suppress(OSError, EOFError, tarfile.TarError), tarfile.open(
        os.path.join(stack.tree_root(), "stock", archive)
    ) as pinned:
        for member in pinned:
            if re.fullmatch(COMPARED, name := member.name.partition("/")[2].removeprefix("env/SE3Transformer/")):
                # Skip missing files and packages, as code that needs them fails later.
                with contextlib.suppress(OSError, AttributeError):
                    if (now := in_use(root, name)) != (was := pinned.extractfile(member).read()):
                        edited[name] = not re.fullmatch(RUN_AS_WRITTEN, name) and code_of(now) != code_of(was)
    return edited


def edited_in_run(root):
    """Call `edited_files` in a subprocess so it sees the run's import path, not the caller's."""
    code = "import json, sys; from rfdiffusion1_opt import edits; print(json.dumps(edits.edited_files(sys.argv[1])))"
    env = dict(stack.child_environment()[0], PYTHONSAFEPATH="1")
    with contextlib.suppress(OSError, ValueError, IndexError):
        child = subprocess.run([sys.executable, "-c", code, root], env=env, capture_output=True, text=True)
        return json.loads(child.stdout.splitlines()[-1])
    return edited_files(root)


def need_stock(mode, find=edited_files) -> bool:
    """Warn of edits that `mode` could ignore, and return whether they call for mode `off`."""
    if (stack._mode_from_env(mode) or modes.default_mode()) not in ("exact", "fast") or not (root := stack.rfd_root()):
        return False
    edited = find(root)
    if changed := [name for name, could_be_ignored in edited.items() if could_be_ignored]:
        emit(
            f"{PREFIX} WARNING: using --mode off, which is slower, because your RFdiffusion differs from the "
            f"supported version: {', '.join(changed)}. Restore the supported version for full speed."
        )
    elif "rfdiffusion/inference/model_runners.py" in edited:
        emit(
            f"{PREFIX} WARNING: your edits to model_runners.py will run, but any changes they make to the network or "
            "the symmetry may be ignored. If they make any, use --mode off."
        )
    return bool(changed)
