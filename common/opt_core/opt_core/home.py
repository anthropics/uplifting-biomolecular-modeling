"""Locate a kit's root directory and manage sys.path."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

ENV_TREE = "MODEL_OPT"


class HomeError(RuntimeError):
    """Raised when the kit's root directory lacks required entries."""


def _is_another_kit(home: str, package_file: str) -> bool:
    """Return True if `home` is another kit's directory.

    Sourcing a kit's config leaves MODEL_OPT set to that kit in the shell.
    """
    packages = (
        [path.name for path in Path(home, "opt").glob("*_opt")] if os.path.isfile(os.path.join(home, "run.sh")) else []
    )
    return bool(packages) and Path(package_file).absolute().parent.name not in packages


def tree_home(
    package_file: str,
    *,
    env_tree: str = ENV_TREE,
    env_home: Optional[str] = None,
    levels: int = 2,
    require: Iterable[str] = (),
    environ: Optional[Mapping[str, str]] = None,
) -> str:
    """Return the kit's root directory from the environment, or else from the package's location."""
    environ = os.environ if environ is None else environ
    if env_home and environ.get(env_home):
        home, how = os.path.abspath(environ[env_home]), f"${env_home}"
    elif env_tree and environ.get(env_tree) and not _is_another_kit(environ[env_tree], package_file):
        home, how = os.path.abspath(environ[env_tree]), f"${env_tree}"
    else:
        d = os.path.dirname(os.path.abspath(package_file))
        for _ in range(levels):
            d = os.path.dirname(d)
        home, how = d, f"{levels} levels above the package"
    missing = [r for r in require if not os.path.exists(os.path.join(home, r))]
    if missing:
        variables = " or ".join(v for v in (env_home, env_tree) if v)
        raise HomeError(
            f"kit directory {home} ({how}) is missing {', '.join(missing)}. Set {variables} to the kit directory."
        )
    return home


def opt_home(package_file: str, **kw) -> str:
    return os.path.join(tree_home(package_file, **kw), "opt")


def kit_path(tree: str, *rel: str) -> str:
    return os.path.join(tree, *rel)


def place_on_sys_path(entries: Sequence[str], *, after: Optional[str] = None, path: Optional[list] = None) -> list:
    """Put `entries` on sys.path, after `after` if it is an existing entry, else at the front."""
    path = sys.path if path is None else path
    entries = [os.path.abspath(e) for e in entries]
    for e in entries:
        while e in path:
            path.remove(e)
    at = 0
    if after is not None and after in path:
        at = path.index(after) + 1
    for i, e in enumerate(entries):
        path.insert(at + i, e)
    return path
