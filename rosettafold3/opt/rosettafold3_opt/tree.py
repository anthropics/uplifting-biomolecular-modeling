"""Classify an installed rf3 package as upstream, patched or unknown.

Mode `off` needs the upstream files because the patched `graph_flags.py` enables CUDA graphs by default.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from importlib.machinery import PathFinder
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

from . import _core

_gates = _core.load("gates")

# Files install.sh overwrites. Upstream has no `graph_flags.py`.
RF3_FILES = (
    "rf3/graph_flags.py",
    "rf3/diffusion_samplers/inference_sampler.py",
    "rf3/model/RF3_structure.py",
    "rf3/model/layers/af3_diffusion_transformer.py",
    "rf3/loss/loss.py",
)
STATES = ("stock", "patched")
PATCHED_DIR = "patched"


def stock_src_path(rel: str) -> str:
    return os.path.join("models", "rf3", "src", rel)


def sha256_file(path: str) -> Optional[str]:
    if not os.path.isfile(path):
        return None
    return _gates.sha256_file(path)


@dataclass(frozen=True)
class Digests:
    patched: Dict[str, str]
    stock: Dict[str, str]
    sources: Dict[str, str]


def digests(kit_home: str, stock_src: str) -> Digests:
    """Hash the kit's patched files and the corresponding upstream files."""

    def need(path: str) -> str:
        d = sha256_file(path)
        if d is None:
            raise FileNotFoundError(f"Reference file not found in this checkout: {path}")
        return d

    sources: Dict[str, str] = {}
    patched = {}
    for rel in RF3_FILES:
        p = os.path.join(kit_home, PATCHED_DIR, rel)
        patched[rel] = need(p)
        sources[f"patched:{rel}"] = p
    stock = {}
    for rel in RF3_FILES[1:]:
        p = os.path.join(stock_src, stock_src_path(rel))
        stock[rel] = need(p)
        sources[f"stock:{rel}"] = p
    return Digests(patched, stock, sources)


@dataclass
class TreeState:
    site_packages: str
    state: str
    files: Dict[str, str] = field(default_factory=dict)
    shas: Dict[str, Optional[str]] = field(default_factory=dict)
    unknown: List[str] = field(default_factory=list)

    @property
    def rf3_count(self) -> str:
        want = "patched" if self.state == "patched" else "stock"
        n = sum(
            1
            for f in RF3_FILES
            if self.files.get(f) == want or (want == "stock" and f == RF3_FILES[0] and self.files.get(f) == "absent")
        )
        return f"{self.state}({n}/{len(RF3_FILES)})"

    def line(self) -> str:
        return f"tree={self.rf3_count} site-packages={self.site_packages}"


def _same_code(*paths) -> bool:
    """Return whether the Python files differ only in comments, docstrings and formatting."""
    try:
        trees = [ast.parse(Path(path).read_bytes()) for path in paths]
    except (OSError, SyntaxError, TypeError, ValueError):
        return False
    for node in (node for tree in trees for node in ast.walk(tree)):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            node.value.value = ""
    return len(set(map(ast.dump, trees))) == 1


def classify(site_packages: str, lists: Digests) -> TreeState:
    """Hash the rf3 files under `site_packages` and classify the installation."""
    files: Dict[str, str] = {}
    shas: Dict[str, Optional[str]] = {}
    for f in RF3_FILES:
        s = sha256_file(os.path.join(site_packages, f))
        shas[f] = s
        if s is None:
            files[f] = "absent"
        elif s == lists.patched.get(f):
            files[f] = "patched"
        elif s == lists.stock.get(f):
            files[f] = "stock"
        elif _same_code(os.path.join(site_packages, f), lists.sources.get(f"patched:{f}")):
            files[f] = "patched"
        else:
            files[f] = "unknown"
    rf3 = [files[f] for f in RF3_FILES]
    if rf3[0] == "absent" and all(c == "stock" for c in rf3[1:]):
        state = "stock"
    elif all(c == "patched" for c in rf3):
        state = "patched"
    else:
        state = "unknown"
    unknown = [f for f, c in files.items() if c == "unknown"]
    return TreeState(site_packages, state, files, shas, unknown)


_LOCATE = (
    "import importlib.util, os, sys; s = importlib.util.find_spec(sys.argv[1]); "
    "print(os.path.dirname(os.path.dirname(os.path.abspath(s.origin))) if s and s.origin else 'ABSENT')"
)


def locate_of(python: str, package: str = "rf3", timeout: float = 120) -> str:
    """Return the directory where interpreter `python` finds `package`, without importing it."""
    r = subprocess.run([python, "-c", _LOCATE, package], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{python} cannot locate {package}: {(r.stderr or r.stdout).strip()[-400:]}")
    lines = [ln.strip() for ln in r.stdout.strip().splitlines() if ln.strip()]
    d = lines[-1] if lines else "ABSENT"
    if d == "ABSENT":
        raise RuntimeError(
            f"{python}: the {package} package is not installed (the required version is listed in stock/PINS.json)"
        )
    return d


COPIED_FROM = "rosettafold3_opt_copied_from.json"


def missed_edits(site_packages: str, added: bool = True) -> list:
    """Return upstream files edited since install.

    With `added`, also return new files.
    """

    def as_pip_wrote(copy):  # In a container, dates can't tell which of the two files was edited.
        digest = base64.urlsafe_b64encode(hashlib.sha256(copy.read_bytes()).digest()).rstrip(b"=")
        return any(digest in record.read_bytes() for record in Path(sources["rf3"]).parent.glob("rc_foundry-*/RECORD"))

    def changed(source, copied):
        file, copy = source.stat(), copied.stat()
        if file.st_mtime < copy.st_mtime and as_pip_wrote(copied):
            return True
        # Check ctime too, since `rsync -a` preserves old mtimes.
        return file.st_mtime > copy.st_mtime or (
            file.st_mtime < copy.st_mtime and copy.st_ctime <= installed < file.st_ctime
        )

    def takes_part(file, copy):  # A new file counts if it takes an installed module's name, or the command names it.
        named = f"{file.parent.name}={file.stem}", f".{file.stem}."
        module = copy.parent if file.name == "__init__.py" else copy.with_suffix("")
        taken = module.is_dir() and file.stat().st_size or os.path.exists(f"{module}.py")
        return (file.suffix == ".py" and taken) or any(
            word.lstrip("+").removesuffix(".yaml") == named[0] or "_target_=" in word and named[1] in word
            for word in sys.argv
        )

    try:
        # install.sh writes this backup once, at the end of the first install, so its mtime marks install time.
        backup = Path(site_packages, "rf3/loss/loss.py.hoist_orig")
        installed = backup.stat().st_mtime if backup.exists() else 0
        sources = json.loads(Path(site_packages, COPIED_FROM).read_text())
        pairs = [
            (file, Path(site_packages, name, file.relative_to(top)))
            for name, top in sources.items()
            for file in Path(top).rglob("*")
            if file.suffix in (".py", ".yaml")
            and not file.name.startswith((".", "version.py"))
            and ".ipynb_checkpoints" not in file.parts
        ]
        pairs = [(file, kept if (kept := Path(f"{copy}.hoist_orig")).exists() else copy) for file, copy in pairs]
        missed = [
            file
            for file, copy in pairs
            if (
                changed(file, copy) and file.read_bytes() != copy.read_bytes()
                if copy.exists()
                else added or takes_part(file, copy)
            )
        ]
    except (OSError, ValueError):
        return []
    return missed


def use_sources(site_packages: str, edited: list) -> bool:
    """Redirect imports of upstream packages to their source directories, if still possible.

    Use a meta_path hook, not sys.path, because spawned workers inherit sys.path.
    """
    sources = json.loads(Path(site_packages, COPIED_FROM).read_text())
    if "foundry" in sys.modules and any(file.is_relative_to(sources["foundry"]) for file in edited):
        return False
    sys.meta_path.insert(
        0,
        SimpleNamespace(
            find_spec=lambda name, *_: PathFinder.find_spec(name, [os.path.dirname(sources[name])])
            if name in sources
            else None
        ),
    )
    if "rf3" in sys.modules:
        sys.modules["rf3"].__path__ = [sources["rf3"]]
    return True


def use_added(site_packages: str, loaded: set) -> None:
    """Import modules that the installed copy lacks from upstream's source, and note them in `loaded`."""
    sources = json.loads(Path(site_packages, COPIED_FROM).read_text())

    def find_spec(name, *_):
        top, *below = name.split(".")
        if spec := top in sources and PathFinder.find_spec(name, [os.path.join(sources[top], *below[:-1])]):
            loaded.add(name + ".")
            return spec

    sys.meta_path.append(SimpleNamespace(find_spec=find_spec))


def this_site_packages() -> str:
    import importlib.util

    s = importlib.util.find_spec("rf3")
    if s is None or not s.origin:
        raise RuntimeError(
            "the rf3 package is not installed in this interpreter (the required version is listed in stock/PINS.json)"
        )
    return os.path.dirname(os.path.dirname(os.path.abspath(s.origin)))


def state_of(python: Optional[str], lists: Digests) -> TreeState:
    return classify(this_site_packages() if python is None else locate_of(python), lists)


def expect(ts: TreeState, *states: str) -> None:
    if ts.state not in states:
        detail = ", ".join(f"{f}={c}" for f, c in ts.files.items())
        raise RuntimeError(
            f"unexpected state of the installed rf3 files in {ts.site_packages}: got {ts.state!r}, expected "
            f"{'|'.join(states)}: {detail}"
        )
