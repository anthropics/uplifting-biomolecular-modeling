"""Locate and check the Borzoi kit and the pinned upstream scripts.

The `optimized_scripts/` directory contains the entry script generated from the upstream script's bytes.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
from typing import Dict, Optional

KIT_RELPATH = os.path.join("opt", "datapath", "pipeline_tf")
FROZEN = "optimized_scripts"
KIT_NAME = f"pipeline_tf.{FROZEN}"  # Same as `_KIT_STAMP["kit"]` in the kit's optimized_scripts/borzoi_sad.py.
KIT_COMPOSITION = {"KIT_FWD": "1"}  # Enables the optimized forward pass.
ENTRY = "borzoi_sad.py"
SED_ENTRY = "borzoi_sed.py"
STOCK_SCRIPTS_REL = os.path.join("src", "scripts")
PINS_RELPATH = os.path.join("stock", "PINS.json")


class KitError(RuntimeError):
    """Raised when the constants in the kit's writer.py are missing or invalid."""


def sha256_file(path: str, bufsize: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _is_another_kit(folder: str) -> bool:
    return os.path.isfile(os.path.join(folder, "opt", "pyproject.toml")) and not os.path.isdir(
        os.path.join(folder, "opt", "borzoi_opt")
    )


def model_root() -> str:
    """Return the borzoi/ directory from $MODEL_OPT, else the one containing this package.

    $MODEL_OPT is ignored if it points to another model's kit.
    """
    env = os.environ.get("MODEL_OPT")
    if env and not _is_another_kit(env):
        return os.path.abspath(env)
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def kit_dir(root: Optional[str] = None) -> str:
    return os.path.join(root or model_root(), KIT_RELPATH)


def frozen_name() -> str:
    return FROZEN


def kit_name() -> str:
    return KIT_NAME


def frozen_dir(root: Optional[str] = None) -> str:
    return os.path.join(kit_dir(root), FROZEN)


def kit_entry(script: str = ENTRY, root: Optional[str] = None) -> str:
    return os.path.join(frozen_dir(root), script)


def kit_tests_dir(root: Optional[str] = None) -> str:
    return os.path.join(kit_dir(root), "tests")


def declared_frozen_dirs(kd: str) -> Optional[tuple]:
    p = os.path.join(kd, "__init__.py")
    if not os.path.isfile(p):
        return None
    for node in ast.parse(open(p, encoding="utf-8").read()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "FROZEN_DIRS" for t in node.targets
        ):
            v = ast.literal_eval(node.value)
            return tuple(v) if isinstance(v, (tuple, list)) else None
    return None


def check_kit(root: Optional[str] = None) -> dict:
    """Check that the `optimized_scripts/` directory and its entry script exist."""
    kd, fd = kit_dir(root), frozen_dir(root)
    if not os.path.isdir(kd):
        return {
            "ok": False,
            "dir": kd,
            "frozen": FROZEN,
            "reason": f"kit directory not found: {kd} (MODEL_OPT={os.environ.get('MODEL_OPT')!r})",
        }
    entry = os.path.join(fd, ENTRY)
    reasons = []
    if not os.path.isdir(fd):
        reasons.append(f"directory of optimized code not found: {fd}")
    elif not os.path.isfile(entry):
        reasons.append(f"optimized script not found: {entry}")
    return {
        "ok": not reasons,
        "dir": kd,
        "frozen": FROZEN,
        "frozen_dir": fd,
        "entry": entry,
        "declared_frozen_dirs": declared_frozen_dirs(kd),
        "reason": "; ".join(reasons) if reasons else None,
    }


_ENV_READ = re.compile(r"""(?:environ\.get|environ\[|getenv)\(?\s*['"](KIT_[A-Z0-9_]+)['"]""")


def kit_env_names(root: Optional[str] = None) -> tuple:
    fd = frozen_dir(root)
    names = set()
    for d in (fd, os.path.join(fd, "kitlib")):
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".py"):
                names.update(_ENV_READ.findall(open(os.path.join(d, f), encoding="utf-8").read()))
    return tuple(sorted(names))


def writer_table(root: Optional[str] = None) -> dict:
    """Parse the writer constants in the kit's writer.py without importing it."""
    p = os.path.join(frozen_dir(root), "kitlib", "writer.py")
    tree = ast.parse(open(p, encoding="utf-8").read())
    consts: Dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in ("WRITER", "TIER", "WRITER_STATS"):
                    consts[t.id] = ast.literal_eval(node.value)
    missing = [k for k in ("WRITER", "TIER", "WRITER_STATS") if k not in consts]
    if missing or not isinstance(consts.get("WRITER"), str) or not isinstance(consts.get("TIER"), str):
        raise KitError(f"could not read the settings in {p} (missing: {missing}). Restore this file if it was edited.")
    return {"writer": consts["WRITER"], "tier": consts["TIER"], "stats": tuple(consts["WRITER_STATS"]), "file": p}


def pins(root: Optional[str] = None) -> dict:
    p = os.path.join(root or model_root(), PINS_RELPATH)
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def stock_script_pin(script: str = ENTRY, root: Optional[str] = None) -> Optional[dict]:
    try:
        return dict(pins(root)["stock_scripts"][script])
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _absolute(file: str) -> str:
    """Make `file` absolute, resolving symlinks before '..'.

    Plain os.path.abspath could name a different file than the one the OS opens.
    """
    folder, name = os.path.split(file)
    return (
        os.path.join(os.path.realpath(folder, strict=True), name)
        if os.pardir in folder.split(os.sep)
        else os.path.abspath(file)
    )


def stock_entry(script: str = ENTRY, environ=None) -> Optional[str]:
    """Return upstream's script under $BORZOI_DIR, else the one on PATH."""
    environ = os.environ if environ is None else environ
    bd = environ.get("BORZOI_DIR")
    if bd:
        p = os.path.join(bd, STOCK_SCRIPTS_REL, script)
        if os.path.isfile(p):
            return _absolute(p)
    # Skip "." and empty PATH entries so a local script isn't mistaken for Borzoi's.
    w = shutil.which(script, path=os.pathsep.join(d for d in os.get_exec_path(environ) if os.path.normpath(d) != "."))
    return _absolute(w) if w else None


def check_stock(script: str = ENTRY, root: Optional[str] = None, environ=None) -> dict:
    """Check that upstream's script exists and its SHA-256 matches the pin."""
    entry = stock_entry(script, environ)
    pin = stock_script_pin(script, root)
    if entry is None:
        return {
            "ok": False,
            "entry": None,
            "pinned": False,
            "sha256": None,
            "pin": pin,
            "reason": f"{script} not found. Set BORZOI_DIR to your borzoi repository, or put {script} on PATH",
        }
    got = sha256_file(entry)
    if pin is None:
        return {
            "ok": False,
            "entry": entry,
            "pinned": False,
            "sha256": got,
            "pin": None,
            "reason": f"stock/PINS.json has no checksum for {script!r}",
        }
    ok = got == pin.get("sha256")
    return {
        "ok": ok,
        "entry": entry,
        "pinned": ok,
        "sha256": got,
        "pin": pin,
        "reason": None
        if ok
        else f"{entry} differs from the pinned version (sha256 {got[:12]}…, expected {str(pin.get('sha256'))[:12]}…)",
    }


def same_code(script: str, entry: str) -> bool:
    with open(script, "rb") as theirs, open(entry, "rb") as ours:
        try:
            return ast.dump(ast.parse(theirs.read())) == ast.dump(
                ast.parse(re.sub(rb"(?ms)^ *# ---- .*?^ *# ---- end kit.*?$", b"", ours.read()))
            )
        except SyntaxError:
            return False


def is_kit_entry(path: str, script: str = ENTRY, root: Optional[str] = None) -> bool:
    if not path:
        return False
    p = os.path.realpath(path)
    try:
        if os.path.samefile(p, kit_entry(script, root)):
            return True
    except OSError:
        pass
    d = os.path.dirname(p)
    if os.path.basename(p) == script and os.path.isdir(os.path.join(d, "kitlib")):
        try:
            return sha256_file(p) == sha256_file(kit_entry(script, root))
        except OSError:
            return False
    return False
