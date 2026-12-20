"""Check that no kit code or settings are active, then run upstream `borzoi_sad.py`.

The script's SHA-256 must match the pinned hash. Arguments after `--` are passed to the script.

This module imports only the standard library.
"""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import sys
from typing import Iterable, List, Optional

PREFIX = "[borzoi-opt stock]"
EXIT_NOT_STOCK = 3
KIT_MODULE_NAMES = ("kitlib",)  # The kit's runtime package.
FORBIDDEN_PREFIXES = ("KIT_",)  # Environment variables the kit reads.
FORBIDDEN_NAMES = ("BORZOI_OPT",)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _forbidden(environ) -> List[str]:
    return sorted(k for k in environ if k in FORBIDDEN_NAMES or any(k.startswith(p) for p in FORBIDDEN_PREFIXES))


def _under(path: str, roots: List[str]) -> bool:
    p = os.path.realpath(path)
    return any(p == r or p.startswith(r + os.sep) for r in roots)


def kit_modules_loaded(kit_dirs: Iterable[str], modules=None) -> List[str]:
    modules = sys.modules if modules is None else modules
    roots = [os.path.realpath(d) for d in kit_dirs if d]
    return sorted(
        m
        for m, mod in list(modules.items())
        if m.split(".")[0] in KIT_MODULE_NAMES or (roots and _under(getattr(mod, "__file__", None) or "", roots))
    )


def env_proof(
    kit_dirs: Iterable[str],
    stock_entry: str,
    stock_sha256: Optional[str],
    environ=None,
    modules=None,
    path=None,
    meta_path=None,
) -> dict:
    environ = os.environ if environ is None else environ
    modules = sys.modules if modules is None else modules
    path = sys.path if path is None else path
    meta_path = sys.meta_path if meta_path is None else meta_path
    roots = [os.path.realpath(d) for d in kit_dirs if d]
    hits = _forbidden(environ)
    kit_mods = kit_modules_loaded(kit_dirs, modules)
    kit_dirs_on_path = sorted(p for p in path if p and roots and _under(p, roots))
    armed = [
        type(f).__name__
        for f in meta_path
        if type(f).__module__ == "borzoi_opt._autoload" and getattr(f, "armed", True)
    ]
    tf_loaded = "tensorflow" in modules
    entry_ok = os.path.isfile(stock_entry)
    got = _sha256(stock_entry) if entry_ok else None
    pinned = bool(stock_sha256) and got == stock_sha256
    proof = {
        "forbidden_present": hits,
        "kit_modules_loaded": kit_mods,
        "kit_dirs_on_path": kit_dirs_on_path,
        "autoload_armed": armed,
        "tensorflow_loaded_before_proof": tf_loaded,
        "stock_entry": stock_entry,
        "stock_entry_sha256": got,
        "stock_pin_sha256": stock_sha256,
        "stock_entry_pinned": pinned,
        "no_user_site": bool(sys.flags.no_user_site),
        "python": sys.executable,
        "ok": not (hits or kit_mods or kit_dirs_on_path or armed or tf_loaded) and entry_ok and pinned,
    }
    return proof


def _split(argv: List[str]):
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1 :]
    return argv, []


def run(argv: Optional[List[str]] = None) -> int:
    import argparse

    own, stock = _split(list(sys.argv[1:] if argv is None else argv))
    ap = argparse.ArgumentParser(
        description="Run the original borzoi_sad.py, after checking that no optimizations are loaded."
    )
    ap.add_argument("--proof-json", required=True)
    ap.add_argument("--stock-entry", required=True)
    ap.add_argument("--stock-sha256", default="")
    ap.add_argument(
        "--kit-dirs",
        default="",
        help=f"{os.pathsep}-separated directories of optimized code, which must not be imported or on sys.path",
    )
    a = ap.parse_args(own)
    kit_dirs = [d for d in a.kit_dirs.split(os.pathsep) if d]
    proof = env_proof(kit_dirs, a.stock_entry, a.stock_sha256 or None)
    proof["stock_argv"] = list(stock)
    os.makedirs(os.path.dirname(os.path.abspath(a.proof_json)), exist_ok=True)

    def write_proof() -> None:
        with open(a.proof_json, "w", encoding="utf-8") as fh:
            json.dump(proof, fh, indent=1, default=str)
            fh.write("\n")

    write_proof()
    if not proof["ok"]:
        print(
            f"{PREFIX} NOT ACTIVE: mode off needs the unmodified script with no optimizations loaded. Variables set: "
            f"{proof['forbidden_present']}, optimized modules loaded: {proof['kit_modules_loaded']}, their "
            f"directories on sys.path: {proof['kit_dirs_on_path']}, import hooks: {proof['autoload_armed']}, "
            f"TensorFlow already imported: {proof['tensorflow_loaded_before_proof']}, script unmodified: "
            f"{proof['stock_entry_pinned']} (sha256 {proof['stock_entry_sha256']}, expected "
            f"{proof['stock_pin_sha256']})",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_NOT_STOCK
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"{PREFIX} ENV-CLEAN ok: entry={a.stock_entry} sha256={str(proof['stock_entry_sha256'])[:12]}… "
            f"kit_modules=none kit_dirs=none autoload=none no_user_site={proof['no_user_site']}",
            file=sys.stderr,
            flush=True,
        )
    rc = 0
    try:
        sys.argv = [a.stock_entry] + list(stock)
        # Put the script's directory first, as Python would.
        if sys.path[0] == os.path.dirname(os.path.realpath(__file__)):
            sys.path[0] = os.path.dirname(os.path.realpath(a.stock_entry))
        runpy.run_path(a.stock_entry, run_name="__main__")
    except SystemExit as e:
        code = e.code
        rc = 0 if code is None else (code if isinstance(code, int) else 1)
    finally:
        proof["kit_modules_loaded_after"] = kit_modules_loaded(kit_dirs)
        write_proof()
        if proof["kit_modules_loaded_after"]:
            print(
                f"{PREFIX} WARNING: optimized modules were loaded while running the original script: "
                f"{proof['kit_modules_loaded_after']}",
                file=sys.stderr,
                flush=True,
            )
    return rc


def main(argv: Optional[List[str]] = None) -> int:
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
