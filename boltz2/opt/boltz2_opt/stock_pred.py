"""Run upstream `boltz predict` for mode `off` in a process verified free of kit optimizations."""

from __future__ import annotations

import glob
import hashlib
import importlib.metadata as md
import json
import os
import sys
from typing import List, Optional

PREFIX = "[boltz2-opt stock]"
EXIT_NOT_STOCK = 3
STOCK_ENTRY = ("boltz.main", "cli")


# Package modules exempt from the kit-module check.
OWN_MODULES = ("boltz2_opt", "boltz2_opt.stock_pred", "boltz2_opt._autoload", "boltz2_opt.kernels")


def _tree_digest(root: str):  # Return (count, SHA-256) of all .py files concatenated in sorted order, as in PINS.json.
    files = sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True))
    h = hashlib.sha256()
    for f in files:
        with open(f, "rb") as fh:
            h.update(fh.read())
    return len(files), h.hexdigest()


def env_proof(
    environ,
    env_absent: List[str],
    kit_modules: List[str],
    kit_dirs: List[str],
    pins: Optional[dict] = None,
    modules=None,
    path=None,
) -> dict:
    """Report whether this process is free of kit code and whether boltz matches `pins`."""
    from opt_core import stock_proof as core

    modules = sys.modules if modules is None else modules
    path = sys.path if path is None else path
    scanned = {k: v for k, v in list(modules.items()) if k not in OWN_MODULES}
    proof = core.env_proof(
        env_absent=list(env_absent),
        kit_dirs=list(kit_dirs),
        module_prefixes=list(kit_modules),
        environ=environ,
        modules=scanned,
        path=list(path),
    )
    problems = [] if proof["ok"] else [core.violations_sentence(proof)]
    if proof.get("core_modules_loaded"):
        problems.append(f"unexpected opt_core modules loaded: {','.join(proof['core_modules_loaded'])}")
    boltz_ok = None
    tree = None
    if pins:
        try:
            ver = md.version("boltz")
        except md.PackageNotFoundError:
            ver = None
        import importlib.util

        spec = importlib.util.find_spec("boltz")
        root = os.path.dirname(spec.origin) if spec and spec.origin else None
        want = pins["upstream"]["installed_tree"]
        if root:
            n, sha = _tree_digest(root)
            tree = {"root": root, "n_py_files": n, "sha256_all_py_concat": sha}
            boltz_ok = ver == pins["boltz_version"] and n == want["n_py_files"] and sha == want["sha256_all_py_concat"]
        else:
            boltz_ok = False
        if not boltz_ok:
            problems.append(
                f"installed boltz does not match the expected version or source files: version {ver}, files {tree}"
            )
    sc = modules.get("sitecustomize")
    proof.update(
        {
            "ok": bool(proof["ok"]) and not problems,
            "problems": problems,
            "executable": sys.executable,
            "python": sys.version.split()[0],
            "cwd": os.getcwd(),
            "environment_kept": {
                k: environ[k] for k in ("BOLTZ_CACHE", "TRITON_CACHE_DIR", "CUDA_VISIBLE_DEVICES") if k in environ
            },
            "forbidden_prefixes": list(env_absent),
            "kit_dirs": list(kit_dirs),
            "sitecustomize": getattr(sc, "__file__", None) if sc else None,
            "boltz_pinned": boltz_ok,
            "boltz_tree": tree,
            "modules_at_proof": len(modules),
        }
    )
    return proof


def without_secrets(words: list) -> str:
    """Return the command line with MSA server secrets masked."""
    secret = ("--msa_server_password", "--api_key_value")
    return " ".join(
        "***" if before in secret else word.split("=")[0] + "=***" * ("=" in word) if word.startswith(secret) else word
        for before, word in zip(["", *words], words)
    )


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print(
            f"{PREFIX} usage: python -s -m boltz2_opt.stock_pred --env-absent A,B --kit-modules M,N --kit-dirs D1,D2 "
            "--pins PINS [--proof-only 1] [--kernels-route stock|default --kernels-expect SPEC --kernels-settings W "
            "--kernels-json P] -- predict ...",
            file=sys.stderr,
        )
        return 2
    i = argv.index("--")
    opts, stock_args = argv[:i], argv[i + 1 :]
    from . import kernels  # `env_proof` exempts `kernels`, whose import loads only the standard library.

    kopts, opts = kernels.parse_cli_opts(opts)
    o = {}
    it = iter(opts)
    for k in it:
        o[k] = next(it, "")
    pins = json.load(open(o["--pins"])) if o.get("--pins") else None
    proof = env_proof(
        os.environ,
        [x for x in o.get("--env-absent", "").split(",") if x],
        [x for x in o.get("--kit-modules", "").split(",") if x],
        [x for x in o.get("--kit-dirs", "").split(",") if x],
        pins,
    )
    proof["stock_args"] = stock_args
    if not proof["ok"]:
        print(f"{PREFIX} NOT STOCK: " + "; ".join(proof["problems"]), flush=True)
        return EXIT_NOT_STOCK
    if o.get("--proof-only") == "1":
        print(f"{PREFIX} environment verified as the original boltz (check only, nothing run)", flush=True)
        return 0
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"{PREFIX} proven stock: boltz {pins['boltz_version'] if pins else '?'} at "
            f"{proof['boltz_tree']['root'] if proof['boltz_tree'] else '?'}; running: boltz "
            f"{without_secrets(stock_args)}",
            flush=True,
        )
    import importlib

    entry = getattr(importlib.import_module(STOCK_ENTRY[0]), STOCK_ENTRY[1])
    from . import phase

    phase.install()
    if kopts:
        kernels.install(mode="stock", **kopts)
    try:
        entry.main(args=stock_args, prog_name="boltz", standalone_mode=True)
    except SystemExit as e:
        return int(e.code or 0) if not isinstance(e.code, str) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
