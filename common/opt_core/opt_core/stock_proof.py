"""Check that an upstream run (mode `off`) starts in a clean process.

Before importing upstream, the child process checks environment variables, loaded modules, sys.path
and import hooks, then writes the result to a JSON file. A failed check exits with EXIT_NOT_STOCK.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Iterable, List, Mapping, Optional, Sequence

EXIT_NOT_STOCK = 3


def forbidden(environ: Mapping[str, str], prefixes: Iterable[str]) -> List[str]:
    prefixes = tuple(prefixes)
    return sorted(k for k in environ if any(k.startswith(p) for p in prefixes))


def strip_env(environ: Mapping[str, str], prefixes: Iterable[str], names: Iterable[str] = ()) -> tuple:
    prefixes = tuple(prefixes)
    names = set(names)
    out, stripped = {}, []
    for k, v in environ.items():
        if k in names or any(k.startswith(p) for p in prefixes):
            stripped.append(k)
        else:
            out[k] = v
    return out, sorted(stripped)


def _under(path: str, roots: Sequence[str]) -> bool:
    p = os.path.realpath(path)
    return any(p == r or p.startswith(r + os.sep) for r in roots)


def _roots(kit_dirs: Iterable[str]) -> List[str]:
    return [os.path.realpath(d) for d in kit_dirs if d]


def strip_pythonpath(value: Optional[str], kit_dirs: Iterable[str]) -> tuple:
    roots = _roots(kit_dirs)
    keep, stripped = [], []
    for e in (value or "").split(os.pathsep):
        if not e:
            continue
        (stripped if roots and _under(e, roots) else keep).append(e)
    return (os.pathsep.join(keep) or None), stripped


def _under_prefix(name: str, prefixes: Sequence[str]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def kit_modules_loaded(
    kit_dirs: Iterable[str], module_prefixes: Iterable[str], modules: Optional[Mapping] = None
) -> List[str]:
    """Return loaded kit modules, matched by name prefix or file location."""
    modules = sys.modules if modules is None else modules
    roots = _roots(kit_dirs)
    prefixes = tuple(module_prefixes)

    def _file(mod):
        f = getattr(mod, "__file__", None)
        return f if isinstance(f, str) and f else None

    return sorted(
        m
        for m, mod in list(modules.items())
        if (prefixes and _under_prefix(m, prefixes)) or (roots and _file(mod) is not None and _under(_file(mod), roots))
    )


CORE_ALLOWED_IN_STOCK = ("opt_core", "opt_core.stock_proof")  # opt_core modules allowed in an upstream process.
UPSTREAM_FIX_MODULE = "opt_core.upstream_fix"
CORE_ALLOWED_WITH_UPSTREAM_FIX = CORE_ALLOWED_IN_STOCK + (UPSTREAM_FIX_MODULE,)
# An upstream process may also load the modules that block public servers.
SERVER_GATE = ("opt_core.servers", "opt_core.of3_servers")


def core_modules_loaded(modules: Optional[Mapping] = None, allowed: Sequence[str] = CORE_ALLOWED_IN_STOCK) -> List[str]:
    modules = sys.modules if modules is None else modules
    return sorted(
        m for m in modules if (m == "opt_core" or m.startswith("opt_core.")) and m not in {*allowed, *SERVER_GATE}
    )


def armed_finders(meta_path: Optional[Sequence] = None, finder_module_suffix: str = "._autoload") -> List[str]:
    """Return class names of enabled autoload finders on `sys.meta_path`."""
    meta_path = sys.meta_path if meta_path is None else meta_path
    out = []
    for f in meta_path:
        mod = type(f).__module__ or ""
        if (mod.endswith(finder_module_suffix) or mod == "opt_core.autoload") and getattr(f, "armed", True):
            out.append(type(f).__name__)
    return out


def env_proof(
    *,
    env_absent: Iterable[str],
    kit_dirs: Iterable[str],
    module_prefixes: Iterable[str] = (),
    environ: Optional[Mapping] = None,
    modules: Optional[Mapping] = None,
    path: Optional[Sequence[str]] = None,
    meta_path: Optional[Sequence] = None,
    det_exception: Optional[dict] = None,
) -> dict:
    """Check that this process is clean and return the result as a dict."""
    environ = os.environ if environ is None else environ
    modules = sys.modules if modules is None else modules
    path = sys.path if path is None else path
    meta_path = sys.meta_path if meta_path is None else meta_path
    env_absent = list(env_absent)
    kit_dirs = list(kit_dirs)
    roots = _roots(kit_dirs)
    hits = forbidden(environ, env_absent)
    kit_mods = kit_modules_loaded(kit_dirs, module_prefixes, modules)
    kit_dirs_on_path = sorted(p for p in path if p and roots and os.path.exists(p) and _under(p, roots))
    armed = armed_finders(meta_path)
    sc = modules.get("sitecustomize")
    sc_file = getattr(sc, "__file__", None) if sc is not None else None
    kit_sitecustomize = sc_file if (sc_file and roots and _under(sc_file, roots)) else None
    torch_loaded = "torch" in modules
    core_extra = core_modules_loaded(modules)
    proof = {
        "env_absent": env_absent,
        "forbidden_present": hits,
        "kit_modules_loaded": kit_mods,
        "kit_dirs_on_path": kit_dirs_on_path,
        "autoload_armed": armed,
        "kit_sitecustomize": kit_sitecustomize,
        "torch_loaded_before_proof": torch_loaded,
        "core_modules_loaded": core_extra,
        "no_user_site": bool(sys.flags.no_user_site),
        "python": sys.executable,
        "det_exception": None,
    }
    if det_exception is None:
        proof["ok"] = not (
            hits or kit_mods or kit_dirs_on_path or armed or kit_sitecustomize or torch_loaded or core_extra
        )
        return proof
    dev = []
    exp_env = dict(det_exception.get("env") or {})
    exp_dirs = [os.path.realpath(d) for d in det_exception.get("pythonpath") or []]
    exp_forbidden = forbidden(exp_env, env_absent)
    if hits != exp_forbidden:
        dev.append(f"forbidden environment variables {hits}, expected {exp_forbidden}")
    for k, v in exp_env.items():
        if environ.get(k) != v:
            dev.append(f"{k}={environ.get(k)!r}, expected {v!r}")
    if sorted(os.path.realpath(p) for p in kit_dirs_on_path) != sorted(exp_dirs):
        dev.append(
            f"kit directories on sys.path {kit_dirs_on_path}, expected {list(det_exception.get('pythonpath') or [])}"
        )
    exp_sc = [os.path.join(d, "sitecustomize.py") for d in exp_dirs]
    if exp_sc and (not kit_sitecustomize or os.path.realpath(kit_sitecustomize) not in exp_sc):
        dev.append(f"sitecustomize is {kit_sitecustomize or sc_file or 'none'}, expected {exp_sc[0]}")
    allowed_mods = ["sitecustomize"] if exp_sc else []
    if [m for m in kit_mods if m not in allowed_mods]:
        dev.append(f"kit modules loaded {kit_mods}, expected {allowed_mods}")
    if armed:
        dev.append(f"autoload finder enabled: {armed}")
    proof["det_exception"] = {
        "env": exp_env,
        "pythonpath": list(det_exception.get("pythonpath") or []),
        "sitecustomize": kit_sitecustomize,
        "modules": kit_mods,
        "torch_loaded_by_sitecustomize": torch_loaded,
        "deviations": dev,
    }
    proof["ok"] = not dev
    return proof


def after_call_check(
    kit_dirs: Iterable[str],
    module_prefixes: Iterable[str] = (),
    *,
    lever_modules: Iterable[str] = (),
    det_exception: Optional[dict] = None,
    modules: Optional[Mapping] = None,
) -> dict:
    """Repeat the kit module check after the upstream call returns."""
    modules = sys.modules if modules is None else modules
    after = kit_modules_loaded(kit_dirs, module_prefixes, modules)
    allowed = ["sitecustomize"] if det_exception and det_exception.get("pythonpath") else []
    extra = [m for m in after if m not in allowed]
    levers = sorted(m for m in lever_modules if m in modules)
    return {"kit_modules_loaded_after": after, "lever_modules_imported": levers, "after_ok": not extra and not levers}


def violations_sentence(proof: Mapping) -> str:
    """Return an error message describing why the clean-process check failed."""
    if proof.get("det_exception"):
        return "deterministic settings do not match: " + "; ".join(proof["det_exception"]["deviations"])
    return (
        f"forbidden environment variables {proof['forbidden_present']}, kit modules {proof['kit_modules_loaded']}, "
        f"kit directories {proof['kit_dirs_on_path']}, autoload finders {proof['autoload_armed']}, kit sitecustomize "
        f"{proof['kit_sitecustomize']}, torch loaded {proof['torch_loaded_before_proof']}"
    )


def clean_sentence(proof: Mapping) -> str:
    return (
        f"absent={','.join(proof['env_absent']) or 'none'} "
        f"kit_modules={','.join(proof['kit_modules_loaded']) or 'none'} "
        f"kit_dirs={','.join(proof['kit_dirs_on_path']) or 'none'} no_user_site={proof['no_user_site']}"
    )


def stock_command(
    python: str,
    module: str,
    *,
    proof_json: str,
    env_absent: Iterable[str],
    kit_dirs: Iterable[str],
    args: Sequence[str],
    module_prefixes: Iterable[str] = (),
    det: Optional[dict] = None,
) -> List[str]:
    """Build the argv that launches the upstream child process."""
    cmd = [
        python, "-s", "-m", module, "--proof-json", proof_json, "--env-absent", ",".join(env_absent),
        "--kit-dirs", os.pathsep.join(kit_dirs),
    ]
    prefixes = list(module_prefixes)
    if prefixes:
        cmd += ["--module-prefixes", ",".join(prefixes)]
    if det:
        cmd += [
            "--det-env",
            ",".join(f"{k}={v}" for k, v in (det.get("env") or {}).items()),
            "--det-path",
            os.pathsep.join(det.get("pythonpath") or []),
        ]
    return cmd + ["--", *args]


def split_argv(argv: Sequence[str]) -> tuple:
    argv = list(argv)
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1 :]
    return argv, []


def parse_stock_argv(argv: Sequence[str], prog: str = "python -s -m <module>") -> tuple:
    """Parse child process arguments into `(options, upstream_args)`."""
    import argparse

    own, stock = split_argv(argv)
    ap = argparse.ArgumentParser(
        prog=prog, description="Run the original code after checking that no kit code is loaded."
    )
    ap.add_argument("--proof-json", required=True)
    ap.add_argument("--env-absent", required=True)
    ap.add_argument("--kit-dirs", default="")
    ap.add_argument("--module-prefixes", default="")
    ap.add_argument("--det-env", default="")
    ap.add_argument("--det-path", default="")
    a = ap.parse_args(own)
    a.env_absent = [s for s in a.env_absent.split(",") if s]
    a.kit_dirs = [d for d in a.kit_dirs.split(os.pathsep) if d]
    a.module_prefixes = [s for s in a.module_prefixes.split(",") if s]
    a.det_exception = None
    if a.det_env or a.det_path:
        a.det_exception = {
            "env": dict(kv.split("=", 1) for kv in a.det_env.split(",") if kv),
            "pythonpath": [d for d in a.det_path.split(os.pathsep) if d],
        }
    return a, stock


def write_proof(path: str, proof: Mapping) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(proof, fh, indent=1, default=str)
        fh.write("\n")
    return path
