"""Run unmodified ProGen2 sample.py or likelihood.py in a clean process (mode `off`).

A compatibility layer lets upstream's model class run on the pinned transformers version.

Usage, from the upstream run directory:
    python -s -m progen2_opt.stock_cli --script likelihood.py -- --model progen2-small --context 1MK...
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

from . import outputs, report, stack, stock_compat

PREFIX = "[progen2-opt stock]"
KIT_MODULE_PREFIXES = (
    "progen2_engines.progen2",
    "progen2_decode",
    "sampler_exact",
    "oneread_loader",
    "kit_t1",
    "progen2_engines.compare.bit_equal",
)
# Paths whose presence marks a sys.path entry as a kit directory.
KIT_PATH_MARKERS = ("progen2_decode.py", os.path.join("progen2_engines", "progen2", "kits"))
LOAD_RE = "loading parameters took "
ITEM_ARGS = "MODEL_OPT_ITEM_ARGS"


def env_absent_spec(pins: Optional[dict]) -> List[str]:
    """Return variable names, or prefixes ending in '_', that must be absent."""
    env_rules = (pins or {}).get("stock_environment") or {}
    return list(env_rules.get("must_be_absent_prefixes") or (pins or {}).get("must_be_absent") or ("PROGEN2_",))


def env_allowed(pins: Optional[dict], data_env: Tuple[str, ...]) -> Tuple[str, ...]:
    env_rules = (pins or {}).get("stock_environment") or {}
    return tuple(dict.fromkeys(list(env_rules.get("allowed_exceptions") or []) + list(data_env)))


def _forbidden(environ, spec) -> list:
    hits = []
    for s in spec:
        for k in environ:
            if k.startswith(s) if s.endswith("_") else k == s:
                hits.append(k)
    return sorted(set(hits))


CLEAN_RECORD: Dict[str, list] = {"stripped": [], "kept": []}


def clean_env(environ: Dict[str, str], spec: List[str], allowed: Tuple[str, ...]) -> Dict[str, str]:
    """Return the environment without forbidden variables or kit directories on PYTHONPATH."""
    env = {
        k: v
        for k, v in environ.items()
        if k in allowed or not any((k.startswith(s) if s.endswith("_") else k == s) for s in spec)
    }
    CLEAN_RECORD["stripped"] = sorted(k for k in environ if k not in env)
    CLEAN_RECORD["kept"] = sorted(k for k in env if k in allowed)
    pp = [p for p in (env.get("PYTHONPATH") or "").split(os.pathsep) if p and not _is_kit_dir(p)]
    if pp:
        env["PYTHONPATH"] = os.pathsep.join(pp)
    else:
        env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _is_kit_dir(p: str) -> bool:
    return any(os.path.exists(os.path.join(p, m)) for m in KIT_PATH_MARKERS)


def env_proof(env_absent: List[str], environ=None, modules=None, path=None, allowed: Tuple[str, ...] = ()) -> dict:
    """Check this process for forbidden variables, kit modules and kit paths.

    Raises RuntimeError listing every violation.
    """
    environ = os.environ if environ is None else environ
    modules = sys.modules if modules is None else modules
    path = sys.path if path is None else path
    hits = [h for h in _forbidden(environ, env_absent) if h not in allowed]
    kit_mods = sorted(m for m in modules if m.startswith(KIT_MODULE_PREFIXES))
    kit_dirs = sorted(p for p in path if p and _is_kit_dir(p))
    torch_loaded = "torch" in modules
    proof = {
        "env_absent": list(env_absent),
        "env_allowed": list(allowed),
        "forbidden_present": hits,
        "kit_modules": kit_mods,
        "kit_dirs": kit_dirs,
        "torch_loaded_before_proof": torch_loaded,
        "no_user_site": bool(sys.flags.no_user_site),
        "cwd": os.getcwd(),
        "argv": list(sys.argv),
    }
    bad = []
    if hits:
        bad.append(f"these environment variables must be unset: {hits}")
    if kit_mods:
        bad.append(f"kit modules loaded: {kit_mods}")
    if kit_dirs:
        bad.append(f"kit directories on sys.path: {kit_dirs}")
    if bad:
        raise RuntimeError("cannot run the original code on its own: " + "; ".join(bad))
    return proof


def proof_line(proof: dict) -> str:
    stripped = ",".join(proof.get("stripped") or []) or "none"
    kept = ",".join(proof.get("kept") or proof.get("env_allowed") or []) or "none"
    ENV_CLEAN_FMT = f"[progen2-opt stock] ENV-CLEAN ok stripped={stripped} kept={kept}"
    return (
        ENV_CLEAN_FMT + f" absent={','.join(proof['env_absent'])} kit_modules=none kit_dirs=none "
        f"no_user_site={proof['no_user_site']} cwd={proof['cwd']}"
    )


def proc_line(route: str, upstream_name: str, pid: int, cwd: str) -> str:
    size = upstream_name[len("progen2-") :] if upstream_name.startswith("progen2-") else upstream_name
    STOCK_PROC_FMT = f"[progen2-opt stock] {route} progen2-{size} pid={pid} cwd={cwd}"
    return STOCK_PROC_FMT


def load_wall_of_stdout(stdout: str) -> Optional[float]:
    """Parse upstream's `loading parameters took <s>s` line."""
    for l in stdout.splitlines():
        if l.startswith(LOAD_RE):
            try:
                return float(l[len(LOAD_RE) :].rstrip().rstrip("s"))
            except ValueError:
                return None
    return None


def script_of(route: str) -> str:
    return {"sample": "sample.py", "score": "likelihood.py"}[route]


def item_argv(route: str, item: dict, upstream_name: str, job_argv: List[str]) -> List[str]:
    """Build the script arguments for one item of a job."""
    if route == "sample":
        return ["--model", upstream_name] + list(job_argv) + outputs.sample_argv(item)
    return ["--model", upstream_name] + list(job_argv) + ["--context", item["context"]]


def child_command(
    route: str, script_argv: List[str], env_absent: List[str], allowed: Tuple[str, ...] = ()
) -> List[str]:
    cmd = [
        stack.python(), "-s", "-m", "progen2_opt.stock_cli", "--script", script_of(route),
        "--env-absent", ",".join(env_absent),
    ]
    if allowed:
        cmd += ["--env-allowed", ",".join(allowed)]
    if CLEAN_RECORD["stripped"] or CLEAN_RECORD["kept"]:
        cmd += ["--stripped", ",".join(CLEAN_RECORD["stripped"]), "--kept", ",".join(CLEAN_RECORD["kept"])]
    return cmd + ["--"] + list(script_argv)


def run_passthrough(
    route: str,
    script_argv: List[str],
    upstream_name: str,
    workdir: str,
    env: Dict[str, str],
    env_absent: List[str],
    allowed: Tuple[str, ...] = (),
) -> dict:
    """Run upstream in a child process that shares this process's stdout and stderr."""
    cmd = child_command(route, script_argv, env_absent, allowed)
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, cwd=workdir, env=env)
    report.status(proc_line(route, upstream_name, p.pid, workdir))
    try:
        rc = p.wait(timeout=stack.PROCESS_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = p.wait()
        print(f"{PREFIX} timed out after {stack.PROCESS_TIMEOUT_S}s and was stopped", file=sys.stderr, flush=True)
    return {"rc": rc, "wall_s": time.monotonic() - t0, "cmd": cmd, "pid": p.pid}


def run_item(
    route: str,
    item: dict,
    upstream_name: str,
    workdir: str,
    env: Dict[str, str],
    env_absent: List[str],
    allowed: Tuple[str, ...] = (),
    job_argv: Optional[List[str]] = None,
) -> dict:
    """Run upstream on one job item, capturing its output."""
    argv = item_argv(route, item, upstream_name, list(job_argv or []))
    # Pass the item in the environment, since other users can read a command line.
    env = {**env, ITEM_ARGS: json.dumps(argv, ensure_ascii=False)}
    cmd = child_command(route, [ITEM_ARGS], env_absent, allowed)
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, cwd=workdir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    report.status(proc_line(route, upstream_name, p.pid, workdir))
    try:
        out, err = p.communicate(timeout=stack.PROCESS_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        p.kill()
        out, err = p.communicate()
        err = (err or "") + f"\n{PREFIX} timed out after {stack.PROCESS_TIMEOUT_S}s and was stopped"
    wall = time.monotonic() - t0
    return {
        "rc": p.returncode,
        "wall_s": wall,
        "stdout": out,
        "stderr": err,
        "block": outputs.block_of_stdout(route, out),
        "load_s": load_wall_of_stdout(out),
        "cmd": cmd,
        "pid": p.pid,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -s -m progen2_opt.stock_cli", allow_abbrev=False)
    ap.add_argument("--script", required=True, choices=("sample.py", "likelihood.py"))
    ap.add_argument(
        "--env-absent",
        default="PROGEN2_",
        help="comma-separated environment variables that must be unset; a name ending in '_' is a prefix",
    )
    ap.add_argument("--env-allowed", default="", help="comma-separated exceptions to --env-absent")
    ap.add_argument("--stripped", default="", help="comma-separated variables that the caller removed (for logging)")
    ap.add_argument("--kept", default="", help="comma-separated variables that the caller kept (for logging)")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="arguments for the script, after --")
    a = ap.parse_args(argv)
    rest = a.rest[1:] if a.rest and a.rest[0] == "--" else a.rest
    if rest == [ITEM_ARGS]:
        rest = json.loads(os.environ.pop(ITEM_ARGS))
    spec = [s for s in a.env_absent.split(",") if s]
    proof = env_proof(spec, allowed=tuple(s for s in a.env_allowed.split(",") if s))
    proof["stripped"] = [x for x in a.stripped.split(",") if x]
    proof["kept"] = [x for x in a.kept.split(",") if x]
    report.status(proof_line(proof))
    script = os.path.join(os.getcwd(), a.script)
    if not os.path.isfile(script):
        print(
            f"{PREFIX} ERROR: {script} not found (run this from the directory with the original scripts)",
            file=sys.stderr,
            flush=True,
        )
        return 2
    sys.argv = [a.script] + list(rest)
    if "" not in sys.path and os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())  # Make upstream's `models` package importable.
    stock_compat.install()
    print(
        f"{PREFIX} using a compatibility layer for transformers {stack.stack_versions()['transformers']} "
        "(the original code was written for 4.16.2)",
        file=sys.stderr,
        flush=True,
    )
    runpy.run_path(a.script, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
