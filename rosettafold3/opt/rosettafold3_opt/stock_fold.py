"""Run upstream's `rf3 fold` CLI in a clean subprocess on an unmodified interpreter."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple, Sequence

from . import _core
from . import report as _report
from . import settings as _settings
from . import tree as _tree

_stock_proof = _core.load("stock_proof")

PREFIX = _report.PREFIX_STOCK


def must_be_absent(pins: dict) -> List[str]:
    return list(pins["stock_environment"]["must_be_absent_prefixes"])


def clean_env(pins: dict, environ=None) -> Tuple[Dict[str, str], List[str]]:
    """Remove variables with forbidden name prefixes and return (env, removed names)."""
    prefixes = must_be_absent(pins)
    environ, stripped = _stock_proof.strip_env(os.environ if environ is None else environ, prefixes)
    environ["PYTHONDONTWRITEBYTECODE"] = environ.get("PYTHONDONTWRITEBYTECODE", "1")
    return environ, stripped


PROBE_SENTINEL = "ROSETTAFOLD3_OPT_PATH_PROBE "


def kit_dirs_on_path(python: str, opt_root: str, env: Dict[str, str]) -> List[str]:
    """Return any kit directories or the kit package visible to `python`.

    Only the sentinel line is parsed, because site hooks may print banners at startup.
    """
    code = (
        "import sys, os, json, importlib.util; root = os.path.realpath(sys.argv[1]); "
        "kits = [os.path.join(root, d) for d in ('forward', 'rosettafold3_opt')]; "
        "bad = [p for p in sys.path if p and any(os.path.realpath(p).startswith(k) for k in kits)]; "
        "s = importlib.util.find_spec('rosettafold3_opt'); "
        f"print({PROBE_SENTINEL!r} + json.dumps(bad + (['rosettafold3_opt@' + str(s.origin)] if s else [])))"
    )
    r = subprocess.run([python, "-c", code, opt_root], capture_output=True, text=True, env=env, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(
            f"Python interpreter for the original code ({python}) failed the sys.path check: "
            f"{(r.stderr or r.stdout)[-400:]}"
        )
    verdicts = [ln[len(PROBE_SENTINEL) :] for ln in r.stdout.splitlines() if ln.startswith(PROBE_SENTINEL)]
    if len(verdicts) != 1:
        raise RuntimeError(
            f"Python interpreter for the original code ({python}) did not report a sys.path check "
            f"result: {r.stdout[-400:]!r}"
        )
    return [str(x) for x in json.loads(verdicts[0])]


def proof(python: str, pins: dict, lists: _tree.Digests, opt_root: str) -> Tuple[Dict[str, str], _tree.TreeState, str]:
    """Check that the interpreter and environment for the upstream run are clean."""
    env, stripped = clean_env(pins)
    ts = _tree.state_of(python, lists)
    _tree.expect(ts, "stock")
    kd = kit_dirs_on_path(python, opt_root, env)
    if kd:
        raise RuntimeError(
            f"Python interpreter for the original code ({python}) has this checkout's kit directories or "
            f"package on its path: {kd}"
        )
    prefixes = must_be_absent(pins)
    present = [k for k in env if any(k.startswith(p) for p in prefixes)]
    if present:
        raise RuntimeError(f"environment for the original code still contains {present}")
    line1 = f"{PREFIX} ENV-CLEAN ok: absent={','.join(prefixes)} files={ts.rf3_count} kit_dirs=none" + (
        f" stripped={','.join(stripped)}" if stripped else ""
    )
    line2 = f"{PREFIX} TREE {ts.line()}"
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(line1, file=sys.stderr, flush=True)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(line2, file=sys.stderr, flush=True)
    else:
        print(f"{PREFIX} Running with --mode off.", file=sys.stderr, flush=True)
    return env, ts, line1


def command(
    python: str, inputs: str, out_dir: str, ckpt: str, overrides: Optional[Sequence[str]], seed: Optional[int]
) -> List[str]:
    """Build the `rf3 fold` command line with the caller's overrides and seed."""
    ov = _settings.overrides(overrides, seed)
    # Quote the checkpoint path if needed so that Hydra parses it correctly.
    ckpt = (
        '"' + re.sub(r'(\\*)("|\Z)', lambda m: 2 * m[1] + '\\"' * len(m[2]), ckpt) + '"'
        if re.search(r"[^\w/.+-]", ckpt, re.ASCII)
        else ckpt
    )
    misread = re.compile(r"(?i)[\d_.e+-]+|null|true|false|nan|inf")  # Hydra would read 2026_01_31 as a number.
    inputs, out_dir = (f"./{path}" if misread.fullmatch(str(path)) else path for path in (inputs, out_dir))
    return [python, "-m", "rf3.cli", "fold", f"inputs={inputs}", f"out_dir={out_dir}", f"ckpt_path={ckpt}"] + ov


def _seed_dir(out_dir: str, seed) -> str:
    return os.path.join(out_dir, f"seed-{seed}") if seed is not None else out_dir


def fold_process(cmd: List[str], env: Dict[str, str], log=None) -> int:
    """Run the fold command, sending it SIGTERM if this process dies."""
    return subprocess.run(
        cmd,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT if log else None,
        preexec_fn=_core.load("process").sigterm_on_parent_exit(),
    ).returncode


def run(
    python: str,
    pins: dict,
    lists: _tree.Digests,
    opt_root: str,
    *,
    inputs: str,
    out_dir: str,
    ckpt: str,
    overrides: Sequence[str] = (),
    seeds: Sequence[Optional[int]] = (),
    log_path: Optional[str] = None,
) -> dict:
    """Run `rf3 fold` once per seed into `<out_dir>/seed-<s>/`, or `<out_dir>/` for seed `None`."""
    env, ts, line = proof(python, pins, lists, opt_root)
    runs = []
    os.makedirs(out_dir, exist_ok=True)
    for s in seeds:
        od = _seed_dir(out_dir, s)
        cmd = command(python, inputs, od, ckpt, overrides, s)
        t0 = time.time()
        with open(log_path, "a", encoding="utf-8") if log_path else open(os.devnull, "w") as lf:
            lf.write("$ " + " ".join(cmd) + "\n")
            rc = fold_process(cmd, env, lf if log_path else None)
        runs.append({"seed": s, "cmd": cmd, "rc": rc, "wall_s": round(time.time() - t0, 1), "out_dir": od})
        if rc != 0:
            break
    ok = all(x["rc"] == 0 for x in runs) and len(runs) == len(seeds)
    return {
        "status": "PASS" if ok else "FAIL",
        "runs": runs,
        "proof": line,
        "tree": ts.line(),
        "tree_state": ts.state,
        "python": python,
    }
