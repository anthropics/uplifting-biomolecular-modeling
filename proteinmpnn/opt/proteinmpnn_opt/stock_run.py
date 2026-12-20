"""Run upstream ProteinMPNN (mode `off`) in a subprocess with a clean environment."""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from opt_core.process import sigterm_on_parent_exit

from . import inputs as _inputs
from . import outputs as _outputs
from . import report as _report
from . import settings as _settings
from . import stack
from .modes import WORKER_DIR, PARSER_DIR

PROOF_FILE = "stock_env_proof.json"
KIT_DIR_MARKERS = (WORKER_DIR, PARSER_DIR)


class StockError(RuntimeError):
    """Raised when upstream's scripts cannot be launched."""


def _is_kit_path(p: str) -> bool:
    ap = os.path.abspath(p) if p else ""
    opt = os.path.join(stack.tree_home(), "opt")
    return bool(p) and (ap.startswith(opt + os.sep) or ap == opt or any(m in ap for m in KIT_DIR_MARKERS))


def clean_env(base: Optional[dict] = None, users_code: bool = False) -> Tuple[dict, dict]:
    """Return (env, removed) after dropping excluded variables and kit PYTHONPATH entries."""
    base = dict(os.environ if base is None else base)
    p = stack.pins()
    prefixes, keep = tuple(p["must_be_absent_prefixes"]), set(p["must_be_absent_except"])
    removed: Dict[str, List[str]] = {"variables": [], "pythonpath": []}
    env = {}
    for k, v in base.items():
        # Skip the prefix filter for user-modified code, which may read those variables.
        if (
            k in stack.PACKAGE_ENV
            or k in stack.INTERPRETER_ENV
            or (k.startswith(prefixes) and k not in keep and not users_code)
        ):
            removed["variables"].append(k)
            continue
        env[k] = v
    pp = [e for e in env.get("PYTHONPATH", "").split(os.pathsep) if e]
    kept = [e for e in pp if not _is_kit_path(e)]
    removed["pythonpath"] = [e for e in pp if _is_kit_path(e)]
    if kept:
        env["PYTHONPATH"] = os.pathsep.join(kept)
    else:
        env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env, removed


def core_root() -> str:
    """Return the directory that contains the `opt_core` package."""
    import opt_core

    return os.path.dirname(os.path.dirname(os.path.abspath(opt_core.__file__)))


def env_proof(env: dict, python: str = sys.executable) -> dict:
    """Run Python with `env` and return a report of any kit code or variables it sees.

    Raises StockError if the subprocess gives no report.
    """
    p = stack.pins()
    prefixes, keep = list(p["must_be_absent_prefixes"]), list(p["must_be_absent_except"])
    root = core_root()
    code = (
        "import sys; sys.path[:] = filter(None, sys.path); import json, os; pre = %r; keep = %r; core = %r; "
        "sys.path.insert(0, core); from opt_core.stock_proof import env_proof; sys.path.remove(core); mods = {n: m "
        "for n, m in list(sys.modules.items()) if getattr(m, '__file__', None) or n.startswith('proteinmpnn_opt')}; "
        "proof = env_proof(env_absent=(), kit_dirs=%r, module_prefixes=('proteinmpnn_opt',), modules=mods); "
        "proof.update({'present': sorted(k for k in os.environ if k.startswith(tuple(pre)) and k not in keep), "
        "'pythonpath': os.environ.get('PYTHONPATH'), 'sys_path': sys.path, 'python': sys.executable}); "
        "print(json.dumps(proof, default=str))"
    ) % (prefixes, keep, root, [stack.kit_home(), os.path.dirname(os.path.abspath(__file__))])
    try:
        out = subprocess.run([python, "-c", code], capture_output=True, text=True, env=env, timeout=120)
        failure = None if out.returncode == 0 else "exit code %d: %s" % (out.returncode, out.stderr.strip()[-300:])
    except (OSError, subprocess.TimeoutExpired) as e:
        out, failure = None, str(e)[-300:]
    seen = None
    if failure is None:
        try:
            seen = json.loads(out.stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            failure = "no valid output: %s" % out.stderr.strip()[-300:]
    if failure is not None:
        raise StockError("could not check the Python environment (%s), so the original script was not run" % failure)
    seen["kit_dirs_on_path"] = sorted(
        set(seen.get("kit_dirs_on_path") or [])
        | {e for e in seen.get("sys_path", []) if _is_kit_path(e) and os.path.exists(os.path.abspath(e))}
    )
    seen["checked_prefixes"] = prefixes
    seen["excepted"] = keep
    seen["mpnn_dir"] = env.get(stack.ENV_MPNN_DIR)
    seen["core_root"] = root
    return seen


def saved_a_result(out_dir: str) -> bool:
    """Return whether the last run's script saved a nonempty result anywhere in `out_dir`."""
    start = Path(out_dir, PROOF_FILE).stat().st_mtime
    files = (f for f in Path(out_dir).rglob("*") if f.suffix in (".fa", ".fasta", ".npz"))
    return any(f.is_file() and f.stat().st_size and f.stat().st_mtime > start for f in files)


def _run(cmd: List[str], env: dict, cwd: Optional[str], echo: bool = True) -> Tuple[int, float]:
    """Run `cmd` and return (rc, wall_s), hiding output unless `echo`."""
    t0 = time.time()
    out = None if echo else subprocess.DEVNULL
    # Inherit file descriptors, since an argument may name /dev/fd/N.
    rc = subprocess.call(
        cmd, env=env, cwd=cwd, stdout=out, stderr=out, close_fds=False, preexec_fn=sigterm_on_parent_exit()
    )
    return rc, time.time() - t0


def run(
    variant: str,
    input_path: str,
    out_dir: str,
    stock_args: Optional[List[str]] = None,
    chain_id_jsonl: Optional[str] = None,
    fixed_positions_jsonl: Optional[str] = None,
    echo: bool = True,
    python: str = sys.executable,
) -> dict:
    """Run upstream ProteinMPNN once and return a record of the run."""
    os.makedirs(out_dir, exist_ok=True)
    users_code = bool(stack.users_code())
    env, removed = clean_env(users_code=users_code)
    proof = env_proof(env, python)
    proof["removed"] = removed
    with open(os.path.join(out_dir, PROOF_FILE), "w", encoding="utf-8") as fh:
        json.dump(proof, fh, indent=1)
    _report.log_status(_report.env_clean_line(proof))
    rec: dict = {
        "route": "stock",
        "variant": variant,
        "commands": [],
        "env_proof": proof,
        "rc": None,
        "wall_s": 0.0,
        "n_inputs": None,
    }
    pairs = _settings.parse(stock_args, variant)
    knobs = _settings.stock_argv(pairs)
    mdir = stack.mpnn_dir()
    if not mdir or not os.path.isfile(os.path.join(mdir, "protein_mpnn_run.py")):
        raise StockError(
            f"{stack.ENV_MPNN_DIR}={mdir!r} does not contain protein_mpnn_run.py. Set it to your ProteinMPNN clone"
        )
    kind = _inputs.classify(input_path)
    rec["order"] = "given"
    if kind == "pdb":  # A single PDB goes to upstream's --pdb_path without a parse step.
        rec["n_inputs"] = 1
        cmd = [
            python,
            os.path.join(mdir, "protein_mpnn_run.py"),
            "--pdb_path",
            _inputs.absolute(input_path),
            "--out_folder",
            _inputs.absolute(out_dir),
        ]
        if chain_id_jsonl:
            cmd += ["--chain_id_jsonl", _inputs.absolute(chain_id_jsonl)]
    else:
        if kind == "dir":
            rec["parsed"] = os.path.join(out_dir, _inputs.PARSED)
            parsed = _inputs.own_name(rec["parsed"])
            cmd = [
                python,
                os.path.join(mdir, "helper_scripts", "parse_multiple_chains.py"),
                "--input_path",
                glob.escape(_inputs.absolute(input_path)),
                "--output_path",
                parsed,
            ]
            _report.log_cmd("stock", variant, cmd)
            rc, w = _run(cmd, env, None, echo)
            rec["commands"].append({"step": "parse", "cmd": cmd, "rc": rc, "wall_s": w})
            rec["wall_s"] += w
            rec["parser"] = "stock"
            rec["order"] = "parse helper (file-system order)"
            if rc != 0:
                rec["rc"] = rc
                return rec
        else:
            parsed = rec["parsed"] = _inputs.absolute(input_path)
        rec["n_inputs"] = _inputs.parse_count(parsed, _settings.whole_number(pairs, variant, "--max_length"))
        # Without --chain_id_jsonl, upstream designs every chain.
        rec["assigned"] = _inputs.absolute(chain_id_jsonl) if chain_id_jsonl else None
        cmd = (
            [python, os.path.join(mdir, "protein_mpnn_run.py"), "--jsonl_path", parsed]
            + (["--chain_id_jsonl", rec["assigned"]] if rec["assigned"] else [])
            + ["--out_folder", _inputs.absolute(out_dir)]
        )
    may_pick = users_code and (variant == "vanilla" or _settings.weights_given(pairs))
    # Upstream looks for default weights next to the script's resolved path, which may be outside `mdir`.
    if not may_pick and not _settings.given(pairs).get("--path_to_model_weights"):
        cmd += ["--path_to_model_weights", _settings.weights_dir(pairs, variant, mdir)]
        knobs = _settings.stock_argv(
            [pair for pair in pairs if pair[0] != "--path_to_model_weights" or pair[1] is None]
        )
    if fixed_positions_jsonl:
        cmd += ["--fixed_positions_jsonl", _inputs.absolute(fixed_positions_jsonl)]
    if assigns := _settings.chains_for_each_file(pairs, input_path, chain_id_jsonl):
        chains = _inputs.own_name(os.path.join(_inputs.absolute(out_dir), _inputs.PDB_ASSIGNED))
        cmd += ["--chain_id_jsonl", _inputs.write_pdb_assignment(parsed, _settings.pdb_path_chains(pairs), chains)]
    cmd += knobs
    _report.log_cmd("stock", variant, cmd)
    rc, w = _run(cmd, env, None, echo)
    if assigns:
        os.remove(chains)
    if kind == "dir":
        _outputs.save_parsed(parsed, rec["parsed"])
    rec["commands"].append({"step": "design", "cmd": cmd, "cwd": None, "rc": rc, "wall_s": w})
    rec["wall_s"] += w
    rec["rc"] = rc
    return rec
