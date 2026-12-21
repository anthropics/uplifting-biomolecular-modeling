"""Run the ProteinMPNN kit worker for modes other than `off`."""

from __future__ import annotations

import glob
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Tuple, Dict, List, Optional

from opt_core.process import sigterm_on_parent_exit

from . import inputs as _inputs
from . import outputs as _outputs
from . import report as _report
from . import settings as _settings
from . import stack
from . import stage as _stage
from . import upstream
from .modes import LOWMEM as _modes_LOWMEM, Resolution

KIT_LINES = {
    "probe": r"^.*hybrid_gemm: PROBE (PASS|FAIL).*$",
    "not_served": r"^exact mode can't speed up .*$",
    "out_of_memory": r"^\S*Error: .*(out of memory|CUBLAS_STATUS_ALLOC_FAILED)",
    "error": r"^[\w.]*(Error|Exception)(: .*)?$",
    # Bad input, bad weights or a full disk, where a restart is unlikely to help.
    "real_failure": (
        r"^inputs: (nothing|stopped) "
        r"|.*(can't use backbone|device-side assert triggered|JSONDecodeError|in load_model$"
        r"|No space left|Disk quota)"
    ),
}
STATUS_LINES = ("fused_draw: PROBE PASS", "hybrid_gemm: PROBE PASS")


class KitRunError(RuntimeError):
    """Raised when the kit cannot be launched."""


def kit_lines(text: str) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for key, pat in KIT_LINES.items():
        hits = [ln for ln in text.splitlines() if re.match(pat, ln)]
        if hits:
            out[key] = hits[:8]
    return out


def _is_record(line: str) -> bool:
    return line.lstrip().startswith("{") and ('"hybrid_gemm_probe"' in line or '"refused"' in line)


def _is_status(line: str) -> bool:
    return _is_record(line) or line.startswith(STATUS_LINES)


def worker_record(text: str) -> Optional[dict]:
    """Return the worker's end-of-run JSON record, or None if absent."""
    for ln in reversed(text.splitlines()):
        ln = ln.strip()
        if _is_record(ln):
            try:
                return json.loads(ln)
            except json.JSONDecodeError:
                return None
    return None


def probe_word(cell: dict | None) -> str:
    verdict = str((cell or {}).get("verdict") or "")
    m = re.match(r"\s*PROBE (PASS|FAIL)\b", verdict)
    if m:
        return m.group(1)
    return "not requested" if verdict.startswith("not requested") else "unobserved"


def lever_evidence(res: Resolution, record: Optional[dict]) -> dict:
    """Classify each requested optimization using the worker's end-of-run record."""
    ev: dict = {"applied": [], "dropped": [], "gated": {}, "unobserved": [], "detection": None}
    if not record:
        ev["detection"] = "none (the design process did not report which optimizations ran)"
        return ev
    mode_value = next((res.flags[i + 1] for i in range(len(res.flags) - 1) if res.flags[i] == "--mode"), None)
    for name in res.levers:
        if name == "hybrid_gemm" and record.get("hybrid_gemm") and not record.get("hybrid_gemm_active"):
            probe = record.get("hybrid_gemm_probe") if isinstance(record.get("hybrid_gemm_probe"), dict) else {}
            ev["gated"][name] = "hybrid_gemm probe: " + probe_word(probe)
        elif name in record:
            (ev["applied"] if record[name] else ev["dropped"]).append(name)
        elif name == mode_value and "mode" in record:
            (ev["applied"] if record["mode"] == name else ev["dropped"]).append(name)
        else:
            ev["unobserved"].append(name)
    return ev


def crash(rec: dict) -> str:
    """Return the cause of an unexpected failure in the worker, or an empty string."""
    if "real_failure" in rec["lines"] or not rec["n_inputs"]:
        return ""
    if -rec["rc"] in (signal.SIGABRT, signal.SIGBUS, signal.SIGFPE, signal.SIGSEGV):
        return signal.strsignal(-rec["rc"])
    return rec["lines"].get("error", [""])[-1] if rec["rc"] == 1 else ""


def _relay(line: str) -> None:
    """Print a line, discarding stdout if the pipe is closed."""
    try:
        print(line, end="", flush=True)
    except UnicodeError:
        _relay(line.encode("ascii", "replace").decode())
    except OSError:
        with open(os.devnull, "w") as nowhere:
            os.dup2(nowhere.fileno(), sys.stdout.fileno())


def _wait(proc: subprocess.Popen, echo: bool) -> str:
    """Wait for a child, optionally echoing its stdout and stderr, and return both."""
    lines, errors = [], []
    reader = threading.Thread(target=errors.extend, args=(proc.stderr,), daemon=True)
    reader.start()
    for line in proc.stdout:
        lines.append(line.decode(errors="replace"))
        if echo and (_report.verbose() or not _is_status(lines[-1])):
            _relay(lines[-1])
    reader.join()
    proc.communicate()
    stderr = b"".join(errors).decode(errors="replace")
    if echo:
        print(stderr, end="", file=sys.stderr, flush=True)
    return "".join([*lines, "\n", stderr])


def _launch(cmd: List[str], env: dict, cwd: Optional[str], echo: bool = True) -> dict:
    """Run a kit executable to completion and collect its output."""
    t0 = time.time()
    stack.mark_launched()
    proc = subprocess.Popen(
        cmd,
        env=env,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=False,
        preexec_fn=sigterm_on_parent_exit(),
    )
    text = _wait(proc, echo)
    return {
        "cmd": cmd,
        "cwd": cwd,
        "rc": proc.returncode,
        "wall_s": time.time() - t0,
        "lines": kit_lines(text),
        "worker_record": worker_record(text),
    }


ONE_PDB = "one_pdb"
INPUTS_READY = "inputs.ready"  # Marker file created after parsing. The worker waits for it before reading inputs.


def _launch_overlapped(
    parse_cmd: List[str], worker_cmd: List[str], ready: str, env: dict, echo: bool = True, then=lambda: None
) -> Tuple[dict, Optional[dict]]:
    """Run the parser and the worker together so worker startup overlaps parsing.

    Returns (parse_result, worker_result), with `worker_result` None if parsing failed.
    """
    t0 = time.time()
    stack.mark_launched()
    pp = subprocess.Popen(
        parse_cmd,
        env=env,
        cwd=None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=False,
        preexec_fn=sigterm_on_parent_exit(),
    )
    wp = subprocess.Popen(
        worker_cmd,
        env=env,
        cwd=None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=False,
        preexec_fn=sigterm_on_parent_exit(),
    )
    ptext = _wait(pp, echo)
    pr = {
        "cmd": parse_cmd,
        "cwd": None,
        "rc": pp.returncode,
        "wall_s": time.time() - t0,
        "lines": kit_lines(ptext),
        "worker_record": None,
        "step": "parse",
    }
    if pp.returncode != 0:
        wp.kill()
        wp.communicate()
        return pr, None
    try:
        then()  # Write any inputs that depend on the parser's output.
    except (OSError, ValueError):
        wp.kill()
        wp.communicate()
        raise
    open(ready, "w").close()
    wtext = _wait(wp, echo)
    wr = {
        "cmd": worker_cmd,
        "cwd": None,
        "rc": wp.returncode,
        "wall_s": time.time() - t0,
        "lines": kit_lines(wtext),
        "worker_record": worker_record(wtext),
        "step": "design",
    }
    return pr, wr


def run(
    res: Resolution,
    input_path: str,
    out_dir: str,
    stock_args: Optional[List[str]] = None,
    chain_id_jsonl: Optional[str] = None,
    fixed_positions_jsonl: Optional[str] = None,
    echo: bool = True,
    python: str = sys.executable,
) -> dict:
    """Run the kit worker for a resolved mode and return a record of the run."""
    os.makedirs(out_dir, exist_ok=True)
    env = stack.kit_env()
    hook = upstream.site_hook()
    env["MPNN_SITE_HOOK"] = hook or "a startup file"
    rec: dict = {
        "route": res.route,
        "variant": res.variant,
        "commands": [],
        "rc": None,
        "wall_s": 0.0,
        "n_inputs": None,
        "lines": {},
        "worker_record": None,
        "site_hook": hook,
    }
    pairs = _settings.parse(stock_args, res.variant)
    knobs = _settings.kit_argv(pairs, res.variant)
    stage_dir = None
    try:
        stage_dir = tempfile.mkdtemp(prefix="proteinmpnn_opt_stage_", dir=stack.temp_root())
        paths = _stage.stage_base(stage_dir)
    except OSError as e:  # Upstream's script needs no temporary files, so it can run instead.
        if stage_dir:
            _stage.remove(stage_dir)
        cause = e.strerror or e.args[0][0][2]  # shutil.Error holds a list of failed copies.
        where = stage_dir or e.filename or "TMPDIR"
        return dict(rec, lines={"not_served": [f"exact mode can't write its temporary files in {where} ({cause})"]})
    if stack.temp_root():  # Put the worker's own temporary files there too.
        env["TMPDIR"] = stage_dir
    kept = os.path.join(out_dir, _inputs.PARSED)
    parsed = own = _inputs.own_name(kept)
    try:
        mdir = stack.mpnn_dir()
        if not mdir or not os.path.isfile(os.path.join(mdir, "protein_mpnn_utils.py")):
            raise KitRunError(
                f"{stack.ENV_MPNN_DIR}={mdir!r} does not contain protein_mpnn_utils.py. Set "
                "it to your ProteinMPNN clone"
            )
        if res.transform == _modes_LOWMEM:
            rec["lowmem"] = {"executable": _stage.LOWMEM_WORKER}
        kind = _inputs.classify(input_path)
        rec["order"] = "given"
        parse_cmd = None
        if kind == "dir":
            parse_cmd = [
                python,
                paths["fast_parse"],
                "--input_path",
                glob.escape(_inputs.absolute(input_path)),
                "--output_path",
                parsed,
            ]
            rec["parser"] = "kit"
            rec["order"] = "parse helper (file-system order)"
        elif kind == "pdb":
            one = os.path.join(stage_dir, ONE_PDB)
            os.makedirs(one)
            # Upstream strips the last four characters of the file name.
            os.symlink(_inputs.absolute(input_path), os.path.join(one, os.path.basename(input_path)[:-4] + ".pdb"))
            pcmd = [python, paths["fast_parse"], "--input_path", glob.escape(one), "--output_path", parsed]
            rec["parser"] = "kit"
            _report.log_cmd("kit", res.variant, pcmd)
            r = _launch(pcmd, env, None, echo)
            r["step"] = "parse"
            rec["commands"].append(r)
            rec["wall_s"] += r["wall_s"]
            if r["rc"] != 0:
                rec["rc"] = r["rc"]
                return rec
        else:
            parsed = _inputs.absolute(input_path)
        with open(os.path.join(mdir, "protein_mpnn_run.py"), "rb") as fh:
            weights_only = re.findall(rb"(?m)^[^#\n]*weights_only\s*=\s*(True|False)", fh.read())
        # Load the weights as the clone's script does. PyTorch allows only one of these variables.
        if b"True" in weights_only:
            env.update(TORCH_FORCE_WEIGHTS_ONLY_LOAD="1", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="0")
        elif weights_only and env.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "").lower() not in ("1", "y", "yes", "true"):
            env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        rec["parsed"] = {"dir": kept, "pdb": None, "parsed": parsed}[kind]
        if kind == "pdb":  # Upstream ignores --chain_id_jsonl for --pdb_path input.
            rec["assigned"] = None
            rec["pdb_path_chains"] = _settings.pdb_path_chains(pairs)
            chains = _inputs.write_pdb_assignment(
                parsed, rec["pdb_path_chains"], os.path.join(stage_dir, _inputs.PDB_ASSIGNED)
            )
        elif _settings.chains_for_each_file(pairs, input_path, chain_id_jsonl):
            rec["assigned"] = None
            rec["pdb_path_chains"] = _settings.pdb_path_chains(pairs)
            chains = os.path.join(stage_dir, _inputs.PDB_ASSIGNED)
        else:
            rec["assigned"] = _inputs.absolute(chain_id_jsonl) if chain_id_jsonl else None
            # Without --chain_id_jsonl, design every chain, as upstream does.
            chains = rec["assigned"] or _inputs.write_unassigned(os.path.join(stage_dir, _inputs.UNASSIGNED))
        weights = _settings.weights_dir(pairs, res.variant, mdir)
        cmd = [
            python, paths["worker_lowmem"] if res.transform == _modes_LOWMEM else paths["worker"],
            "--jsonl_path", parsed, "--chain_id_jsonl", chains, "--out_folder", _inputs.absolute(out_dir),
            "--path_to_model_weights", weights,
        ] + knobs
        if fixed_positions_jsonl:
            cmd += ["--fixed_positions_jsonl", _inputs.absolute(fixed_positions_jsonl)]
        cmd += list(res.flags)
        if parse_cmd is not None:
            ready = os.path.join(stage_dir, INPUTS_READY)
            cmd += ["--inputs_ready", ready]
            _report.log_cmd("kit", res.variant, parse_cmd)
            _report.log_cmd("kit", res.variant, cmd)
            r, rw = _launch_overlapped(
                parse_cmd,
                cmd,
                ready,
                env,
                echo,
                lambda: "pdb_path_chains" in rec
                and _inputs.write_pdb_assignment(parsed, rec["pdb_path_chains"], chains),
            )
            rec["commands"].append(r)
            rec["wall_s"] = r["wall_s"]
            if rw is None:
                rec["rc"] = r["rc"]
                return rec
            rec["n_inputs"] = _inputs.parse_count(parsed, _settings.whole_number(pairs, res.variant, "--max_length"))
            rec["commands"].append(rw)
            rec["wall_s"] = rw["wall_s"]
            rec["rc"] = rw["rc"]
            rec["lines"] = rw["lines"]
            rec["worker_record"] = rw.get("worker_record")
        else:
            rec["n_inputs"] = _inputs.parse_count(parsed, _settings.whole_number(pairs, res.variant, "--max_length"))
            _report.log_cmd("kit", res.variant, cmd)
            r = _launch(cmd, env, None, echo)
            r["step"] = "design"
            rec["commands"].append(r)
            rec["wall_s"] += r["wall_s"]
            rec["rc"] = r["rc"]
            rec["lines"] = r["lines"]
            rec["worker_record"] = r.get("worker_record")
    finally:
        _stage.remove(stage_dir)
        if os.path.isdir(input_path) and rec["n_inputs"] is not None:
            _outputs.save_parsed(own, kept)
        elif os.path.exists(own):
            os.remove(own)
    return rec
