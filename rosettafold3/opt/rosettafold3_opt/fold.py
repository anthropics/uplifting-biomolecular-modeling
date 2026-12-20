"""Run `rf3 fold` once per seed in the selected mode.

Optimized modes use the patched rf3 installation, and mode `off` uses the unmodified one.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple, Sequence

from . import _core
from . import leversoff as _leversoff
from . import big as _big
from . import weights as _weights
from . import report as _report
from . import settings as _settings
from . import stack as _stack
from . import stock_fold as _stock
from . import tree as _tree
from .modes import ENV, reach_env, resolve
from .scripts import NEEDS_ONE_GPU, SLOWER


# Settings that make a run on several GPUs use upstream's operations.
NO_KERNELS = {"ROWPAIR_TRIATT_CORE": "torch", "ROWPAIR_TRIMUL_KERNELS": "torch", "ROWPAIR_DIT_ROWS": "engine"}


class NotActive(RuntimeError):
    """Raised when a run is rejected before any fold process starts."""


def kit_env(
    res, environ=None, tally_file: Optional[str] = None, n_gpu: int = 1, allow_partial: bool = False
) -> Dict[str, str]:
    """Build the environment for a fold process in an optimized mode.

    `ALLOW_PARTIAL_ENV` is set only from `allow_partial`, never inherited.
    """
    env = dict(os.environ if environ is None else environ)
    env.pop(_big.ALLOW_PARTIAL_ENV, None)
    if allow_partial:
        env[_big.ALLOW_PARTIAL_ENV] = "1"
    conflicts = _stack.env_conflicts(res, env)
    if conflicts:
        raise RuntimeError(
            "environment variables conflict with mode %s: %s"
            % (res.row, ", ".join(f"{k}={v!r}" for k, v in conflicts.items()))
        )
    env.update(res.switches)
    env.update(reach_env(n_gpu))
    env[ENV] = res.row
    env["PYTHONDONTWRITEBYTECODE"] = env.get("PYTHONDONTWRITEBYTECODE", "1")
    if tally_file:
        env[_stack.ENV_TALLY_FILE] = tally_file
    env[_stack.ENV_N_GPU] = str(int(n_gpu))
    _core.load("mem.torch_alloc").keep_native(_report.TAG, env)
    return env


def launch(cmd: List[str], env: Dict[str, str], n_gpu: int, *, stdout=None) -> int:
    """Run one fold, as one process or as `n_gpu` rank processes.

    Returns 0 if every rank succeeds, else the failing rank's code. A seed drawn here is appended to `cmd`.
    """
    if int(n_gpu) == 1:
        return _stock.fold_process(cmd, env, stdout)
    if cmd_seed(cmd) is None:  # All ranks must use the same seed so their random numbers match.
        seed = random.SystemRandom().randrange(2**31)
        cmd.append(f"seed={seed}")
        print(
            f"{_report.PREFIX} n_gpu={int(n_gpu)} seed={seed} drawn=1 (no seed was given, so all ranks use this "
            "random seed. Pass seed=<s> to set it.)",
            file=sys.stderr,
            flush=True,
        )
    from . import rowpair as _rowpair

    runner, kwargs = _rowpair.launch_argv(cmd, env, int(n_gpu))
    return int(runner(stdout=stdout, **kwargs))


def seed_dir(out_dir: str, seed: Optional[int]) -> str:
    """Return the output directory for `seed`, or `out_dir` itself if unseeded."""
    return _stock._seed_dir(out_dir, seed)


def seed_label(seed: Optional[int]) -> str:
    return f"seed {seed}" if seed is not None else "unseeded"


def cmd_seed(cmd: List[str]) -> Optional[int]:
    for t in cmd:
        if isinstance(t, str) and t.startswith("seed="):
            try:
                return int(t[len("seed=") :])
            except ValueError:
                return None
    return None


def _rank_logs(run: dict) -> str:
    """Return the logs of a run on several GPUs."""
    from .rowpair import ranks_dir

    text = ""
    for rank in range(run["n_gpu"]):
        with contextlib.suppress(OSError), open(f"{ranks_dir(run['cmd'])}/rank{rank}.log", "rb") as log:
            text += log.read().decode(errors="replace") + "\n"
    return text


def run_kit(
    mode: str,
    *,
    inputs: str,
    out_dir: str,
    ckpt: str,
    overrides: Sequence[str] = (),
    seeds: Sequence[Optional[int]] = (),
    log_path: Optional[str] = None,
    n_gpu: int = 1,
    allow_partial: bool = False,
) -> dict:
    res = resolve(mode, _stack.kit_home(), fpf_home=_stack.fpf_home())
    rep_gate = _stack.n_gpu_gate(res.mode, n_gpu)
    n_gpu = rep_gate["n_gpu"]
    python = _stack.opt_python()
    lists = _stack.tree_digests()
    ts = _tree.state_of(python, lists)
    _tree.expect(ts, res.tree_state)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(f"{_report.PREFIX} TREE {ts.line()}", file=sys.stderr, flush=True)
    else:
        print(
            f"{_report.PREFIX} Running with --mode {res.mode}." + (f" Log: {log_path}" if log_path else ""),
            file=sys.stderr,
            flush=True,
        )
    os.makedirs(out_dir, exist_ok=True)
    runs = []
    tallies = {}
    rank_blocks: Dict[str, Dict[int, dict]] = {}
    rank_census: Dict[str, list] = {}
    for s in seeds:
        od = seed_dir(out_dir, s)
        if s is None and n_gpu > 1:
            od = os.path.join(od, "")  # The slash makes the ranks' folder OUT/.ranks, not OUT.ranks.
        tally_file = os.path.join(out_dir, f".tally_{os.urandom(8).hex()}.json")
        env = kit_env(res, tally_file=tally_file, n_gpu=n_gpu, allow_partial=allow_partial)
        cmd = _stock.command(python, inputs, od, ckpt, overrides, s)
        t0 = time.time()
        with open(log_path, "a", encoding="utf-8") if log_path else open(os.devnull, "w") as lf:
            lf.write(
                "$ "
                + " ".join(f"{k}={v}" for k, v in res.switches.items())
                + f" {ENV}={res.row} {_stack.ENV_N_GPU}={n_gpu} "
                + " ".join(cmd)
                + "\n"
            )
            lf.flush()
            rc = launch(cmd, env, n_gpu, stdout=lf if log_path else None)
        runs.append(
            {"seed": s, "cmd": cmd, "rc": rc, "wall_s": round(time.time() - t0, 1), "out_dir": od, "n_gpu": n_gpu}
        )
        if os.path.exists(tally_file):
            try:
                tallies[str(s)] = json.load(open(tally_file, "r", encoding="utf-8"))
            finally:
                os.remove(tally_file)
        rank_tallies = sorted(p for p in os.listdir(out_dir) if p.startswith(os.path.basename(tally_file) + ".rank"))
        for p in rank_tallies:
            try:
                rank_blocks.setdefault(str(s), {})[_rank_of(p)] = json.load(
                    open(os.path.join(out_dir, p), "r", encoding="utf-8")
                )
            except (OSError, ValueError):
                pass
            os.remove(os.path.join(out_dir, p))
        runs[-1]["ranks_reported"] = (1 if str(s) in tallies else 0) + len(rank_tallies)
        if rc != 0:
            break
    again = functools.partial(
        run_kit, mode, inputs=inputs, out_dir=out_dir, ckpt=ckpt, overrides=overrides, seeds=seeds, log_path=log_path
    )
    # Start again only if no input has finished, so that no result is replaced.
    logs = _rank_logs(runs[0]) if n_gpu > 1 and len(runs) == 1 and runs[0]["rc"] else ""
    if NEEDS_ONE_GPU in logs:
        print(
            f"{_report.PREFIX} WARNING this model has custom code and can't be split across GPUs, so the run starts "
            f"again on one GPU. {SLOWER}",
            file=sys.stderr,
            flush=True,
        )
        # Keep the seed that `launch` drew, since it names the output folders.
        drawn = cmd[-1:] if seeds[0] is None and cmd_seed(overrides) is None else []
        return again(overrides=[*overrides, *drawn], n_gpu=1, allow_partial=allow_partial)
    failed = re.search("KERNEL FAILED (.*)", logs)
    if failed and not NO_KERNELS.items() <= os.environ.items():
        from unittest.mock import patch

        print(
            f"{_report.PREFIX} WARNING an optimization failed ({failed[1]}), so the run starts again without most of "
            "the kit's kernels. This is slower, and may use more GPU memory.",
            file=sys.stderr,
            flush=True,
        )
        off = [os.environ.get(_leversoff.ENV), *(name for name in res.levers if name.startswith("fpf_"))]
        with patch.dict(os.environ, NO_KERNELS | {_leversoff.ENV: ",".join(filter(None, off))}):
            return again(n_gpu=n_gpu, allow_partial=allow_partial)
    ok = all(x["rc"] == 0 for x in runs) and len(runs) == len(seeds)
    failures = [f"{seed_label(x['seed'])}: rc={x['rc']}" for x in runs if x["rc"] != 0]
    mismatch = n_gpu_failures(n_gpu, runs, tallies)
    if mismatch:
        for m in mismatch:
            print(f"{_report.PREFIX} NOT ACTIVE: reason={m}", file=sys.stderr, flush=True)
        failures += mismatch
        ok = False
    # Skip runs that fell back to unoptimized code.
    with_levers = [x for x in runs if not tallies.get(str(x["seed"]), {}).get("as_stock")]

    def judged(name: str) -> List[dict]:
        """Leave out runs that only lost this optimization, which get a warning from `log_notes`."""
        return [x for x in with_levers if name not in _report.lost(tallies.get(str(x["seed"]), {}))]

    if res.fpf_arm:
        failures += fpf_failures(seeds, judged("fpf"), tallies)
    for name in ("xtr", "dtk", "mkdit", "confhoist", "confln"):                      # the package levers with a verdict of their own (optimizations whose status can fail the run)
        if name not in res.levers:
            continue
        if int(n_gpu) == 1:
            failures += lever_failures(name, judged(name), tallies)
        else:
            bad, records = lever_rank_failures(name, runs, tallies, rank_blocks, int(n_gpu))
            failures += bad
            rank_census[name] = records
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                for rec in records:
                    print(
                        f"{_report.PREFIX} RANKS " + " ".join(f"{k}={v}" for k, v in rec.items()),
                        file=sys.stderr,
                        flush=True,
                    )
    if res.row == _stack.BIG_MODE:
        failures += big_failures(seeds, judged("big"), tallies)
    ok = ok and not failures
    return {
        "status": "PASS" if ok else "FAIL",
        "runs": runs,
        "tree": ts.line(),
        "tree_state": ts.state,
        "python": python,
        "row": res.row,
        "switches": dict(res.switches),
        "tallies": tallies,
        "fpf_arm": res.fpf_arm,
        "failures": failures,
        "rank_tallies": [tally for ranks in rank_blocks.values() for tally in ranks.values()],
        "n_gpu": n_gpu,
        "n_gpu_mismatch": bool(mismatch),
        **({"rank_levers": rank_census} if rank_census else {}),
    }


def n_gpu_failures(n_gpu: int, runs: List[dict], tallies: Dict[str, dict]) -> List[str]:
    """Report seeds whose reported GPU or rank count differs from `n_gpu`."""
    out = []
    for x in runs:
        if x["rc"] != 0:
            continue
        t = tallies.get(str(x["seed"])) or {}
        active = int(t.get("n_gpu") or 0)
        reported = int(x.get("ranks_reported") or 0)
        if active != int(n_gpu) or reported != int(n_gpu):
            out.append(
                f"n_gpu_mismatch requested={int(n_gpu)} active={active} ranks_reported={reported} (seed {x['seed']})"
            )
    return out


def lever_failures(name: str, runs: List[dict], tallies: Dict[str, dict]) -> List[str]:
    """Report seeds whose statistics for optimization `name` are missing or not ok."""
    out = []
    for x in runs:
        if x["rc"] != 0:
            continue
        t = (tallies.get(str(x["seed"])) or {}).get(name)
        if not t:
            out.append(f"{seed_label(x['seed'])}: {name} did not write its counts at exit")
        elif not t.get("ok"):
            out.append(f"{seed_label(x['seed'])}: {name} {t.get('reason') or 'not ok'}")
    return out


def _rank_of(tally_name: str) -> int:
    return int(tally_name.rsplit(".rank", 1)[1])


LEVER_CENSUS_KEYS = ("calls", "served", "gated", "fallback")


def lever_rank_failures(
    name: str, runs: List[dict], tallies: Dict[str, dict], rank_blocks: Dict[str, Dict[int, dict]], n_gpu: int
) -> Tuple[List[str], List[dict]]:
    """Check optimization `name` on every rank of a multi-GPU run.

    Returns (failures, records), one record per seed for the RANKS log line.
    """
    failures: List[str] = []
    records: List[dict] = []
    for x in runs:
        if x["rc"] != 0:
            continue
        s = str(x["seed"])
        blocks = {0: (tallies.get(s) or {}).get(name)}
        for r, t in sorted((rank_blocks.get(s) or {}).items()):
            blocks[int(r)] = (t or {}).get(name)
        states = {}
        sums = {k: 0 for k in LEVER_CENSUS_KEYS}
        per_rank = []
        for r in range(int(n_gpu)):
            b = blocks.get(r)
            if not b:
                failures.append(f"{seed_label(x['seed'])} rank {r}: {name} did not write its counts at exit")
                states[r] = "missing"
                per_rank.append("-")
                continue
            c = b.get("census") or {}
            for k in LEVER_CENSUS_KEYS:
                sums[k] += int(c.get(k) or 0)
            per_rank.append(str(int(c.get("calls") or 0)))
            if b.get("conflict"):
                states[r] = f"off:conflict:{b['conflict']}"
            elif b.get("on") and b.get("ok"):
                states[r] = "on"
            else:
                states[r] = "fail"
                failures.append(f"{seed_label(x['seed'])} rank {r}: {name} {b.get('reason') or 'not ok'}")
        kinds = sorted(set(v for v in states.values() if v not in ("missing", "fail")))
        if len(kinds) > 1:
            failures.append(
                f"{seed_label(x['seed'])}: {name} ranks disagree "
                f"({', '.join(f'rank {r}={v}' for r, v in sorted(states.items()))})"
            )
        records.append(
            {
                "lever": name,
                "seed": s,
                "n_gpu": int(n_gpu),
                "ranks_reported": sum(1 for r in range(int(n_gpu)) if blocks.get(r)),
                "state": (
                    kinds[0]
                    if len(kinds) == 1 and len(states) == int(n_gpu) and all(v == kinds[0] for v in states.values())
                    else "mixed"
                ),
                **sums,
                "per_rank_calls": ",".join(per_rank),
            }
        )
    return failures, records


def fpf_failures(seeds: List[int], runs: List[dict], tallies: Dict[str, dict]) -> List[str]:
    out = []
    for x in runs:
        if x["rc"] != 0:
            continue
        t = (tallies.get(str(x["seed"])) or {}).get("fpf")
        if not t:
            out.append(f"{seed_label(x['seed'])}: the FPF optimization did not write its counts at exit")
        elif not t.get("ok"):
            out.append(f"{seed_label(x['seed'])}: FPF {t.get('reason') or 'not ok'}")
    return out


def _no_rollout(t: dict) -> Optional[str]:
    from . import upstream as _upstream

    up = (t or {}).get("upstream")
    return _upstream.no_rollout_reason(up) if isinstance(up, dict) else None


def big_failures(seeds: List[int], runs: List[dict], tallies: Dict[str, dict]) -> List[str]:
    """Report seeds whose `big` mode statistics are missing or record a nonzero exit code."""
    out = []
    for x in runs:
        if x["rc"] != 0:
            continue
        b = (tallies.get(str(x["seed"])) or {}).get("big")
        if not b:
            out.append(f"{seed_label(x['seed'])}: big mode did not write its record at exit")
            continue
        v = b.get("exit") or {}
        why = _no_rollout(tallies.get(str(x["seed"])) or {})
        if (
            v.get("exit_code", 1) != 0
            and why
            and not int(b.get("units") or 0) > 0
            and not (b.get("census") or {}).get("n_partial")
        ):
            continue  # Upstream predicted nothing, so the mode's hooks never ran.
        if v.get("exit_code", 1) != 0:
            reasons = v.get("reasons") or {}
            out.append(
                f"{seed_label(x['seed'])}: big exit {v.get('exit_code')} partial={','.join(v.get('partial') or [])} "
                + "; ".join(f"{k}: {r}" for k, r in reasons.items())
            )
    return out


def run(
    mode: str,
    *,
    inputs: str,
    out_dir: str,
    ckpt: str,
    overrides: Sequence[str] = (),
    seeds: Sequence[Optional[int]] = (),
    log_path: Optional[str] = None,
    n_gpu: int = 1,
    allow_partial: bool = False,
) -> dict:
    """Run the given mode and return the run record."""
    pins = _stack.pins()
    ckpt = ckpt or _stack.checkpoint_path()
    if not ckpt:
        raise ValueError(
            f"no checkpoint given: pass --ckpt or set {_stack.ENV_CKPT} (the weights listed in stock/PINS.json)"
        )
    if not os.path.isfile(ckpt):
        raise ValueError(f"checkpoint not found: {ckpt}")
    if not (os.path.exists(real := os.path.realpath(ckpt)) and os.path.samefile(real, ckpt)):
        raise ValueError(
            f"rf3 would resolve the checkpoint path {ckpt!r} to a different or missing file. Copy the checkpoint to a "
            "directory without symbolic links."
        )
    if "${" in ckpt:
        raise ValueError(
            f"rf3 cannot read the checkpoint path {ckpt!r} as written. Use a path that does not contain '${{'"
        )
    _weights.announce(ckpt, pins, verb="pred")
    overrides = _settings.check(overrides)
    try:
        res = resolve(mode, _stack.kit_home(), fpf_home=_stack.fpf_home())
    except _leversoff.WithholdError as e:
        print(f"{_report.PREFIX} NOT ACTIVE: {e}", file=sys.stderr, flush=True)
        raise NotActive(str(e)) from e
    try:
        _stack.n_gpu_gate(res.mode, n_gpu)
    except _stack.ActivationError as e:
        print(f"{_report.PREFIX} NOT ACTIVE: {e}", file=sys.stderr, flush=True)
        raise NotActive(str(e)) from e
    if res.row == "off":
        lists = _stack.tree_digests()
        python = _stack.stock_python()
        rec = _stock.run(
            python,
            pins,
            lists,
            _stack.opt_root(),
            inputs=inputs,
            out_dir=out_dir,
            ckpt=ckpt,
            overrides=overrides,
            seeds=seeds,
            log_path=log_path,
        )
    else:
        rec = run_kit(
            mode,
            inputs=inputs,
            out_dir=out_dir,
            ckpt=ckpt,
            overrides=overrides,
            seeds=seeds,
            log_path=log_path,
            n_gpu=n_gpu,
            allow_partial=allow_partial,
        )
    rec["settings"] = _settings.describe(overrides)
    return rec


FAIL_ESCAPE = (
    "an optimization in this mode did not run with this GPU or environment; use `--mode off` to run the original RF3"
)


@contextlib.contextmanager
def following(log_path: str, start: int):
    """Print kit warnings from the log during a fold."""
    shown, done = set(), threading.Event()
    warning = rf"^(?:{re.escape(_report.PREFIX)} WARNING |\[opt_core\] WARNING: not writing checkpoints).*"

    def follow(at=start):
        while not done.wait(2):
            if os.path.isfile(log_path):
                with contextlib.suppress(OSError), open(log_path, "rb") as log:
                    log.seek(at)
                    text = log.read().rpartition(b"\n")[0]
                    at += len(text)
                    for line in re.findall(
                        warning, text.decode(errors="replace"), re.M
                    ):
                        if line not in shown:
                            shown.add(line)
                            print(line, file=sys.stderr, flush=True)

    thread = threading.Thread(target=follow, daemon=True)
    thread.start()
    try:
        yield shown
    finally:
        done.set()
        thread.join()


def log_notes(rec: dict, log_path: str, start: int) -> List[str]:
    text, kit = "", re.escape(_report.PREFIX)
    if os.path.isfile(log_path):
        with open(log_path, "rb") as log:
            log.seek(start)
            text = log.read().decode(errors="replace")
    # Match an opt_core warning and any NAMED_FALLBACK lines after it.
    core = r"\[opt_core\] WARNING:? .*(?:\nNAMED_FALLBACK:.*)*"
    core += r"|\[opt_core\] \S+: not loading .*"  # A binary that failed its checksum.
    lines = re.findall(rf"^(?:{kit} (?:NOTE|WARNING):? .*|{core})", text, re.M)
    for run in rec["runs"]:
        if run.get("n_gpu", 1) > 1:  # The main log has only rank 0's lines.
            lines += re.findall(rf"^(?:{core})", _rank_logs(run), re.M)
    # Take warnings from the statistics too, as the log may not be readable.
    lines += [line for tally in rec.get("tallies", {}).values() for line in tally.get("warnings", ())]
    if losses := [
        line
        for tally in (*rec.get("tallies", {}).values(), *rec.get("rank_tallies", ()))
        for line in _report.loss_warnings(tally)
    ]:
        lines += losses + re.findall(r"^\[fpf_rf3.*?\] .*(?:KERNEL ERROR|ROW ERROR|CAPTURE FAILED).*", text, re.M)[:1]
    for line in re.findall(
        rf"^{kit} (?:PREFETCH|AWRITE) (.*(?:main process|parent:no_helper|parent:helper_gone|=DIFFERENT:).*)",
        text,
        re.M,
    )[:1]:
        if not any(r["rc"] for r in rec["runs"]):  # Failed runs can also log such lines.
            lines.append(f"{_report.PREFIX} WARNING a background process failed, so this run was slower ({line})")
    lines = list(dict.fromkeys(lines))
    if any((tally.get("upstream") or {}).get("early_stopped") for tally in rec.get("tallies", {}).values()):
        lines.append(
            f"{_report.PREFIX} NOTE rf3 stopped early on some inputs because their pLDDT was low, and did not write "
            "their structures. To fold them, add early_stopping_plddt_threshold=0 and use a new --out_dir"
        )
    if any(r["rc"] for r in rec["runs"]):
        errors = re.findall(
            rf"^(?:{kit} NOT ACTIVE(?!.*partly applied)|(?:\[rank\d+\]: )?[\w.]+(?:Error|Exception|Refused))\b.*",
            text,
            re.M,
        )
        errors = [line for line in errors if not re.search("Error (loading|locating)", line)] or errors
        lines += [
            f"{_report.PREFIX} rf3 fold failed; see {log_path}" + ". The log's last error:" * bool(errors),
            *errors[-1:],
        ]
    return lines


def summary_line(rec: dict) -> str:
    walls = ",".join(str(r["wall_s"]) for r in rec["runs"])
    fails = ("; ".join(rec["failures"])) if rec.get("failures") else ""
    return (
        f"{_report.PREFIX} pred {rec['status']} row={rec.get('row', 'off')} runs={len(rec['runs'])} wall_s={walls} "
        f"tree={rec['tree_state']}"
        + (f" fpf={rec['fpf_arm']}" if rec.get("fpf_arm") else "")
        + (f" failures={fails}" if fails else "")
        + (
            f" ({'these results may be wrong' if _report.UNSAFE.search(fails) else FAIL_ESCAPE})"
            if fails
            and rec.get("status") == "FAIL"
            and rec.get("row", "off") != "off"
            and not any(r.get("rc") for r in rec["runs"])
            else ""
        )
    )
