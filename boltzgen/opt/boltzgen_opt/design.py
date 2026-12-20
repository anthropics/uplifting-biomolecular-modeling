"""Run one BoltzGen design job: upstream's `configure`, then the selected mode.

In `fast` and `big`, `configure` runs with the fixes from spec_faults.py.

Upstream can skip failed batches and still exit 0, so each run ends by counting the designs it wrote.
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
import random
import re
import shlex
import signal
import site
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

from opt_core import stock_proof

from . import census, kernels, manifest, modes, report, shown, spec_faults, stack, stock_design
from .codes import EXIT_NOT_ACTIVE

TIMING_FILE = "opt_timing.jsonl"
RUN_LOG = "opt_run.log"
STEPS_FILE = "steps.yaml"
STOCK_ENV_KEEP = ("HF_HUB_OFFLINE", "PYTHONUNBUFFERED")


class DesignError(RuntimeError):
    pass


def stock_env(base: Optional[dict] = None) -> Tuple[dict, List[str]]:
    """Return an environment for running upstream, and the variable names removed from it."""
    se = stack.pins()["stock_environment"]
    base, dropped = stock_proof.strip_env(
        os.environ if base is None else base, list(se["must_be_absent_prefixes"]) + list(se["must_be_absent_names"])
    )
    base["HF_HUB_OFFLINE"] = base.get("HF_HUB_OFFLINE", "1")
    base["PYTHONUNBUFFERED"] = "1"
    base["PYTHONSAFEPATH"] = "1"  # Keep the working directory off sys.path on Python 3.11+.
    return base, dropped


def item_id(run_dir: str) -> str:
    return os.path.basename(os.path.normpath(run_dir)) or "?"


def kit_env(
    res: modes.Resolution,
    run_dir: str,
    base: Optional[dict] = None,
    exp: Optional[dict] = None,
    arm: bool = True,
    seed: Optional[int] = None,
) -> Tuple[dict, List[str]]:
    env, dropped = stack.mode_env(res, base)
    env["HF_HUB_OFFLINE"] = env.get("HF_HUB_OFFLINE", "1")
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONSAFEPATH"] = "1"  # Keep the working directory off sys.path on Python 3.11+.
    # With `SLURM_NTASKS` set, Lightning starts no processes for other GPUs, so their batches never run.
    env.pop("SLURM_NTASKS", None)
    env["BG_TIMING_FILE"] = os.path.join(run_dir, TIMING_FILE)
    expect = exp["expect"] if exp else "on"
    if arm:
        env[census.ENV_KERNELS] = census.payload(res.mode, expect, item=item_id(run_dir), seed=seed)
    return env, dropped


def configure_args(cache: Optional[str], user_args: List[str]) -> List[str]:
    """Return the caller's configure args, adding `--cache` unless the caller passed one."""
    return (["--cache", cache] if cache and "--cache" not in user_args else []) + list(user_args)


def configure_cmd(
    spec: str | List[str], run_dir: str, user_args: List[str], cache: Optional[str], mode: str = "off"
) -> List[str]:
    specs = [spec] if isinstance(spec, str) else spec
    start = (
        ["-S", "-c", stock_preamble("boltzgen_opt.spec_faults")]
        if mode in spec_faults.MODES
        else ["-m", "boltzgen.cli.boltzgen"]
    )
    return [sys.executable, *start, "configure", *specs, "--output", run_dir] + configure_args(cache, user_args)


def configure(
    spec: str | List[str],
    run_dir: str,
    user_args: List[str],
    cache: Optional[str],
    log_path: Optional[str] = None,
    mode: str = "off",
) -> dict:
    cmd = configure_cmd(spec, run_dir, user_args, cache, mode)
    env, dropped = stock_env()
    os.makedirs(run_dir, exist_ok=True)
    log_path = log_path or os.path.join(run_dir, "opt_configure.log")
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as fh:
        r = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        tail = open(log_path, encoding="utf-8", errors="replace").read()[-1500:]
        raise DesignError(
            f"configure failed rc={r.returncode} (boltzgen {shlex.join(cmd[cmd.index('configure') :])}):\n{tail}"
        )
    steps = read_steps(run_dir)
    return {
        "cmd": cmd,
        "wall_s": round(time.time() - t0, 3),
        "steps": [s["name"] for s in steps],
        "dropped_env": dropped,
        "log": log_path,
        "kernels_resolution": kernels.upstream_resolution(log_path),
    }


CONFIGURE_LOG = "opt_configure.log"


def kernel_expectation(mode: str, run_dir: str, conf: Optional[dict] = None) -> dict:
    """Return which kernels should run, given the mode and upstream's `Using kernels:` line."""
    res = (conf or {}).get("kernels_resolution") or kernels.upstream_resolution(os.path.join(run_dir, CONFIGURE_LOG))
    exp = kernels.expectation(mode, res)
    exp["resolution"] = res
    return exp


def gpu_steps_of(run_dir: str, steps: Optional[List[str]] = None) -> List[str]:
    names = [s["name"] for s in read_steps(run_dir)]
    if steps:
        names = [n for n in names if n in steps]
    return [n for n in names if n in stack.GPU_STEPS]


def read_steps(run_dir: str) -> List[dict]:
    import yaml

    with open(os.path.join(run_dir, STEPS_FILE), encoding="utf-8") as fh:
        return list(yaml.safe_load(fh)["steps"])


def step_seed(seed: Optional[int], i: int) -> Optional[int]:
    return None if seed is None else (seed + i) % 2**32


def resumed_seed(seed: Optional[int], run_dir: str, step: str) -> Optional[int]:
    """Derive a new seed under --reuse to avoid regenerating existing designs."""
    asked = design_request(run_dir)
    if seed is None or not (
        asked and asked["reuse"] and asked["step"] == step and (asked["requested"] or 0) > asked["specs"]
    ):
        return seed
    kept, batch = glob.glob("*.cif", root_dir=asked["output_dir"]), asked["diffusion_samples"]
    last = max(map(int, re.findall(r"_(\d+)\.cif$", "\n".join(kept), re.M)), default=-1)
    return random.Random(f"{seed} {(last // batch + 1) * batch}").randrange(2**32) if kept else seed


STOCK_MODULE = "boltzgen_opt.stock_design"
# Put this kit's packages on sys.path before site runs, so an installed copy of `boltzgen_opt`
# elsewhere cannot shadow them.
STOCK_PREAMBLE = (
    "import sys; sys.path[:0] = [p for p in %r if p not in sys.path]; import boltzgen_opt, opt_core.stock_proof; import site; site.main(); "
    "import runpy; runpy.run_module(%r, run_name='__main__', alter_sys=True)"
)


def stock_preamble(module: str = STOCK_MODULE) -> str:
    return STOCK_PREAMBLE % (stack.package_roots(), module)


def stock_step_cmd(seed: Optional[int], config: str, proof_json: str) -> List[str]:
    """Build the command that runs one upstream step via `STOCK_PREAMBLE`."""
    se = stack.pins()["stock_environment"]
    cmd = stock_proof.stock_command(
        sys.executable,
        STOCK_MODULE,
        proof_json=proof_json,
        env_absent=list(se["must_be_absent_prefixes"]) + list(se["must_be_absent_names"]),
        kit_dirs=[stack.kit_dir(k) for k in modes.KITS],
        args=[stock_design.NO_SEED if seed is None else str(seed), config],
        module_prefixes=stack.KIT_MODULE_PREFIXES,
    )
    i = cmd.index("-m")
    if cmd[i + 1] != STOCK_MODULE:
        raise AssertionError(f"unexpected stock_command format: {cmd[: i + 2]}")
    # Keep the user site-packages if this process uses them, as after `pip install --user`.
    for_user = site.getusersitepackages() in sys.path
    return cmd[:1] + ["-S", *([] if for_user else ["-s"]), "-c", stock_preamble()] + cmd[i + 2 :]


def run_stock(run_dir: str, seed: Optional[int], echo: bool = True) -> dict:
    """Run each upstream step in its own clean subprocess, without optimizations."""
    steps = read_steps(run_dir)
    env, dropped = stock_env()
    log_path = os.path.join(run_dir, RUN_LOG)
    per_step = []
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        for i, s in enumerate(steps):
            name, cfg = s["name"], os.path.join(run_dir, s["config_file"])
            proof = os.path.join(run_dir, f"stock_env_proof_{name}.json")
            cmd = stock_step_cmd(own := resumed_seed(step_seed(seed, i), run_dir, name), cfg, proof)
            e = dict(env)
            e[stack.ENV_STEP] = name
            e["BOLTZGEN_PIPELINE_PROGRESS"] = f"Step {i + 1}/{len(steps)}"
            ts = time.time()
            rc = _run_tee(cmd, e, log, echo)
            pr = _read_json(proof)
            per_step.append(
                {
                    "step": name,
                    "seed": own,
                    "rc": rc,
                    "wall_s": round(time.time() - ts, 3),
                    "proof_ok": bool(pr and pr.get("ok")),
                    "proof": proof,
                }
            )
            if rc != 0:
                break
    rc = per_step[-1]["rc"] if per_step else 1
    return {
        "form": "process",
        "arm": "stock",
        "steps": per_step,
        "rc": rc,
        "wall_s": round(time.time() - t0, 3),
        "dropped_env": dropped,
        "log": log_path,
        "stock_env_proof": [p["proof"] for p in per_step],
        "kernels": None,
        "route": census.route_of("off"),
    }


def runner_cmd(res: modes.Resolution, run_dir: str, seed: int, steps: Optional[List[str]] = None) -> List[str]:
    cmd = [sys.executable, os.path.join(stack.opt_home(), res.runner), run_dir, str(seed)]
    if steps:
        cmd.append(",".join(steps))
    return cmd


def run_kit(
    res: modes.Resolution,
    run_dir: str,
    seed: int,
    echo: bool = True,
    steps: Optional[List[str]] = None,
    exp: Optional[dict] = None,
) -> dict:
    exp = exp or kernel_expectation(res.mode, run_dir)
    # Only the runner process runs the model, and only if there are GPU steps.
    model_processes = 1 if gpu_steps_of(run_dir, steps) else 0
    env, dropped = kit_env(res, run_dir, exp=exp, arm=bool(model_processes), seed=seed)
    cmd = runner_cmd(res, run_dir, seed, steps)
    log_path = os.path.join(run_dir, RUN_LOG)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        rc = _run_tee(cmd, env, log, echo)
    out = {
        "form": "process",
        "arm": "kit",
        "cmd": cmd,
        "rc": rc,
        "wall_s": round(time.time() - t0, 3),
        "dropped_env": dropped,
        "log": log_path,
        "pythonpath": env.get("PYTHONPATH"),
        "exported": dict(res.env),
        "route": census.route_of(res.mode),
    }
    out.update(evidence(res, run_dir, log_path, exp=exp, model_processes=model_processes))
    return out


def evidence(
    res: modes.Resolution, run_dir: str, log_path: str, exp: Optional[dict] = None, model_processes: int = 1
) -> dict:
    lines = _lines(log_path)
    ev = stack.levers_from_lines(lines, res)
    exp = exp or kernel_expectation(res.mode, run_dir)
    ev["kernels"] = kernels.census_of(lines, exp, model_processes, where=f" ({log_path})")
    times = _read_json(os.path.join(run_dir, "inproc_times.json"))
    if times:
        ev["levers_applied"].append("inproc")
        ev["inproc_times"] = times
    else:
        ev["levers_fallback"].append("inproc")
        ev["fallback_reasons"]["inproc"] = "inproc_times.json not found (the runner did not finish)"
    ev["partial"] = bool(ev["levers_fallback"])
    return ev


DESIGN_SOURCE_TASK = "data_from_yaml.FromYamlDataModule"  # Data module of a step that generates designs from the spec.
# Upstream logs these two messages when it skips a batch.
UPSTREAM_OOM_SKIP = re.compile(r"\| WARNING: ran out of memory, skipping batch")
UPSTREAM_FEATURIZER_SKIP = re.compile(r"WARNING: Skipping batch\. Exception for ")
UPSTREAM_LOST = re.compile(
    r"(Failed to parse|Tokenizer failed on|Molecule loading failed for|Featurizer failed on|Validation structure writing failed on) .+ with error "
)
UPSTREAM_ANALYSED = re.compile(r"Computed metrics successfully for (\d+) out of (\d+)\.")
DESIGN_SUFFIX, NATIVE_SUFFIX = ".cif", "_native.cif"


def design_request(run_dir: str) -> Optional[dict]:
    """Return the step that generates designs and how many it requests, or None.

    The count per spec file is multiplicity * diffusion_samples, as in the writer's own
    `total_files` upstream.
    """
    import yaml

    try:
        configured = read_steps(run_dir)
    except (OSError, yaml.YAMLError, ValueError, KeyError, TypeError):
        return None
    for s in configured:
        path = os.path.join(run_dir, s["config_file"])
        try:
            with open(path, encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh) or {}
        except (OSError, yaml.YAMLError):
            continue
        data = cfg.get("data") or {}
        if not str(data.get("_target_", "")).endswith(DESIGN_SOURCE_TASK):
            continue
        dc = data.get("cfg") or {}
        specs = dc.get("yaml_path")
        n_specs = len(specs) if isinstance(specs, (list, tuple)) else 1
        mult, samples = _count(dc.get("multiplicity", 1)), _count(cfg.get("diffusion_samples", 1))
        out = str(cfg.get("output") or "")
        if out and not os.path.isabs(out):
            out = os.path.abspath(out)
        requested = n_specs * mult * samples if mult is not None and samples is not None else None
        return {
            "step": s["name"],
            "config": path,
            "output_dir": out,
            "specs": n_specs,
            "multiplicity": mult,
            "diffusion_samples": samples,
            "requested": requested,
            "reuse": bool(dc.get("skip_existing")),
        }
    return None


def _count(v) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def designs_written(out_dir: str, since: Optional[float] = None) -> Tuple[int, int]:
    """Return (written, stale) counts of design files, where stale files predate `since`."""
    try:
        names = os.listdir(out_dir)
    except OSError:
        return 0, 0
    written = stale = 0
    for n in names:
        if not n.endswith(DESIGN_SUFFIX) or n.endswith(NATIVE_SUFFIX):
            continue
        # 1 s slack for file timestamp granularity.
        if since is None or (_mtime(os.path.join(out_dir, n)) or 0.0) >= since - 1.0:
            written += 1
        else:
            stale += 1
    return written, stale


def designs_census(run_dir: str, log_lines: List[str]) -> dict:
    """Count the designs the run requested and wrote, and the batches upstream skipped.

    Skip messages can follow progress-bar output on the same log line.
    """
    c = {
        "step": None,
        "requested": None,
        "produced": None,
        "oom_skipped": sum(1 for ln in log_lines if UPSTREAM_OOM_SKIP.search(ln)),
        "featurizer_skipped": sum(1 for ln in log_lines if UPSTREAM_FEATURIZER_SKIP.search(ln)),
        "stale": 0,
        "reuse": False,
        "output_dir": None,
        "config": None,
    }
    req = design_request(run_dir)
    if req is not None:
        since = None if req["reuse"] else _mtime(os.path.join(run_dir, STEPS_FILE))
        produced, stale = designs_written(req["output_dir"], since)
        c.update(req, produced=produced, stale=stale)
    return c


def account_designs(run_dir: str, run: dict) -> dict:
    """Count the finished run's designs and print a `DESIGNS` line if needed."""
    c = designs_census(run_dir, _lines(run.get("log") or os.path.join(run_dir, RUN_LOG)))
    if (
        c.get("requested") != c.get("produced")
        or c.get("oom_skipped")
        or c.get("featurizer_skipped")
        or c.get("stale")
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        report.say(report.designs_line(c))
    return c


def missing_results(run_dir: str, designs: dict) -> Optional[str]:
    """Return why some results are missing, or None.

    Upstream can exit 0 in these cases.
    """
    if n := designs["oom_skipped"]:
        return (
            f"the GPU ran out of memory and BoltzGen skipped {n} batch(es), so their results are missing. Try a "
            "smaller --diffusion_batch_size or --mode big, with a new --output"
        )
    if n := designs["featurizer_skipped"]:
        return (
            f"BoltzGen skipped {n} batch(es) after a featurizer error, so their results are missing. "
            f"See {RUN_LOG} for details"
        )
    if any(map(UPSTREAM_LOST.search, lines := _lines(os.path.join(run_dir, RUN_LOG)))):
        return f"BoltzGen couldn't read or write some designs, so their results are missing. See {RUN_LOG} for details"
    if n := sum(int(given) - int(done) for line in lines for done, given in UPSTREAM_ANALYSED.findall(line)):
        return f"BoltzGen's analysis failed on {n} design(s), so they are not ranked. See {RUN_LOG} for details"


def end_orphans(p, after_s=10):
    """If `p` fails, kill descendants still holding its output pipe so reads don't block forever."""
    pipe = "pipe:[%d]" % os.fstat(p.stdout.fileno()).st_ino

    def watch():
        if p.wait():
            time.sleep(after_s)
            for link in glob.glob("/proc/[0-9]*/fd/1"):
                with contextlib.suppress(OSError):
                    if os.readlink(link) == pipe:
                        os.kill(int(link.split("/")[2]), signal.SIGKILL)

    threading.Thread(target=watch, daemon=True).start()


def _run_tee(cmd: List[str], env: dict, log, echo: bool) -> int:
    p = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace"
    )
    assert p.stdout is not None
    end_orphans(p)
    announced = None  # Print the mode announcement once, though each GPU's process logs it.
    for line in p.stdout:
        log.write(line)
        line = line if report.core_report.is_shown(line) else shown(line)
        if echo and line != announced:
            announced = line if " Running with --mode " in line else announced
            sys.stderr.write(line)
            sys.stderr.flush()
    return p.wait()


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _lines(log_path: str) -> List[str]:
    try:
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            return fh.read().splitlines()
    except OSError:
        return []


def _mtime(path: str) -> Optional[float]:
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def missing_kernels(run: dict) -> Optional[str]:
    """Return the cause if a failed cuEquivariance import stopped the run before any step."""
    if run["rc"] != EXIT_NOT_ACTIVE:
        return None
    found = re.search(
        rf"NOT ACTIVE: .* kernels, which are unavailable .*? Cause: ((?:{census.FAILED_IMPORT}).*)\. Use ",
        "\n".join(_lines(run["log"])),
    )
    return found and found[1]


def process_report(res: modes.Resolution, run: dict, gpu: Optional[dict]) -> dict:
    rep = {
        "active": res.active and run.get("rc") == 0,
        "mode": res.mode,
        "form": "process",
        "switches": modes.describe_line(res),
        "levers_applied": run.get("levers_applied", []),
        "levers_fallback": run.get("levers_fallback", []),
        "fallback_reasons": run.get("fallback_reasons", {}),
        "levers_unavailable": [],
        "partial": run.get("partial", False),
        "dropped_env": run.get("dropped_env", []),
        "boltzgen_version": stack.boltzgen_version(),
        "package_version": stack.package_version(),
        "gpu": gpu,
        "gpu_gate": run.get("gpu_gate"),
        "stack_key": stack.stack_key(gpu) if gpu else None,
        "python": sys.version.split()[0],
        "torch": None,
        "pythonpath": run.get("pythonpath"),
        "exported": run.get("exported"),
        "kit_stats_lines": run.get("kit_stats_lines"),
        "rc": run.get("rc"),
    }
    if not res.active:
        rep["reason"] = (
            "mode off: no optimizations applied"
            if run.get("rc") == 0
            else f"original BoltzGen run failed rc={run.get('rc')}"
        )
        rep["stock_env_proof"] = run.get("stock_env_proof")
    elif run.get("rc") == EXIT_NOT_ACTIVE:
        rep["reason"] = (
            f"the kit's child process could not activate the mode (exit {EXIT_NOT_ACTIVE}; see the NOT ACTIVE "
            f"line in {run.get('log')})"
        )
    elif run.get("rc") != 0:
        rep["reason"] = f"kit run failed rc={run.get('rc')} (see {run.get('log')})"
    if run.get("oom") or (run.get("designs") or {}).get("oom_skipped"):
        rep["oom"] = True
    if run.get("kernels") is not None:
        rep["kernels"] = {**run["kernels"], "route": run.get("route")}
    return rep
