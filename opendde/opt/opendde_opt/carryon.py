# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Keep `pred` running, with a warning, when an optimization fails."""

import itertools
import json
import multiprocessing
import os
import re
import sys
from pathlib import Path

from . import ablate, lncensus, modes, outputs, phase, report, search, smalln

# Fallbacks that can mean wrong or missing results, not just lost speed.
_DOUBTFUL = re.compile("poison_probe_failed|nonfinite_coordinates|bigln_guard|rowpair_tp|writer_overlap")
_BUILD_FAILURE = re.compile(
    r"(ImportError: .*GLIBC|Failed to find C compiler|Command '.*-lcuda|libcuda.so cannot|CompilationError|PTXASError|OutOfResources).*|triton/runtime/build\.py(?s:.*?)\n(?P<last>[\w.]+Error: .*)"
)
_OUR_KERNELS = (*modes.SAMPLER_LEVERS, *smalln.FLOOR_LEVERS, "dit_hoist", "dit_align", "stepgraph", "chunk_lift")
REQUESTS_ENV = "MODEL_OPT_RESTART_REQUESTS"  # The launcher's folder, where a rank asks for all ranks to start again.
_COMMAND = {}  # Command line and environment, saved only when run from the CLI.
RUNNING = []  # The mode and configuration that `pred` is running.


def doubtful(fallbacks) -> list:
    return [fallback for fallback in fallbacks if _DOUBTFUL.search(fallback)]


def excused_failures(rep: dict) -> list:
    """Return "name:cause" for unused optimizations that failed to start."""
    unused = {name: (rep.get("levers_inert_reasons") or {}).get(name) or "" for name in rep.get("levers_inert") or ()}
    found = [
        f"{name}:{cause[0]}"
        for name, why in unused.items()
        if (cause := re.search("(provider_refusal|probe_not_bit_equal).*|no-triton", why))
    ]
    errors = getattr(sys.modules.get("fpf_engines"), "ERRORS", {})
    found += [f"fpf_trimul_exact:{error}" for error in dict.fromkeys(errors.values())]
    if error := getattr(sys.modules.get("odde_arm_t"), "COUNTS", {}).get("errors", {}).get("att_last"):
        found.append(f"triattn:{error}")
    refused = getattr(stepgraph := sys.modules.get("opendde_opt.stepgraph"), "STATS", {}).get("refused", {})
    # A mismatch is routine for large inputs on the GPUs that have a `card_row`.
    if any(why.startswith("verify_mismatch") for why in refused) and not stepgraph.card_row():
        found.append("stepgraph:the sampler's CUDA graph gave different results from running without it")
    # Inputs estimated to need 8192 MiB or more routinely run without the graph, and gain little from it.
    if any(int(mib) < 8192 for why in refused for mib in re.findall(r"^memory_est_(\d+)", why)):
        found.append("stepgraph:too little GPU memory was free for the sampler's CUDA graph")
    if short := refused.get("oom_at_capture"):
        found.append(
            f"stepgraph:GPU memory ran out while the sampler's CUDA graph was being set up, in {short} prediction(s)"
        )
    why = getattr(sys.modules.get("opt_core.kernels.triattn"), "_RESOLVE_REFUSED", {}).get("triattn_exact")
    return found + [f"triattn_exact:{why}"] * bool(why and "triattn_exact" in unused)


def warn(mode: str, fallbacks) -> None:
    from opt_core import lost

    causes = {}
    for fallback in fallbacks:
        name, cause = (
            *re.split("[:=]", fallback, maxsplit=1),
            "the original code ran in its place (set MODEL_OPT_VERBOSE=1 for details)",
        )[:2]
        if name == "lever_never_ran":
            evidence = report.lever_evidence(name := cause, report.kit_stats())
            reasons = [
                f"{key}={value}"
                for key, value in evidence.items()
                if value and re.search("aside|refus|unavail|error", key)
            ]
            cause = f"it never ran ({', '.join(reasons) or 'set MODEL_OPT_VERBOSE=1 for details'})"
        causes.setdefault(name, []).append(cause.strip())
    lost.go_on(report.PREFIX, mode, {name: "; ".join(found) for name, found in causes.items()})


def warn_a_script(rep: dict) -> None:
    """Warn about optimizations that failed while running the user's own code."""
    failures = [
        fallback
        for fallback in rep.get("levers_fallback") or ()
        if re.search("(?i)error|fail|refused|disabled|unavailable", fallback)
    ]
    failures += excused_failures(dict(rep, levers_inert=rep.get("levers_planned")))
    if error := getattr(sys.modules.get("odde_arm_t"), "COUNTS", {}).get("errors", {}).get("trimul_last"):
        failures.append(f"trimul:{error}")
    failed = getattr(sys.modules.get("odde_served_levers"), "STATE", {}).get("errors")
    if phase._STATE["predicted"] and rep.get("kit_installs") == [] and not failed:
        failures.append(
            "the trunk's and the sampler's kernels:they are installed only on a runner from "
            "runner.batch_inference.get_default_runner()"
        )
    if len(rep.get("kit_installs") or ()) > 1:
        failures.append("some of the sampler's:they are installed only on the first model that a process loads")
    warn(rep.get("mode") or rep.get("line_name"), failures)
    if doubts := doubtful(failures):
        print(
            f"{report.PREFIX} WARNING: after {', '.join(doubts)}, the results could be wrong",
            file=sys.stderr,
            flush=True,
        )


def relay(logs, shown: str = "") -> None:
    for line in dict.fromkeys(
        line
        for log in logs
        for line in re.findall(r"\[(?:opendde|odde|opt_core)[^\]]*\] WARNING.*(?:\nNAMED_FALLBACK:.*)*", log)
    ):
        if line not in shown:
            print(line, file=sys.stderr, flush=True)


def remember_command() -> None:
    if "TORCHELASTIC_RUN_ID" in os.environ and sys.orig_argv[1:2] == ["-u"]:
        return  # This is one of torchrun's workers, which can't start again alone.
    # Skip Python's own options, such as -u.
    names = (word for last, word in itertools.pairwise(sys.orig_argv) if word[:1] != "-" and last not in ("-W", "-X"))
    if os.path.basename(next(names, "")) in ("opendde_opt", "opendde-opt"):
        _COMMAND.update(words=sys.orig_argv[1:], env=dict(os.environ))


def restart(mode: str, causes: dict, how: str, env=None, flags=()) -> None:
    """Rerun this command with `env` and `flags` added, or return if impossible."""
    from . import tp

    if not _COMMAND or "torch" not in sys.modules or not sys.modules["torch"].cuda.is_available():
        return
    if not tp.in_rank_process():
        _start_again(mode, causes, how, env, flags)
    elif folder := _COMMAND["env"].get(REQUESTS_ENV):
        with open(part := os.path.join(folder, str(os.getpid())), "w") as file:
            json.dump(dict(causes=causes, how=how, env=env or {}, flags=flags), file, default=repr)
        os.rename(part, part + ".request")
        sys.stdout.flush()
        os._exit(1)  # The launcher then stops the other ranks, and prints the cause.


def first_request(folder: str) -> dict:
    """In the launcher, return the ranks' earliest request to start again, or {} if there is none."""
    for path in sorted(Path(folder).glob("*.request"), key=os.path.getmtime):
        with open(path) as file:
            if os.fstat(file.fileno()).st_uid == os.getuid():  # Another user may have swapped the folder.
                return json.load(file)
    return {}


def warn_of_restart(mode: str, causes: dict, how: str) -> None:
    from opt_core import lost

    lost.go_on(report.PREFIX, mode, causes)
    print(f"{report.PREFIX} WARNING: starting again {how}", file=sys.stderr, flush=True)


def _start_again(mode: str, causes: dict, how: str, env, flags) -> None:
    warn_of_restart(mode, causes, how)
    for child in multiprocessing.active_children():
        child.terminate()
    if announced := os.environ.get(search.ANNOUNCED_ENV):
        _COMMAND["env"][search.ANNOUNCED_ENV] = announced
    words = _COMMAND["words"]
    end = words.index("--") if "--" in words else len(words)
    sys.stdout.flush()
    os.execve(sys.executable, [sys.executable, *words[:end], *flags, *words[end:]], _COMMAND["env"] | (env or {}))


def _saved(jobs: list, out_dir: str) -> str:
    name = f"{outputs.MERGED}{os.urandom(6).hex()}-final-updated.json"  # A run on a folder skips this ending.
    with open(os.path.join(out_dir, name), "x") as query:
        json.dump(jobs, query)
    return query.name


def restart_without_fused_layer_norm(mode: str, error: Exception) -> None:
    how = "with LAYERNORM_TYPE=torch, which can change the results, in exact mode too"
    restart(mode, {"OpenDDE's fused LayerNorm": str(error)}, how, env={"LAYERNORM_TYPE": "torch"})


def _turned_off(line: str, group) -> tuple[list, dict]:
    """Return the enabled optimizations in `group` and the env that disables them."""
    names = [name for name in group if name in modes.LINES[line].levers and name not in ablate.requested()]
    env = {ablate.ENV: ",".join([*ablate.requested(), *names])}
    if group is _OUR_KERNELS and "tp_triatt" in modes.LINES[line].levers:
        from opt_core.mem.rowpair.restart import WITHOUT_KERNELS

        from .tp_diffusion import ENV_DIT_KERNEL

        if not WITHOUT_KERNELS.items() <= _COMMAND.get("env", {}).items():
            return [*names, "tp_triatt", "tp_trimul"], env | WITHOUT_KERNELS | {ENV_DIT_KERNEL: "stock"}
    return names, env


def restart_if_unbuildable(trace: str) -> None:
    """Before the first result, restart without our kernels if one can't be built.

    A retry with OpenDDE's own code would lose `big`'s memory savings.
    """
    if RUNNING and not phase._STATE["predicted"]:
        restart_without_our_kernels(*RUNNING, trace)


def restart_without_cuequivariance(mode: str, line: str, problems, chosen) -> None:
    checks = (lncensus.K["presence"] or {}).get("sites") or {}, lncensus.K["probe"] or {}
    error = lambda site: next(filter(None, ((check.get(site) or {}).get("error") for check in checks)), None)
    causes = {site: error(site) or cause for site, cause in (problem.split("=", 1) for problem in problems)}
    flags = [f"--{flag}=torch" for flag, site in modes._KNOB_SITES.items() if site in causes and flag not in chosen]
    if len(flags) == len(causes):
        how = (
            f"with {' '.join(flags)} in place of cuEquivariance. That needs more GPU memory and can change the "
            "results, in exact mode too"
        )
        env = None
        if unbuilt := [
            cause for cause in causes.values() if "CalledProcessError" in cause or _BUILD_FAILURE.search(cause)
        ]:
            # Our kernels wouldn't build either. Disable them now, because they might fail only
            # after some jobs have run.
            names, env = _turned_off(line, _OUR_KERNELS)
            causes |= dict.fromkeys(names, unbuilt[0])
        restart(mode, causes, how, env=env, flags=flags)


def restart_without_our_kernels(mode: str, line: str, error: Exception, ours: bool = False) -> None:
    failed = getattr(sys.modules.get("odde_served_levers"), "STATE", {}).get("errors")
    # Unescape the traceback that OpenDDE embeds in the error.
    build = _BUILD_FAILURE.search(str(error).replace("\\n", "\n").replace("\\'", "'"))
    groups = [modes.SAMPLER_LEVERS] if failed and "accel_v2.dit_attn" in failed else []
    for group in [*groups, _OUR_KERNELS] if failed or build or ours else ():
        names, env = _turned_off(line, group)
        if not names:
            continue
        cause = error if failed or ours else build["last"] or build[0]
        if phase._STATE["predicted"]:
            sys.exit(
                f"{report.PREFIX} ERROR: the kit's GPU kernels can't run here, so the jobs listed in the output's ERR "
                f"folder failed. Cause: {cause}\n"
                f"The finished jobs are kept. Run the others with {ablate.ENV}={env[ablate.ENV]}"
            )
        restart(mode, dict.fromkeys(names, cause), "without them", env=env)


def restart_with_offloading(error: Exception, jobs: list, out_dir: str) -> None:
    """Rerun the failed jobs with offloading, if `big` expected one to fit without it and it didn't."""
    from . import big, retry, stepgraph

    # OpenDDE raises this error only after it has tried every job and seed.
    if "sample(s) failed. First error" not in str(error) or doubtful(stepgraph.fallbacks(["stepgraph"])):
        return
    gate = big.policies().get("pair_offload")
    failed = [
        job
        for job in jobs
        if job.get("name") not in retry.FINISHED or os.path.exists(os.path.join(out_dir, "ERR", f"{job['name']}.txt"))
    ]
    short = [job["name"] for job in failed if job.get("name") in retry.SHORT_OF_MEMORY]
    if short and _COMMAND and gate and not gate["on"]:
        how = (
            f"for the {len(failed)} unfinished job(s), since {short[0]!r} ran out of GPU memory. They will now keep "
            "their largest arrays in host memory, which is much slower"
        )
        if os.environ.get(search.ANNOUNCED_ENV) == search.digest(jobs):
            os.environ[search.ANNOUNCED_ENV] = search.digest(failed)
        restart("big", {}, how, env={gate["gate_var"]: "0"}, flags=["-i", _saved(failed, out_dir)])
