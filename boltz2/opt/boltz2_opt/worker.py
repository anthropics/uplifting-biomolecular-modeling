"""Run `pred` through the kit's persistent worker."""

from __future__ import annotations

import fcntl
import glob
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

import opt_core
from opt_core import lost

from . import losses
from . import (
    __version__,
    affinity_leg,
    manifest as mf,
    modes,
    report as rep,
    resume,
    rowpair_msa,
    settings as _settings,
    skipped,
    sources,
    stack,
)


from .worker_launch import KERNELS_CENSUS  # noqa: E402


AFFINITY_JSON = "affinity_{name}.json"  # Upstream's affinity output file name.


def affinity_inputs(items: List[dict]) -> List[str]:
    """Return names of inputs whose YAML declares the affinity property.

    Match the property key case-insensitively, as upstream's schema parser does.
    """
    import yaml

    names = []
    for it in items:
        try:
            doc = yaml.safe_load(open(it["yaml"])) or {}
        except (OSError, ValueError, yaml.YAMLError):
            continue  # Upstream reports unreadable YAMLs itself.
        props = doc.get("properties") if isinstance(doc, dict) else None
        if isinstance(props, list) and any(
            isinstance(p, dict) and p and next(iter(p)).lower() == "affinity" for p in props
        ):
            names.append(it["name"])
    return names


def has_ligand(item: dict) -> bool:
    if not os.access(item["yaml"], os.R_OK):
        return False
    with open(item["yaml"], errors="replace") as file:
        return bool(re.search(r"""(?im)^([^#\n]*\bligand["']?\s*:|>[^|\n]*\|(ccd|smiles)\b)""", file.read()))


STRUCTURE_SUFFIX = {"mmcif": "cif", "pdb": "pdb"}


def expected_files(name: str, affinity: bool, output_format: str = "mmcif") -> List[str]:
    """Return the files that mark an (input, seed) unit as complete."""
    return [f"{name}_model_0.{STRUCTURE_SUFFIX[output_format]}"] + (
        [AFFINITY_JSON.format(name=name)] if affinity else []
    )


# Input types that boltz predict accepts, as in boltz/main.py check_inputs.
INPUT_SUFFIXES = (".fa", ".fas", ".fasta", ".yml", ".yaml")


def expand_inputs(paths: List[str]) -> List[str]:
    """Expand paths into the input files that `boltz predict` would accept."""
    files: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            for e in sorted(os.listdir(p)):
                q = os.path.join(p, e)
                if os.path.isdir(q):
                    raise ValueError(
                        f"Found directory {q} instead of .fasta or .yaml. Nested directories are not supported."
                    )
                if os.path.splitext(e)[1].lower() not in INPUT_SUFFIXES:
                    raise ValueError(
                        f"Unable to parse filetype {os.path.splitext(e)[1]} ({q}), please "
                        "provide a .fasta or .yaml file."
                    )
                files.append(q)
        elif os.path.isfile(p):
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return files


def items_from_yamls(paths: List[str]) -> List[dict]:
    """Build one record per input file, raising if two files share a stem."""
    items, seen = [], set()
    for y in expand_inputs(paths):
        name = os.path.splitext(os.path.basename(y))[0]
        if name in seen:
            raise ValueError(
                f"two inputs have the same name {name!r} (input file names without the extension must be unique)"
            )
        seen.add(name)
        items.append({"name": name, "uid": name, "yaml": os.path.abspath(y)})
    return items


def claim(out_dir: str) -> tuple:
    os.makedirs(os.path.join(out_dir, "_kit"), exist_ok=True)
    lock = open(os.path.join(out_dir, "_kit", "lock"), "a")
    for number in range(1, 10_000):
        try:
            fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, number)
            return str(number) if number > 1 else "", lock
        except (BlockingIOError, PermissionError):
            continue
        except OSError:  # Some file systems lack lock support, so fall back to the plain `_kit` directory.
            break
    return "", lock


def code_folder() -> tempfile.TemporaryDirectory:
    """Create a temporary directory for worker modules.

    Prefer Triton's cache, since other users may be able to write to TMPDIR.
    """
    cache = os.path.abspath(os.environ.get("TRITON_CACHE_DIR") or os.path.expanduser("~/.triton/cache"))
    try:
        os.makedirs(cache, exist_ok=True)
        return tempfile.TemporaryDirectory(prefix="boltz2_opt_", dir=cache)
    except OSError:
        return tempfile.TemporaryDirectory(prefix="boltz2_opt_")


def run(
    mode: str,
    yamls: List[str],
    out_dir: str,
    seeds: List[int],
    *,
    tag: Optional[str] = None,
    extra_record: Optional[dict] = None,
    allow_partial: bool = False,
    n_gpu=1,
    settings: Optional[dict] = None,
    unseeded: bool = False,
    bare: bool = False,
    pair_type: str = "",
    cause: str = "",
) -> int:
    """Run the kit worker on the inputs and return the exit code."""
    row = modes.resolve(mode)
    if row["route"] != modes.PINNED_ROUTE:
        rep.say(rep.not_active_line(f"mode {row['mode']} does not use the worker"))
        return rep.EXIT_USAGE
    rep.arm_tally(row["mode"], row["route"])
    plan = stack.gate(row["mode"], need_gpu=True, n_gpu=n_gpu)
    row = modes.resolve(row["mode"])  # Resolve again, since stack.gate may drop optimizations for this GPU.
    P = int(plan["n_gpu"] or 1)
    rep.arm_tally(row["mode"], row["route"], n_gpu=P)
    if P == 1 and (too_old := stack.capability_reasons(plan["gpu"])):
        cause, plan["reasons"] = too_old[0], [reason for reason in plan["reasons"] if reason not in too_old]
    if plan["reasons"]:
        rep.say(rep.not_active_line("; ".join(plan["reasons"])))
        rep.set_rc(rep.EXIT_NOT_ACTIVE)
        mf.record(
            mf.build(
                "pred",
                row["mode"],
                report={"active": False, "reason": plan["reasons"]},
                rc=rep.EXIT_NOT_ACTIVE,
                extra=extra_record,
            )
        )
        return rep.EXIT_NOT_ACTIVE
    try:
        items = items_from_yamls(yamls)
    except (FileNotFoundError, ValueError) as e:
        rep.say(rep.not_active_line(f"inputs: {e}"))
        rep.set_rc(rep.EXIT_USAGE)
        return rep.EXIT_USAGE
    aff = set(affinity_inputs(items))
    try:
        eff = _settings.worker_settings(mode, settings)
        if P > 1 and (settings or {}).get("write_embeddings"):
            raise ValueError("--write_embeddings requires --n_gpu 1")
    except ValueError as e:
        rep.say(rep.not_active_line(f"settings: {e}"))
        rep.set_rc(rep.EXIT_USAGE)
        return rep.EXIT_USAGE
    retrying = bare or bool(pair_type)
    if pair_type == "float32":
        eff["run_off"] = eff["run_off"] | {"pairfuse": "overflow"}
    modes.set_ligand(not retrying and "pairfuse" in modes.MODES[row["mode"]]["levers"] and any(map(has_ligand, items)))
    # Record this run's disabled optimizations before staging so later resolve() calls see them.
    modes.set_run_drops(eff["run_off"])
    modes.set_n_gpu(P)
    row = modes.resolve(mode)
    named, weights = eff["options"].get("checkpoint"), plan.get("weights") or {}
    original = (
        weights.get("status") == "pinned" and (not named or resume._content(named) == resume._content(weights["file"]))
    )
    modes.set_original_weights(original)
    if not original and (named or weights.get("status") == "unknown") and not retrying and row["mode"] != "exact":
        rep.say(
            f"{rep.PREFIX} WARNING: fast and big modes can be less accurate with a checkpoint other than the "
            "released one, so compare a few results with --mode exact in a copy of this --out_dir"
        )
    row = modes.resolve(mode)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    override = eff["override"] or tag == "warm"
    if unseeded:  # Give each input fresh random numbers, as in Boltz. The seed only names the output folder.
        eff["unseeded"] = True
    eff["kernels"] = row["kernels"]  # Set before hashing the jobs so that `--no_kernels` runs count as separate jobs.
    how = [row["mode"], __version__, opt_core.__version__, (plan.get("weights") or {}).get("sha256")]
    jobs = resume.job_digests(items, eff, aff, how)
    try:
        # Keep this reference so the reservation is held until the function returns.
        _reserved = retrying or tag == "warm" or resume.reserve(jobs, seeds, out_dir)
        lines = sources.forget_changed(
            items,
            out_dir,
            eff["options"] | {"override": eff["override"], "retrying": retrying},
            lambda changed: override
            or resume.keep_others_results(jobs, seeds, out_dir, changed, eff, () if retrying else aff),
        )
    except sources.Refusal as e:
        rep.say(rep.not_active_line(str(e)))
        rep.set_rc(rep.EXIT_USAGE)
        return rep.EXIT_USAGE
    if eff["options"].get("use_msa_server") and "msa_server_url" not in eff["options"]:
        lines.append(f"NOTE: proteins without an MSA will be sent to {sources.PUBLIC}")
    for line in lines:
        rep.say(f"{rep.PREFIX} {line}")
    asked, items = (
        len(items),
        resume.unfinished(items, seeds, out_dir, eff | {"override": override or retrying}, aff, how),
    )
    if done := asked - len(items):
        rep.say(
            f"{rep.PREFIX} NOTE: {done} of {asked} input(s) already have predictions with this mode and these "
            "options, skipping. Use --override to predict them again"
        )
        if glob.glob(stack.worker_log_path(os.path.join(glob.escape(out_dir), "_kit*"), "*")):
            rep.say(
                f"{rep.PREFIX} NOTE: another run in this --out_dir was killed, crashed or is still running, so its "
                "predictions have not been checked"
            )
        rep.count(ok=done * len(seeds))
    if not items:
        rep.set_rc(rep.EXIT_OK)
        return rep.EXIT_OK
    number, _lock = claim(out_dir)  # Keep this reference so the lock is held until the function returns.
    tag = (tag or "pred") + number
    workdir = os.path.join(out_dir, "_kit" + number)
    if cause:  # If optimizations cannot start, disable them. Unlike --mode off, this keeps the kit's fixes.
        no_kernels = bool(re.search(losses.NO_KERNELS, cause))
        off = {
            lever: "no_kernels" if no_kernels else "cannot_start"
            for lever in modes.MODES[row["mode"]]["levers"]
            if lever not in ("prefetch", "writer_overlap") and (P == 1 or modes.LEVER_ATTACH.get(lever) != "xl")
        }
        modes.set_run_drops(off | eff["run_off"])
        row = modes.resolve(mode)
        eff["kernels"], eff["options"]["bare"] = row["kernels"], True
        ours = "all of the kit's GPU code" if P == 1 else "the kit's GPU kernels"
        lost.go_on(rep.PREFIX, row["mode"], dict.fromkeys([ours, *["Boltz's own kernels"] * no_kernels], cause))
        if bare and no_kernels:
            rep.say(
                f"{rep.PREFIX} WARNING: results will differ from a normal run's, as with --no_kernels. Once the cause "
                "is fixed, --override predicts them again"
            )
    elif bare:
        eff["options"]["bare"] = True
        modes.set_run_drops(
            {
                lever: "out_of_memory"
                for lever in modes.MODES[row["mode"]]["levers"]
                if lever not in ("prefetch", "writer_overlap")
            }
            | eff["run_off"]
        )
        row = modes.resolve(mode)
        rep.say(
            f"{rep.PREFIX} WARNING: {len(items)} input(s), starting with {items[0]['name']}, ran out of GPU memory "
            "and will be predicted again with the original Boltz-2 layers. --mode big needs less memory"
        )
    if unseeded and not retrying:
        rep.say(
            f"{rep.PREFIX} NOTE: no --seed was given, so this call draws new random numbers, as Boltz does. Its "
            "results are filed under s0, but --seed 0 won't reproduce them"
        )
    if pair_type == "bfloat16":
        rep.say(
            f"{rep.PREFIX} WARNING: {len(items)} input(s), starting with {items[0]['name']}, ran out of GPU memory "
            "in float32. They will be predicted again in bfloat16, where a ligand can miss its pocket more often"
        )
    if pair_type == "float32":
        rep.say(
            f"{rep.PREFIX} WARNING: {len(items)} input(s), starting with {items[0]['name']}, gave NaN or infinity "
            "with the pair tensor in float16. They will be predicted again in float32, which is slower"
        )
    os.makedirs(workdir, exist_ok=True)
    code = code_folder()
    try:
        staged = stack.stage(row["mode"], code.name)
    except RuntimeError as e:
        rep.say(rep.not_active_line(str(e)))
        rep.set_rc(rep.EXIT_NOT_ACTIVE)
        return rep.EXIT_NOT_ACTIVE
    stamps = lambda name, s: {
        (file, os.lstat(os.path.join(out_dir, "by_seed", name, f"s{s}", file)).st_mtime_ns)
        for file in stack.output_files(out_dir, name, s)
    }  # noqa: E731
    # If the worker fails, files from before this call don't count as outputs.
    earlier = {(item["name"], s): stamps(item["name"], s) for item in items for s in seeds}
    batch = stack.write_batch(workdir, tag, items, seeds, out_dir, settings=eff)
    env = stack.child_env(row["mode"], n_gpu=P)
    if bare and not cause and len(items) == 1:  # Short of memory, so start the affinity process only when it is needed.
        env[affinity_leg.FORM_ENV] = "item"
    if cause and P > 1:  # The GPUs still share each input, but without the kit's kernels.
        env |= dict.fromkeys(("ROWPAIR_TRIATT_CORE", "ROWPAIR_TRIMUL_KERNELS", "ROWPAIR_DIT_CORE"), "torch")
    report = {
        "active": True,
        "mode": row["mode"],
        "route": row["route"],
        "tier": row["tier"],
        "gpu": (plan["gpu"] or {}).get("name"),
        "n_gpu": P,
        "settings": dict(eff),
        "levers_applied": list(row["levers"]) + (["rowpair_tp"] if P > 1 else []),
        "levers_fallback": [],
        "partial": False,
        "env": dict(row["env"], **stack.tp_exports(env, P)),
        "card_off": dict(row.get("card_off") or {}),
        "off": dict(row.get("off") or {}),
        "run_off": dict(row.get("run_off") or {}),
        "tp_off": dict(row.get("tp_off") or {}),
        "worker": stack.worker_name(row["mode"]),
        "kernels": row["kernels"],
        "boltz_version": (plan["pins"] or {}).get("version"),
        "package_version": __version__,
    }
    if (
        report["run_off"]
        or report.get("card_off")
        or modes.levers_off_words()
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        rep.say(rep.active_line(report))
    else:
        rep.say(f"{rep.PREFIX} Running with --mode {report['mode']}.")
    log_path = os.path.join(out_dir, f"{tag}_worker.log")
    # Remove worker files left by a crashed run.
    for log in glob.glob(os.path.join(glob.escape(workdir), "*_worker_log.json")):
        remove_launch_records(workdir, os.path.basename(log).removesuffix("_worker_log.json"), P)
    import time as _time

    t_launch = _time.time()
    rc = stack.run_worker(
        row["mode"],
        code.name,
        batch,
        log_path,
        env=env,
        n_gpu=P,
        settings_word=_settings.settings_word(settings),
        num_workers=eff["num_workers"],
    )
    ended = True
    try:
        wlog = stack.read_worker_log(stack.worker_log_path(workdir, tag))
        ended = rc == 0 or "total_wall_s" in (wlog or {})
        text = open(log_path, errors="replace").read() if os.path.isfile(log_path) else ""
        ev, problems = stack.evidence(
            row["mode"],
            wlog,
            text,
            n_gpu=P,
            rank_worker_logs=stack.rank_logs(batch, P) if P > 1 else None,
            sampling_steps=eff["sampling_steps"],
        )
        rank_logs = [
            log
            for rank in range(P)
            if P > 1 and os.path.isfile(log := os.path.join(workdir, "ranks", f"rank{rank}.log"))
        ]
        for line in relay_lines(text, rank_logs):
            rep.say(line)
        # PyTorch starts each line of a rank's traceback with "[rankN]: ".
        texts = [re.sub(r"(?m)^\[rank\d+\]: ", "", Path(log).read_text(errors="replace")) for log in rank_logs]
        crashed = rc > 0 and not ended
        why = losses.cannot_start(wlog or {}, texts or [text], os.path.realpath(code.name)) if crashed else ""
        if P == 1 and rc >= 0:
            why = why or losses.failed_capture(text)
        sound = set()
        if why and wlog and not stack.partial_activation(row["mode"], ev)[0]:
            others = [p for p in problems if re.search(losses.GRAVE, p) or not re.search(CUT_SHORT, p.split("(")[0])]
            sound = losses.before_the_failure(wlog, text, others) - skipped.failed_from_log(wlog).keys()
        kept = {
            name
            for name, _ in sound
            if all(
                (name, s) in sound
                and {*resume._files(name, eff, name in aff)} <= {file for file, _ in stamps(name, s) - earlier[name, s]}
                for s in seeds
            )
        }
        # Don't rerun finished inputs without `big` mode's memory savings.
        begun = {unit["name"] for unit in (wlog or {}).get("per_item", ())}
        if row["mode"] == "big" and (begun - kept or len(kept) == len(items)):
            why = ""
        if why and (not (bare or cause) or row["kernels"] != "off" and re.search(losses.NO_KERNELS, why)):
            ended = True
            items = [item for item in items if item["name"] not in kept] or items[-1:]
            kept -= {item["name"] for item in items}
            if begun:
                rep.say(
                    f"{rep.PREFIX} WARNING: an optimization failed, so {len(items)} input(s), starting "
                    f"with {items[0]['name']}, will be predicted again with slower code"
                    + f". Keeping {len(kept)} finished input(s)"
                    * bool(kept)
                )
            for line in rep.template_lines(ev) if kept else ():
                rep.say(line)
            rep.count(ok=len(kept) * len(seeds))
            resume.remember(out_dir, jobs, kept, seeds)
            resume.forget(out_dir, [dict(item, seed=seed) for item in items for seed in seeds])
            return run(
                mode,
                [item["yaml"] for item in items],
                out_dir,
                seeds,
                tag="again",
                allow_partial=allow_partial,
                settings=settings,
                unseeded=unseeded,
                n_gpu=P,
                bare=True,
                cause=why,
            )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            rep.say(peak_summary(text, rank_logs, P))
        census_path = os.path.join(workdir, KERNELS_CENSUS.format(tag=tag))
        from . import kernels as _kernels

        census = _kernels.read_record(census_path, since=t_launch)  # Ignore a record written before this launch.
        fallbacks, gates = stack.partial_activation(row["mode"], ev) if wlog is not None else ([], {})
        if P > 1:
            lost.go_on(rep.PREFIX, row["mode"], losses.on_ranks(rank_logs, stack.rank_logs(batch, P)))
        lost.go_on(rep.PREFIX, row["mode"], gates)
        safe_settings = any(":safe(" in fallback for fallback in fallbacks)
        if not allow_partial:
            lost.go_on(rep.PREFIX, row["mode"], dict(fallback.split(":", 1) for fallback in fallbacks))
            fallbacks = []
        report.update(
            {
                "levers_fallback": fallbacks,
                "partial": bool(fallbacks),
                "gates": gates,
                "allow_partial": bool(allow_partial),
            }
        )
        short = {name for (name, _), why in skipped.failed_from_log(wlog).items() if why.startswith(skipped.OOM_REASON)}
        problems = [p_ for p_ in problems if not (short and re.search(CUT_SHORT, p_))]
        large = {unit["name"] for unit in (wlog or {}).get("per_item", ()) if unit.get("large")}
        # Several GPUs work in row blocks, but the attention bias stays whole and outgrows 32-bit indexing.
        huge = {unit["name"] for unit in (wlog or {}).get("per_item", ()) if unit.get("tokens", 0) > 23170}
        if cause and (over := large if P == 1 else huge):
            problems.append(f"{min(over)} is too large for the original Boltz-2 layers, so its results may be wrong")
        gone, problems = losses.only_lost(wlog or {}, "\n".join([text, *texts[1:]]), problems, bool(large))
        lost.go_on(rep.PREFIX, row["mode"], gone)
        unpinned = "torch_version" in gone.get("exactln", "") or "pin:" in gone.get("msa2", "")
        if row["mode"] == "exact" and (safe_settings or unpinned):
            rep.say(
                f"{rep.PREFIX} WARNING: these results may differ from the original Boltz-2's, because exact mode "
                "has not been checked with "
                + ("the fallback kernel settings that this run used" if safe_settings else "this version of PyTorch")
            )
        # Affinity can run out of memory here because the structure model stays loaded, unlike upstream.
        crowded = {
            name
            for (name, _), why in skipped.failed_from_log(wlog).items()
            if why == affinity_leg.NO_RESULT and re.search("out of memory|ALLOC_FAILED|CUSOLVER_STATUS", text)
        }
        may_retry = ended and row["mode"] != "big" and not cause and not (bare and len(items) == 1)
        retry = [
            item["yaml"]
            for item in items
            if may_retry
            and item["name"] not in large
            and (item["name"] in crowded or row["levers"] and item["name"] in short)
        ]
        # A NaN first seen in the coordinates comes from the sampler, not the pair tensor.
        not_finite = {
            unit["name"]
            for unit in (wlog or {}).get("per_item", ())
            if unit.get("not_finite") and unit["not_finite"][0] != "coords"
        }
        in_float16 = row["env"].get("BOLTZ_PAIRFUSE", "").startswith("f16")
        overflowed = [
            item["yaml"]
            for item in items
            if ended and in_float16 and item["name"] in not_finite and item["yaml"] not in retry
        ]
        if ended and pair_type == "float32" and row["mode"] == "big":
            overflowed = [item["yaml"] for item in items if item["name"] in short]
        if retry or overflowed:
            # A retry's results can differ, so mark earlier ones as unfinished. Without --override, it moves them aside.
            redone = () if retrying else {item["name"] for item in items if item["yaml"] in retry + overflowed}
            resume.forget(out_dir, [dict(name=name, seed=s) for name in redone for s in seeds if earlier[name, s]])
            items = [item for item in items if item["yaml"] not in retry + overflowed]
            problems = problems if items else []

        def missing(name, s):
            have = {file for file, _ in stamps(name, s) - (earlier[name, s] if rc else set())}
            return next((f for f in expected_files(name, name in aff, eff["output_format"]) if f not in have), None)

        acct = skipped.units(
            items, seeds, skipped.skipped_from_log(wlog), missing, failed=skipped.failed_from_log(wlog)
        )
        n_ok, n_fail = acct["ok"], acct["failed"]
        for u in acct["failed_units"]:
            rep.say(skipped.failed_line(u["name"], u["seed"], u["reason"]))
        rep.count(ok=n_ok, failed=n_fail)
        rep.tally_headroom(ev.get("headroom_gated") or 0)
        report["outputs"] = {k: acct[k] for k in ("expected", "ok", "failed", "status", "failed_units", "skipped")}
        parse_failed_all = bool(acct.get("all_skipped")) and bool(items)
        if parse_failed_all:  # If nothing parsed, report the parse error instead of optimization checks.
            problems[:] = [parse_failure_reason(items, acct)]
        # The worker can run to completion and still exit 1 because of a bad input.
        failed_checks = ended and any(
            rc == 0 or "gate refused: fallbacks,unserved_iterators (" not in p_ for p_ in problems
        )
        if rc != 0:
            problems.append(f"worker exit code {rc} (log: {log_path})")
        if rc == rep.EXIT_KERNELS:
            problems[:] = [p_ for p_ in problems if not p_.startswith("worker exit code")] + [
                f"KERNELS check failed in the worker process (exit code {rep.EXIT_KERNELS})"
            ]
        exit_code = rep.run_exit(report, ev, problems, fallbacks, rc, n_fail, allow_partial)
        if parse_failed_all and exit_code == rep.EXIT_NOT_ACTIVE:
            exit_code = rep.EXIT_FAILED
            rep.set_rc(exit_code)
        if exit_code == rep.EXIT_NOT_ACTIVE and short:  # Running out of memory can make optimizations look inactive.
            exit_code = rep.EXIT_FAILED
            rep.set_rc(exit_code)
        k_rc = rep.kernels_exit(
            row["mode"],
            rc,
            [census or ev.get("kernels")] if (census or ev.get("kernels")) else [],
            where=f"{KERNELS_CENSUS.format(tag=tag)} / the KERNELS line in {os.path.basename(log_path)}",
            all_skipped=acct["all_skipped"],
        )
        # Fail the run if the kernel check failed or left no record.
        if k_rc == rep.EXIT_KERNELS or (k_rc == rep.EXIT_NOT_ACTIVE and exit_code == rep.EXIT_OK):
            exit_code = k_rc
            report["active"] = False
            report["reason"] = "; ".join([x for x in [report.get("reason"), f"KERNELS exit {k_rc}"] if x])
            rep.set_rc(exit_code)
        # Mark failed or rejected results as unfinished so a rerun does not skip them.
        refused = (
            wlog is None
            or failed_checks
            or (fallbacks and not allow_partial)
            or exit_code in (rep.EXIT_NOT_ACTIVE, rep.EXIT_KERNELS)
        )
        resume.forget(
            out_dir,
            again := [dict(item, seed=seed) for item in items for seed in seeds] if refused else acct["failed_units"],
        )
        if ended:  # Don't mark overwritten folders finished after a crash, as they may mix files from two jobs.
            resume.remember(out_dir, jobs, {item["name"] for item in items} - {unit["name"] for unit in again}, seeds)
        mf.record(
            mf.build(
                "pred",
                row["mode"],
                report=report,
                evidence=ev,
                inputs=mf.input_records(items),
                outputs=mf.output_records(out_dir, items, seeds),
                settings=_settings.manifest_settings(row["mode"], eff, seeds, P),
                staged=staged,
                command=stack.worker_command(
                    batch, row["mode"], P, _settings.settings_word(settings), eff["num_workers"]
                ),
                rc=rc,
                kernels_census=census,
                extra=dict(
                    extra_record or {},
                    worker_log=stack.worker_log_path(workdir, tag),
                    worker_stdout=log_path,
                    kernels_census_path=census_path,
                ),
            )
        )
        if overflowed:
            next_type = "bfloat16" if pair_type else "float32"
            exit_code = max(
                exit_code,
                run(
                    mode,
                    overflowed,
                    out_dir,
                    seeds,
                    tag=next_type,
                    allow_partial=allow_partial,
                    settings=settings,
                    unseeded=unseeded,
                    pair_type=next_type,
                ),
            )
            rep.set_rc(exit_code)
        # Retry these together, and then each in its own process, as an earlier input can leave memory fragmented.
        tokens = {unit["name"]: unit.get("tokens", 0) for unit in (wlog or {}).get("per_item", ())}
        alone, failed = sorted(retry, key=lambda yaml: tokens.get(Path(yaml).stem, 0)), {}
        for k, group in enumerate([[yaml] for yaml in alone] if bare else filter(None, [retry]), 1):
            step = "structure" if (name := Path(group[0]).stem) in short else "affinity"
            if failed.get(step):  # A smaller input failed alone at that step.
                acct = skipped.units([dict(name=name)], seeds, {}, missing, failed=skipped.failed_from_log(wlog))
                for u in acct["failed_units"]:
                    rep.say(skipped.failed_line(name, u["seed"], u["reason"]))
                rep.count(ok=acct["ok"], failed=acct["failed"])
                resume.forget(out_dir, [dict(name=name, seed=seed) for seed in seeds])
                continue
            failed[step] = run(
                mode,
                group,
                out_dir,
                seeds,
                tag=f"alone{k}-" if bare else "again",
                allow_partial=allow_partial,
                settings=settings,
                unseeded=unseeded,
                bare=True,
            )
            rep.set_rc(exit_code := max(exit_code, failed[step]))
        return exit_code
    finally:
        if ended:  # Keep a crashed worker's log so that the next run warns about its predictions.
            remove_launch_records(workdir, tag, P)


# Matches problems caused by a prediction running out of memory.
CUT_SHORT = r"^(?!trunk CUDA-graph|.*bitcmp_mismatch).*OutOfMemoryError|pairfuse gate=False| accounting: |\*calls=|(?:served|handled).no|none was sampled|never[-_]|never marked|dit_tf32: flag_restored"


def parse_failure_reason(items: list, acct: dict) -> str:
    """Return the run's failure reason when no input parsed in the worker."""
    units = acct.get("failed_units") or []
    first = units[0] if units else {"name": (items[0]["name"] if items else "?"), "reason": skipped.REASON}
    n = len(items)
    return (
        f"inputs: {n}/{n} failed to parse and nothing was predicted (first failure: input "
        f"{first['name']}, {first['reason']})"
    )


def launch_records(kit_dir: str, tag: str, n_gpu: int = 1) -> List[str]:
    dirs = [kit_dir] + [stack.rank_dir(kit_dir, r) for r in range(1, int(n_gpu or 1))]
    return [
        p
        for d in dirs
        for p in (
            stack.worker_log_path(d, tag),
            os.path.join(d, KERNELS_CENSUS.format(tag=tag)),
            os.path.join(d, "_affinity_leg"),
        )
    ]


def remove_launch_records(kit_dir: str, tag: str, n_gpu: int = 1) -> List[str]:
    """Remove the worker's temporary files for `tag` and return the paths removed."""
    gone = []
    for p in launch_records(kit_dir, tag, n_gpu):
        if os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
            gone.append(p)
        elif os.path.isfile(p):
            try:
                os.remove(p)
                gone.append(p)
            except OSError:
                pass
    return gone


RELAY_LINES = (  # Regexes for worker log lines that are relayed verbatim to stdout.
    skipped.LINE_RE,
    skipped.STOCK_OOM_RE,
    r"WARNING: (?:RDKit ETKDGv3|the ligand used for affinity) .*",
    r"Warning: MSA does not match input sequence(?:[^\]]*\]){2}.*",
    r"\[boltz2-opt [^\]]*\] KERNELS route=.*",
    r"\[boltz2-opt [^\]]*\] KERNELS-REFUSED route=.*",
    r"\[boltz2-opt\] WARNING: in .*",
    r"\[boltz2-opt\] WARNING: .* has a torn bond .*",
    r"\[boltz2-opt\] UPSTREAM-FIX item=.*",
    r"\[opt_core\] \S+ not loading .*",  # A binary failed its checksum.
    r"\[opt_core\] (?:NOTE|WARNING)\b.*(?:\nNAMED_FALLBACK:.*)*",  # Includes any NAMED_FALLBACK lines that follow it.
    r"NAMED_FALLBACK:.*(?:_failed|:error:).*",
    r"PHASE item=.*",
    r"\[boltz2-opt\] PEAK item=.*",
    r"\[boltz2-opt\] PEAK-NOTE .*",
    re.escape(f"{rep.PREFIX} [{rowpair_msa.FEATS_WHAT}] rank ") + r".*",
    r"(?:[\w.]*\.)?RowpairRefused: .*",
)


def relay_lines(text: str, rank_logs: List[str]) -> List[str]:
    """Return the lines to relay from the worker log, then other ranks' logs."""
    import re

    pat = re.compile("^(?:" + "|".join(RELAY_LINES) + ")$", re.M)
    out = [m.group(0) for m in pat.finditer(text)]
    for p_ in sorted(rank_logs):
        m = re.search(r"rank(\d+)\.log$", os.path.basename(p_))
        if m and int(m.group(1)) > 0 and os.path.isfile(p_):
            out += [
                x.group(0)
                for x in pat.finditer(open(p_, errors="replace").read())
                if not x.group(0).startswith("PHASE ")
            ]
    if os.environ.get("MODEL_OPT_VERBOSE") != "1":
        out = [
            line
            for line in out
            if not re.match(
                r"\[[^]]*\] (CELLS |KERNELS .* verdict=PASS|\[feats\] .*ranks_equal=yes)|UNCOVERED_CELL:", line
            )
        ]
    return list(
        {
            line
            if line.startswith(
                (f"{rep.PREFIX} UPSTREAM-FIX", f"{rep.PREFIX} WARNING", "[opt_core] ", "NAMED_FALLBACK:")
            )
            else k: line
            for k, line in enumerate(out)
        }.values()
    )


def peak_summary(text: str, rank_logs: List[str], n_gpu: int) -> str:
    """Summarize the per-item peak memory lines across all ranks."""
    import re

    pat = re.compile(r"\[boltz2-opt\] PEAK item=(\S+) alloc_gib=([0-9.]+) reserved_gib=([0-9.]+)$", re.M)
    per_rank = {0: text} if int(n_gpu or 1) == 1 or not rank_logs else {}
    for p_ in rank_logs:
        m = re.search(r"rank(\d+)\.log$", os.path.basename(p_))
        if m and os.path.isfile(p_):
            per_rank[int(m.group(1))] = open(p_, errors="replace").read()
    rows = sorted({(int(k), it, float(a), float(r)) for k, t in per_rank.items() for it, a, r in pat.findall(t)})
    f = lambda xs: f"{max(xs):.2f}" if xs else "-"  # noqa: E731
    return (
        f"{rep.PREFIX} PEAK-SUMMARY items={len({r[1] for r in rows})} "
        f"rank0_max_alloc_gib={f([a for k, _, a, _ in rows if k == 0])} "
        f"rankmax_alloc_gib={f([a for _, _, a, _ in rows])} "
        f"rankmax_reserved_gib={f([r for _, _, _, r in rows])} ranks={int(n_gpu or 1)}"
    )


def parse_seeds(s: str) -> List[int]:
    return [int(x) for x in str(s).replace(";", ",").split(",") if x.strip()]
