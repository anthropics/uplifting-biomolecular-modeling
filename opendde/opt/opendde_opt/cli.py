"""Command-line interface for OpenDDE prediction with optional optimizations.

Usage:
    python -m opendde_opt {pred,check,warm} [--mode off|exact|fast|big] ...

`check` reports whether a mode would activate, without running the model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import shutil
import sys
import tempfile
import time
from pathlib import Path

from . import ENV_MODE
from . import lncensus as _lncensus
from . import stockknob as _stockknob
from . import phase as _phase
from . import alloc as _alloc
from . import det as _det
from . import frozen as _frozen
from .templates import _absolute
from opt_core.oom import is_oom
from opt_core.process import sigterm_on_parent_exit
from . import inputs as _inputs
from . import manifest as _manifest
from . import carryon, modes, outputs, settings, stack
from . import nostdin as _nostdin
from . import report as _report
from . import retry as _retry
from . import search as _search
from . import smalln as _smalln
from . import chunklift as _chunklift
from . import stepgraph as _stepgraph
from . import _producers
from . import big
from . import templates as _templates
from . import tp as _tp

PROG = "python -m opendde_opt"
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = 0, 1, 2, 3
EXIT_KERNELS = _lncensus.EXIT_KERNELS  # Exit code when a required kernel is missing or was not used.
STOCK_PROOF_NAME = "stock_env_proof.json"
from .stock_pred import STOCK_ENTRY

USAGE = f"""usage: {PROG} <command> [--mode off|exact|fast|big] ...
  pred    -i <query.json> -o <out_dir> [OpenDDE flags: --seeds|-s --cycle|-c --step|-p --sample|-e --dtype --model_name|-n --use_msa --use_template --use_rna_msa --need_atom_confidence --trimul_kernel --triatt_kernel] [--det 0|1] [--n_gpu P] [--root <OPENDDE_ROOT_DIR>] [--template_mmcif_dir D] [--allow-partial] [-- <extra opendde pred args>]
          OpenDDE flags are passed through unchanged. --n_gpu > 1 requires --mode big.
  check   [--json]
  warm    [-o <out_dir>] [--keep]
modes: {', '.join(modes.MODES)} (default {modes.DEFAULT_MODE})
exit codes:
  0  success
  1  the command failed
  2  usage error
  3  not active: the mode cannot run, or an optimization failed in a way that could make the results wrong
     (in that case the outputs are kept and the manifest lists the fallbacks)
  5  kernels refused: a kernel that this call can't do without is missing or was not used
"""


class CliError(Exception):
    def __init__(self, msg: str, code: int = EXIT_USAGE):
        super().__init__(msg)
        self.code = code


def split_selection(argv: list[str]) -> tuple[str, list[str]]:
    """Remove `--mode` from argv and return (mode, remaining args).

    Raise CliError if `--mode` disagrees with OPENDDE_OPT.
    """
    rest, mode = [], None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--mode" and i + 1 < len(argv):
            mode = argv[i + 1]
            i += 2
            continue
        if a.startswith("--mode="):
            mode = a.split("=", 1)[1]
            i += 1
            continue
        rest.append(a)
        i += 1
    env_mode = (os.environ.get(ENV_MODE) or "").strip().lower()
    if mode and env_mode and mode.lower() != env_mode:
        raise CliError(f"--mode {mode} disagrees with {ENV_MODE}={env_mode}. Set only one of them.")
    if mode:
        return modes.check_mode(mode), rest
    if env_mode:
        return modes.check_mode(env_mode), rest
    return modes.DEFAULT_MODE, rest


def resolve_or_refuse(sel: str, tree: str) -> modes.Resolution:
    try:
        return modes.resolve(sel, tree, os.environ)
    except modes.OpenModeError as e:
        raise CliError(str(e), EXIT_NOT_ACTIVE) from e
    except (ValueError, KeyError) as e:
        raise CliError(str(e), EXIT_USAGE) from e


def stock_command(tree: str, stock_args: list[str], proof_json: str, det_level: int = 0) -> tuple[list[str], dict]:
    """Build the command and environment to run upstream in a clean subprocess."""
    pins = stack.pins(tree)
    se = pins["stock_environment"]
    prefixes = list(se["must_be_absent_prefixes"])
    if det_level:
        prefixes = [p for p in prefixes if p not in se.get("allowed_under_det", [])]
    reads = list(se.get("reads", []))
    kit_dirs = [modes.kit_dir(tree, k) for k in modes.KIT_DIRS]
    env = {k: v for k, v in os.environ.items() if not any(k.startswith(p) for p in prefixes)}
    env.pop(ENV_MODE, None)
    roots = [os.path.realpath(d) for d in kit_dirs]
    pp = [
        p
        for p in env.get("PYTHONPATH", "").split(os.pathsep)
        if p and not any(os.path.realpath(p).startswith(r) for r in roots)
    ]
    if pp:
        env["PYTHONPATH"] = os.pathsep.join(pp)
    else:
        env.pop("PYTHONPATH", None)
    cmd = [
        sys.executable, "-m", "opendde_opt.stock_pred", "--proof-json", proof_json, "--env-absent", ",".join(prefixes),
        "--env-reads", ",".join(reads), "--kit-dirs", os.pathsep.join(kit_dirs), "--", *stock_args,
    ]
    return cmd, env


def _call_relay(cmd: list[str], env: dict) -> tuple[int, str]:
    """Run `cmd`, echoing its merged stdout and stderr, and return (rc, output)."""
    lines = []
    p = subprocess.Popen(
        cmd,
        env=env,
        preexec_fn=sigterm_on_parent_exit(),
        stdin=_nostdin.CHILD_STDIN,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line)
        rc = p.wait()
    finally:
        if p.poll() is None:
            p.kill()
    return rc, "".join(lines)


def one_query(folder: str, out: str) -> str:
    """Merge a folder's query files into one file."""
    jobs, where = [], {}
    for f in sorted(Path(folder).rglob("*.json"), key=str):
        if (
            f.is_file()
            and not f.name.endswith(("-update-msa.json", "-final-updated.json"))
            and Path(out).resolve() not in f.resolve().parents
        ):
            if bad := input_refusal(str(f)):
                raise ValueError(bad)
            for job in _inputs.load_query(str(f)):
                if where.setdefault(job["name"], f) != f:
                    raise ValueError(
                        f"{where[job['name']]} and {f} both have a job named {job['name']}. Results are stored by job "
                        "name, so each job needs a unique name"
                    )
                jobs.append(job)
    if not jobs:
        raise ValueError("it contains no *.json query files")
    text = json.dumps(jobs)
    # Put a hash in the name, since other runs may share `out`. A run on a folder skips files with this ending.
    merged = os.path.join(out, f"{outputs.MERGED}{hashlib.sha256(text.encode()).hexdigest()[:12]}-final-updated.json")
    os.makedirs(out, exist_ok=True)
    with open(part := f"{merged}.{os.urandom(4).hex()}", "x") as fh:
        fh.write(text)
    os.replace(part, merged)
    return merged


def input_refusal(path: str) -> str | None:
    """Return why the query at `path` can't be used, or None if it loads."""
    if not os.path.isfile(path):
        return f"input_missing:{path}"
    try:
        _inputs.load_query(path)
    except Exception as e:  # noqa: BLE001
        return f"input_unreadable:{path} ({type(e).__name__}: {e})"
    return None


def run_stock_cli(args: list[str]) -> int:
    """Run upstream's click CLI in this process and return its exit code."""
    import importlib
    from . import phase as _phase

    entry = getattr(importlib.import_module(STOCK_ENTRY[0]), STOCK_ENTRY[1])
    _phase.install()
    try:
        entry.main(args=list(args), prog_name="opendde", standalone_mode=True)
    except SystemExit as e:
        code = e.code
        return 0 if code is None else (code if isinstance(code, int) else 1)
    return 0


def _common_pred(p: argparse.ArgumentParser):
    p.add_argument(
        "-i", "--input", required=True, help="OpenDDE query JSON file (a list of jobs), or a directory of such files."
    )
    p.add_argument("-o", "--out_dir", required=True)
    p.add_argument("--det", default="0", help="Whether to use deterministic settings (0 or 1).")
    p.add_argument(
        "--root",
        default=None,
        help="Root directory of the model weights. Default: the OPENDDE_ROOT_DIR environment variable.",
    )
    p.add_argument(
        "--template_mmcif_dir",
        default=None,
        help=(
            "Directory containing <pdb>.cif for each template hit in the query's templatesPath files, used with "
            "--use_template true. Default: the directory of the hits files, or its mmcif/ subdirectory if present."
        ),
    )
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "Accept a run in which an optimization failed in a way that could make the results wrong. Without this "
            "flag, such a run keeps its outputs but exits with code 3. A run that only loses speed needs no flag."
        ),
    )
    settings.add_arguments(p, stack.tree_root())
    p.add_argument(
        "--n_gpu",
        type=int,
        default=1,
        help=(
            "Number of GPUs to split the pair representation across. Values above 1 are refused unless --mode big is "
            "used and that many GPUs are visible. Default: 1."
        ),
    )


def rank_argv(a, n_gpu: int, out_dir: str, extra: list[str], templates=None, seed_args=()):
    """Return a function that builds the command line for rank `r`."""

    def argv_of(r: int) -> list[str]:
        cmd = [
            sys.executable, "-m", "opendde_opt", "pred", "--mode", "big", "--n_gpu", str(int(n_gpu)),
            "-i", _absolute(a.input), "-o", _tp.rank_out_dir(out_dir, r), *settings.stated_args(a),
            *seed_args, "--det", str(a.det),
        ]
        if templates is not None and templates[2]:
            cmd += ["--root", templates[2]]  # Pass the weights root, not this process's template overlay.
        elif a.root:
            cmd += ["--root", a.root]
        if templates is not None and templates[1]:
            cmd += ["--template_mmcif_dir", templates[1]]
        if a.allow_partial:
            cmd.append("--allow-partial")
        return cmd + (["--", *extra] if extra else [])

    return argv_of


def pred_parent(
    a,
    res: modes.Resolution,
    n_gpu: int,
    out_dir: str,
    extra: list[str],
    tree: str,
    inp: dict,
    started: float,
    templates=None,
) -> int:
    """Launch one process per GPU and write the launcher manifest.

    The parent does not run the model. Rank 0 writes the final outputs.
    """
    from opt_core.mem.rowpair import launch as _launch
    from opt_core.mem.rowpair import evidence as _evidence

    jobs = _inputs.load_query(a.input)
    try:
        # Decide the seed once here so the ranks don't each draw one.
        seed = settings.run_seed(settings.stated(a, extra), jobs, n_gpu)
    except ValueError as e:
        print(f"{_report.PREFIX} PRED refused: exit {EXIT_USAGE} reason={e}", flush=True)
        return EXIT_USAGE
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"{_report.PREFIX} LAUNCH mode=big {_tp.fields(n_gpu)} line={_tp.LINE_NAME} "
            f"{settings.run_seed_fields(seed)} ranks={n_gpu} {_tp.data_form_fields()} out={out_dir} "
            f"rank_dirs={os.path.join(out_dir, _tp.RANK_SUBDIR)}",
            flush=True,
        )

    def on_line(text):
        from opt_core.mem.rowpair.launch import is_shown

        if is_shown(text):
            print(f"[r0] {text}", end="" if text.endswith("\n") else "\n", flush=True)

    env = dict(os.environ)
    while True:  # A rank can ask for all ranks to start again, with more variables and flags.
        with tempfile.TemporaryDirectory(prefix="opendde-opt-") as folder:
            env[carryon.REQUESTS_ENV] = folder
            if _tp.failed_jobs(env):  # Jobs are skipped by position, and the user's file may have changed.
                a.input = carryon._saved(jobs, folder)
            argv_of = rank_argv(a, n_gpu, out_dir, extra, templates=templates, seed_args=seed.args)
            try:
                recs = _tp.run_ranks(n_gpu, argv_of, out_dir, on_line=on_line, env=env)
                break
            except _launch.RankFailed as e:
                request = carryon.first_request(folder)
                if not request.get("causes"):
                    print(_evidence.rank_failed_line(_report.TAG, e), flush=True)
                    print(f"{_report.PREFIX} PRED big {_tp.fields(n_gpu)} rc={EXIT_FAIL} reason={str(e)!r}", flush=True)
        if not request:
            return EXIT_FAIL
        carryon.warn_of_restart("big", request["causes"], request["how"])
        env |= request["env"]
        vars(a).update(flag.removeprefix("--").split("=") for flag in request["flags"])
    rcs = {int(x["rank"]): (EXIT_FAIL if x.get("rc") is None else int(x["rc"])) for x in recs}
    logs = {
        int(x["rank"]): open(x["log"], errors="replace").read()
        for x in recs
        if x.get("log") and os.path.isfile(x["log"])
    }
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        for pl in _phase.peak_summary(logs):
            print(pl, flush=True)
    carryon.relay(logs.values(), shown=logs.get(0, ""))
    tcensus = _templates.census_ranks(logs, templates[0]) if templates is not None else None
    rc = max(rcs.values()) if rcs else EXIT_FAIL
    r0m = {}
    try:
        with open(os.path.join(out_dir, _manifest.NAME)) as fh:
            r0m = json.load(fh)
    except (OSError, ValueError):
        pass
    r0_n = int(((r0m.get("activation") or {}).get("n_gpu")) or 0)
    mm = _tp.mismatch(n_gpu, len(rcs), "rank processes the launcher ran") or (
        _tp.mismatch(n_gpu, r0_n, "rank 0's activation report") if rc == 0 else None
    )
    if mm:  # Fail if the rank count differs from the requested --n_gpu.
        print(f"{_report.PREFIX} NOT ACTIVE mode=big reason={mm}", flush=True)
        print(f"{_report.PREFIX} PRED big {_tp.fields(n_gpu)} rc={EXIT_NOT_ACTIVE} reason={mm!r}", flush=True)
        return EXIT_NOT_ACTIVE
    idx = outputs.index_cli(out_dir)
    m = _manifest.build(
        command="pred",
        mode="big",
        line=_tp.LINE_NAME,
        activation={
            "active": rc == 0,
            "n_gpu": int(n_gpu),
            "sharding": "rowpair",
            "ranks": rcs,
            "rank_walls_s": {int(x["rank"]): x.get("wall_s") for x in recs},
            "rank0_manifest": os.path.join(out_dir, _manifest.NAME),
        },
        tree=tree,
        stock_flags=settings.describe(settings.effective(a, extra, tree), settings.stated(a, extra), tree, env),
        det=_det.describe(_det.check_level(a.det)),
        inputs=inp,
        outputs={"n_files": idx["n_files"]},
        gpu=stack.gpu_info(),
        stack_key=os.environ.get("MODEL_OPT_STACK_KEY"),
        root=os.environ.get("OPENDDE_ROOT_DIR"),
        started=started,
        exit_code=rc,
        extra={
            "launcher": "opt_core.mem.rowpair.launch.run_rank_processes",
            "rank_dirs": {r: _tp.rank_out_dir(out_dir, r) for r in range(int(n_gpu))},
            "runseed": {"value": seed.value, "source": seed.source, "ranks": int(n_gpu)},
            "templates": _templates_record(True, *templates, tcensus) if templates is not None else None,
        },
    )
    mp = _manifest.write(os.path.join(out_dir, _tp.RANK_SUBDIR), m)
    if rc or any(rcs.values()) or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"{_report.PREFIX} PRED big {_tp.fields(n_gpu)} rc={rc} "
            f"ranks={','.join(f'r{k}:{v}' for k, v in sorted(rcs.items()))} "
            f"files={idx['n_files']} launcher_manifest={mp}",
            flush=True,
        )
    else:
        print(f"{_report.PREFIX} Results are in {out_dir}", flush=True)
    if tcensus is not None:
        _templates_line(tcensus)
    return (
        EXIT_OK
        if rc == 0
        else (EXIT_NOT_ACTIVE if rc == EXIT_NOT_ACTIVE else (EXIT_KERNELS if rc == EXIT_KERNELS else EXIT_FAIL))
    )


def _templates_record(use_template: bool, rows: list, mmcif_dir, weights_root, model_root, census) -> dict | None:
    if not use_template:
        return None
    return {
        "use_template": True,
        "mmcif_dir": mmcif_dir,
        "weights_root": weights_root,
        "model_root": model_root,
        "overlay": model_root != weights_root,
        "chains": [{k: r[k] for k in ("task", "chain", "path", "pdb_ids")} for r in rows],
        "census": census,
    }


def _templates_line(census: dict) -> None:
    """Print template hit counts per sequence and a note for each mismatch."""
    seqs = census["sequences"]
    found = ";".join(
        f"{(k if len(k) <= 12 else k[:12] + '…')}:named="
        f"{v['named'][0] if len(v['named']) == 1 else v['named']},found={v['found']}"
        for k, v in sorted(seqs.items())
    )
    print(
        f"{_report.PREFIX} PRED TEMPLATES census: sequences={len(seqs)} all_found={census['ok']} "
        f"real={census['real']}/{census['slots']} form={census['form']} {found or 'no templated chain'}",
        flush=True,
    )
    for note in census["notes"]:
        print(f"{_report.PREFIX} PRED TEMPLATES NOTE {note}", flush=True)


def cmd_pred(argv: list[str]) -> int:
    sel, rest = split_selection(argv)
    extra = []
    if "--" in rest:
        i = rest.index("--")
        extra = rest[i + 1 :]
        rest = rest[:i]
    p = argparse.ArgumentParser(
        prog=f"{PROG} pred",
        description="Run opendde pred with the given OpenDDE flags and write opt_manifest.json next to the outputs.",
    )
    _common_pred(p)
    a = p.parse_args(rest)
    try:
        a.input = one_query(a.input, a.out_dir) if os.path.isdir(a.input) else a.input
        bad = input_refusal(a.input)
    except (OSError, ValueError) as e:
        bad = f"input_unreadable:{a.input} ({type(e).__name__}: {e})"
    if bad:
        print(f"{_report.PREFIX} PRED refused: exit {EXIT_USAGE} reason={bad}", flush=True)
        return EXIT_USAGE
    tree = stack.tree_root()
    # Treat upstream's `--deterministic` as `--det 1`.
    det_level = _det.check_level(a.det) or int(_frozen._truthy(_frozen._value("deterministic", extra)))
    st, eff = settings.stated(a, extra), settings.effective(a, extra, tree)
    # Record any --triatt_kernel or --trimul_kernel value other than `auto`.
    knobs = _stockknob.plan(settings.stock_knobs(st))
    kw = f"stock_knobs={_stockknob.word(knobs)} " if knobs else ""
    out_dir = _absolute(a.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    started = time.time()
    if a.root:
        os.environ["OPENDDE_ROOT_DIR"] = a.root
    root = os.environ.get("OPENDDE_ROOT_DIR")
    ckpt = os.path.join(root, "checkpoint", "opendde.pt") if root else None
    use_template = _frozen._truthy(eff["use_template"])
    tmpl_rows, tmpl_dir, model_root = [], None, root
    if use_template:
        try:
            tmpl_rows = _templates.hits_of(_inputs.load_query(a.input))
            tmpl_dir = _templates.mmcif_dir_of(tmpl_rows, a.template_mmcif_dir)
        except _templates.TemplateInputError as e:
            raise CliError(f"templates: {e}", EXIT_USAGE) from None
        if root:
            model_root = _templates.model_root(root, tmpl_dir, out_dir)
            os.environ["OPENDDE_ROOT_DIR"] = model_root  # Set this before upstream is imported.
        n_named = sum(len(r["pdb_ids"]) for r in tmpl_rows)
        print(
            f"{_report.PREFIX} TEMPLATES use_template=true protein_chains={len(tmpl_rows)} "
            f"templated={sum(1 for r in tmpl_rows if r['pdb_ids'])} hits_named={n_named} "
            f"mmcif_dir={tmpl_dir} root={model_root}" + (f" (overlay of {root})" if model_root != root else ""),
            flush=True,
        )
    res = resolve_or_refuse(sel, tree)
    if not stack.stack_line(tree).startswith("STACK OK") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(f"{_report.PREFIX} {stack.stack_line(tree)}", flush=True)
    try:  # --n_gpu > 1 is allowed only in mode `big` with enough GPUs.
        n_gpu = _tp.check(a.n_gpu, res.mode)
    except _tp.TpRefused as e:
        print(f"{_report.PREFIX} NOT ACTIVE mode={res.name} n_gpu={a.n_gpu} reason={str(e)!r}", flush=True)
        raise CliError(str(e), EXIT_NOT_ACTIVE) from None
    modeword = "off" if res.line is None else (res.mode or res.name)
    note = settings.dtype_note(eff["dtype"], modeword)
    if note:
        print(f"{_report.PREFIX} {note}", flush=True)
    # Read and describe the query now, since the file may change during the prediction.
    inp, jobs = _inputs.describe_query(a.input), _inputs.load_query(a.input)

    search = _search.allowed() and not _tp.in_rank_process() and _frozen._truthy(_frozen._flag("use_msa", eff, extra))
    # A shell can pass several options as one word, which would hide "--use_msa false".
    search = search and not any(" --use_msa" in word for word in argv)
    # Fail here rather than let upstream download missing or wrong-size files.
    gate = _frozen.problems(model_root, a.input, eff, extra, tree=tree, search=search)
    if gate:
        advice = (
            f". {_search.advice()}" if any("proteinChain has no pairedMsaPath" in problem for problem in gate) else ""
        )
        raise CliError(
            "pre-run check failed (" + str(len(gate)) + " problem(s) found): " + " || ".join(gate) + advice,
            EXIT_NOT_ACTIVE,
        )
    # Leave mode `off` alone unless one of these variables could allow a search.
    if res.line is not None or any(map(os.environ.get, ("OPENDDE_REMOTE_MSA", _search.HOST_ENV, "MODEL_OPT_SERVERS"))):
        _search.stop_at_a_failed_search()
        if _search.announce(jobs if search else []) and n_gpu > 1:  # Search once here, and not in every rank.
            a.input = _search.run(_absolute(a.input), out_dir, [*settings.stated_args(a), *extra])
    # Upstream uses the last `--load_checkpoint_path` given.
    stated_ckpt = _frozen._value("load_checkpoint_path", extra)
    _manifest.set_loaded(_absolute(stated_ckpt) if stated_ckpt else None)
    weights = _manifest.weights(root, tree=tree)
    if (
        weights.get("checkpoint_match") != "pinned"
        or weights.get("digest_memo_error")
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        print(_manifest.weights_line(weights, _report.PREFIX), flush=True)
    full_precision = eff["dtype"] == "fp32" and modeword in ("off", "exact")
    if weights.get("checkpoint_match") != "pinned" and not full_precision and not _tp.in_rank_process():
        print(
            f"{_report.PREFIX} NOTE 16-bit precision sometimes shifts ipTM a lot. To confirm important results, set "
            "LAYERNORM_TYPE=torch and add --mode exact --dtype fp32",
            flush=True,
        )
    if n_gpu > 1 and res.line is not None and not _tp.in_rank_process():
        return pred_parent(
            a, res, n_gpu, out_dir, extra, tree, inp, started,
            templates=(tmpl_rows, tmpl_dir, root, model_root) if use_template else None,
        )
    if n_gpu > 1 and res.line is not None:
        mm = _tp.mismatch(n_gpu, _tp.rank_world(), "the world size set by the launcher for this rank")
        if mm:  # Don't run a rank started for a different world size.
            print(f"{_report.PREFIX} NOT ACTIVE mode={res.name} reason={mm}", flush=True)
            raise CliError(mm, EXIT_NOT_ACTIVE)
        _tp.enter_rank_process(n_gpu)
        res = resolve_or_refuse(sel, tree)
    ckpt_args = ["--load_checkpoint_path", ckpt] if ckpt else []
    stock_args = [
        "pred", "-i", _absolute(a.input), "-o", out_dir, *settings.stated_args(a), *settings.base_args(a, extra),
        *ckpt_args, *_det.cli_args(det_level), *extra,
    ]
    det_env = _det.env(det_level)
    if res.line is None:  # Mode `off`: run upstream in a clean subprocess.
        # Status file written by the upstream subprocess, removed after reading.
        proof_dir = tempfile.mkdtemp(prefix="stock_proof_")
        proof_json = os.path.join(proof_dir, STOCK_PROOF_NAME)
        cmd, env = stock_command(tree, stock_args, proof_json, det_level)
        env.update(det_env)
        activation = stack.activate("off", tree=tree, n_gpu=n_gpu)
        if use_template:  # Capture the child's output for upstream's `Found <n> templates` lines.
            rc, transcript = _call_relay(cmd, env)
        else:
            rc = subprocess.call(cmd, env=env, preexec_fn=sigterm_on_parent_exit(), stdin=_nostdin.CHILD_STDIN)
        tcensus = _templates.census(transcript.splitlines(), tmpl_rows) if use_template else None
        proof = (
            json.load(open(proof_json))
            if os.path.isfile(proof_json)
            else {"ok": False, "reason": "no proof file written"}
        )
        shutil.rmtree(proof_dir, ignore_errors=True)
        activation["stock_proof"] = proof
        if rc == 3 or not proof.get("ok"):
            activation["reason"] = f"the original OpenDDE did not run unmodified: {proof}"
        idx = outputs.index_cli(out_dir)
        nonfinite = outputs.nonfinite_cli(idx)
        activation["structures"] = {"found": outputs.found_structures(idx)}
        m = _manifest.build(
            command="pred",
            mode="off",
            line=None,
            activation=activation,
            tree=tree,
            stock_flags=settings.describe(eff, st, tree),
            det=_det.describe(det_level),
            inputs=inp,
            outputs={"n_files": idx["n_files"]},
            gpu=stack.gpu_info(),
            stack_key=os.environ.get("MODEL_OPT_STACK_KEY"),
            root=root,
            started=started,
            exit_code=rc,
            extra={
                "stock_cmd": cmd,
                "stock_proof": proof,
                "stock_args": stock_args,
                "nonfinite_outputs": nonfinite,
                "templates": _templates_record(use_template, tmpl_rows, tmpl_dir, root, model_root, tcensus),
            },
        )
        mp = _manifest.write(out_dir, m)
        kblock = proof.get("kernels") or {}
        # Treat a missing kernels record in the child's status file as a failure.
        kernels_ok = bool(kblock.get("line")) and not kblock.get("problems")
        if rc or nonfinite or not proof.get("ok") or kernels_ok is False or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"{_report.PREFIX} PRED mode=off route={modes.route_word(None, None, n_gpu)} "
                f"{settings.fields(eff, st)} {kw}rc={rc} stock_proof_ok={proof.get('ok')} files={idx['n_files']} "
                f"nonfinite={len(nonfinite)} kernels_ok={kernels_ok} manifest={mp}",
                flush=True,
            )
        if rc == EXIT_KERNELS or (rc == 0 and not kernels_ok):
            why = kblock.get("problems") or ["kernels_census_missing_from_stock_proof"]
            print(
                f"{_report.PREFIX} PRED KERNELS refused: exit {EXIT_KERNELS} "
                f"route={modes.route_word(None, None, n_gpu)} " + " ".join(why),
                flush=True,
            )
            return EXIT_KERNELS
        if nonfinite and not (rc == 3 or not proof.get("ok")):  # Non-finite outputs from upstream also fail the run.
            print(
                f"{_report.PREFIX} PRED NONFINITE refused: exit {EXIT_NOT_ACTIVE} "
                f"{outputs.NONFINITE}={','.join(nonfinite)} (some outputs contain non-finite values. The "
                f"outputs and {mp} are kept)",
                flush=True,
            )
            return EXIT_NOT_ACTIVE
        if tcensus is not None:
            _templates_line(tcensus)
        return EXIT_NOT_ACTIVE if (rc == 3 or not proof.get("ok")) else (EXIT_OK if rc == 0 else EXIT_FAIL)
    try:
        big.plan(res, a.input)  # Use the query's token counts to choose settings before activation.
        _smalln.plan(res, a.input)
        _chunklift.plan(res, a.input)
        _stepgraph.plan(res, a.input)
    except modes.OpenModeError as e:
        print(f"{_report.PREFIX} NOT ACTIVE mode={res.name} reason={e}", flush=True)
        raise CliError(str(e), EXIT_NOT_ACTIVE) from None
    offload = big.policies().get("pair_offload") if res.mode == "big" and n_gpu == 1 else None
    sizes = [count["residue_tokens"] for count in big.count_tokens(jobs).values()]
    if offload and offload["on"] and any(size < offload["gate"] for size in sizes):
        print(
            f"{_report.PREFIX} NOTE inputs under {offload['gate']} residues will use the larger inputs' memory-saving "
            "settings, which are much slower and round differently. To avoid that, run them separately",
            flush=True,
        )
    # Let the `--det` environment variables override the mode's.
    rep = stack.activate(sel, tree=tree, overrides=det_env, jobs=_inputs.load_query(a.input), n_gpu=n_gpu)
    if not rep.get("active"):
        raise CliError(f"not active: {rep.get('reason')}", EXIT_NOT_ACTIVE)
    _stockknob.export()  # Export the kernel flags for the attention and TriMul hooks.
    mm = _tp.mismatch(n_gpu, rep.get("n_gpu", 1), "the activation report")
    if mm:
        print(f"{_report.PREFIX} NOT ACTIVE mode={res.name} reason={mm}", flush=True)
        raise CliError(mm, EXIT_NOT_ACTIVE)
    try:  # Check the LayerNorm backend before loading weights.
        rep["layernorm"] = _lncensus.census(strict=True, stream=sys.stdout)
    except _lncensus.NotLoaded as e:
        carryon.restart_without_fused_layer_norm(modeword, e)
        print(f"{_report.PREFIX} NOT ACTIVE mode={res.name} reason={str(e)!r}", flush=True)
        raise CliError(str(e), EXIT_NOT_ACTIVE) from None
    route = modes.route_word(res.line, res.mode, n_gpu)
    try:
        _lncensus.arm(route, modes.kernel_expectations(res.line, ln_requested=settings.ln_requested(), n_gpu=n_gpu, knobs=knobs),
                      tag=_report.PREFIX, strict=True, stream=sys.stdout, layernorm=rep["layernorm"])
    except _lncensus.KernelsRefused as e:
        carryon.restart_without_cuequivariance(modeword, res.line.name, e.problems, knobs)
        print(
            f"{_report.PREFIX} PRED KERNELS refused: exit {EXIT_KERNELS} route={route} " + " ".join(e.problems),
            flush=True,
        )
        return EXIT_KERNELS
    tcensus = None
    carryon.RUNNING[:] = modeword, res.line.name
    if _tp.in_rank_process():  # On an exception, use os._exit so that cleanup doesn't wait on other ranks.
        try:
            rc = run_stock_cli(stock_args)
            if _tp.failed_jobs():
                raise RuntimeError("a job failed before the restart. Its report is in the output's ERR folder")
        except BaseException as _e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            if isinstance(_e, Exception) and not is_oom(_e) and not _phase._STATE["predicted"]:
                carryon.restart_without_our_kernels(modeword, res.line.name, _e)
            print(
                f"{_report.PREFIX} ROWPAIR event=rank_failed rank={_tp.rank()} failfast=os_exit "
                f"{type(_e).__name__}: {str(_e)[:400]}",
                flush=True,
            )
            sys.stdout.flush()
            sys.stderr.flush()
            # Pass the kernel check's exit code on to the launcher.
            os._exit(EXIT_KERNELS if isinstance(_e, _lncensus.KernelsRefused) else 1)
    else:
        collector = _templates.FoundCollector().attach() if use_template else None
        try:
            rc = run_stock_cli(stock_args)
        except Exception as e:
            if not is_oom(e):
                carryon.restart_without_our_kernels(modeword, res.line.name, e)
            carryon.restart_with_offloading(e, jobs, out_dir)
            raise
        finally:
            if collector is not None:
                collector.detach()
        tcensus = _templates.census(collector.lines, tmpl_rows) if collector is not None else None
    slower_kernels = _lncensus.excuse_slower_paths() if rc == 0 else []
    rc = _lncensus.finish(rc)
    facts = {
        "det": bool(det_level),
        "n_gpu": n_gpu,
        "rank": _tp.rank(),
        "token_floors": _alloc.token_floor(jobs),
        "stock_knobs": dict(knobs),
    }
    rep = stack.refresh(predicted=True, facts=facts)
    rep["det"] = det_level
    if _retry.RETRIED:
        rep["retried"] = _retry.RETRIED
    rep["kernels"] = _lncensus.record()
    ran_world = (_tp.STATS["n_gpu"] if _tp.STATS.get("group") else _tp.rank_world()) if n_gpu > 1 else 1
    # Fail if the process group size differs from --n_gpu.
    mm = _tp.mismatch(n_gpu, ran_world, "the process group used for the sharded run")
    if mm:
        print(f"{_report.PREFIX} NOT ACTIVE mode={res.name} reason={mm}", flush=True)
        raise CliError(mm, EXIT_NOT_ACTIVE)
    idx = outputs.index_cli(out_dir)
    owed, found = outputs.expected_structures(stock_args, jobs), outputs.found_structures(idx)
    nonfinite = outputs.nonfinite_cli(idx)
    rep["structures"] = {"owed": owed, "found": found}
    m = _manifest.build(
        command="pred",
        mode=res.mode,
        line=res.line.name,
        activation=rep,
        tree=tree,
        stock_flags=settings.describe(eff, st, tree),
        det=_det.describe(det_level),
        inputs=inp,
        outputs={"n_files": idx["n_files"]},
        gpu=stack.gpu_info(),
        stack_key=os.environ.get("MODEL_OPT_STACK_KEY"),
        root=root,
        started=started,
        exit_code=rc,
        extra={
            "stock_args": stock_args,
            "applied": stack.applied(),
            "allow_partial": bool(a.allow_partial),
            "nonfinite_outputs": nonfinite,
            "templates": _templates_record(use_template, tmpl_rows, tmpl_dir, root, model_root, tcensus),
        },
    )
    mp = _manifest.write(out_dir, m)
    refused_pin = ",".join(f"{k}:{v}" for k, v in sorted((rep.get("levers_refused_on_pin") or {}).items()))
    fw = _report.floor_word(rep)
    cw = _report.ceiling_word(rep)
    if (
        rc
        or nonfinite
        or carryon.doubtful(rep.get("levers_fallback") or [])
        or found["total"] != owed["total"]
        or refused_pin
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        print(
            f"{_report.PREFIX} PRED {res.name} {_tp.fields(n_gpu)} {settings.fields(eff, st)} rc={rc} "
            f"levers={','.join(rep.get('levers_applied') or [])} partial={rep.get('partial')} "
            + (f"floor={fw} " if fw else "")
            + (f"ceiling={cw} " if cw else "")
            + (f"ablated={','.join(rep['ablated'])} " if rep.get("ablated") else "")
            + kw
            + (f"refused_on_pin={refused_pin} " if refused_pin else "")
            + f"files={idx['n_files']} structures={found['total']}/{owed['total']} "
            f"nonfinite={len(nonfinite)} manifest={mp}",
            flush=True,
        )
    if nonfinite:
        print(
            f"{_report.PREFIX} PRED NONFINITE refused: exit {EXIT_NOT_ACTIVE} "
            f"{outputs.NONFINITE}={','.join(nonfinite)} (some outputs contain non-finite values. The "
            f"outputs and {mp} are kept)",
            flush=True,
        )
        return EXIT_NOT_ACTIVE
    fallbacks = [*(rep.get("levers_fallback") or []), *slower_kernels, *carryon.excused_failures(rep)]
    if rc == 0 and (doubtful := carryon.doubtful(fallbacks)) and not a.allow_partial:
        print(
            f"{_report.PREFIX} PRED PARTIAL refused: exit {EXIT_NOT_ACTIVE} fallbacks={','.join(doubtful)} "
            f"(after this failure, the results could be wrong. The outputs and {mp} are kept. Pass "
            "--allow-partial to accept such a run)",
            flush=True,
        )
        return EXIT_NOT_ACTIVE
    if found["total"] < owed["total"]:  # Fail on missing structures even if upstream reported success.
        missing = {
            k: f"{found['per_item'].get(k, 0)}/{v}"
            for k, v in owed["per_item"].items()
            if found["per_item"].get(k, 0) < v
        }
        print(
            f"{_report.PREFIX} PRED INCOMPLETE exit {EXIT_FAIL}: structures {found['total']}/{owed['total']} "
            f"missing={missing} (OpenDDE's per-seed errors are in the output above. The outputs and {mp} are kept)",
            flush=True,
        )
        return EXIT_FAIL
    if rc == EXIT_KERNELS:
        print(
            f"{_report.PREFIX} PRED KERNELS refused: exit {EXIT_KERNELS} route={route} "
            + " ".join((rep.get('kernels') or {}).get('problems') or []),
            flush=True,
        )
        return EXIT_KERNELS
    if tcensus is not None:
        _templates_line(tcensus)
    if rc == 0 and fallbacks:
        carryon.warn(modeword, fallbacks)
        if doubtful:
            print(
                f"{_report.PREFIX} WARNING: after {', '.join(doubtful)}, the results could be wrong. They are "
                "accepted because of --allow-partial",
                file=sys.stderr,
                flush=True,
            )
    return EXIT_OK if rc == 0 else EXIT_FAIL


def cmd_check(argv: list[str]) -> int:
    sel, rest = split_selection(argv)
    p = argparse.ArgumentParser(
        prog=f"{PROG} check",
        description="dry run: check the installation and GPU for the chosen mode, without running the model.",
    )
    p.add_argument("--json", action="store_true")
    a = p.parse_args(rest)
    tree = stack.tree_root()
    rep = stack.activate(sel, dry_run=True, tree=tree)
    rep["stack"] = stack.stack_line(tree)
    _manifest.set_loaded(None)  # Clear any checkpoint recorded by an earlier `pred` in this process.
    facts = {
        "tree": tree,
        "weights": _manifest.weights(os.environ.get("OPENDDE_ROOT_DIR"), tree=tree, refresh=True),
        "stack_key": os.environ.get("MODEL_OPT_STACK_KEY"),
        "target_gpu": os.environ.get("MODEL_OPT_TARGET_GPU"),
        "versions": _manifest.versions(),
    }
    rep["facts"] = facts
    if a.json:
        print(json.dumps(rep, indent=1, default=str))
    else:
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            for k in (
                "stack", "line", "tier", "hook", "levers_planned", "levers_unavailable", "levers_untested",
                "pythonpath", "exports", "unset", "reason",
            ):
                if k in rep and rep[k] not in (None, [], {}):
                    v = rep[k]
                    print(f"  {k}: {json.dumps(v) if isinstance(v, (list, dict)) else v}")
        elif not str(rep.get("reason")).startswith(("dry run", "mode off: ")):
            print(f"{_report.PREFIX} Check failed: {rep.get('reason')}", file=sys.stderr, flush=True)
        print(
            f"  gpu: {rep.get('gpu')}  opendde: {rep.get('opendde_version')}  checkpoint: "
            f"{facts['weights'].get('checkpoint_present')} at {facts['weights'].get('root')} "
            f"match={facts['weights'].get('checkpoint_match')}"
        )
        if facts["weights"].get("checkpoint_match") != "pinned" or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(_manifest.weights_line(facts["weights"], _report.PREFIX))
    resolvable = rep.get("dry_run") and rep.get("reason", "").startswith("dry run")
    if resolvable:
        from opt_core.report import gpu_label

        print(f"{_report.PREFIX} Check finished. GPU: {gpu_label(rep.get('gpu'))}", file=sys.stderr, flush=True)
    return EXIT_OK if (resolvable or (sel == "off" and "refused" not in rep.get("reason", ""))) else EXIT_NOT_ACTIVE


def cmd_warm(argv: list[str]) -> int:
    from . import warm as _warm

    sel, rest = split_selection(argv)
    p = argparse.ArgumentParser(
        prog=f"{PROG} warm", description="Warm up by running one prediction on OpenDDE's smallest documented example."
    )
    p.add_argument("-o", "--out_dir", default=None)
    p.add_argument("--keep", action="store_true")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(rest)
    r = _warm.run(sel, a.out_dir, keep=a.keep)
    if os.path.isfile(r.get("log") or ""):
        carryon.relay([open(r["log"], errors="replace").read()])
    if r["status"] != "PASS" or r.get("reason") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(_warm.summary_line(r), flush=True)
    else:
        print(f"{_report.PREFIX} Warm-up finished. Log: {r.get('log')}", file=sys.stderr, flush=True)
    if a.json:
        print(json.dumps(r, indent=1, default=str))
    return EXIT_OK if r["status"] == "PASS" else (EXIT_NOT_ACTIVE if r.get("rc") == 3 else EXIT_FAIL)


COMMANDS = {"pred": cmd_pred, "check": cmd_check, "warm": cmd_warm}


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        carryon.remember_command()
    argv = list(sys.argv[1:] if argv is None else argv)
    from ._core_gate import gate

    gate(__file__, _report.TAG)  # Exit if opt_core is missing or too old.
    r = _producers.refusal()
    if r:
        print(r, file=sys.stderr, flush=True)
        return EXIT_NOT_ACTIVE
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE, end="")
        return EXIT_OK if argv else EXIT_USAGE
    for note in settings.stock_env_notes():
        print(f"{_report.PREFIX} {note}", file=sys.stderr, flush=True)
    stack.note_ignored_variables()
    _nostdin.detach()  # Detach stdin, since kalign blocks on an open non-tty stdin.
    settings.apply_stock_env()  # Set the default LAYERNORM_TYPE before upstream is imported.
    cmd = argv[0]
    fn = COMMANDS.get(cmd)
    if fn is None:
        print(f"{_report.PREFIX} unknown command {cmd!r}\n{USAGE}", end="", file=sys.stderr)
        return EXIT_USAGE
    try:
        return fn(argv[1:])
    except CliError as e:
        print(f"{_report.PREFIX} ERROR: {e}", file=sys.stderr, flush=True)
        return e.code
    finally:
        os.environ.pop(_search.ANNOUNCED_ENV, None)  # A script that called this may search for other jobs next.
