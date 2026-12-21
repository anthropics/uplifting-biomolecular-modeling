"""Run OpenFold3 predictions, checks and warm-ups under an optimization mode.

Usage:
    python -m openfold3_ob0_opt {pred,check,warm} [--mode exact|fast|big|off] [--n_gpu 1|2|4|8] ...

Upstream's options keep their names, as in run_openfold.py.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import sys
from typing import Tuple, List, Optional, Sequence, Union

from . import __version__
from . import modes
from . import restart
from .report import PREFIX, exit_code

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = 0, 1, 2, 3
EXIT_TEMPLATES_DROPPED = 5  # Exit code when declared templates never reach the model.
UPSTREAM_FIX_FLAG = "--upstream-fix"  # Must equal opt_core.upstream_fix.FLAG.
# Upstream `run_openfold predict` options.
UPSTREAM_KNOBS = (
    "--num-diffusion-samples",
    "--num-model-seeds",
    "--runner-yaml",
    "--use-msa-server",
    "--use-templates",
)
# Options other than --runner-yaml are omitted when not given, so upstream's defaults apply, as in
# stock/src/openfold3/run_openfold.py:124-166. Sample and seed defaults follow model_config.py:184 +
# entry_points/validator.py:311.
UPSTREAM_USE_TEMPLATES = "true"  # Upstream's default for --use-templates.
# Settings for the warm-up prediction.
WARM_KNOBS = {"use_msa_server": "false", "use_templates": "false", "num_model_seeds": 1, "num_diffusion_samples": 1}


def _err(msg: str) -> None:
    print(f"{PREFIX} {msg}", file=sys.stderr, flush=True)


def resolve_mode(arg: Optional[str], environ=None) -> str:
    environ = os.environ if environ is None else environ
    from opt_core.modes import mode_argument

    envmode = (environ.get("OPENFOLD3_OB0_OPT") or "").strip().lower()
    if arg and envmode and arg.lower() != envmode:
        raise SystemExit(_usage(f"--mode {arg} disagrees with OPENFOLD3_OB0_OPT={envmode}. Set only one of them."))
    return mode_argument(arg, envmode, modes.table())


def _usage(msg: str) -> int:
    _err(msg)
    return EXIT_USAGE


def _home() -> str:
    from . import env as _env

    return _env.tree_home()


def _ckpt(arg: Optional[str]) -> Optional[str]:
    return arg or os.environ.get("OPENFOLD3_OB0_CKPT")


def resolve_checkpoint(a) -> Tuple[Optional[str], Optional[str]]:
    """Return the checkpoint as (path, None) or (None, name), raising if both are given."""
    name = getattr(a, "inference_ckpt_name", None)
    if name:
        if getattr(a, "ckpt", None):
            raise ValueError(
                f"--ckpt {a.ckpt} and --inference-ckpt-name {name} cannot be used together. Pass only one of them."
            )
        return None, name
    return _ckpt(getattr(a, "ckpt", None)), None


def weights_by_name(name: str, what: str) -> dict:
    """Log and return a record for a checkpoint that upstream resolves by name, without hashing it."""
    _err(
        f"WEIGHTS {what}: --inference-ckpt-name {name} is resolved by OpenFold3 under $OPENFOLD_CACHE and not checked "
        "against the expected checksum: weights_pinned=unknown"
    )
    return {"ckpt": None, "ckpt_name": name, "weights_pinned": None, "resolved_by": "upstream"}


def effective_use_templates(a) -> str:
    """Return the --use-templates value, or upstream's default if not given."""
    word = str(getattr(a, "use_templates", None) or UPSTREAM_USE_TEMPLATES).strip().lower()
    return "true" if word in ("1", "t", "y", "yes", "on") else word


def resolve_upstream_fix(a, home: str, verb: str) -> List[str]:
    """Resolve the requested upstream fix IDs and check their preconditions."""
    value = getattr(a, "upstream_fix", None)
    if not value:
        return []
    from opt_core import upstream_fix as _upstream_fix

    ids = _upstream_fix.parse(value)
    if not ids:
        return []
    from . import upstream_fix_registry

    word = WARM_KNOBS["use_templates"] if verb == "warm" else effective_use_templates(a)
    return upstream_fix_registry(home).resolve(ids, run={"verb": verb, "use_templates": word})


def apply_upstream_fix(ids: List[str], home: str, what: str) -> Optional[List[dict]]:
    """Install the requested upstream fixes in this process, or return None on failure."""
    if not ids:
        return []
    from opt_core import upstream_fix as _upstream_fix
    from . import upstream_fix_registry

    try:
        records = upstream_fix_registry(home).apply(ids, log=_err)
    except Exception as e:  # noqa: BLE001
        _err(
            f"NOT ACTIVE: {_upstream_fix.NOT_APPLIED} ({what} {UPSTREAM_FIX_FLAG} "
            f"{','.join(ids)}): {type(e).__name__}: {e}"
        )
        return None
    return records


def _not_empty(path: str) -> str:
    if not path:
        raise argparse.ArgumentTypeError("the path is empty")
    return path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="openfold3_ob0-opt", description=__doc__.splitlines()[0])
    ap.add_argument("--version", action="version", version=f"openfold3_ob0_opt {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, ckpt=True):
        p.add_argument(
            "--mode",
            default=None,
            help=(
                "Optimization mode: exact, fast, big or off (off runs the original OpenFold3). Default: "
                "$OPENFOLD3_OB0_OPT if set, otherwise fast."
            ),
        )
        p.add_argument(
            "--n_gpu",
            default=None,
            help=(
                "Number of GPUs per prediction: 1, or 2, 4 or 8 with --mode big, which splits the pair "
                "representation across the GPUs on this machine. Default: $OPENFOLD3_OB0_OPT_N_GPU, else 1."
            ),
        )
        p.add_argument(
            "--conf-dtype",
            default=None,
            choices=("bf16", "fp32"),
            help=(
                "Dtype of the confidence heads: bf16 (autocast, as in OpenFold3 0.4.1) or fp32 (as in OpenFold3 "
                "0.5.0). Default: $OPENFOLD3_OB0_OPT_CONF_DTYPE, else bf16 in fast and big and fp32 in exact."
            ),
        )
        p.add_argument(
            "--z-dtype",
            default=None,
            choices=("bf16", "fp32"),
            help=(
                "Dtype of the trunk outputs s and z passed to diffusion sampling: bf16 (as in OpenFold3 0.4.1) "
                "or fp32 (as in OpenFold3 0.5.0). Default: $OPENFOLD3_OB0_OPT_Z_DTYPE, else bf16 in fast and big "
                "modes and fp32 in exact mode."
            ),
        )
        p.add_argument(
            "--graphs-max-tokens",
            default=None,
            help=(
                "Maximum query size for CUDA graph capture, in polymer tokens (OPENFOLD3_OB0_OPT_GRAPHS_MAX_TOKENS): "
                "N captures graphs only for queries of at most N tokens, 0 or 'off' never captures, and 'always' "
                "means no limit. The default is 512 in exact mode, and no limit otherwise. In fast mode, trunk_graph "
                "may capture regardless. Use MODEL_OPT_LEVERS_OFF to disable it."
            ),
        )
        p.add_argument(
            "--no-compile",
            dest="no_compile",
            action="store_true",
            help=(
                f"Same as {modes.ENV_LEVERS_OFF}=compile. Has no effect in this kit, since no mode uses torch.compile."
            ),
        )
        if ckpt:
            p.add_argument(
                "--ckpt",
                "--inference-ckpt-path",
                "--inference_ckpt_path",
                dest="ckpt",
                default=None,
                help=(
                    "Path to the model checkpoint, passed to run_openfold predict as --inference-ckpt-path. "
                    "Default: $OPENFOLD3_OB0_CKPT."
                ),
            )

    def upstream_fix_flag(p):
        p.add_argument(
            UPSTREAM_FIX_FLAG,
            dest="upstream_fix",
            default=None,
            metavar="ID[,ID...]",
            help="This kit has no optional fixes, so leave this out.",
        )

    p = sub.add_parser("pred", help="Run run_openfold predict on one query file in the selected mode.")
    common(p)
    p.add_argument(
        "--query-json",
        "--query_json",
        dest="query_json",
        required=True,
        help="Query JSON file, passed to run_openfold predict.",
    )
    p.add_argument("--output-dir", "--output_dir", dest="output_dir", required=True)
    p.add_argument(
        "--num-model-seeds",
        "--num_model_seeds",
        type=int,
        default=None,
        help="Number of model seeds, passed to run_openfold predict. Default: the runner yaml's seed list, else [42].",
    )
    p.add_argument(
        "--num-diffusion-samples",
        "--num_diffusion_samples",
        type=int,
        default=None,
        help="Number of diffusion samples per query, passed to run_openfold predict. Default: 5.",
    )
    p.add_argument(
        "--use-templates",
        "--use_templates",
        default=None,
        help="Whether to use templates (true or false), passed to run_openfold predict. Default: true.",
    )
    p.add_argument(
        "--use-msa-server",
        "--use_msa_server",
        default=None,
        help=(
            "Whether to use the MSA server (true or false), passed to run_openfold predict. If true, all protein "
            "sequences are sent to the server, including those that already have MSAs, and the names of template "
            "hits are sent to RCSB. Set false to send no sequences."
        ),
    )
    p.add_argument(
        "--use_tf32",
        "--use-tf32",
        dest="use_tf32",
        default=None,
        help="Whether to use TF32 matmuls (true or false), passed to run_openfold predict. Default: true.",
    )
    p.add_argument(
        "--inference-ckpt-name",
        "--inference_ckpt_name",
        dest="inference_ckpt_name",
        default=None,
        help=(
            "Checkpoint name, passed to run_openfold predict instead of a path. OpenFold3 resolves it under "
            "$OPENFOLD_CACHE and fails if the file is absent. Cannot be combined with --ckpt, and "
            "$OPENFOLD3_OB0_CKPT is ignored. This checkpoint is not checked against the expected checksum."
        ),
    )
    p.add_argument(
        "--runner-yaml",
        "--runner_yaml",
        type=_not_empty,
        default=None,
        action="append",
        help=(
            "Runner yaml to merge over the mode's configuration, in any mode including off. Can be repeated, and "
            "later files take precedence. Default: the mode's configuration alone."
        ),
    )
    p.add_argument("--det", default="0", help="Set to 1 to run with deterministic settings. Default: 0.")
    p.add_argument(
        "--allow-template-drop",
        action="store_true",
        help="Don't fail (exit code 5) if a query's declared templates did not reach the model. The run still reports "
        "TEMPLATES DROPPED.",
    )
    upstream_fix_flag(p)

    p = sub.add_parser(
        "check", help="Check the mode on this machine without running a prediction. A given checkpoint is hashed again."
    )
    common(p)
    p.add_argument("--json", default=None, help="File to write the check report to, as JSON.")
    p.add_argument("--det", default="0", help="The --det value of the pred run to check. Default: 0.")
    p.add_argument(
        "--runner-yaml",
        "--runner_yaml",
        type=_not_empty,
        default=None,
        action="append",
        help=(
            "Runner yaml of the pred run to check, merged as pred merges it. Can be repeated. Default: the "
            "mode's configuration alone."
        ),
    )

    p = sub.add_parser(
        "warm",
        help=(
            "Run one prediction on an example input in the selected mode to warm up imports, JIT builds "
            "and CUDA graph captures."
        ),
    )
    common(p)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--tiling",
        default=None,
        help=(
            "Size of the warm-up input, from 1to1 (n barnase and n barstar chains, 199 tokens, the default) to 6to6 "
            "(1194 tokens), or a comma-separated list to run in turn, such as 2to2,4to4,6to6 to prepare for inputs "
            "of about 400, 800 and 1200 tokens."
        ),
    )
    upstream_fix_flag(p)
    return ap


def expected_structures(
    query_json: Optional[str], runner_yaml, num_model_seeds: Optional[int], num_diffusion_samples: Optional[int]
) -> Optional[int]:
    from opt_core.of3_outputs import Due

    return Due(
        "",
        query_json,
        runner_yaml if isinstance(runner_yaml, (list, tuple)) else [runner_yaml],
        num_model_seeds,
        num_diffusion_samples,
    ).count


def structures_due(argv: List[str], environ=None):
    """Return a `Due` tracking the expected structures.

    Call before the run so that files from earlier runs are not counted.
    """
    from opt_core.of3_outputs import Due
    from . import env as _env

    flags = dict(zip(argv[::2], argv[1::2]))
    counts = (int(flags.get(flag, 0)) for flag in ("--num-model-seeds", "--num-diffusion-samples"))
    from . import templ_census

    due = Due(
        flags["--output-dir"],
        flags["--query-json"],
        [_env.openfold_cache(environ)["user_runner_yml"], flags["--runner-yaml"]],
        *counts,
    )
    due = restart.DUE = restart.HANDED.get("due") or due
    templ_census.leave_out(due.finished)
    return due


def exit_rule(
    what: str,
    rc: int,
    n_cif: Optional[int],
    expected: Optional[int],
    partial: bool,
    arm_complete,
    dropped: int = 0,
    allow_template_drop: bool = False,
    conf_not_written: int = 0,
) -> (int, dict):
    """Return (exit code, decision record) for a finished run, and log the result."""
    incomplete = bool(expected is not None and n_cif is not None and n_cif < expected)
    is_partial = bool(partial) or arm_complete is False
    if rc != 0:
        code, reason = rc, f"run_openfold exit code {rc}"
    elif conf_not_written:
        code, reason = (
            EXIT_FAIL,
            (
                "incomplete: confidence scores not written for "
                f"{int(conf_not_written)}/{expected if expected is not None else '?'} structures "
                f"(structures {n_cif}/{expected if expected is not None else '?'}; model files without "
                "confidence scores are not counted)"
            ),
        )
    elif incomplete:
        code, reason = EXIT_FAIL, f"incomplete: {n_cif}/{expected} structures"
    elif dropped and not allow_template_drop:
        code, reason = (
            EXIT_TEMPLATES_DROPPED,
            (
                f"TEMPLATES DROPPED: {dropped} quer{'y' if dropped == 1 else 'ies'} reached the model "
                "without the templates of a declared chain (fallbacks=templates_dropped). Use "
                "--allow-template-drop to accept this"
            ),
        )
    elif dropped and not is_partial:
        code, reason = (
            EXIT_OK,
            (
                f"template drop accepted by --allow-template-drop ({dropped} quer{'y' if dropped == 1 else 'ies'}, "
                "still recorded as fallbacks=templates_dropped)"
            ),
        )
    elif is_partial:
        code, reason = (
            EXIT_NOT_ACTIVE,
            (
                "NOT ACTIVE: the run completed, but some optimizations were not applied (set "
                "MODEL_OPT_VERBOSE=1 for details)"
            ),
        )
    else:
        code, reason = (
            EXIT_OK,
            "ok"
            if expected is not None
            else "ok (expected count unknown: only the exit code and the optimizations were checked)",
        )
    gate = {
        "rule": "rc; incomplete -> 1; templates dropped -> 5 unless allow_template_drop; partial -> 3",
        "rc": rc,
        "n_cif": n_cif,
        "expected": expected,
        "incomplete": incomplete or bool(conf_not_written),
        "confidence_not_written": int(conf_not_written),
        "templates_dropped": int(dropped),
        "allow_template_drop": bool(allow_template_drop),
        "partial": is_partial,
        "arm_complete": arm_complete,
        "exit_code": code,
        "reason": reason,
    }
    if (
        code
        or dropped
        or is_partial
        or conf_not_written
        or expected is None
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        _err(
            f"{what}: exit rule -> {code} ({reason}; structures {n_cif}/{expected if expected is not None else '?'}; "
            f"templates_dropped={int(dropped)}; partial={is_partial}; allow_template_drop={bool(allow_template_drop)})"
        )
    else:
        _err(f"Finished with {n_cif} structure(s).")
    return code, gate


def gated_manifest(
    out_dir: str, rep: dict, what: str, rc: int, expected: Optional[int], allow_template_drop: bool = False, **kw
) -> int:
    """Build the run record and return the exit code."""
    from . import manifest as _manifest

    man = _manifest.build(rep, out_dir=out_dir, **kw)
    man["templates"] = templates_guard(rc, kw.get("stock_proof"), failed=(man.get("n_cif") or 0) < (expected or 0))
    from .stack import only_lost_speed

    made_nothing = (rc or expected) and not man.get("n_cif")
    if rep.get("active") and not made_nothing and only_lost_speed(rep) and man.get("partial"):
        man.update(partial=False, arm_complete=None)
    code, gate = exit_rule(
        what,
        rc,
        man.get("n_cif"),
        expected,
        man.get("partial"),
        man.get("arm_complete"),
        dropped=len(man["templates"]["dropped"]),
        allow_template_drop=allow_template_drop,
        conf_not_written=len((man.get("structure_first") or {}).get("confidence_not_written") or []),
    )
    man["exit_code"], man["exit_rule"] = code, gate
    records = os.environ.get(_manifest.RECORDS_ENV)  # The tensor-parallel launcher reads rank 0's record from here.
    if records:
        _manifest.dump(os.path.join(records, f"rank{tp_rank() or 0}.json"), man)
    return code


def templates_guard(rc: int, stock_proof: Optional[dict] = None, failed: bool = False) -> dict:
    """Compare declared templates with featurized ones and log any drops."""
    from . import templ_census

    declared = templ_census.declared()
    feats = (
        dict((stock_proof or {}).get("templates_featurised") or {})
        if stock_proof is not None
        else templ_census.featurised()
    )
    dropped = templ_census.judge(declared, feats) if rc == 0 else []
    # Skip queries that failed before reaching the model.
    dropped = [x for x in dropped if x["query"] in feats or not failed]
    for line in (templ_census.featurised_lines(declared, feats) if rc == 0 else []) + templ_census.drop_lines(dropped):
        _err(line.split("] ", 1)[1] if line.startswith("[") else line)  # _err adds its own tag.
    return {"declared": declared, "featurised": feats, "dropped": dropped, "judged": rc == 0}


# `check` always rehashes the checkpoint. Other commands may use a cached hash.
WEIGHTS_REFRESH = {"check": True, "pred": False, "warm": False}


def weights_check(ckpt: str, home: str, *, what: str, refresh: bool = False):
    """Compare the checkpoint's hash with the pinned weights and return (record, exit code).

    A mismatch only logs a warning.
    """
    from . import digest_memo, stack

    info = stack.weights_gate(ckpt, home, refresh=refresh)
    if not info["exists"]:
        return info, _usage(f"Checkpoint not found: {ckpt}")
    unread, read = (os.path.join(x, "runner.yml") for x in (os.path.dirname(ckpt), openfold_cache_default(ckpt)))
    if os.path.lexists(unread) and os.path.realpath(unread) != os.path.realpath(read):
        _err(
            f"WARNING: {unread} is not read, so any MSA server or other setting in it isn't used. If it is yours, set "
            "OPENFOLD_CACHE to its directory"
        )
    if info["is_pinned"]:
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _err(
                f"WEIGHTS {digest_memo.word('pinned', info['digest_cached_utc'])}: {ckpt} sha256={info['sha256'][:8]} "
                f"matches the expected checkpoint {info['pinned_file']}"
            )
        return info, EXIT_OK
    _err(
        f"WARNING: WEIGHTS {digest_memo.word('unknown', info['digest_cached_utc'])} sha256={info['sha256'][:8]} "
        f"({ckpt} does not match the expected checkpoint {info['pinned_file']}, checksum {info['pinned_sha256'][:8]} "
        "in stock/PINS.json). Continuing with these weights. "
        "Fast and big modes can be less accurate with other weights, so compare a few results with --mode off."
    )
    return info, EXIT_OK


def predict_argv(
    ckpt: Optional[str],
    query_json: str,
    output_dir: str,
    runner_yaml: str,
    *,
    use_msa_server=None,
    use_templates=None,
    num_model_seeds=None,
    num_diffusion_samples=None,
    use_tf32=None,
    ckpt_name=None,
) -> List[str]:
    """Build the `run_openfold predict` argument list, omitting options not given."""
    argv = ["--query-json", query_json, "--output-dir", output_dir, "--runner-yaml", runner_yaml]
    if ckpt:
        argv += ["--inference-ckpt-path", ckpt]
    elif ckpt_name:
        argv += ["--inference-ckpt-name", ckpt_name]
    for flag, val in (
        ("--use-msa-server", use_msa_server),
        ("--use-templates", use_templates),
        ("--use_tf32", use_tf32),
    ):
        if val is not None:
            argv += [flag, str(val).strip().lower()]
    for flag, val in (("--num-model-seeds", num_model_seeds), ("--num-diffusion-samples", num_diffusion_samples)):
        if val is not None:
            argv += [flag, str(int(val))]
    return argv


def row_counts(a) -> tuple:
    return (a.num_model_seeds, a.num_diffusion_samples)


def protocol_dims(runner_yaml: Optional[str], argv=()) -> dict:
    """Return a run's recycles, diffusion steps and diffusion samples.

    Recycle and step defaults are as in projects/of3_all_atom/config/model_config.py.
    """
    dims = {"recycles": 3, "diffusion_steps": 200, "diffusion_samples": 5}
    if runner_yaml:
        import yaml

        path = runner_yaml if os.path.isabs(runner_yaml) else os.path.join(_home(), runner_yaml)
        try:
            with open(path, encoding="utf-8") as f:
                doc = yaml.safe_load(f) or {}
        except (OSError, ValueError, yaml.YAMLError):
            doc = None
        if doc is None:
            dims["recycles"] = dims["diffusion_steps"] = "?"
        else:
            shared = (((doc.get("model_update") or {}).get("custom") or {}).get("architecture") or {}).get(
                "shared"
            ) or {}
            if "num_recycles" in shared:
                dims["recycles"] = int(shared["num_recycles"])
            if "no_full_rollout_steps" in (shared.get("diffusion") or {}):
                dims["diffusion_steps"] = int(shared["diffusion"]["no_full_rollout_steps"])
            dims["diffusion_samples"] = (shared.get("diffusion") or {}).get("no_full_rollout_samples", 5)
    argv = list(argv)
    if "--num-diffusion-samples" in argv:
        dims["diffusion_samples"] = int(argv[argv.index("--num-diffusion-samples") + 1])
    dims["trunk_passes"] = dims["recycles"] + 1 if isinstance(dims["recycles"], int) else "?"
    dims["confidence_passes"] = dims["diffusion_samples"]
    return dims


def protocol_line(runner_yaml: Optional[str], argv=()) -> str:
    d = protocol_dims(runner_yaml, argv)
    return "[openfold3_ob0-opt] " + " ".join(
        f"{k}={d[k]}" for k in ("recycles", "trunk_passes", "diffusion_steps", "diffusion_samples", "confidence_passes")
    )


STOCK_KERNEL_MODES = ("off", "exact")


def kernel_policy(mode: Optional[str], det_level: int = 0) -> Optional[str]:
    """Return the baseline runner yaml for `off` and `exact`, else None."""
    if mode not in STOCK_KERNEL_MODES:
        return None
    return modes.STOCK_DET_YAML if int(det_level or 0) >= 1 else modes.STOCK_YAML


def line_member(line: Optional[modes.Line], mode: Optional[str], det: int = 0) -> str:
    """Return the runner yaml that a mode requires."""
    member = kernel_policy(mode, det)
    if member:
        return member
    if line is None and mode == "fast":
        line = modes.LINES[("fast", None)]
    if line is not None and line.runner_yaml:
        return line.runner_yaml
    raise UnnamedRoute(
        f"no runner yaml is defined for mode={mode or '-'} line={route_label(line, mode) if line is not None else '-'}"
    )


class UnnamedRoute(RuntimeError):
    """Raised when no runner yaml is defined for a mode."""


def route_label(line: Optional[modes.Line], mode: Optional[str]) -> str:
    for (m, l), ln in modes.LINES.items():
        if line is not None and ln is line:
            return m if l is None else f"{m}/{l}"
    return mode or "stock"


def callers_precision(home: str, runner_yaml):
    import yaml

    for path in reversed(caller_yamls(runner_yaml)):
        with open(os.path.join(home, path), encoding="utf-8") as fh:
            match yaml.safe_load(fh):
                case {"pl_trainer_args": {"precision": named}}:
                    return named
    return None


def caller_yamls(runner_yaml: Union[None, str, Sequence[str]]) -> List[str]:
    if not runner_yaml:
        return []
    return [runner_yaml] if isinstance(runner_yaml, str) else [y for y in runner_yaml if y]


def row_yaml(
    home: str,
    line: Optional[modes.Line] = None,
    runner_yaml: Union[None, str, Sequence[str]] = None,
    mode: Optional[str] = None,
    det: int = 0,
    as_given: bool = False,
) -> str:
    """Return the mode's runner yaml with any --runner-yaml files merged on top.

    Under `off` and `exact` the caller's keys win, and in `fast` and `big` the mode's required keys win.
    """
    if mode is None and line is not None:
        mode = next((m for (m, _l), ln in modes.LINES.items() if ln is line), None)
    member = line_member(line, mode, det)
    callers = caller_yamls(runner_yaml)
    if callers and as_given:  # The caller's yaml is already composed, so use it as is.
        return callers[-1] if os.path.isabs(callers[-1]) else os.path.join(home, callers[-1])
    base, overlays = member, []
    if kernel_policy(mode, det) and callers_precision(home, callers) in (32, "32", "32-true"):
        base = modes.SHIPPED_YAML
    for y in callers:
        named = named_configuration(home, y)
        # Under `off` and `exact`, skip a yaml identical to the mode's own.
        if named in (modes.STOCK_YAML, modes.STOCK_DET_YAML) and kernel_policy(mode, det):
            continue
        if named == modes.SHIPPED_YAML and mode in ("off", "exact"):
            base = y if os.path.isabs(y) else os.path.join(home, y)
            _err(
                f"note: runner yaml {y} is the original OpenFold3 predict preset ({modes.SHIPPED_YAML}), so mode "
                f"{mode} uses it as the base configuration. Keys it does not set take the OpenFold3 defaults."
            )
            continue
        overlays.append(y)
    if overlays and os.path.isfile(base if os.path.isabs(base) else os.path.join(home, base)):
        return compose_runner_yaml(home, base, overlays, route_label(line, mode), pinned=mode not in ("off", "exact"))
    return base if os.path.isabs(base) else os.path.join(home, base)


COMPOSED_PREFIX = "runner_composed_"


def required_overlay(home: str, member: str) -> dict:
    """Load the mode's runner yaml, making its eval kernel flags and trainer precision explicit."""
    import copy, yaml
    from .stock_pred import LIGHTNING_DEFAULT_PRECISION

    path = member if os.path.isabs(member) else os.path.join(home, member)
    with open(path, encoding="utf-8") as fh:
        doc = copy.deepcopy(yaml.safe_load(fh) or {})
    node = doc
    for key in KERNEL_FLAGS_PATH:
        nxt = node.get(key)
        node[key] = nxt if isinstance(nxt, dict) else {}
        node = node[key]
    node.update(yaml_kernel_flags(path))
    pta = doc.get("pl_trainer_args")
    doc["pl_trainer_args"] = pta if isinstance(pta, dict) else {}
    doc["pl_trainer_args"].setdefault("precision", LIGHTNING_DEFAULT_PRECISION)
    return doc


# Lists that are merged rather than replaced, so the caller's presets still apply.
UNION_LISTS = ("model_update.presets",)


def deep_overlay(base, over, prefix: str = ""):
    """Merge `over` into `base` and return (merged, changed leaves)."""
    if not isinstance(base, dict) or not isinstance(over, dict):
        return over, ([f"{prefix.rstrip('.') or '<document>'} ({base!r} -> {over!r})"] if base != over else [])
    out, changed = dict(base), []
    for k, v in over.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k], sub = deep_overlay(out[k], v, f"{prefix}{k}.")
            changed += sub
        elif f"{prefix}{k}" in UNION_LISTS and k in out and isinstance(out[k], list) and isinstance(v, list):
            merged = list(v) + [x for x in out[k] if x not in v]
            if "predict" not in v:  # Later presets win, so put `predict` first to keep `low_mem` intact.
                merged.sort(key=lambda x: x != "predict")
            if merged != out[k]:
                changed.append(f"{prefix}{k} ({out[k]!r} -> {merged!r})")
            out[k] = merged
        else:
            if k in out and out[k] != v:
                changed.append(f"{prefix}{k} ({out[k]!r} -> {v!r})")
            out[k] = v
    return out, changed


def compose_runner_yaml(
    home: str, member: str, caller_yaml: Union[str, Sequence[str]], label: str, pinned: bool = True
) -> str:
    """Merge caller yamls with the mode's yaml into a temp file and log overridden keys."""
    import atexit, shutil, yaml

    names = [caller_yaml] if isinstance(caller_yaml, str) else list(caller_yaml)
    docs = []
    for name in names:
        src = name if os.path.isabs(name) else os.path.join(home, name)
        with open(src, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh) or {}
        if not isinstance(doc, dict):
            raise ValueError(f"--runner-yaml {name}: the document is not a mapping")
        docs.append(doc)
    if pinned:
        merged = {}
        for doc in docs:
            merged, _ = deep_overlay(merged, doc)
        merged, overridden = deep_overlay(merged, required_overlay(home, member))
    else:
        with open(member if os.path.isabs(member) else os.path.join(home, member), encoding="utf-8") as fh:
            merged = yaml.safe_load(fh) or {}
        overridden = []
        for doc in docs:
            merged, changed = deep_overlay(merged, doc)
            overridden += changed
    shown = ", ".join(names)
    atexit.register(shutil.rmtree, dst_dir := tempfile.mkdtemp(prefix="openfold3_ob0_opt_"), ignore_errors=True)
    dst = os.path.join(
        dst_dir, f"{COMPOSED_PREFIX}{label.replace('/', '_')}_{'+'.join(os.path.basename(n) for n in names)}"
    )
    with open(dst, "w", encoding="utf-8") as fh:
        if pinned:
            fh.write(
                f"# {shown} (the caller's runner yaml, an overlay) composed under {member} (the {label} route's "
                "required configuration: its keys win); written by openfold3_ob0_opt.cli.compose_runner_yaml\n"
            )
        else:
            fh.write(
                f"# {member} (the base configuration under off) with {shown} (the caller's runner yaml, an overlay: "
                "its keys win) laid on it; written by openfold3_ob0_opt.cli.compose_runner_yaml\n"
            )
        yaml.safe_dump(merged, fh, sort_keys=False)
    if pinned:
        _err(
            f"note: runner yaml {shown} merged into the {label} configuration ({member}) and written to {dst}. "
            f"Keys overridden by {label}: {'; '.join(overridden) if overridden else 'none'}"
        )
    else:
        _err(
            f"note: runner yaml {shown} applied over the base configuration "
            f"({member if not member.startswith(home) else os.path.relpath(member, home)}) and written to {dst}. Base "
            f"keys overridden: {'; '.join(overridden) if overridden else 'none'}"
        )
    return dst


# Hash prefixes.
OLDER_DIGESTS = {
    modes.SHIPPED_YAML: "41901746e42b4311",
    modes.STOCK_YAML: "578cf896a099f3b7",
}


def named_configuration(home: str, path: str) -> Optional[str]:
    """Return which known yaml `path` matches by location or hash."""
    from . import manifest

    names = list(dict.fromkeys((modes.STOCK_YAML, modes.STOCK_DET_YAML, modes.SHIPPED_YAML)))
    p = path if os.path.isabs(path) else os.path.join(home, path)
    for rel in names:
        if os.path.realpath(p) == os.path.realpath(os.path.join(home, rel)):
            return rel
    try:
        digest = manifest.sha256_file(p) if os.path.isfile(p) else None
    except OSError:
        return None
    for rel in names:
        f = os.path.join(home, rel)
        if digest and (
            os.path.isfile(f) and manifest.sha256_file(f) == digest or OLDER_DIGESTS.get(rel) == digest[:16]
        ):
            return rel
    return None


def stock_family(home: str, path: str) -> bool:
    return named_configuration(home, path) in (modes.STOCK_YAML, modes.STOCK_DET_YAML)


# Key path of the eval kernel flags in a runner yaml.
KERNEL_FLAGS_PATH = ("model_update", "custom", "settings", "memory", "eval")
# Upstream's eval defaults for the kernel flags, as in openfold3/projects/of3_all_atom/config/model_config.py:114-120.
KERNEL_FLAG_DEFAULTS = {
    "use_deepspeed_evo_attention": False,
    "use_cueq_triangle_kernels": False,
    "use_triton_triangle_kernels": True,
}


def yaml_kernel_flags(path: str) -> dict:
    """Return the kernel flags a runner yaml resolves to, raising on non-boolean values."""
    import yaml

    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    node = doc
    for key in KERNEL_FLAGS_PATH:
        node = node.get(key) if isinstance(node, dict) else None
        if node is None:
            node = {}
            break
    flags = {}
    for flag, default in KERNEL_FLAG_DEFAULTS.items():
        value = node.get(flag, default) if isinstance(node, dict) else default
        if not isinstance(value, bool):
            raise ValueError(f"{path}: {flag} is {value!r}, not a YAML boolean")
        flags[flag] = value
    return flags


def yaml_ds4sci_off(path: str) -> bool:
    return not yaml_kernel_flags(path)["use_deepspeed_evo_attention"]


def yaml_kernels_on(path: str) -> Tuple[str, ...]:
    return tuple(flag for flag, value in yaml_kernel_flags(path).items() if value)


STACK_REFUSED = "ERROR"
DS4SCI_STACK: dict = {}  # DeepSpeed evoformer attention probe result, for the run record.


def ds4sci_stack_check(home: str, yml: str, what: str, probe=None) -> Optional[str]:
    """Return an error if the yaml enables DS4Sci attention but the DeepSpeed op isn't prebuilt."""
    if yaml_ds4sci_off(yml):
        return None
    from . import stack

    ok, detail = (probe or stack.evoformer_attn_op)()
    DS4SCI_STACK["evoformer_attn_op"] = [ok, detail]
    if ok is True:
        return None
    return (
        f"{STACK_REFUSED}: {what}: the runner yaml {os.path.relpath(yml, home)} enables use_deepspeed_evo_attention, "
        f"but the deepspeed {stack.DS4SCI_OP} op is not installed ({detail}). Use an environment with the prebuilt "
        f"op, or a runner yaml with DS4Sci attention off ({modes.SHIPPED_YAML} or {modes.KERNELS_OFF_YAML})"
    )


def resolve_runner_yaml(arg: Union[None, str, Sequence[str]], home: str) -> Union[None, str, List[str]]:
    """Resolve --runner-yaml paths against the working directory, then the kit directory."""
    if not arg:
        return None
    if not isinstance(arg, str):
        return [resolve_runner_yaml(one, home) for one in arg if one]
    from opt_core.weights_folder import _absolute

    for cand in (arg,) if os.path.isabs(arg) else (_absolute(arg), os.path.join(home, arg)):
        if os.path.isfile(cand):
            return cand
    raise ValueError(f"--runner-yaml {arg}: file not found (searched the working directory and {home})")


MISSING_YAML = "RUNNER YAML MISSING"
GRAPHS_YAML_REFUSED = "CUDA graphs are not supported with third-party attention kernels"


def line_yaml_check(home: str, line: Optional[modes.Line], yml: str, what: str) -> Optional[str]:
    """Return an error if the yaml is missing or incompatible with the mode's CUDA graphs."""
    if yml and not os.path.isfile(yml):
        return (
            f"{what}: {MISSING_YAML}: runner yaml {os.path.relpath(yml, home) if yml.startswith(home) else yml} "
            "not found in this checkout"
        )
    if line and modes.line_graphed(line):
        on = [f for f in yaml_kernels_on(yml) if f not in modes.CAPTURE_SAFE_KERNEL_FLAGS]
        if on:
            return (
                f"{what}: {GRAPHS_YAML_REFUSED}: the runner yaml {os.path.relpath(yml, home)} enables "
                f"{' and '.join(on)}, which cannot be captured in CUDA graphs (supported: "
                f"{', '.join(modes.CAPTURE_SAFE_KERNEL_FLAGS)}, or kernels off). Pass no --runner-yaml (this mode "
                "uses "
                f"{line_member(line, next((m for (m, _l), known in modes.LINES.items() if known is line), None))}), "
                "or use --mode exact or off"
            )
    return None


def stock_argv(a, home: str, ckpt: Optional[str], query_json: str, line: Optional[modes.Line] = None) -> List[str]:
    from . import det as _det

    yml = row_yaml(
        home,
        line,
        runner_yaml=a.runner_yaml,
        mode=resolve_mode(a.mode),
        det=_det.level(getattr(a, 'det', 0)),
        as_given=bool(getattr(a, "runner_yaml_composed", False)),
    )
    from .stock_pred import effective_precision

    if resolve_mode(a.mode) in ("off", "exact") and effective_precision(yml) == "bf16-mixed":
        _err(
            "NOTE this run uses bfloat16, which can be less accurate on a few sensitive targets. To use float32, the "
            "original code's slower default, set pl_trainer_args.precision to 32-true in your --runner-yaml file."
        )
    return predict_argv(
        ckpt,
        query_json,
        a.output_dir,
        yml,
        use_msa_server=a.use_msa_server,
        use_templates=a.use_templates,
        num_model_seeds=a.num_model_seeds,
        num_diffusion_samples=a.num_diffusion_samples,
        use_tf32=getattr(a, "use_tf32", None),
        ckpt_name=None if ckpt else getattr(a, "inference_ckpt_name", None),
    )


def openfold_cache_default(ckpt: Optional[str], environ: Optional[dict] = None) -> Optional[str]:
    """Return $OPENFOLD_CACHE, else the checkpoint's directory, else None.

    Use ~/.openfold3 instead of the checkpoint's directory if either has a runner.yml.
    """
    environ = os.environ if environ is None else environ
    from opt_core.weights_folder import _absolute

    folders = [os.path.dirname(_absolute(ckpt)), os.path.expanduser("~/.openfold3")] if ckpt else []
    with_settings = [x for x in folders if os.path.lexists(os.path.join(x, "runner.yml"))]
    return environ.get("OPENFOLD_CACHE") or next(iter(folders[bool(with_settings) :]), None)


def run_stock_subprocess(
    a,
    home: str,
    ckpt: Optional[str],
    query_json: str,
    mode_env: str = "off",
    ckpt_info=None,
    det: int = 0,
    upstream_fix: Optional[List[str]] = None,
) -> int:
    from . import det as _det
    from . import env as _env
    from opt_core import stock_proof as _proof

    prefixes = _env.must_be_absent(home)
    env = _env.strip(prefixes)
    kit_dirs = _env.kit_dirs(home, det=det)
    det_exc = _det.stock_exception(det, home)
    # Pass the deterministic settings to the subprocess, prepending their sitecustomize directory to PYTHONPATH.
    if det_exc:
        env.update(det_exc["env"])
        env["PYTHONPATH"] = os.pathsep.join(
            list(det_exc["pythonpath"]) + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        )
    cache = openfold_cache_default(ckpt, env)
    if cache:
        env["OPENFOLD_CACHE"] = cache
    argv = stock_argv(a, home, ckpt, query_json)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _err(protocol_line(argv[argv.index("--runner-yaml") + 1], argv))
    refused = ds4sci_stack_check(home, argv[argv.index("--runner-yaml") + 1], f"pred --mode {mode_env}")
    if refused:
        _err(refused)
        return EXIT_NOT_ACTIVE
    fd, proof_json = tempfile.mkstemp(prefix="openfold3_ob0_opt_stock_proof_", suffix=".json")
    os.close(fd)
    cmd = _proof.stock_command(
        sys.executable,
        "openfold3_ob0_opt.stock_pred",
        proof_json=proof_json,
        env_absent=prefixes,
        kit_dirs=kit_dirs,
        args=argv,
        det=det_exc,
    )
    cmd[cmd.index("--") : cmd.index("--")] = ["--home", home] + (
        [UPSTREAM_FIX_FLAG, ",".join(upstream_fix)] if upstream_fix else []
    )
    if ckpt:
        env["OPENFOLD3_OB0_CKPT"] = ckpt
    os.makedirs(a.output_dir, exist_ok=True)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _err(
            f"original OpenFold3 subprocess: {' '.join(cmd[:4])} ... (environment variables removed: "
            f"{','.join(prefixes)}; kit directories removed from PYTHONPATH; det={det}"
            + (
                (
                    f": {' '.join(f'{k}={v}' for k, v in det_exc['env'].items())} "
                    f"PYTHONPATH={os.pathsep.join(det_exc['pythonpath'])} first"
                )
                if det_exc
                else ""
            )
            + f"; OPENFOLD_CACHE={env.get('OPENFOLD_CACHE') or '~/.openfold3 (OpenFold3 default)'})"
        )
    due = structures_due(argv, env)
    from opt_core import process

    rc = process.call(cmd, env=env)
    proof = None
    try:
        if os.path.getsize(proof_json):
            with open(proof_json, encoding="utf-8") as fh:
                proof = json.load(fh)
    finally:
        os.unlink(proof_json)
    rep = {
        "active": False,
        "mode": "off",
        "reason": "stock: the original OpenFold3 code in a clean subprocess",
        "package_version": __version__,
    }
    yml = argv[argv.index("--runner-yaml") + 1]
    expected = due.count
    # Record the fixes that the subprocess reports applying, not the ones requested.
    code = gated_manifest(
        a.output_dir,
        rep,
        "pred --mode off",
        rc,
        expected,
        structures=due.written(),
        allow_template_drop=getattr(a, "allow_template_drop", False),
        command="pred",
        argv=argv,
        checkpoint=ckpt_info or ckpt,
        runner_yaml=yml,
        det=det,
        stock_proof=proof,
        extra={"stock_subprocess": cmd, **DS4SCI_STACK},
        upstream_fix=[r["id"] for r in ((proof or {}).get("upstream_fix") or [])],
    )
    if proof and not proof.get("ok"):
        return EXIT_NOT_ACTIVE
    return code


def query_tokens(query_json: Optional[str]) -> Optional[int]:
    from . import inputs as _inputs

    try:
        return _inputs.polymer_tokens(_inputs.load(query_json))[0] if query_json else None
    except (OSError, ValueError):
        return None


def apply_graphs_cap_flag(a) -> None:
    """Set the CUDA graph token cap from --graphs-max-tokens, raising if the env var disagrees."""
    val = getattr(a, "graphs_max_tokens", None)
    if val is None:
        return
    cur = os.environ.get(modes.ENV_GRAPHS_MAX_TOKENS)
    if cur not in (None, "", str(val)):
        raise ValueError(f"--graphs-max-tokens {val} disagrees with {modes.ENV_GRAPHS_MAX_TOKENS}={cur}")
    os.environ[modes.ENV_GRAPHS_MAX_TOKENS] = str(val)
    modes.graphs_cap()


def apply_dtype_flag(a, dest: str, env: str, env_source: str) -> None:
    val = getattr(a, dest, None)
    if val is None:
        return
    cur = os.environ.get(env)
    if cur not in (None, "", str(val)):
        raise ValueError(f"--{dest.replace('_', '-')} {val} disagrees with {env}={cur}")
    os.environ[env] = str(val)
    os.environ.setdefault(env_source, "env")


def apply_conf_dtype_flag(a) -> None:
    apply_dtype_flag(a, "conf_dtype", modes.ENV_CONF_DTYPE, modes.ENV_CONF_DTYPE_SOURCE)
    apply_dtype_flag(a, "z_dtype", modes.ENV_Z_DTYPE, modes.ENV_Z_DTYPE_SOURCE)


def apply_no_compile_flag(a) -> None:
    """Map --no-compile, a no-op in this kit, onto `modes.ENV_LEVERS_OFF`."""
    if not getattr(a, "no_compile", False):
        return
    names = modes.levers_off_names()
    if "compile" not in names:
        os.environ[modes.ENV_LEVERS_OFF] = ",".join(names + ("compile",))


def route_options(a, mode: str):
    """Check the GPU count, then return the --det level and the mode's configuration name."""
    from . import det as _det

    lv = _det.level(a.det)
    a.n_tokens = query_tokens(getattr(a, "query_json", None))
    el = modes.line_for(mode, n_gpu=getattr(a, "n_gpu", None))
    a.n_gpu = modes.check_n_gpu_route(mode, el, getattr(a, "n_gpu", None))
    a.line = el
    foreign = modes.foreign_params(mode, el, args={"n_gpu": a.n_gpu})
    if foreign:
        raise ValueError("; ".join(foreign))
    if mode == "big" and el in modes.TP_LINES:
        modes.check_tp_world(a.n_gpu)
    return lv, el


# In single-GPU `big` mode, offloading is process-wide, so queries large enough to use it run in a separate pass.
# Run the offload pass last, so the config files left in the output directory come from it.
ITEM_GROUP_ORDER = ("below", "engaged")
ITEM_GROUP_LINE = {"below": modes.OF3O_ASIDE_WORD, "engaged": "resident"}
# Exit codes from most to least severe. Other nonzero codes are more severe still.
RC_SEVERITY = (EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE, EXIT_TEMPLATES_DROPPED)
QUERY_JSON_FLAGS = ("--query-json", "--query_json")


def worst_rc(rcs) -> int:
    """Return the most severe nonzero exit code, or 0 if there is none."""
    nz = [int(r) for r in rcs if r]
    if not nz:
        return EXIT_OK
    return min(nz, key=lambda r: RC_SEVERITY.index(r) if r in RC_SEVERITY else -1)


def swap_query_json(argv: List[str], path: str) -> Optional[List[str]]:
    """Return `argv` with a new query JSON path, or None unless the flag appears exactly once."""
    out, hits, i = [], 0, 0
    while i < len(argv):
        tok = str(argv[i])
        opt, eq, _ = tok.partition("=")
        if opt.startswith("--") and len(opt) > len("--query") and any(f.startswith(opt) for f in QUERY_JSON_FLAGS):
            hits += 1
            if eq:
                out.append(f"{opt}={path}")
                i += 1
            else:
                out += [opt, path]
                i += 2
            continue
        out.append(tok)
        i += 1
    return out if hits == 1 else None


def item_gate_groups(a, mode: str, el: Optional[str], below_floor: bool = False) -> Optional[dict]:
    """Group queries by size for offloading or sharding, or return None for a single pass."""
    argv = getattr(a, "_argv", None)
    if mode != "big" or argv is None or swap_query_json(argv, a.query_json) is None:
        return None
    from . import inputs as _inputs

    try:
        qs = _inputs.load(a.query_json)
        each = _inputs.polymer_tokens_each(qs)
        tokens, environ = {k: v[0] for k, v in each.items()}, os.environ
        # Set apart the queries that are too short to shard, or the whole list would fall back to upstream.
        if el in modes.TP_LINES:
            from . import tp

            # With over 20 ligands, treat the size as unknown (0) so the query stays sharded.
            tokens = {k: n * (ligands <= 20) for k, (n, ligands) in each.items()}
            chunk = tp.chunk_of_run(a.query_json, world=a.n_gpu)[0]
            environ = {
                "OF3O_MIN_TOKENS": str(
                    1 + max((n for n in tokens.values() if not tp.FLOOR.verdict(n, a.n_gpu, chunk)["ok"]), default=0)
                )
            }
            if below_floor:  # A query was found too small to shard, so require at least two chunks per rank.
                tokens, environ = (
                    {k: n or 1 for k, (n, _) in each.items()},
                    {"OF3O_MIN_TOKENS": str(2 * a.n_gpu * chunk)},
                )
        groups = modes.of3o_item_groups(modes.LINES[(mode, "resident")], tokens, environ) if len(each) >= 2 else None
    except (OSError, ValueError, AttributeError, KeyError):
        return None
    if groups is None or not groups["below"] or not (groups["engaged"] or el in modes.TP_LINES):
        return None
    return {**groups, "query_set": qs, "line": el}


RUN_SUMMARY = "summary.txt"
RUN_QUERY_SET = "inference_query_set.json"
RUN_SUMMARY_RE = re.compile(
    r"PREDICTION SUMMARY \(COMPLETE\).*?Total Queries Processed: (\d+)\s+- Successful Queries:\s+(\d+)\s+- Failed Queries:\s+(\d+)"
    r"(?:\s*\n\s*Failed Queries: ([^\n]*))?",
    re.S,
)


def read_run_rollups(out_dir: str) -> dict:
    """Parse the run summary and query set dump in `out_dir`, with None for unreadable files."""
    rec = {"summary": None, "query_set": None}
    try:
        with open(os.path.join(out_dir, RUN_SUMMARY), encoding="utf-8") as fh:
            m = RUN_SUMMARY_RE.search(fh.read())
        if m:
            rec["summary"] = (
                int(m[1]),
                int(m[2]),
                int(m[3]),
                [s.strip() for s in (m[4] or "").split(",") if s.strip()],
            )
    except (OSError, ValueError):
        pass
    try:
        with open(os.path.join(out_dir, RUN_QUERY_SET), encoding="utf-8") as fh:
            qs = json.load(fh)
        if isinstance(qs, dict) and isinstance(qs.get("queries"), dict):
            rec["query_set"] = qs
    except (OSError, ValueError):
        pass
    return rec


def merge_run_rollups(out_dir: str, records: List[dict], order: List[str]) -> List[str]:
    """Merge each pass's run summary and query set dump, and return the files rewritten.

    The summary is written in upstream's format.
    """
    done: List[str] = []
    sums = [r.get("summary") for r in records]
    if sums and all(s is not None for s in sums):
        total, ok, failed = (sum(s[i] for s in sums) for i in range(3))
        names = sorted(set(n for s in sums for n in s[3]))
        text = [
            "\n" + "=" * 50,
            "    PREDICTION SUMMARY (COMPLETE)    ",
            "=" * 50,
            f"Total Queries Processed: {total}",
            f"  - Successful Queries:  {ok}",
            f"  - Failed Queries:      {failed}",
        ]
        if names:
            text.append(f"\nFailed Queries: {', '.join(names)}")
        text.append("=" * 50 + "\n")
        with open(os.path.join(out_dir, RUN_SUMMARY), "w", encoding="utf-8") as fh:
            fh.write("\n".join(text))
        done.append(RUN_SUMMARY)
    dumps = [r.get("query_set") for r in records]
    if dumps and all(d is not None for d in dumps):
        union = {}
        for d in dumps:
            union.update(d["queries"])
        rank = {str(n): i for i, n in enumerate(order)}
        merged = {**dumps[-1], "queries": dict(sorted(union.items(), key=lambda kv: rank.get(str(kv[0]), len(rank))))}
        with open(os.path.join(out_dir, RUN_QUERY_SET), "w", encoding="utf-8") as fh:
            json.dump(merged, fh, indent=4, ensure_ascii=False)
        done.append(RUN_QUERY_SET)
    return done


def pass_expected(query_json: str, a) -> Optional[int]:
    from . import env as _env

    defaults = _env.openfold_cache({"OPENFOLD_CACHE": openfold_cache_default(resolve_checkpoint(a)[0])})[
        "user_runner_yml"
    ]
    return expected_structures(query_json, [defaults, *caller_yamls(getattr(a, "runner_yaml", None))], *row_counts(a))


def group_structures(out_dir: str, names) -> int:
    from . import manifest as _manifest

    return sum((_manifest.count_structures(os.path.join(out_dir, str(n))) or 0) for n in names)


def run_item_groups(a, groups: dict) -> int:
    """Run small and large queries in separate subprocesses and return the worst exit code."""
    import shutil
    import time
    from opt_core import process
    from . import inputs as _inputs

    passes = [(side, tuple(groups[side])) for side in ITEM_GROUP_ORDER if groups.get(side)]
    _err(modes.item_gate_line(groups, engaged_line=groups.get("line") or "resident"))
    tmp = tempfile.mkdtemp(prefix=f"{__package__}_items_")
    stem = os.path.splitext(os.path.basename(str(a.query_json)))[0] or "queries"
    environ = getattr(a, "_environ", None)
    rcs: List[int] = []
    rollups: List[dict] = []
    mark = lambda: (found := read_run_rollups(a.output_dir)["summary"]) and (
        found,
        os.stat(os.path.join(a.output_dir, RUN_SUMMARY)).st_mtime_ns,
    )  # noqa: E731
    try:
        for k, (side, names) in enumerate(passes, 1):
            before = mark()
            qj = os.path.join(tmp, f"{stem}.{side}.json")
            _inputs.dump(_inputs.subset(groups["query_set"], names), qj)
            # Run the small queries on one GPU, clearing multi-GPU variables that a one-GPU run rejects.
            alone = side == "below" and groups["line"] in modes.TP_LINES
            cmd = [sys.executable, "-m", __package__] + swap_query_json(a._argv, qj) + ["--n_gpu", "1"] * alone
            env = environ and {
                name: value
                for name, value in environ.items()
                if not (alone and re.match(r"OF3TP_|.*_OPT_N_GPU$", name))
            }
            expected = pass_expected(qj, a)
            _err(
                f"{modes.ITEM_GATE_NAME} pass {k}/{len(passes)} {side}: items={','.join(names)} "
                f"line={ITEM_GROUP_LINE[side] if side == 'below' else groups['line']} query_json={qj}"
            )
            t0 = time.time()
            rc = process.call(cmd, env=env)
            rc = rc if rc >= 0 else 128 - rc  # Report a signal kill as 128+N, like the shell.
            made = group_structures(a.output_dir, names)
            rollups.append(read_run_rollups(a.output_dir))
            # A pass that was killed or ran nothing writes no new summary, so fill one in.
            if len(passes) > 1 and (before or rc and k == 1) and before == mark():
                rollups[-1]["summary"] = (len(names), 0, len(names), list(names)) if rc else (0, 0, 0, [])
            eff = EXIT_FAIL if (rc == 0 and expected is not None and made < expected) else rc
            rcs.append(eff)
            _err(
                f"{modes.ITEM_GATE_NAME} pass {k}/{len(passes)} {side}: "
                f"rc={rc}{f' -> {eff} (incomplete)' if eff != rc else ''} wall_s={time.time() - t0:.1f} "
                f"structures={made}/{expected if expected is not None else '?'}"
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    restored = (
        merge_run_rollups(a.output_dir, rollups, list((groups["query_set"].get("queries") or {}).keys()))
        if len(rollups) == len(passes)
        else []
    )
    rc = worst_rc(rcs)
    _err(
        f"{modes.ITEM_GATE_NAME}: passes={len(rcs)} rc={rc} "
        f"({' '.join(f'{side}={r}' for (side, _), r in zip(passes, rcs))}) "
        f"rollups={','.join(restored) if restored else 'last-pass'}"
    )
    return rc


def run_the_rest(a, due, failed: set) -> None:
    """Predict, with new ranks, the queries that were left when a failure ended the old ones."""
    from opt_core import process
    from opt_core.of3_outputs import _stamp, half_written

    from . import inputs

    written = {path for path in due.written() if not half_written(path)}
    done = [name for name, paths in due.paths.items() if name not in failed and written >= {*paths}]
    left = [name for name in due.paths if name not in {*failed, *done, *due.finished}]
    seeds = due.count // len(due.paths) // due.samples
    good, bad = (seeds * len({*names} - {*due.finished}) for names in (done, failed))
    reports = [read_run_rollups(a.output_dir) | {"summary": (good + bad, good, bad, [*failed])}]
    with tempfile.TemporaryDirectory() as folder:
        argv = swap_query_json(a._argv, path := os.path.join(folder, "queries_left_by_ranks.json"))
        # Queries run from the shortest up, so after two failures in a row the others are unlikely to fit.
        if left and not good and os.path.basename(a.query_json) == os.path.basename(path):
            _err(f"WARNING: two queries in a row failed, so {len(left)} more were not tried. They count as failed.")
            reports.append(reports[0] | {"summary": (seeds * len(left), 0, seeds * len(left), left)})
        elif left and argv:
            _err("WARNING: the run stopped early. Starting again for the other queries, which repeats any MSA search.")
            inputs.dump(inputs.subset(inputs.load(a.query_json), left), path)
            before = _stamp(due.summary)
            process.call([sys.executable, "-m", __package__, *argv], env=a._environ)
            if _stamp(due.summary) == before:  # That run was cut short, so there is no whole summary to write.
                return
            reports.append(read_run_rollups(a.output_dir))
    merge_run_rollups(a.output_dir, reports, [*due.paths])


def tp_rank() -> Optional[int]:
    """Return the tensor-parallel rank from OF3TP_RANK, or None if unset."""
    r = (os.environ.get("OF3TP_RANK") or "").strip()
    return int(r) if r.isdigit() else None


def run_predict_inprocess(argv: List[str]) -> int:
    """Run upstream's `run_openfold predict` in this process and return its exit code."""
    import importlib

    entry = getattr(importlib.import_module("openfold3.run_openfold"), "cli")
    try:
        entry.main(args=["predict"] + list(argv), prog_name="run_openfold", standalone_mode=True)
    except SystemExit as e:
        return exit_code(e)
    return 0


def cmd_pred(a) -> int:
    import openfold3_ob0_opt
    from . import det as _det

    home = _home()
    mode = resolve_mode(a.mode)
    try:
        ckpt, ckpt_name = resolve_checkpoint(a)
    except ValueError as e:
        return _usage(str(e))
    if not ckpt and not ckpt_name:
        return _usage(
            "No checkpoint given: pass --ckpt, set OPENFOLD3_OB0_CKPT (see configs/h100.env) or "
            "give --inference-ckpt-name"
        )
    try:
        a.runner_yaml = resolve_runner_yaml(a.runner_yaml, home)
        apply_no_compile_flag(a)
        apply_graphs_cap_flag(a)
        apply_conf_dtype_flag(a)
        lv, el = route_options(a, mode)
        fix_ids = resolve_upstream_fix(a, home, "pred")
    except ValueError as e:
        return _usage(str(e))
    rank = tp_rank() if (mode == "big" and el in modes.TP_LINES) else None
    # Don't split a restarted run, since new processes would search again instead of taking over its MSAs.
    groups = item_gate_groups(a, mode, el) if rank is None and not restart.HANDED else None
    if rank is None and (mode == "off" or groups or el == "tp"):
        from opt_core.of3_scripts import in_a_script

        # --use-msa-server unblocks the MSA server only when given on this process's own command line.
        server_blocked = str(a.use_msa_server).lower() == "true" and "MODEL_OPT_SERVERS" not in os.environ
        if mode == "big" and modes.OF3O_HOOK in openfold3_ob0_opt.status().get("hooks", ()) and not server_blocked:
            _err(
                "NOTE big mode is already enabled, so all queries run in this process"
                + ", and this call's --n_gpu is ignored" * (el == "tp")
            )
            groups, el, a.n_gpu = None, "resident", 1
        elif in_a_script():
            from opt_core.of3_servers import OWN_SERVER, names_own_server
            from .env import openfold_cache

            advice = (
                "call openfold3.run_openfold.cli from the script, but not with the MSA server (see README.md)"
                if mode == "off"
                else "start the script with openfold3_ob0_opt.enable('big'), which uses one GPU"
                + ", and name the MSA server in MODEL_OPT_SERVERS" * server_blocked
            )
            _err(
                "WARNING: this call runs in new processes, so any changes that your script made to OpenFold3 or "
                f"PyTorch do not apply. To apply them, {advice}"
            )
            # Later passes read the yamls again, so keep them off the public MSA server even if a yaml changes.
            default = openfold_cache({"OPENFOLD_CACHE": openfold_cache_default(ckpt)})["user_runner_yml"]
            if hasattr(a, "_environ") and names_own_server(caller_yamls(a.runner_yaml), caller_yamls(default)):
                a._environ[OWN_SERVER] = "1"
    if groups is not None:
        return run_item_groups(a, groups)
    if ckpt_name:
        info = weights_by_name(ckpt_name, f"pred --mode {mode} --det {lv}")
    else:
        info, rc = weights_check(ckpt, home, what=f"pred --mode {mode} --det {lv}", refresh=WEIGHTS_REFRESH["pred"])
        if rc:
            return rc
    if rank is None:
        from . import templ_census

        templ_census.record_file(a.query_json, enabled=effective_use_templates(a) == "true")
    if mode == "off":
        return run_stock_subprocess(a, home, ckpt, a.query_json, ckpt_info=info, det=lv, upstream_fix=fix_ids)
    if (mode == "big" and el in modes.TP_LINES) and rank is None:
        from . import tp as _tp

        if a.runner_yaml:
            a.runner_yaml = row_yaml(home, modes.LINES[(mode, el)], runner_yaml=a.runner_yaml, mode=mode, det=lv)
        code = _tp.launch(
            a, home, ckpt, info, lv, modes.check_tp_world(a.n_gpu), (EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE)
        )
        return EXIT_FAIL if _tp.kept_incomplete(a) and code in (EXIT_OK, EXIT_TEMPLATES_DROPPED) else code
    ln = modes.effective_line(mode, el, os.environ, query_tokens(a.query_json))
    what = f"pred --mode {mode}"
    # Tensor-parallel ranks take the runner yaml that the launcher already composed.
    yml = row_yaml(home, ln, runner_yaml=a.runner_yaml, mode=mode, det=lv, as_given=rank is not None)
    if a.runner_yaml:
        a.runner_yaml, a.runner_yaml_composed = yml, True
    # Skip the CUDA graph check under `exact`, since upstream's sampler never uses DeepSpeed attention.
    msg = line_yaml_check(home, None if mode == "exact" else ln, yml, what)
    if msg:
        return _usage(msg)
    refused = ds4sci_stack_check(home, yml, what)
    if refused:
        _err(refused)
        return EXIT_NOT_ACTIVE
    cache = openfold_cache_default(ckpt)
    if cache:
        os.environ["OPENFOLD_CACHE"] = cache
    n_tokens = a.n_tokens
    if lv:
        applied = _det.apply_inprocess(lv, graphed=modes.graphed_call(mode, el, n_tokens))
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _err("det: " + json.dumps(applied, default=str))
    try:
        rep = openfold3_ob0_opt.enable(mode, strict=True, n_tokens=n_tokens, n_gpu=a.n_gpu)
    except openfold3_ob0_opt.ActivationError:
        return EXIT_NOT_ACTIVE
    argv = stock_argv(a, home, ckpt, a.query_json, ln)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _err(f"pred{'' if rank is None else f' (tp rank {rank})'}: run_openfold predict {' '.join(argv)}")
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _err(protocol_line(argv[argv.index("--runner-yaml") + 1], argv))
    if not yaml_ds4sci_off(yml):  # Fail early if the DS4Sci op is installed but can't be loaded.
        from .stack import DS4SCI_NOT_LOADED, ds4sci_load

        ok, detail = ds4sci_load()
        if not ok:
            _err(
                f"NOT ACTIVE: {DS4SCI_NOT_LOADED}: {detail} (runner yaml {os.path.relpath(yml, home)}). Use an "
                "environment with the prebuilt evoformer_attn op, or turn off use_deepspeed_evo_attention."
            )
            return EXIT_NOT_ACTIVE
        _err(f"DS4SCI evoformer_attn op loaded: {detail}")
    if rank is not None and el in modes.TP_LINES:
        _err(f"[openfold3_ob0-opt tp rank {rank}] {modes.replicated_sync_policy(el, lv)}")
    if apply_upstream_fix(fix_ids, home, what) is None:
        return EXIT_NOT_ACTIVE
    due = structures_due(argv)
    try:
        rc = run_predict_inprocess(argv)
    except Exception as error:
        from .stack import instances

        if not instances():  # Some kernels are set up before the model is built.
            restart.check(error)
        raise
    # Some optimizations show as active only after a prediction, so skip checking them if
    # `skip_existing` left nothing to predict.
    if due.finished and due.finished == [*due.paths]:
        rep = dict(rep, levers_requested=[], levers=[])
    if rank is not None:
        from . import tp as _tp

        _err(f"[openfold3_ob0-opt tp rank {rank}] {_tp.allocator_peak_line()}")
    yml = argv[argv.index("--runner-yaml") + 1]
    expected = due.count if not rank else None  # Only rank 0 writes predictions.
    extra = dict(DS4SCI_STACK)
    if rank is not None and el == "tp":
        from .tp_rowpair import schedule_record

        extra["tp_schedule"] = schedule_record()
    return gated_manifest(
        a.output_dir,
        rep,
        f"pred --mode {mode}" + (f" (tp rank {rank})" if rank is not None else ""),
        rc,
        expected,
        structures=due.written(),
        allow_template_drop=getattr(a, "allow_template_drop", False),
        command="pred",
        argv=argv,
        checkpoint=info,
        runner_yaml=yml,
        det=lv,
        extra=extra or None,
        upstream_fix=fix_ids,
    )


def cmd_check(a) -> int:
    from . import stack

    mode = resolve_mode(a.mode)
    try:
        apply_no_compile_flag(a)
        apply_graphs_cap_flag(a)
        apply_conf_dtype_flag(a)
        route_options(a, mode)
    except ValueError as e:
        return _usage(str(e))
    environ = None
    if a.line in modes.TP_LINES:
        environ = {**os.environ, "OF3TP_RANK": "0", "OF3TP_WORLD": str(modes.check_tp_world(a.n_gpu))}
    rep = stack.activate(mode, dry_run=True, environ=environ, n_tokens=a.n_tokens, n_gpu=a.n_gpu)
    from . import det as _det

    home = _home()
    try:
        a.runner_yaml = resolve_runner_yaml(a.runner_yaml, home)
    except ValueError as e:
        return _usage(str(e))
    ln = None if mode == "off" else modes.LINES.get((mode, a.line))
    yml = row_yaml(home, ln, runner_yaml=a.runner_yaml, mode=mode, det=_det.level(a.det))
    msg = line_yaml_check(home, None if mode == "exact" else ln, yml, f"check --mode {mode}")
    if msg:
        return _usage(msg)
    refused = ds4sci_stack_check(home, yml, f"check --mode {mode}")
    if refused:
        rep = dict(rep, stack_refused=refused)
        _err(refused)
    ckpt = _ckpt(a.ckpt)
    if ckpt:
        info, wrc = weights_check(ckpt, home, what=f"check --mode {mode}", refresh=WEIGHTS_REFRESH["check"])
        if wrc != EXIT_OK:
            return wrc
        rep = dict(rep, checkpoint=info)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1, default=str)
            fh.write("\n")
    if refused:
        return EXIT_NOT_ACTIVE
    if mode == "off":
        return EXIT_OK
    from .report import DRY_RUN_OK

    if rep.get("reason") == DRY_RUN_OK:
        from opt_core.report import gpu_label

        _err(f"Check finished. GPU: {gpu_label(rep.get('gpu'))}")
    return EXIT_OK if rep.get("reason") == DRY_RUN_OK else EXIT_NOT_ACTIVE


def warm_argv(
    home: str, ckpt: str, query: str, out_dir: str, line: Optional[modes.Line] = None, mode: Optional[str] = None
) -> List[str]:
    if mode is None:
        mode = (
            next((mk for (mk, lk), ln in modes.LINES.items() if ln is line), None)
            if line is not None
            else modes.DEFAULT_MODE
        )
    return predict_argv(ckpt, query, out_dir, row_yaml(home, line, mode=mode), **WARM_KNOBS)


def cmd_warm(a) -> int:
    import openfold3_ob0_opt
    from . import warm as _warm

    home = _home()
    mode = resolve_mode(a.mode)
    if mode == "off":
        return _usage("warm is not supported with --mode off")
    apply_no_compile_flag(a)
    ckpt = _ckpt(a.ckpt)
    if not ckpt:
        return _usage("No checkpoint given: pass --ckpt or set OPENFOLD3_OB0_CKPT")
    try:
        fix_ids = resolve_upstream_fix(a, home, "warm")
    except ValueError as e:
        return _usage(str(e))
    info, rc = weights_check(ckpt, home, what=f"warm --mode {mode}", refresh=WEIGHTS_REFRESH["warm"])
    if rc:
        return rc
    out = os.path.abspath(a.out)
    ln = modes.LINES[(mode, modes.line_for(mode))]
    wy = row_yaml(home, ln, mode=mode)
    msg = line_yaml_check(home, ln, wy, f"warm --mode {mode}")
    if msg:
        return _usage(msg)
    refused = ds4sci_stack_check(home, wy, f"warm --mode {mode}")
    if refused:
        _err(refused)
        return EXIT_NOT_ACTIVE
    try:
        tilings = _warm.tilings_of(a.tiling)
    except ValueError as e:
        return _usage(str(e))
    q = _warm.public_query(home, os.path.join(out, "query"), ",".join(tilings))
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _err(
            f"WARM input=1BRS tilings={','.join(tilings)} "
            f"n_tokens={','.join(str(_warm.tiling_tokens(t)) for t in tilings)} queries={len(tilings)} "
            "(run in turn by one process)"
        )
    else:
        _err("Warming up with a test input. Ignore its scores.")
    try:
        rep = openfold3_ob0_opt.enable(mode, strict=True)
    except openfold3_ob0_opt.ActivationError:
        return EXIT_NOT_ACTIVE
    pred_out = os.path.join(out, "pred")
    argv = warm_argv(home, ckpt, q, pred_out, ln, mode=mode)
    if apply_upstream_fix(fix_ids, home, f"warm --mode {mode}") is None:
        return EXIT_NOT_ACTIVE
    due = structures_due(argv)
    rc = run_predict_inprocess(argv)
    yml = argv[argv.index("--runner-yaml") + 1]
    expected = due.count
    return gated_manifest(
        pred_out,
        rep,
        f"warm --mode {mode}",
        rc,
        expected,
        structures=due.written(),
        command="warm",
        argv=argv,
        checkpoint=info,
        runner_yaml=yml,
        det=0,
        upstream_fix=fix_ids,
    )


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    if any(
        word.startswith("--use-m") and not word.startswith("--use-msa-server")
        for word in (x.replace("_", "-") for x in argv)
    ):
        # The MSA server check matches only the full spelling.
        ap.error("spell out --use-msa-server in full, because true sends your sequences to a server")
    a = ap.parse_args(argv)
    # Saved so `run_item_groups` can rerun this command for each group.
    a._argv, a._environ = list(argv), dict(os.environ)
    try:
        return {"pred": cmd_pred, "check": cmd_check, "warm": cmd_warm}[a.cmd](a)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else EXIT_USAGE
    except UnnamedRoute as e:
        _err(f"NOT ACTIVE: {e}")
        return EXIT_NOT_ACTIVE
    except ValueError as e:
        return _usage(str(e))
