"""Design protein sequences with Caliby. See README.md for examples.

Exit codes: 0 success, 1 failure or missing designs, 2 invalid arguments, 3 a setup check failed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import List, Optional, Tuple

from . import (
    __version__,
    inputs as _inputs,
    manifest,
    modes,
    report as _report,
    settings as _settings,
    stack,
    warm as _warm,
)
from .report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE

PROG = stack.TAG


class CliError(Exception):
    def __init__(self, msg: str, code: int = EXIT_USAGE):
        super().__init__(msg)
        self.code = code


def _variant_from(a) -> str:
    v = (getattr(a, "variant", None) or os.environ.get(stack.ENV_VARIANT) or modes.DEFAULT_VARIANT).strip().lower()
    if v not in modes.VARIANTS:
        raise CliError(f"unknown variant {v!r} (expected {'|'.join(modes.VARIANTS)})", EXIT_USAGE)
    return v


def _mode_variant(a) -> Tuple[str, str]:
    """Resolve (mode, variant) from flags or the environment, raising CliError if invalid."""
    v = _variant_from(a)
    m = (getattr(a, "mode", None) or os.environ.get(stack.ENV_MODE) or modes.default_mode(v)).strip().lower()
    why = modes.mode_refusal(m, v)
    if why:
        raise CliError(why, EXIT_USAGE)
    return m, v


def _child_env(mode: str, variant: str, row_env: dict) -> dict:
    """Build the child environment, replacing the caller's optimization settings with the mode's."""
    from opt_core.process import child_env

    export = {stack.ENV_TREE: stack.tree_home()}
    if mode != "off":
        export.update({stack.ENV_MODE: mode, stack.ENV_VARIANT: variant, **row_env})
    env = child_env(os.environ, strip_prefixes=stack.STOCK_ABSENT_PREFIXES, export=export)
    # Keep a Caliby clone in the current folder from shadowing the installed package.
    env.setdefault("PYTHONSAFEPATH", "1")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def _run_child(argv: List[str], env: dict) -> int:
    """Run a child process and return its exit code."""
    from opt_core.process import sigterm_on_parent_exit

    proc = subprocess.Popen(argv, env=env, start_new_session=True, preexec_fn=sigterm_on_parent_exit())
    try:
        return proc.wait()
    except KeyboardInterrupt:
        import signal

        os.killpg(proc.pid, signal.SIGTERM)
        raise


def designs_written(timing: Optional[dict]) -> int:
    """Return `n_designs` from timing.json, or 0 if it is absent."""
    return int((timing or {}).get("n_designs") or 0)


def designs_wanted(files: List[str], n_seqs: int, timing: Optional[dict]) -> int:
    """Return the requested design count, from timing.json if available.

    This keeps the count consistent with designs_written() if another run overwrote the file.
    """
    timing = timing or {}
    return timing.get("n_inputs", len(files)) * int(
        timing["options"].get("num_seqs_per_pdb", 1) if "options" in timing else n_seqs
    )


def incomplete(files: List[str], n_seqs: int, timing: Optional[dict]) -> Optional[str]:
    """Return "<got>/<want>" if fewer designs were written than requested, else None."""
    want = designs_wanted(files, n_seqs, timing)
    got = designs_written(timing)
    return f"{got}/{want}" if got < want else None


def usage_refusal(variant: str, knobs: dict) -> Optional[str]:
    """Return an error message if the options are invalid, else None."""
    if knobs.get("pos_constraint_csv") == "":
        return "--pos_constraint_csv needs a file name."
    only = _settings.ensemble_only_given(knobs)
    if only and variant != _settings.ENSEMBLE_VARIANT:
        return f"{', '.join(only)} can only be used with --variant ensemble32."
    return None


def run_design(
    mode: str,
    variant: str,
    files: List[str],
    out_dir: str,
    *,
    seed: Optional[int] = None,
    det: int = 0,
    command: str = "design",
    **knobs,
) -> int:
    """Run one design job in a child process and return the command's exit code.

    `knobs` are upstream keyword arguments, where None means not given.
    """
    knobs = {k: v for k, v in knobs.items() if v is not None}
    cw = int(knobs.get("clean_workers") or 1)  # Upstream's default.
    try:
        res = modes.resolve(mode, variant, cw)
    except ValueError as e:
        raise CliError(str(e), EXIT_USAGE)
    why = usage_refusal(variant, knobs)
    if why:
        raise CliError(why, EXIT_USAGE)
    if det and seed is None:
        raise CliError('--det 1 needs --seed.', EXIT_USAGE)
    if os.path.isfile("caliby/api.py"):
        _report.say(
            f"{_report.PREFIX} WARNING: The current directory contains a copy of Caliby. The installed version will "
            "run instead, so any edits to that copy are ignored."
        )
    out_dir = _inputs.absolute(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    if switches := stack.kit_switches_in():
        _report.say(f"{_report.PREFIX} NOTE: These environment variables are reset for the run: {' '.join(switches)}")
    listing = None
    if sum(map(len, files)) > 500_000:  # Avoid argv length limits for long file lists.
        listing = tempfile.NamedTemporaryFile(buffering=0)
        listing.write(json.dumps(files).encode())
    wargs = _settings.writer_args(
        variant, [f"@{listing.name}"] if listing else files, out_dir, seed=seed, det=det, **knobs
    )
    sdesc = _settings.describe(variant, seed=seed, det=det, **knobs)
    t0 = time.time()
    if mode == "off":
        argv = [
            sys.executable, "-m", "caliby_opt.stock_design", "--variant", variant,
            "--model_name", sdesc["model_name"], "--out_dir", out_dir, "--",
        ] + wargs
        env = _child_env("off", variant, {})
    else:
        argv = [
            sys.executable, "-m", "caliby_opt.design_run", "--mode", mode, "--variant", variant,
            "--clean_workers", str(cw), "--model_name", sdesc["model_name"], "--out_dir", out_dir,
        ]
        argv += ["--"] + wargs
        env = _child_env(mode, variant, res.env)
    rc = _run_child(argv, env)
    timing = None
    tpath = os.path.join(out_dir, "timing.json")
    if os.path.isfile(tpath):
        with open(tpath, encoding="utf-8") as fh:
            timing = json.load(fh)
    short = incomplete(files, sdesc["num_seqs_per_pdb"], timing) if rc == EXIT_OK else None
    if short:
        _report.say(f'{_report.PREFIX} incomplete: {short} designs were written.')
        rc = EXIT_FAIL
    manifest.update(
        out_dir,
        command=command,
        exit_code=rc,
        settings=sdesc,
        timing=timing,
        incomplete=short,
        wall_s=round(time.time() - t0, 1),
        parent_argv=sys.argv,
        inputs=files,
    )
    ran = "off" if (mode, variant) in modes.RUNS_AS_OFF else mode
    _report.say(
        f"{_report.PREFIX} {command} mode={ran} variant={variant} rc={rc} out={out_dir} "
        f"designs={timing.get('n_designs') if timing else None} wall={round(time.time() - t0, 1)}s"
    )
    return rc


def cmd_design(a) -> int:
    mode, variant = _mode_variant(a)
    try:
        files = _inputs.resolve(a.input)
    except (FileNotFoundError, ValueError) as e:
        raise CliError(f"--input: {e}", EXIT_USAGE)
    knobs = {k: getattr(a, k, None) for k in list(_settings.PASS_THROUGH) + list(_settings.ENSEMBLE_ONLY)}
    return run_design(mode, variant, files, a.out_dir, seed=a.seed, det=a.det, **knobs)


def cmd_warm(a) -> int:
    mode, variant = _mode_variant(a)
    return _warm.run(mode, variant, run_design, out_dir=a.out_dir, keep=a.keep)


def cmd_check(a) -> int:
    """Report whether the mode can be enabled on this machine, without running a design."""
    mode, variant = _mode_variant(a)
    from . import activate

    env = _child_env(mode, variant, {})
    _, stripped = stack.strip_env(dict(os.environ))
    rep = activate.check(mode, variant, a.clean_workers, need_gpu=not a.no_gpu, env=env, ckpt=a.model_name)
    rep["stripped_from_caller_env"] = stripped
    rep["table"] = {k: v for k, v in modes.table().items()}
    if a.json:
        print(json.dumps(rep, indent=1, default=str))
    else:
        print(_report.check_line(rep))
        if rep.get("switches"):
            print(f"  Optimizations: {_report.words(_report.in_use(rep))}")
        if stripped:
            print('  Environment variables that are reset for the run: ' + " ".join(stripped))
    return EXIT_OK if not rep.get("would_refuse") else EXIT_NOT_ACTIVE


def _bool_word(s: str) -> bool:
    v = str(s).strip().lower()
    if v in ("true", "1", "yes"):
        return True
    if v in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true|false, got {s!r}")


class _WarnIfRepeated(argparse.Action):
    def __call__(self, parser, namespace, value, option_string=None):
        if getattr(namespace, self.dest) not in (None, value):
            _report.say(
                f"{_report.PREFIX} WARNING: --{self.dest} was given more than once, so "
                f"{getattr(namespace, self.dest)!r} is ignored. Pass it once, with the values combined."
            )
        setattr(namespace, self.dest, value)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=PROG, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"caliby_opt {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    def common(p):
        p.add_argument(
            "--mode",
            default=None,
            help=(
                "'fast' is faster than the original Caliby, with small numerical differences. 'exact' is faster with "
                "the same outputs, but only with --variant ensemble32; otherwise it runs as 'off'. 'off' runs the "
                f"original Caliby. Default: ${stack.ENV_MODE} if set, otherwise {modes.DEFAULT_MODE}."
            ),
        )
        p.add_argument(
            "--variant",
            default=None,
            help=(
                "'single' designs on the input structure. 'ensemble32' designs on the input plus conformers "
                f"generated from it. Default: ${stack.ENV_VARIANT} if set, otherwise {modes.DEFAULT_VARIANT}."
            ),
        )

    d = sub.add_parser("design", help='Design sequences for PDB or CIF structures.')
    common(d)
    d.add_argument(
        "--input",
        nargs="+",
        action="extend",
        required=True,
        help='PDB or CIF files, directories of them, or .txt or .list files with one path per line.',
    )
    d.add_argument("--out_dir", required=True, help='Output directory.')
    d.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            'Random seed. Without it, --variant single gives new designs on each run, but ensemble32 gives the '
            'same designs every time.'
        ),
    )
    d.add_argument(
        "--det",
        type=int,
        default=0,
        choices=(0, 1),
        help="Set to 1 to make cuDNN deterministic, as Caliby's own scripts do (default: 0). This needs --seed.",
    )
    d.add_argument(
        "--model_name",
        default=None,
        help=(
            f"Caliby model name or path to a .ckpt file (default: {_settings.DEFAULT_MODEL_NAME}). 'run.sh install "
            "--weights DIR' downloads caliby, soluble_caliby and soluble_caliby_v1."
        ),
    )
    d.add_argument("--device", default=None, help='Torch device (default: cuda if available, otherwise cpu).')
    d.add_argument(
        "--sampling_cfg_path", default=None, help="Sampling YAML config to use instead of Caliby's inference.yaml."
    )
    d.add_argument(
        "--num_seqs_per_pdb",
        type=int,
        default=None,
        help=f'Sequences to design per structure (default: {_settings.DEFAULT_NUM_SEQS_PER_PDB}).',
    )
    d.add_argument("--batch_size", type=int, default=None, help='Structures to design per batch (default: 4).')
    d.add_argument(
        "--omit_aas",
        action=_WarnIfRepeated,
        default=None,
        help='Amino acids to exclude, as comma-separated one-letter codes, e.g. C or C,G.',
    )
    d.add_argument("--temperature", type=float, default=None, help='Potts sampling temperature (default: 0.01).')
    d.add_argument("--num_workers", type=int, default=None, help='Data loading workers (default: 2).')
    d.add_argument(
        "--verbose", type=_bool_word, default=None, metavar="true|false", help='Print constraint info (default: true).'
    )
    d.add_argument(
        "--sampling_overrides",
        nargs="+",
        action="extend",
        default=None,
        metavar="KEY=VALUE",
        help='Overrides for the sampling config, e.g. potts_sampling_cfg.potts_sweeps=200.',
    )
    d.add_argument(
        "--pos_constraint_csv",
        action=_WarnIfRepeated,
        default=None,
        help=(
            'CSV of positional constraints, with a pdb_key column and any of fixed_pos_seq, fixed_pos_scn, '
            'fixed_pos_override_seq, pos_restrict_aatype and symmetry_pos (default: design all positions).'
        ),
    )
    d.add_argument(
        "--clean_workers", type=int, default=None, help='Workers for cleaning the input structures (default: 1).'
    )
    d.add_argument(
        "--num_samples_per_pdb",
        type=int,
        default=None,
        help='ensemble32 only. Conformers to generate per structure (default: 32).',
    )
    d.add_argument(
        "--pp_batch_size",
        type=int,
        default=None,
        help='ensemble32 only. Conformers per Protpardelle-1c batch (default: 8).',
    )
    d.add_argument(
        "--sampling_yaml_path",
        default=None,
        help="ensemble32 only. Protpardelle-1c sampling YAML config (default: Caliby's partial diffusion config).",
    )
    d.add_argument(
        "--max_num_conformers",
        type=int,
        default=None,
        help=(
            'ensemble32 only. Maximum structures per ensemble, counting the input structure if '
            'it is included (default: 32).'
        ),
    )
    d.add_argument(
        "--include_primary_conformer",
        type=_bool_word,
        default=None,
        metavar="true|false",
        help='ensemble32 only. Include the input structure as the first structure in the ensemble (default: true).',
    )
    d.add_argument(
        "--use_primary_res_type",
        type=_bool_word,
        default=None,
        metavar="true|false",
        help="ensemble32 only. Use the first structure's residue types for the whole ensemble (default: true).",
    )
    d.set_defaults(func=cmd_design)

    c = sub.add_parser("check", help='Check your setup without running the model.')
    common(c)
    c.add_argument("--clean_workers", type=int, default=None, help='Same as for the design command.')
    c.add_argument(
        "--model_name",
        default=None,
        help=f'Model whose weights to look for in $MODEL_PARAMS_DIR (default: {_settings.DEFAULT_MODEL_NAME}).',
    )
    c.add_argument("--json", action="store_true", help='Print the full report as JSON.')
    c.add_argument("--no-gpu", action="store_true", help='Skip the GPU check and do not import torch.')
    c.set_defaults(func=cmd_check)

    w = sub.add_parser("warm", help='Compile the GPU kernels ahead of time by designing one small example.')
    common(w)
    w.add_argument(
        "--out_dir",
        default=None,
        help='Save the outputs here (default: a temporary directory that is deleted if the run succeeds).',
    )
    w.add_argument("--keep", action="store_true", help='Keep the temporary directory.')
    w.set_defaults(func=cmd_warm)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if not a.cmd:
        ap.print_help()
        return EXIT_USAGE
    try:
        return a.func(a)
    except CliError as e:
        _report.say(f"{_report.PREFIX} {'NOT ACTIVE: ' if e.code == EXIT_NOT_ACTIVE else ''}{e}")
        return e.code
    except KeyboardInterrupt:
        return 130
