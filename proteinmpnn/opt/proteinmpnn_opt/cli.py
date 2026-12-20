"""Command-line interface for proteinmpnn-opt.

Usage:
    proteinmpnn-opt design --mode off|exact --input PATH --out DIR [options]
    proteinmpnn-opt check --mode exact [options]
    proteinmpnn-opt warm --mode exact [options]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

from . import ActivationError
from . import (
    inputs as _inputs,
    kit_run,
    manifest,
    modes,
    outputs as _outputs,
    report,
    settings as _settings,
    stack,
    stock_run,
    upstream,
    warm,
)

PROG = "proteinmpnn-opt"
USAGE = """\
Usage:
  proteinmpnn-opt design --mode exact|off --input PATH --out DIR [options]
      Design sequences. PATH is a folder of PDB files, a parsed .jsonl file or a single PDB file.
      Accepts the options of protein_mpnn_run.py, including --pdb_path, --jsonl_path and --out_folder.
  proteinmpnn-opt check --mode exact [options]
      Check the GPU, the ProteinMPNN clone and the weights without running the model.
  proteinmpnn-opt warm --mode exact [options]
      Test your setup with a small design run on ProteinMPNN's example inputs.

Run 'proteinmpnn-opt <command> --help' to see the options for a command.
"""
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = (
    report.EXIT_OK,
    report.EXIT_FAIL,
    report.EXIT_USAGE,
    report.EXIT_NOT_ACTIVE,
)


class CliError(Exception):
    def __init__(self, msg: str, code: int = EXIT_USAGE):
        super().__init__(msg)
        self.code = code


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", default=None, help=f"{'|'.join(modes.MODES)} (required unless $PROTEINMPNN_OPT is set). "
                                               "'exact' is faster and gives the same results for the same nonzero --seed; 'off' runs the original ProteinMPNN (design only)")
    p.add_argument("--variant", default=None, help=f"model weights, {'|'.join(modes.VARIANTS)} (default: $PROTEINMPNN_VARIANT if set, otherwise {modes.DEFAULT_VARIANT}). "
                                                  "For design, --use_soluble_model and --path_to_model_weights override this")
    p.add_argument("--bb_batch", type=_whole, default=None, metavar="K",
                   help="max number of backbones per batch in exact mode (default: 16). "
                        "Smaller batches are slower but use less GPU memory. It doesn't change the results")
    p.add_argument("--det", type=int, choices=(0, 1), default=0, help="has no effect. For reproducible results, use a nonzero --seed")


def _whole(text: str) -> int:
    """Parse a positive integer for argparse."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more (got {n})")
    return n


def _opt_out_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--hybrid_gemm", type=int, choices=(0, 1), default=1,
                   help="in exact mode, 1 (default) batches matrix multiplications if a test on your GPU shows that the results "
                        "don't change; 0 turns this off, which can be slower")


def _opt_out(a: argparse.Namespace) -> List[str]:
    """Return the optimizations disabled on the command line, such as `--hybrid_gemm 0`."""
    return [name for name, flag in modes.OPT_OUTS.items() if getattr(a, flag.lstrip("-"), 1) == 0]


def _allow_partial_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--allow-partial", action="store_true",
                   help="use exact mode even if some optimizations can't run, e.g. on a CPU "
                        f"(same as setting {stack.ENV_ALLOW_PARTIAL}=1)")


def _allow_partial(a: argparse.Namespace) -> bool:
    return bool(a.allow_partial) or stack.allow_partial_env()


def _fold_evidence(rep: dict, res: modes.Resolution, ev: dict) -> None:
    """Merge the worker's per-optimization record into the activation report."""
    dropped = set(rep.get("levers_unavailable") or []) | set(ev["dropped"])
    rep["levers_fallback"] = [l for l in res.levers if l in ev["dropped"] or l in ev["gated"]]
    rep["levers_unobserved"] = list(ev["unobserved"])
    rep["gated"] = dict(ev["gated"])
    rep["partial"] = [l for l in res.levers if l in dropped]
    rep["levers_applied"] = [l for l in res.levers if l not in dropped and l not in ev["gated"]]
    if ev["detection"]:
        rep["partial_detection"] = ev["detection"]
        rep["evidence_missing"] = res.route == "worker"


def _mode_variant(a) -> tuple:
    try:
        return stack.resolve_mode_and_variant(a.mode, a.variant)
    except modes.UnsupportedMode as e:
        raise CliError(str(e), EXIT_NOT_ACTIVE) from e
    except (ActivationError, modes.ModeError) as e:
        raise CliError(str(e)) from e


def cmd_design(argv: List[str], echo: bool = True) -> int:
    p = argparse.ArgumentParser(
        prog=f"{PROG} design",
        allow_abbrev=False,
        description="Design sequences with ProteinMPNN.",
        epilog=(
            "All other options of protein_mpnn_run.py also work, with the same names and defaults, e.g. --seed, "
            "--num_seq_per_target, --batch_size, --sampling_temp, --omit_AAs, --omit_AA_jsonl, --bias_AA_jsonl, "
            "--bias_by_res_jsonl, --pssm_jsonl, --model_name, --save_score and --save_probs. A few run without the "
            "speedup: --ca_only, --score_only, --conditional_probs_only, --unconditional_probs_only, "
            "--tied_positions_jsonl and --backbone_noise above 0."
        ),
    )
    _common(p)
    p.add_argument("--jsonl_path", default=None, help="path to a .jsonl file of parsed PDBs, as written by helper_scripts/parse_multiple_chains.py")
    p.add_argument("--pdb_path", default=None, help="path to a single PDB file. Use --pdb_path_chains to choose the chains to design (--chain_id_jsonl is ignored)")
    p.add_argument("--input", default=None, help="path to a folder of PDB files, a parsed .jsonl file or a single PDB file (instead of --jsonl_path or --pdb_path)")
    p.add_argument("--out_folder", default=None, help="path to the output folder, where seqs/, scores/ and probs/ are written")
    p.add_argument("--out", default=None, help="same as --out_folder (use only one of them)")
    p.add_argument("--chain_id_jsonl", default=None, help="path to a dictionary of which chains to design and which to keep fixed: "
                                                         "{name: [[designed chains], [fixed chains]]} (default: design all chains)")
    p.add_argument("--fixed_positions_jsonl", default=None, help="path to a dictionary with fixed positions")
    _opt_out_arg(p)
    _allow_partial_arg(p)
    # Unrecognized arguments belong to upstream's command line.
    a, stock_args = p.parse_known_args(list(map(_settings.in_full, argv)))
    a.pdb_path = a.pdb_path or None
    if a.pdb_path and a.jsonl_path:
        report.log_note("--jsonl_path is ignored because --pdb_path was given")
    a.jsonl_path = None if a.pdb_path else a.jsonl_path  # Upstream ignores --jsonl_path when --pdb_path is given.
    a.input = _given_once(
        a,
        (("--jsonl_path", "jsonl_path"), ("--pdb_path", "pdb_path"), ("--input", "input")),
        "an input. Use --pdb_path for a PDB file, --jsonl_path for a parsed .jsonl file, or --input for either of "
        "those or a folder of PDB files",
    )
    a.out = _given_once(
        a, (("--out_folder", "out_folder"), ("--out", "out")), "an output folder. Use --out_folder or --out"
    )
    if a.jsonl_path and Path(a.input).is_fifo():  # Piped input is read repeatedly, so copy it.
        os.makedirs(a.out, exist_ok=True)
        copy = tempfile.NamedTemporaryFile(suffix=".tmp.jsonl", dir=a.out)
        Path(copy.name).write_bytes(Path(a.input).read_bytes())
        a.input = copy.name
    if a.jsonl_path is None and _inputs.lacks_pdb_extension(a.input):
        # Upstream cuts four characters off the name, so give it a copy that ends in .pdb.
        os.makedirs(a.out, exist_ok=True)
        with tempfile.TemporaryDirectory(suffix=".tmp", dir=a.out) as folder:
            a.input = shutil.copyfile(a.input, os.path.join(folder, os.path.basename(a.input) + ".pdb"))
            return run_design(a, stock_args, echo=echo)
    try:
        kind = _inputs.classify(a.input)
    except _inputs.InputError as e:  # Exit 1 for an unreadable input.
        raise CliError(str(e), EXIT_FAIL) from e
    if a.jsonl_path is not None and kind != "parsed":
        raise CliError(
            f"--jsonl_path {a.jsonl_path} is not a parsed .jsonl file. Use --input for a folder of PDB files, or "
            "--pdb_path for a single PDB file"
        )
    if a.pdb_path is not None and kind != "pdb":
        raise CliError(
            f"--pdb_path {a.pdb_path} is not a PDB file. Use --jsonl_path for a parsed .jsonl file, or --input "
            "for a folder of PDB files"
        )
    if a.jsonl_path is None and kind == "parsed" and not a.input.endswith((".jsonl", ".json")):
        raise CliError(
            f"unrecognized input: {a.input}. Use a .pdb file, a parsed .jsonl file or a folder of .pdb files", EXIT_FAIL
        )
    return run_design(a, stock_args, echo=echo)


def _given_once(a: argparse.Namespace, spellings, what: str) -> str:
    """Require exactly one of several equivalent flags and return its value."""
    got = [(flag, getattr(a, attr)) for flag, attr in spellings if getattr(a, attr) is not None]
    if len(got) != 1:
        raise CliError(
            (
                f"design needs {what}"
                if not got
                else f"{' and '.join(f for f, _ in got)} can't be used together. Use only one of them"
            )
        )
    return str(got[0][1])


def _ignored_options(a: argparse.Namespace, pairs: list) -> List[str]:
    """Return warnings for chain or jsonl options that upstream would ignore."""
    given = {"--chain_id_jsonl": a.chain_id_jsonl, "--fixed_positions_jsonl": a.fixed_positions_jsonl, **dict(pairs)}
    notes = [
        report.NOT_A_FILE_NOTE_FMT % (flag, _inputs.absolute(path))
        for flag, path in given.items()
        if flag.endswith("_jsonl") and path and not os.path.isfile(path)
    ]
    if a.chain_id_jsonl and _inputs.classify(a.input) == "pdb":
        notes.append(report.CHAIN_ID_UNREAD_NOTE_FMT % a.chain_id_jsonl)
    if (
        given.get("--pdb_path_chains")
        and _inputs.classify(a.input) != "pdb"
        and not _settings.chains_for_each_file(pairs, a.input, a.chain_id_jsonl)
    ):
        notes.append(report.PDB_CHAINS_UNREAD_NOTE)
    return notes


def _upstream_variant(rep: dict) -> Optional[str]:
    """Return the variant of the weights that load, if they are upstream's."""
    if not (weights := rep.get("weights")):
        return None
    name = weights["pinned"] or os.path.relpath(os.path.realpath(weights["file"]), os.path.realpath(rep["mpnn_dir"]))
    found = re.fullmatch(r"(vanilla|soluble)_model_weights/v_48_0\d\d\.pt", name)
    return found and found[1]


def run_design(a: argparse.Namespace, stock_args: List[str], echo: bool = True) -> int:
    """Run one design pass from parsed `design` arguments."""
    mode, variant = _mode_variant(a)
    allow_partial = _allow_partial(a)
    opt_out = _opt_out(a)
    bb_batch = getattr(a, "bb_batch", None)
    if bb_batch is not None and mode == "off":
        try:
            # Mode `off` has no backbone batching, so this rejects `--bb_batch`.
            modes.resolve(mode, variant, bb_batch=bb_batch)
        except modes.ModeError as e:
            raise CliError(str(e)) from e
    t0 = time.time()
    try:
        pairs = _settings.parse(stock_args, variant)  # Validates the options for upstream's command line.
        model_name = _settings.model_name(pairs, variant)
        # The weights file is hashed later by the pin check.
        weights_file = _settings.weights_path(pairs, variant, stack.mpnn_dir())
        checked = pairs
        # An edited protein_mpnn_run.py may accept other options, so check only those that could give empty results.
        if mode != "off" and (script := stack.edited_run_script()):
            given = dict(_settings.edited_counts(script) + pairs)
            checked = [
                (f, v)
                for f, v in given.items()
                if f in ("--num_seq_per_target", "--batch_size") or (f == "--sampling_temp" and not v.strip())
            ]
        # Options that `exact` mode can't handle.
        refused = _settings.worker_refuses(checked, variant) if mode != "off" else []
        designs = _settings.designs_per_target(pairs, variant)
        max_length = _settings.whole_number(pairs, variant, "--max_length")
        folder = next(
            (flag.lstrip("-") for flag in _settings.OTHER_PASSES if _settings.whole_number(pairs, variant, flag)),
            "seqs",
        )
    except _settings.SettingsError as e:
        raise CliError(str(e)) from e
    except _inputs.InputError as e:
        raise CliError(str(e), EXIT_FAIL) from e
    # With these options, upstream's script runs instead.
    unsupported = [entry for entry in refused if entry[1].startswith("--")]
    refused = [entry for entry in refused if entry not in unsupported]
    rep: Optional[dict] = None
    # Upstream's weight options override the variant.
    label = (
        "custom"
        if dict(pairs).get("--path_to_model_weights")
        else "soluble"
        if "--use_soluble_model" in dict(pairs)
        else variant
    )
    stats: dict = {"mode": mode, "variant": label}
    rc = EXIT_FAIL
    try:
        if refused:
            rep = {
                "active": False,
                "mode": mode,
                "variant": variant,
                "stock_args": list(stock_args),
                "refused": [token for token, _ in refused],
                "reason": _settings.refusal_reason(mode, refused),
            }
            report.log_activation({**rep, "dry_run": False})
            manifest.write(
                a.out,
                rep,
                command="design",
                argv=sys.argv[1:],
                exit_code=EXIT_NOT_ACTIVE,
                stock_args=stock_args,
                extra={"refused": rep["refused"]},
            )
            rc = EXIT_NOT_ACTIVE
            return rc
        no_result = _inputs.without_result(a.input, max_length)
        changed = stack.users_code(parser_too=os.path.isdir(a.input))
        # Record output mtimes, since upstream may skip a PDB longer than --max_length.
        own = [Path(a.out, folder, Path(a.input).name[:-4] + end) for end in (".fa", ".npz", "_pdb.npz")]
        # Edited code may use other names.
        results = lambda: Path(a.out, folder).glob("*") if changed else filter(os.path.lexists, own)
        times = lambda: {f: f.lstat().st_mtime_ns for f in results()}
        earlier = times() if "--max_length" in dict(pairs) and _inputs.classify(a.input) == "pdb" else None
        warnings = _ignored_options(a, pairs)
        notes = [
            n
            for n in (
                report.designs_note(designs),
                report.NO_RESULT_NOTE_FMT % (len(no_result), no_result[0]) if no_result else None,
                *warnings,
            )
            if n
        ]
        for n in notes:
            report.log_note(n)
        extra = {"designs_per_target": designs, "notes": notes}
        not_served = report.CHANGED_FMT % changed[0] if changed else _settings.refusal_reason(mode, unsupported)
        if mode != "off" and not not_served:
            rep = stack.enable(
                mode,
                variant,
                model_name=model_name,
                opt_out=opt_out,
                weights_file=weights_file,
                bb_batch=bb_batch,
                allow_partial=True,
            )
            if rep["partial"] and not allow_partial:
                not_served = f"{mode} mode found no GPU. If you have one, check nvidia-smi and CUDA_VISIBLE_DEVICES"
        if mode != "off" and not not_served:
            rep["variant"] = stats["variant"] = _upstream_variant(rep) or label
            rep["stock_args"] = list(stock_args)
            rep["allow_partial"] = allow_partial
            report.log_activation(rep)
            res = modes.resolve(mode, variant, opt_out=opt_out, bb_batch=bb_batch)
            with contextlib.redirect_stdout(
                None if _settings.whole_number(pairs, variant, "--suppress_print") else sys.stdout
            ):
                rec = kit_run.run(
                    res,
                    a.input,
                    a.out,
                    stock_args,
                    chain_id_jsonl=a.chain_id_jsonl,
                    fixed_positions_jsonl=a.fixed_positions_jsonl,
                    echo=echo,
                )
            kit_rec = {
                "lines": rec.get("lines"),
                "worker_record": rec.get("worker_record"),
                "commands": [
                    {k: v for k, v in c.items() if k not in ("lines", "worker_record")} for c in rec["commands"]
                ],
            }
            if rec.get("lowmem"):
                kit_rec["lowmem"] = rec["lowmem"]
            wr = rec.get("worker_record") or {}
            if isinstance(wr.get("hybrid_gemm_probe"), dict):
                rep["probe"] = dict(
                    rep.get("probe") or {},
                    worker=wr["hybrid_gemm_probe"],
                    verdict=kit_run.probe_word(wr["hybrid_gemm_probe"]),
                )
            elif (rep.get("probe") or {}).get("requested"):
                rep["probe"] = dict(rep["probe"], verdict="unobserved")
            not_served = "".join(rec["lines"].get("not_served", ()))
            if wr.get("refused"):  # The worker stopped before designing anything.
                not_served = (
                    f"{mode} mode failed a startup test because {wr['fused_draw_probe']['verdict'].partition('-> ')[2]}"
                )
            else:  # Check each requested optimization against the worker's end-of-run record.
                _fold_evidence(rep, res, kit_run.lever_evidence(res, rec.get("worker_record")))
            if rec["rc"] and "out_of_memory" in rec["lines"]:
                not_served = f"{mode} mode ran out of GPU memory, so the run was restarted. Try a smaller --bb_batch"
            elif cause := kit_run.crash(rec):
                not_served = f"{mode} mode crashed ({cause}), so the run was restarted"
            if not not_served and not 0 <= (seed := _settings.whole_number(pairs, variant, "--seed")) < 2**32:
                warnings.append(f"--seed {seed} is a fixed seed that only {mode} mode accepts. Use 0 for a random seed")
            if rec.get("site_hook") and not not_served:
                warnings.append(
                    f"{mode} mode may ignore any changes that {rec['site_hook']} makes to PyTorch. If your results "
                    "depend on them, use --mode off"
                )
        if (
            mode != "off"
            and (dict(pairs).get("--pdb_path_chains") or "").isspace()
            and _inputs.classify(a.input) == "pdb"
        ):
            if not_served:  # Upstream would write empty sequences.
                raise CliError("--pdb_path_chains names no chain. Leave it out to design all chains")
            warnings.append("--pdb_path_chains names no chain, so all chains were designed")
        if mode == "off" or not_served:
            rep = stack.activate("off", variant, dry_run=True, model_name=model_name, weights_file=weights_file)
            rep["mode"] = mode
            findings = rep["pins"].get("findings") or []
            only_weights = findings == [f"weights file not found: {weights_file}"]
            if only_weights and not dict(pairs).get("--path_to_model_weights") and stack.edited_run_script():
                line = f"weights UNCHECKED: {weights_file} is missing, but your script may load another file"
                rep["weights"].update(verdict="unchecked", line=line)
                findings, rep["reason"] = [], None
            rep["reason"] = rep.get("reason") or (
                "mode off runs the original ProteinMPNN"
                if mode == "off"
                else f"{not_served}. Running your clone's script instead"
            )
            rep["variant"] = stats["variant"] = _upstream_variant(rep) or label
            rep["stock_args"] = list(stock_args)
            report.log_activation({**rep, "active": False, "dry_run": False})
            if findings:
                raise CliError("setup check failed: " + "; ".join(findings), EXIT_NOT_ACTIVE)
            print(f"{report.PREFIX} {upstream.UNCHECKED}", file=sys.stderr, flush=True)
            # The script leaves empty files if it fails or designs nothing.
            names = _inputs.backbone_names(a.input) if mode != "off" and folder == "seqs" else set()
            with _outputs.back_up_emptied(a.out, names, no_result) as state:
                rec = stock_run.run(
                    variant,
                    a.input,
                    a.out,
                    stock_args,
                    chain_id_jsonl=a.chain_id_jsonl,
                    fixed_positions_jsonl=a.fixed_positions_jsonl,
                    echo=echo,
                )
                state["failed"] = rec["rc"] != 0 and not changed  # Edited code may split one input across runs.
            stack.mark_launched()
            kit_rec = None
            if mode != "off":
                warnings.append(f"{not_served}. This run used --mode off instead, with no speedup")
        rc = EXIT_OK if rec["rc"] == 0 else EXIT_FAIL
        listing = _outputs.listing(a.out, variant)
        counts = _outputs.counts(listing)
        n_in = rec.get("n_inputs")
        # The folder may also hold files from other runs.
        n_out = min(counts.get(folder, 0), (n_in or 0) - len(no_result))
        if earlier is not None and earlier == times():
            n_out = 0
        if rc == EXIT_OK and n_in and not counts.get(folder) and (script := stack.edited_run_script()):
            moved = f"/{folder}/" not in script or not Path(a.out, folder).is_dir()
            if moved and stock_run.saved_a_result(a.out):
                warnings.append(f"found no results in {Path(a.out, folder)}. Your script may save them elsewhere")
                n_out = n_in - len(no_result)
        # Incomplete when there are no inputs or fewer results than inputs.
        incomplete = f"{n_out}/{n_in}" if n_in == 0 or n_out < (n_in or 0) else None
        fell_to_cpu = not allow_partial and set(rep.get("partial") or ()) == set(modes.NEED_A_GPU)
        if fell_to_cpu:
            warnings.append(
                f"PyTorch can't use the GPU, so {mode} mode ran on the CPU, which is much slower. "
                "Check CUDA_VISIBLE_DEVICES, your driver and your PyTorch version"
            )
        # Without the worker's record, the optimizations can't be verified.
        if rc == EXIT_OK and rep.get("evidence_missing"):
            rc, rep["active"] = EXIT_NOT_ACTIVE, False
            rep["reason"] = (
                "the design process ended without reporting which optimizations ran, so don't use these results. "
                "Check its output for errors"
            )
            report.log_error(rep["reason"])
        elif rc == EXIT_OK and rep.get("partial") and not allow_partial and not fell_to_cpu:
            rc, rep["active"] = EXIT_NOT_ACTIVE, False
            rep["reason"] = f"some optimizations did not run: {','.join(rep['partial'])} ({report.partial_escape(rep)})"
        elif rc == EXIT_OK and incomplete:
            rc = EXIT_FAIL
            if n_in:
                report.log_error(f"results are missing for {n_in - n_out} of {n_in} backbone(s)")
        elif rc != EXIT_OK:
            child = rec["commands"][-1]
            what = "the PDB parser" if child["step"] == "parse" else "the design process"
            report.log_error(
                f"{what} ({os.path.basename(child['cmd'][1])}) failed with exit code "
                f"{child['rc']}. See any messages above"
            )
        if n_in == 0:
            report.log_note(
                "no backbones to design. In a folder, only *.pdb files are read. Backbones longer than "
                "--max_length are skipped"
            )
        for n in warnings:
            print(f"{report.PREFIX} WARNING: {n}", file=sys.stderr, flush=True)
        if rep.get("partial") and rec["rc"] == 0 and not rep.get("evidence_missing") and not fell_to_cpu:
            report.log_partial(rep)
        stats.update(
            {
                "route": rec["route"],
                "rc": rec["rc"],
                "inputs": n_in,
                **{f"n_{k}": v for k, v in counts.items()},
                "wall_s": round(rec["wall_s"], 1),
                "probe": (rep.get("probe") or {}).get("verdict") if (rep.get("probe") or {}).get("requested") else None,
                "partial": ",".join(rep["partial"]) if rep.get("partial") else None,
                "allow_partial": "yes" if rep.get("allow_partial") else None,
                "incomplete": incomplete,
                "exit": rc,
            }
        )
        manifest.write(
            a.out,
            rep,
            command="design",
            argv=sys.argv[1:],
            exit_code=rc,
            stock_args=stock_args,
            inputs={
                "path": _inputs.absolute(a.input),
                "n_items": n_in,
                "parsed": rec.get("parsed"),
                "assigned": rec.get("assigned"),
                "parser": rec.get("parser"),
                "order": rec.get("order"),
            },
            outputs={"counts": counts, "listing": listing},
            kit=kit_rec,
            stock=(
                {"env_proof": rec.get("env_proof"), "commands": rec.get("commands")}
                if rec["route"] == "stock"
                else None
            ),
            wall_s=time.time() - t0,
            extra={"incomplete": incomplete, **extra},
        )
    except (stock_run.StockError, kit_run.KitRunError, _inputs.InputError, _settings.SettingsError) as e:
        if os.path.isdir(a.out):  # Replace any earlier manifest, which would still report success.
            manifest.write(
                a.out,
                {"active": False, "mode": mode, "variant": variant, "reason": str(e)},
                command="design",
                argv=sys.argv[1:],
                exit_code=EXIT_FAIL,
                stock_args=stock_args,
            )
        raise CliError(str(e), EXIT_FAIL) from e
    except ActivationError as e:
        if a.out:
            manifest.write(
                a.out,
                {"active": False, "mode": mode, "variant": variant, "reason": str(e)},
                command="design",
                argv=sys.argv[1:],
                exit_code=EXIT_NOT_ACTIVE,
                stock_args=stock_args,
            )
        raise CliError(str(e), EXIT_NOT_ACTIVE) from e
    finally:
        report.log_exit_tally(stats if "rc" in stats else None)
    return rc


def cmd_check(argv: List[str]) -> int:
    p = argparse.ArgumentParser(
        prog=f"{PROG} check",
        allow_abbrev=False,
        description="Check the GPU, the ProteinMPNN clone and the weights without running the model.",
    )
    _common(p)
    _opt_out_arg(p)
    p.add_argument("--json", action="store_true", help="print the full report as JSON on stdout")
    a = p.parse_args(argv)
    mode, variant = _mode_variant(a)
    if mode == "off":
        raise CliError("check needs --mode exact. Only the design command supports --mode off")
    rep = stack.activate(mode, variant, dry_run=True, opt_out=_opt_out(a), bb_batch=a.bb_batch)
    for note in [
        *((rep.get("pins") or {}).get("notes") or []),
        upstream.UNCHECKED,
        *(report.CHANGED_FMT % path for path in stack.users_code()[:1]),
    ]:
        print(f"{report.PREFIX} check: {note}", file=sys.stderr, flush=True)
    report.log_activation(rep)
    if rep.get("partial") and not rep.get("reason"):
        report.log_partial(rep)
    if a.json:
        print(json.dumps(rep, indent=1, default=str))
    partial_refused = bool(rep.get("partial")) and not rep.get("allow_partial")
    return EXIT_OK if not rep.get("reason") and not partial_refused else EXIT_NOT_ACTIVE


def cmd_warm(argv: List[str]) -> int:
    p = argparse.ArgumentParser(
        prog=f"{PROG} warm",
        allow_abbrev=False,
        description="Test your setup with a small design run on ProteinMPNN's example inputs.",
    )
    _common(p)
    _opt_out_arg(p)
    p.add_argument("--keep", action="store_true", help="keep the temporary output folder instead of deleting it")
    p.add_argument("--json", action="store_true", help="print the result as JSON on stdout")
    _allow_partial_arg(p)
    a = p.parse_args(argv)
    mode, variant = _mode_variant(a)
    if mode == "off":
        raise CliError("warm needs --mode exact. Only the design command supports --mode off")
    try:
        res = warm.run(
            mode, variant, keep=a.keep, allow_partial=_allow_partial(a), opt_out=_opt_out(a), bb_batch=a.bb_batch
        )
    except FileNotFoundError as e:
        raise CliError(str(e), EXIT_NOT_ACTIVE) from e
    print(warm.summary_line(res), flush=True)
    if a.json:
        print(json.dumps(res, indent=1, default=str))
    return EXIT_OK if res["status"] == "PASS" else (EXIT_NOT_ACTIVE if res["rc"] == EXIT_NOT_ACTIVE else EXIT_FAIL)


COMMANDS = {"design": cmd_design, "check": cmd_check, "warm": cmd_warm}


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE, end="")
        return EXIT_OK if argv else EXIT_USAGE
    fn = COMMANDS.get(argv[0])
    if fn is None:
        print(f"{report.PREFIX} unknown command {argv[0]!r}\n{USAGE}", end="", file=sys.stderr)
        return EXIT_USAGE
    try:
        return fn(argv[1:])
    except CliError as e:
        report.log_error(str(e))
        return e.code
