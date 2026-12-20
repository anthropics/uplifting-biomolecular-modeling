"""Command line for the Proteina-Complexa kit.

    complexa-opt design --out <dir> [--mode off|exact|fast|big] [--input <entry>] [-- <complexa generate args>]
    complexa-opt check [--mode M]

Arguments after `--` are passed unchanged to `complexa generate` after the kit's own, so they
take precedence.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import List, Optional

from . import ActivationError, modes, report, settings as _settings, stack


class _Parser(argparse.ArgumentParser):
    """Argument parser that prints errors as one line and exits 2."""

    def error(self, message):
        report.emit(report.usage_refused(message))
        raise SystemExit(report.EXIT_USAGE)


def _parser() -> argparse.ArgumentParser:
    p = _Parser(
        prog="complexa-opt",
        description="Faster binder generation with Proteina-Complexa.",
        epilog="Set MODEL_OPT_VERBOSE=1 to print detailed status lines.",
    )
    sub = p.add_subparsers(dest="command", parser_class=_Parser)
    d = sub.add_parser("design", help="generate binders")
    d.add_argument(
        "--mode",
        default=None,
        help=(
            "fast (fastest, with small numerical differences), exact (a smaller speedup, but matches off), big "
            f"(uses less GPU memory) or off (runs the original code). Default: ${modes.ENV_MODE} if set, "
            f"otherwise {modes.DEFAULT_MODE}"
        ),
    )
    d.add_argument(
        "--input",
        default=None,
        help=(
            "JSON or YAML file with one target, in the format of Proteina-Complexa's targets_dict.yaml. Its "
            "target_path can be relative to this file. Without --input, the target comes from "
            "++generation.task_name=NAME or the config file"
        ),
    )
    d.add_argument(
        "--out",
        required=True,
        help=(
            "output folder for the designs (in inference/), logs and a run summary (opt_manifest.json). "
            "Proteina-Complexa runs in this folder, so use absolute paths in overrides"
        ),
    )
    d.add_argument(
        "overrides",
        nargs="*",
        help=(
            "arguments after -- are passed unchanged to 'complexa generate', for example: -- ++run_name=r1 "
            f"++{_settings.NSAMPLES_KEY}=32 ++seed=5 ++generation.dataloader.batch_size=32 (defaults: "
            "nsamples 4, seed 5, batch_size 16)"
        ),
    )
    c = sub.add_parser(
        "check", help="check the installation, the sizes of the weight files and the GPU, without loading the model"
    )
    c.add_argument("--mode", default=None, help="the mode to check (same choices and default as for design)")
    return p


def _resolve_mode(value: Optional[str]) -> str:
    """Resolve the mode, or exit 2 if unknown or conflicting."""
    try:
        return modes.resolve(value)
    except modes.ModeError as e:
        report.emit(report.usage_refused(str(e)))
        raise SystemExit(report.EXIT_USAGE)


def cmd_check(a) -> int:
    mode = _resolve_mode(a.mode)
    route = modes.route_of(mode)
    cp = stack.check_pins()
    pins = stack.pins()
    reasons: List[str] = []
    bad, detail = cp.check_upstream(pins)
    reasons += bad
    cbad, cdetail = cp.check_configs(pins, detail.get("checkout"))
    reasons += cbad
    try:
        w = stack.weights_gate()
        wlabel = "sizes-only" if w["pinned"] else "UNPINNED"
        reasons += w["bad"]
        report.emit(w["line"])
    except ActivationError as e:
        w, wlabel = None, "none"
        reasons.append(str(e))
    try:
        cs = stack.console_script()["path"]
    except ActivationError as e:
        cs = "none"
        reasons.append(str(e))
    g = stack.gpu()
    if not g.get("name"):
        report.emit(f"{report.PREFIX} WARNING: couldn't find a GPU with nvidia-smi. 'design' needs an NVIDIA GPU.")
    if (af2 := os.environ.get("AF2_DIR")) and not any(
        glob.glob(folder + "*_multimer_v3.npz", root_dir=af2) for folder in ("", "params/")
    ):
        report.emit(
            f"{report.PREFIX} WARNING: couldn't find AlphaFold-Multimer v3 weights in AF2_DIR ({af2}). 'design' needs "
            "them unless you skip scoring. See README.md to download them."
        )
    tg = stack.target_gate(g)
    from opt_core.report import gpu_label

    fields = dict(
        mode=mode,
        route=route,
        upstream=(
            f"{detail.get('version')}@{(detail.get('commit') or 'nogit')[:8]}" if detail.get("version") else "none"
        ),
        dirty=(detail.get("dirty") if detail.get("dirty") is not None else "none"),
        complexa=cs,
        weights=wlabel,
        gpu=gpu_label(g),
        target=(tg.details or {}).get("target") or "none",
        match={True: "yes", False: "no", None: "none"}[tg.details["match"]],
    )
    if route == "kit":  # Optimizations load through a hook in upstream's interpreter, so check it is installed.
        from . import stock_design

        env, _removed = stock_design.clean_env(export={modes.ENV_MODE: mode}, keep_kit_paths=True)
        probe = stack.hook_probe(env, cwd=stack.tree_home())
        fields.update(
            levers=",".join(modes.levers_of(mode)),
            hook=("armed" if probe.get("finder_armed") else ("loaded" if probe.get("autoload_loaded") else "missing")),
            pth=probe.get("pth") or "none",
        )
        if not probe.get("finder_armed"):
            reasons.append(
                f"the kit's startup hook ({stack.PTH_FILE}) isn't active in {probe.get('python')}. Run 'bash run.sh "
                "install' in that environment"
            )
    ok = not reasons
    fields["ok"] = ok
    if reasons:
        fields["reason"] = "; ".join(reasons)
    report.emit(report.dry_run_line(**fields))
    if not ok:
        report.emit(report.refused("setup check failed: " + "; ".join(reasons), mode))
        return report.EXIT_NOT_ACTIVE
    return report.EXIT_OK


def cmd_design(a) -> int:
    mode = _resolve_mode(a.mode)
    from . import inputs as _inputs, kit_design, stock_design

    route = kit_design if modes.route_of(mode) == "kit" else stock_design
    try:
        rec = route.run(mode=mode, out_dir=a.out, input_path=a.input, overrides=a.overrides)
    except _inputs.InputError as e:
        report.emit(report.usage_refused(str(e)))
        return report.EXIT_USAGE
    except (ActivationError, stock_design.StockError) as e:
        report.emit(report.refused(str(e), mode))
        return report.EXIT_NOT_ACTIVE
    return int(rec["exit_code"])


def _is_override(tok: str, before: str) -> bool:
    """Return True if `tok` is a Hydra override such as `key=value`, `++key=value` or `~key`."""
    return (
        bool(tok)
        and not tok.startswith("-")
        and (tok.startswith(("+", "~")) or ("=" in tok and before not in ("--out", "--input")))
    )


def split_overrides(argv: List[str]) -> List[str]:
    """Move Hydra overrides found before `--` to just after it, keeping their order."""
    head = argv[: argv.index("--")] if "--" in argv else list(argv)
    tail = argv[argv.index("--") + 1 :] if "--" in argv else []
    pairs = list(zip(head, ["", *head]))
    moved = [t for t, before in pairs if _is_override(t, before)]
    if not moved:
        return list(argv)
    return [t for t, before in pairs if not _is_override(t, before)] + ["--"] + moved + tail


def main(argv: Optional[List[str]] = None) -> int:
    argv = split_overrides(list(sys.argv[1:] if argv is None else argv))
    p = _parser()
    try:
        a = p.parse_args(argv)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else report.EXIT_USAGE
    if a.command == "design":
        return cmd_design(a)
    if a.command == "check":
        return cmd_check(a)
    report.emit(report.usage_refused("no command given. Use 'complexa-opt design' or 'complexa-opt check'"))
    return report.EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
