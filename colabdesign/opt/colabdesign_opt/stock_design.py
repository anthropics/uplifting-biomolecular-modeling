"""Run BindCraft's binder design step as bindcraft.py does."""

from __future__ import annotations

import argparse
import os
import sys
import time

_LAUNCH = sys.modules.get("colabdesign_opt.launch")
T_START = getattr(_LAUNCH, "T_START", None) or time.perf_counter()
PINS_PATH = getattr(_LAUNCH, "PINS_PATH", None)
EXIT_REFUSED = 3


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="stock_design.py", description="Design one binder with BindCraft.")
    ap.add_argument("--starting-pdb", required=True, help="target PDB file (BindCraft's starting_pdb)")
    ap.add_argument("--chains", required=True, help="target chain(s), e.g. A or A,B (BindCraft's chains)")
    ap.add_argument("--binder-len", type=int, required=True, help="binder length in residues (a single number)")
    ap.add_argument(
        "--target-hotspot-residues",
        default=None,
        help="BindCraft's target_hotspot_residues, verbatim (e.g. 56 | 31,33,57 | A31,A33 | A1-10); absent = none",
    )
    ap.add_argument("--seed", type=int, default=0, help="the trajectory's seed (default 0)")
    ap.add_argument(
        "--params-dir",
        required=True,
        help="AlphaFold weights directory, containing params/params_model_*_multimer_v3.npz",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--binder-name",
        default="design",
        help="binder name; the trajectory is named <binder-name>_l<binder-len>_s<seed>",
    )
    ap.add_argument(
        "--advanced",
        default=None,
        help=(
            "BindCraft advanced settings file (default: "
            "stock/src/bindcraft/settings_advanced/default_4stage_multimer.json)"
        ),
    )
    ap.add_argument(
        "--filters",
        default=None,
        help="BindCraft filters file (default: stock/src/bindcraft/settings_filters/default_filters.json)",
    )
    ap.add_argument("--tree", default=None, help="path to the colabdesign/ directory (default: found automatically)")
    return ap.parse_args(argv)


def _tree(a) -> str:
    from colabdesign_opt import bindcraft

    if a.tree:
        return os.path.abspath(a.tree)
    t = bindcraft.tree_from_pins(PINS_PATH)
    if t:
        return t
    from colabdesign_opt import stack

    return stack.tree_home()


def main(argv=None) -> int:
    a = parse_args(argv)
    from colabdesign_opt import bindcraft, names, report, settings

    tree = _tree(a)
    os.makedirs(a.out, exist_ok=True)
    try:
        prep = bindcraft.prepare(
            tree,
            params_dir=a.params_dir,
            out_dir=a.out,
            binder_len=a.binder_len,
            seed=a.seed,
            tag=a.binder_name,
            advanced=a.advanced,
            filters=a.filters,
        )
    except (bindcraft.Refusal, settings.SettingsError) as e:
        report.log(f"REFUSED: {getattr(e, 'kind', 'settings')}: {e}")
        return EXIT_REFUSED
    # Log the settings just before the design call, to mark its start.
    report.log(report.settings_line(prep["settings"], prep["derived"], a.target_hotspot_residues))
    try:
        bindcraft.run_design(
            prep,
            target=a.starting_pdb,
            chain=a.chains,
            binder_len=a.binder_len,
            hotspot=a.target_hotspot_residues,
            seed=a.seed,
            out_dir=a.out,
            t_start=T_START,
            report=report,
            extra={"script_sha256": names.sha256_file(os.path.abspath(__file__))},
        )
    except (bindcraft.Refusal, settings.SettingsError) as e:
        report.log(f"REFUSED: {getattr(e, 'kind', 'settings')}: {e}")
        return EXIT_REFUSED
    return 0


if __name__ == "__main__":
    sys.exit(main())
