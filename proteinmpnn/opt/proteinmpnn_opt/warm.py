"""Run one `design` pass on upstream's example inputs to check that a mode works.

Outputs go to a temporary directory, which is deleted unless `keep` is set.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from typing import Optional, Sequence

from . import manifest, modes, report, stack

EXAMPLES = os.path.join("inputs", "PDB_monomers", "pdbs")  # Relative to MPNN_DIR.
# Upstream command-line options for the `design` pass.
WARM_STOCK_ARGS = [
    "--num_seq_per_target", "1", "--batch_size", "1", "--sampling_temp", "0.1", "--seed", "37",
    "--backbone_noise", "0.0", "--save_score", "1", "--save_probs", "1", "--omit_AAs", "X", "--model_name", "v_48_020",
]


def example_input(variant: str) -> str:
    mdir = stack.mpnn_dir() or ""
    p = os.path.join(mdir, EXAMPLES)
    if not os.path.isdir(p):
        raise FileNotFoundError(
            f"example inputs not found: {p}. Set {stack.ENV_MPNN_DIR} to a complete ProteinMPNN clone "
            f"(it is currently {mdir!r})"
        )
    return p


def run(
    mode: str,
    variant: str,
    keep: bool = False,
    allow_partial: bool = False,
    opt_out: Sequence[str] = (),
    bb_batch: Optional[int] = None,
) -> dict:
    """Run `design` once on the example inputs and return a summary of the result."""
    from . import cli

    variant = modes.check_variant(variant)
    out = tempfile.mkdtemp(prefix=f"proteinmpnn_opt_warm_{variant}_{mode}_")
    t0 = time.time()
    argv = ["--mode", mode, "--variant", variant, "--input", example_input(variant), "--out", out]
    if allow_partial:
        argv.append("--allow-partial")
    for name in opt_out:
        argv += [modes.OPT_OUTS[name], "0"]
    if bb_batch is not None:
        argv += ["--bb_batch", str(bb_batch)]
    argv += WARM_STOCK_ARGS
    rc = cli.cmd_design(argv)
    wall = time.time() - t0
    n_fa = len([f for f in os.listdir(os.path.join(out, "seqs"))]) if os.path.isdir(os.path.join(out, "seqs")) else 0
    if rc == 0 and n_fa > 0:  # `design` can succeed without the optimizations, but `warm` should fail then.
        ran = manifest.read(out)
        if not ran["active"] or (ran["partial"] and not ran["allow_partial"]):
            rc = report.EXIT_NOT_ACTIVE
    res = {
        "status": "PASS" if rc == 0 and n_fa > 0 else "FAIL",
        "rc": rc,
        "wall_s": round(wall, 1),
        "n_fa": n_fa,
        "out": out,
        "mode": mode,
        "variant": variant,
        "manifest": os.path.join(out, manifest.FILENAME),
    }
    if not keep:
        shutil.rmtree(out, ignore_errors=True)
        res["out"] = None
        res["manifest"] = None
    return res


def summary_line(res: dict) -> str:
    return (
        f"{report.PREFIX} WARM {res['status']} mode={res['mode']} variant={res['variant']} rc={res['rc']} "
        f"wall={res['wall_s']}s fa_files={res['n_fa']}" + (f" out={res['out']}" if res.get("out") else "")
    )
