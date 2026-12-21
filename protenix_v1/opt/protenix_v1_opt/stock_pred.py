"""Run upstream `protenix pred` for mode `off`, after checking that no optimizations are loaded.

`--det` installs deterministic patches after the check passes.
"""

from __future__ import annotations

import json
import os
import site
import sys
from pathlib import Path

from opt_core import stock_proof as SP

PREFIX = "[protenix-v1-opt stock]"
MODULE = "protenix_v1_opt.stock_pred"
# Must match PINS.json stock_environment.must_be_absent_prefixes.
FORBIDDEN_PREFIXES = ("PROTENIX_V1_OPT", "PTX_", "FPF_", "INFOPT_", "PROTENIX_DET_SCATTER")
# Kit module name prefixes that must not be loaded.
KIT_MODULES = (
    "levers_ptx1", "ptx1_", "fpf_trimul_v4", "infopt_graphs", "dit_hoist",
    "fastln_prebuilt", "lnl_fused", "flash_triattn", "apb_ptx1",
    "trunk2_ptx1", "protenix_fpf_msa", "ditfast_ptx1", "protenix_fpf_ditfast",
)
DET_FLAG = "--det"


def command(python: str, *, proof_json: str, kit_dirs, stock_args, det: bool) -> list:
    """Build the command that runs this module in a subprocess."""
    cmd = SP.stock_command(
        python,
        MODULE,
        proof_json=proof_json,
        env_absent=FORBIDDEN_PREFIXES,
        kit_dirs=list(kit_dirs),
        args=list(stock_args),
        module_prefixes=KIT_MODULES,
    )
    # Drop `-s` if Protenix or this kit is installed in user site-packages.
    if site.ENABLE_USER_SITE and any(Path(site.getusersitepackages()).glob("protenix*")):
        cmd.remove("-s")
    if det:
        cmd.insert(cmd.index("--proof-json"), DET_FLAG)
    return cmd


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    own, _ = SP.split_argv(argv)
    det = DET_FLAG in own
    if det:
        argv.remove(DET_FLAG)
    opts, stock_args = SP.parse_stock_argv(argv, prog=f"python -s -m {MODULE}")
    proof = SP.env_proof(env_absent=opts.env_absent, kit_dirs=opts.kit_dirs, module_prefixes=opts.module_prefixes)
    proof["det"] = None
    if det and proof["ok"]:
        from protenix_v1_opt import det as D

        try:
            proof["det"] = D.install()
        except Exception as e:
            proof["ok"] = False
            proof["det"] = {"installed": False, "reason": repr(e)}
    SP.write_proof(opts.proof_json, proof)
    if not proof["ok"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(f"{PREFIX} PROOF {json.dumps(proof, sort_keys=True, default=str)}", file=sys.stderr, flush=True)
    else:
        print(f"{PREFIX} Running with --mode off.", file=sys.stderr, flush=True)
    if not proof["ok"]:
        why = (
            SP.violations_sentence(proof)
            if proof.get("det") is None or (proof["det"] or {}).get("installed", True)
            else f"failed to set up deterministic mode: {proof['det'].get('reason')}"
        )
        print(f"{PREFIX} NOT STOCK: {why}. Nothing was run.", file=sys.stderr, flush=True)
        return SP.EXIT_NOT_STOCK
    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 11:
        os.environ["LAYERNORM_TYPE"] = "torch"
        print(
            f"{PREFIX} NOTE the fused LayerNorm may not run on this GPU, so the original code runs "
            "with LAYERNORM_TYPE=torch",
            file=sys.stderr,
            flush=True,
        )
    from runner.batch_inference import protenix_cli
    from protenix_v1_opt import phase as PH

    proof["phase"] = PH.install(PREFIX)
    from protenix_v1_opt import fused_norm, same_names

    fused_norm.guard()
    same_names.install(sys.modules["runner.inference"])
    from protenix_v1_opt import remote_msa

    why = remote_msa.install(os.environ)
    if why:
        print(f"{PREFIX} NOT ACTIVE: {why}. Nothing was run.", file=sys.stderr, flush=True)
        return SP.EXIT_NOT_STOCK
    SP.write_proof(opts.proof_json, proof)
    rc = 0
    try:
        protenix_cli.main(args=["pred"] + list(stock_args), prog_name="protenix", standalone_mode=False)
    except SystemExit as e:
        rc = int(e.code or 0) if isinstance(e.code, int) or e.code is None else 1
    proof.update(SP.after_call_check(opts.kit_dirs, opts.module_prefixes, lever_modules=("levers_ptx1",)))
    SP.write_proof(opts.proof_json, proof)
    if (
        not proof["after_ok"]
        and (
            not det
            or proof["lever_modules_imported"]
            or set(proof["kit_modules_loaded_after"])
            - {"protenix.utils.det_segment_reduce", "protenix.utils.scatter_utils"}
        )
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        print(
            f"{PREFIX} AFTER kit_modules_loaded_after={','.join(proof['kit_modules_loaded_after']) or 'none'} "
            f"lever_modules_imported={','.join(proof['lever_modules_imported']) or 'none'} "
            f"after_ok={proof['after_ok']}",
            file=sys.stderr,
            flush=True,
        )
    return rc


if __name__ == "__main__":
    sys.exit(main())
