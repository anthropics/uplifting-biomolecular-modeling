"""Run upstream Caliby design in mode `off` and record the environment it ran in."""

from __future__ import annotations

import json
import os
import sys
from typing import List, Optional

from .stack import core_gate

core_gate()  # Check the opt_core version before anything imports it.

from . import ActivationError, enable, manifest, stack  # noqa: E402
from . import activate as _activate  # noqa: E402
from . import report as _report  # noqa: E402
from .design_run import run_writer  # noqa: E402
from .report import EXIT_NOT_ACTIVE  # noqa: E402

PROOF_NAME = "stock_env_proof.json"


def prove() -> dict:
    """Return environment details that show whether kit code can affect this process."""
    proof = stack.stock_env_proof()
    proof["tqdm_disable"] = os.environ.get("TQDM_DISABLE")
    proof["sys_flags"] = {"no_user_site": bool(sys.flags.no_user_site), "argv0": sys.argv[0]}
    proof["kit_dirs_on_sys_path"] = [p for p in sys.path if os.sep + "opt" + os.sep + "forward" + os.sep in p]
    return proof


def write_proof(out_dir: str, proof: dict) -> str:
    path = os.path.join(out_dir, PROOF_NAME)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(proof, fh, indent=1)
    return path


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m caliby_opt.stock_design")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("writer_args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    wargs = list(a.writer_args)
    if wargs and wargs[0] == "--":
        wargs = wargs[1:]
    os.makedirs(a.out_dir, exist_ok=True)
    proof = prove()
    try:
        rep = enable("off", a.variant, ckpt=a.model_name)
    except ActivationError as e:
        proof["verdict"] = f"REFUSED: {e}"
        write_proof(a.out_dir, proof)
        manifest.write(
            a.out_dir, None, command="design", argv=sys.argv, exit_code=EXIT_NOT_ACTIVE, extra={"reason": str(e)}
        )
        return EXIT_NOT_ACTIVE
    proof["tree_digest"] = rep.get("tree_digest")
    proof["tree_state"] = rep.get("tree_state")
    proof["verdict"] = "STOCK"
    write_proof(a.out_dir, proof)
    _report.exit_owned()
    manifest.write(a.out_dir, rep, command="design", argv=sys.argv, settings={"writer_args": wargs})
    rc = run_writer(wargs)
    done = _activate.completion(rep)
    rc = _activate.modules_exit(rc, done, EXIT_NOT_ACTIVE)  # Fail if the kit replaced any upstream module.
    manifest.update(a.out_dir, exit_code=rc, modules_state=done["modules_state"], modules_wrong=done["modules_wrong"])
    return rc


if __name__ == "__main__":
    sys.exit(main())
