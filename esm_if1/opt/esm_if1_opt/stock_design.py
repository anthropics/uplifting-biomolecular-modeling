"""Run upstream's example script in mode `off` after checking that the environment is clean.

Usage:
    python -m esm_if1_opt.stock_design --proof-json PATH --env-absent PREFIXES --kit-dirs DIRS -- SCRIPT [ARGS...]
"""

import contextlib
import os
import sys
import types
from pathlib import Path

from opt_core import stock_proof as _proof

# Importing TAG before the environment check is safe, since the package __init__ imports no opt_core or sibling modules.
from . import TAG

PREFIX = "[" + TAG + "]"
DATA_PATH_ENV = (
    "TORCH_HOME",
    "ESM_IF1_TIMING_JSONL",
    "MODEL_OPT",
    "MODEL_OPT_STATE",
    "ESM_IF1_WEIGHTS",
    "CUDA_VISIBLE_DEVICES",
    "PYTORCH_CUDA_ALLOC_CONF",
)


def env_clean_line(proof):
    if not proof.get("ok"):
        return (
            "%s ERROR: cannot run the original script because optimization code or settings are active in this "
            "Python process. Turn them off and try again. Details: %s" % (PREFIX, _proof.violations_sentence(proof))
        )
    return "%s ENV-CLEAN ok (no optimizations are loaded: %s torch_preloaded=%s; variables set: %s)" % (
        PREFIX,
        _proof.clean_sentence(proof),
        proof["torch_loaded_before_proof"],
        ",".join(proof.get("present") or []) or "none",
    )


def main(argv=None):
    opts, script_argv = _proof.parse_stock_argv(
        sys.argv[1:] if argv is None else argv, prog="python -m esm_if1_opt.stock_design"
    )
    # Exclude torch from the check, since user startup code may import it.
    proof = _proof.env_proof(
        env_absent=opts.env_absent,
        kit_dirs=opts.kit_dirs,
        module_prefixes=opts.module_prefixes,
        det_exception=opts.det_exception,
        modules={name: module for name, module in sys.modules.items() if name != "torch"},
    )
    proof["torch_loaded_before_proof"] = "torch" in sys.modules
    proof["present"] = sorted(k for k in os.environ if k in DATA_PATH_ENV)
    proof["sys_path"] = [e for e in sys.path[1:] if e]
    from . import lines

    try:
        _proof.write_proof(opts.proof_json, proof)
    except OSError as error:  # Writing may fail if another user owns the output file.
        lines.warn_once(f"continuing without saving the environment check ({error})")
    if not proof["ok"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(env_clean_line(proof) + "\n")
    sys.stderr.flush()
    if not proof["ok"]:
        return _proof.EXIT_NOT_STOCK
    from . import upstream_fix

    fixes, script_argv = upstream_fix.split_argv(script_argv)
    if fixes:
        upstream_fix.apply_files(fixes)
    if not script_argv or not os.path.isfile(script_argv[0]):
        sys.stderr.write(
            "%s stock_design: the first argument after -- must be the path to sample_sequences.py (got %r)\n"
            % (PREFIX, script_argv[:1])
        )
        return 2
    sys.argv = list(script_argv)
    sys.path.insert(0, os.path.dirname(script_argv[0]))
    # Avoid runpy, which can lose writes to files the script leaves open.
    # Register `__mp_main__` too, since multiprocessing looks up the main module under that name.
    script = sys.modules["__main__"] = sys.modules["__mp_main__"] = types.ModuleType("__main__")
    script.__file__ = script_argv[0]
    exec(compile(Path(script_argv[0]).read_bytes(), script_argv[0], "exec"), vars(script))
    with contextlib.suppress(ValueError):  # The script may close stdout.
        sys.stdout.flush()
    lines.Clocks("stock").finish(batch=1, inference_mode=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
