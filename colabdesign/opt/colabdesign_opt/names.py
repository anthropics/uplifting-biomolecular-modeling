"""Names shared across the package: modes, optimizations, paths and output files."""

import os

PREFIX = "[colabdesign-opt]"
TAG = "colabdesign-opt"

MODE_OFF, MODE_EXACT, MODE_FAST = "off", "exact", "fast"
MODE_NAMES = (MODE_OFF, MODE_EXACT, MODE_FAST)
KIT_ROUTE_MODES = (MODE_EXACT, MODE_FAST)
DEFAULT_MODE = MODE_FAST

(
    LEVER_COMPILECACHE, LEVER_LOWERCACHE, LEVER_PARCOMPILE, LEVER_HOIST_PREV, LEVER_NOSUB, LEVER_NOSUB_FN, LEVER_TRIMUL,
    LEVER_PALLAS, LEVER_TRIATT, LEVER_OPM_FOLD, LEVER_LN, LEVER_PROJ, LEVER_TRANSITION, LEVER_TXLA,
) = (
    "compilecache", "lowercache", "parcompile", "hoist_prev", "nosub", "nosub_fn", "trimul", "pallas", "triatt",
    "opm_fold", "ln", "proj", "transition", "txla",
)

# Mode suffix that disables optimizations, as in `fast-no-trimul`.
ABLATION_SEP = "-no-"
ABLATION_CLASS = "ablation"


def split_mode_word(word):
    """Split `fast-no-a-no-b` into ("fast", ("a", "b"))."""
    w = (word or "").strip().lower()
    if ABLATION_SEP not in w:
        return w, ()
    base, rest = w.split(ABLATION_SEP, 1)
    return base, tuple(rest.split(ABLATION_SEP))


BINDCRAFT_DIR = os.path.join("stock", "src", "bindcraft")
EXAMPLE_SETTINGS = os.path.join(BINDCRAFT_DIR, "settings_target", "PDL1.json")
EXAMPLE_DIR = os.path.join(BINDCRAFT_DIR, "example")
# Modules that must not be imported when running upstream.
KIT_MODULES = (
    "colabdesign_opt.levers",
    "colabdesign_opt.compilecache_jax",
    "colabdesign_opt.launchpad_parcompile",
    "colabdesign_opt.hoist_prev",
    "colabdesign_opt.nosub",
    "colabdesign_opt.nosub_fn",
    "colabdesign_opt.kernels.trimul_fused",
    "colabdesign_opt.kernels.provider",
    "colabdesign_opt.pallas",
    "colabdesign_opt.kernels.triatt_lever",
    "colabdesign_opt.kernels.layers_opm",
    "colabdesign_opt.kernels.layers_ln",
    "colabdesign_opt.kernels.proj_attn",
    "colabdesign_opt.kernels.layers_transition",
    "colabdesign_opt.kernels",
    "opt_core.kernels.pallas_attn_serve",
    "opt_core.jax_design.subbatch_policy",
    "colabdesign_opt.txla",
)
NEVER_LEVERED = ("stock_design.py", "stock_launch.py", "kit_launch.py")

DESIGN_PDB, DESIGN_FASTA, TRAJECTORY, RUN_LOG = "design.pdb", "design.fasta", "trajectory.jsonl", "run.log"
OUTPUTS = (DESIGN_PDB, DESIGN_FASTA, TRAJECTORY)
DIGEST_FILES = OUTPUTS


def sha256_file(path: str) -> str:
    import hashlib  # Imported lazily because _autoload.py can load this file at interpreter startup.

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def absolute(path: str) -> str:
    """Return an absolute path, resolving symlinks when it contains `..`.

    Plain abspath would resolve `link/..` to the wrong directory.
    """
    return (os.path.realpath if os.pardir in os.fspath(path).split(os.sep) else os.path.abspath)(path)
