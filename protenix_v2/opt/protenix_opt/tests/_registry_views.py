"""Derive expected env.sh variables from the optimization registry for tests."""

from typing import Dict

from protenix_opt.registry import LEVERS

KNOB_KEYS = ()
ATT_KEYS = ("PTX_BLK_ATT", "PTX_BLK_ATT_PROVIDER_MIN_TOKENS")

KNOBS: Dict[str, str] = {
    "DEADSKIP": "0 disables deadskip (env.sh L25)",
    "PTX_BLK_GRAPH": "0 disables the stack graph (env.sh L41)",
    "PTX_SAMPLER_GRAPH": "0 disables the graphed sampler and the hoist (env.sh L44)",
    "PTX_FPF_XL": "0 disables the XL policy (env.sh L59-63)",
    "PTX_FPF_XL_ALLOC": "0 leaves PYTORCH_CUDA_ALLOC_CONF alone (env.sh L61)",
    "PTX_TRIMUL": (
        "exact | tier: the pair-stack TriMul through the shared core by tier word (env.sh: exact under ARM=E, tier "
        "under ARM=T; src/ptx_trimul_routes.py)"
    ),
    "FPF_OPS_EXTRA": "extra registry ops merged after the arm's own (env.sh L31, L59)",
    "INFOPT_FASTLN_PREBUILT": (
        "a pre-set prebuilt fast-LN directory is honoured; unset, env.sh L50-59 auto-selects by "
        "the installed torch version"
    ),
    "PTX_LAZY_INIT": "a pre-set 0 is honoured by modes.resolve() (default 1 in exact and fast)",
}


def env_keys_for(mode_levers) -> set:
    out = set()
    for n in mode_levers:
        lv = LEVERS[n]
        out.update(lv.env_keys)
        out.update(lv.conditional)
    return out


def conditional_keys_for(mode_levers) -> set:
    """Return the conditional env.sh variables for these optimizations."""
    return {k for n in mode_levers for k in LEVERS[n].conditional}


def env_sh_keys_for(mode_levers) -> set:
    return {k for n in mode_levers for k in LEVERS[n].env_keys if not LEVERS[n].extra}
