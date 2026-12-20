"""Block runs that would download weights or caches when PROTENIX_ROOT_FROZEN=1.

Imports only the standard library, since every process loads this module at start-up.
"""

import os

SWITCH = "PROTENIX_ROOT_FROZEN"
ROOT_ENV = "PROTENIX_ROOT_DIR"  # Weights root and download target, as in configs_data.py:22.
# Upstream default model, as in batch_inference.py:609-614 and configs_base.py:54.
STOCK_DEFAULT_MODEL_NAME = "protenix_base_default_v1.0.0"
# Data caches, as in configs_data.py:251-260.
DATA_CACHES = (
    "common/components.cif",
    "common/components.cif.rdkit_mol.pkl",
    "common/obsolete_release_date.csv",
    "common/clusters-by-entity-40.txt",
)
# Needed with --use_template true, as in configs_data.py:243-248.
TEMPLATE_CACHES = ("common/release_date_cache.json", "common/obsolete_to_successor.json")
ESM_MARKERS = ("esm", "ism")


def switch_on(environ) -> bool:
    return (environ.get(SWITCH) or "").strip() == "1"


def _option(argv, names, default):
    """Return an option's last value, as click does."""
    val = default
    it = iter(range(len(argv)))
    for i in it:
        a = argv[i]
        for n in names:
            if a == n and i + 1 < len(argv):
                val = argv[i + 1]
            elif a.startswith(n + "="):
                val = a[len(n) + 1 :]
            elif len(n) == 2 and len(a) > 2 and a.startswith(n):
                val = a[2:]
    return val


def effective(argv) -> dict:
    """Return the model name and template flag that upstream's CLI would resolve."""
    model = _option(argv, ("-n", "--model_name"), STOCK_DEFAULT_MODEL_NAME)
    tmpl = str(_option(argv, ("--use_template",), "false")).strip().lower() in ("1", "true", "yes", "y", "t")
    return {"model_name": model, "use_template": tmpl}


def relpaths(model_name: str, use_template: bool) -> list:
    return list(DATA_CACHES) + (list(TEMPLATE_CACHES) if use_template else []) + [f"checkpoint/{model_name}.pt"]


def check(environ, argv) -> str | None:
    """Return an error if PROTENIX_ROOT_FROZEN=1 and the run would download weights or caches."""
    if not switch_on(environ):
        return None
    eff = effective(argv)
    root = environ.get(ROOT_ENV)
    if any(m in eff["model_name"] for m in ESM_MARKERS):
        return (
            f"{SWITCH}=1 does not support --model_name {eff['model_name']}, which also downloads the ESM checkpoints. "
            f"Choose another checkpoint under {ROOT_ENV}/checkpoint/"
        )
    rels = relpaths(eff["model_name"], eff["use_template"])
    missing = rels if not root else [r for r in rels if not os.path.isfile(os.path.join(root, r))]
    if not missing:
        return None
    return (
        f"required files not found under {ROOT_ENV}={root!r}: {missing} (model_name "
        f"{eff['model_name']}{', --use_template on' if eff['use_template'] else ''}). Protenix cannot download them "
        f"because {SWITCH}=1 is set"
    )
