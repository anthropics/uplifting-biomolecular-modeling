"""Parse colabfold_batch options and look up upstream defaults.

`--msa-only` produces no models, as in batch.py:2160-2161.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

_TABLE: Dict[str, object] = {}


def options_table() -> Dict[str, object]:
    """Parse colabfold_batch's argparse options from the pinned wheel's batch.py."""
    if _TABLE:
        return _TABLE
    import ast, os, zipfile
    from . import stack

    wheel = os.path.join(stack.tree_home(), stack.pins()["upstream"]["colabfold"]["wheel"]["file"])
    with zipfile.ZipFile(wheel) as z:
        tree = ast.parse(z.read("colabfold/batch.py").decode("utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    valued, bare, optional, pos = set(), set(), set(), []
    for node in ast.walk(main):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            names = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            kw = {k.arg: (k.value.value if isinstance(k.value, ast.Constant) else None) for k in node.keywords}
            if not names:
                continue
            if not names[0].startswith("-"):
                pos.append(names[0])
                continue
            (
                bare
                if kw.get("action") in ("store_true", "store_false", "store_const", "count", "help", "version")
                else valued
            ).update(names)
            if kw.get("nargs") == "?":
                optional.update(names)
    _TABLE.update(positionals=pos, valued=frozenset(valued), bare=frozenset(bare), optional_value=frozenset(optional))
    return _TABLE


# Upstream CLI defaults as (default, source line) from colabfold/batch.py main.
UPSTREAM_DEFAULTS: Dict[str, tuple] = {
    "--msa-mode": ("mmseqs2_uniref_env", 1760),
    "--pair-mode": ("unpaired_paired", 1774),
    "--templates": (False, 1790),
    "--num-recycle": (None, 1842),
    "--recycle-early-stop-tolerance": (None, 1849),
    "--num-ensemble": (1, 1857),
    "--num-seeds": (1, 1864),
    "--random-seed": (0, 1870),
    "--num-models": (5, 1877),
    "--model-type": ("auto", 1887),
    "--model-order": ("1,2,3,4,5", 1898),
    "--use-dropout": (False, 1909),
    "--num-relax": (0, 1968),
    "--rank": ("auto", 2009),
    "--sort-queries-by": ("length", 2075),
    "--disable-unified-memory": (False, 2089),
    "--recompile-padding": (10, 2096),
}
# Multimer v3 recycling defaults, as in alphafold/model/config.py:701-702.
MODEL_CONFIG_DEFAULTS = {"num_recycle": 20, "recycle_early_stop_tolerance": 0.5}


def flag_value(stock_flags: Optional[Sequence[str]], flag: str):
    """Return the last value passed for `flag`, else its default in UPSTREAM_DEFAULTS or None."""
    val = UPSTREAM_DEFAULTS[flag][0] if flag in UPSTREAM_DEFAULTS else None
    args = list(stock_flags or [])
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            val = args[i + 1]
        elif a.startswith(flag + "="):
            val = a.split("=", 1)[1]
    return val


MSA_ONLY, ZIP, OVERWRITE, AF3_JSON = "--msa-only", "--zip", "--overwrite-existing-results", "--af3-json"


def flag_present(stock_flags: Optional[Sequence[str]], flag: str) -> bool:
    return any(a.partition("=")[0] == flag for a in (stock_flags or []))


def models_per_seed(stock_flags: Optional[Sequence[str]] = None) -> int:
    """Return the number of models per seed, with the default as in batch.py:1877.

    `--msa-only` gives 0, as in batch.py:2160-2161.
    """
    if flag_present(stock_flags, MSA_ONLY):
        return 0
    return int(flag_value(stock_flags, "--num-models"))


def num_seeds(stock_flags: Optional[Sequence[str]] = None) -> int:
    """Return the number of seeds, with the default as in batch.py:1864."""
    return int(flag_value(stock_flags, "--num-seeds"))


def describe(stock_flags: Optional[Sequence[str]] = None) -> dict:
    """Return the settings recorded in the run manifest."""
    return {
        "stock_flags": list(stock_flags or []),
        "models_per_seed": models_per_seed(stock_flags),
        "num_seeds": num_seeds(stock_flags),
        "defaults": {k: v[0] for k, v in UPSTREAM_DEFAULTS.items()},
        "model_config_defaults": dict(MODEL_CONFIG_DEFAULTS),
    }
