"""Parse Chai-1 fold settings, the keyword arguments of `run_inference`.

Flag names follow stock/src/chai_lab/main.py:38, and defaults follow stock/src/chai_lab/chai1.py:487-502.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import sys
from typing import Dict, List, Optional

from .inputs import absolute


FOLD_KEYS = (
    "use_esm_embeddings", "use_msa_server", "use_templates_server", "recycle_msa_subsample", "num_trunk_recycles",
    "num_diffn_timesteps", "num_diffn_samples", "num_trunk_samples", "low_memory", "msa_server_url",
    "constraint_path", "template_hits_path",
)
BOOL_KEYS = ("use_esm_embeddings", "use_msa_server", "use_templates_server", "low_memory")
STR_KEYS = ("msa_server_url",)
PATH_KEYS = ("constraint_path", "template_hits_path")  # Converted to absolute paths when parsed.
STOCK_FLAGS: Dict[str, str] = {k: "--" + k.replace("_", "-") for k in FOLD_KEYS}
DRIVER_RUN_KW_KEYS = (
    "use_esm_embeddings", "use_msa_server", "msa_server_url", "constraint_path", "use_templates_server",
    "template_hits_path", "recycle_msa_subsample", "num_trunk_recycles", "num_diffn_timesteps", "num_diffn_samples",
    "num_trunk_samples", "device", "low_memory",
)  # Must match the keys of RUN_KW in chai_proto.py.


def _pins() -> dict:
    from . import stack

    p = os.path.join(stack.tree_home(), "stock", "PINS.json")
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def library_defaults(chai1_path: Optional[str] = None) -> Dict[str, object]:
    """Return `run_inference` defaults for FOLD_KEYS from the pinned source, else PINS.json.

    Parses with ast so that chai_lab and torch are not imported.
    """
    if chai1_path is None:
        from . import stack

        chai1_path = os.path.join(stack.tree_home(), "stock", "src", "chai_lab", "chai1.py")
    if os.path.isfile(chai1_path):
        tree = ast.parse(open(chai1_path, "r", encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "run_inference":
                args = node.args
                kw = list(args.kwonlyargs)
                defaults = list(args.kw_defaults)
                out = {}
                for a, d in zip(kw, defaults):
                    if a.arg in FOLD_KEYS and d is not None:
                        out[a.arg] = ast.literal_eval(d)
                missing = [k for k in FOLD_KEYS if k not in out]
                if missing:
                    raise ValueError(f"run_inference in {chai1_path} is missing defaults for {missing}")
                return out
    return dict(_pins()["library_defaults"])


def installed_signature_defaults() -> Optional[Dict[str, object]]:
    """Return the imported `run_inference` defaults for FOLD_KEYS, or None if unavailable."""
    mod = sys.modules.get("chai_lab.chai1")
    fn = getattr(mod, "run_inference", None)
    if fn is None:
        return None
    try:
        sig = inspect.signature(fn)
        return {k: sig.parameters[k].default for k in FOLD_KEYS}
    except (TypeError, ValueError, KeyError):
        return None


def _flag_bool(text: str) -> bool:
    t = str(text).strip().lower()
    if t in ("1", "true", "yes", "on"):
        return True
    if t in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"not a boolean: {text!r}")


def add_fold_arguments(ap) -> None:
    """Add upstream's fold flags to an argparse parser.

    Unset flags are None, meaning upstream's default.
    """
    d = library_defaults()
    g = ap.add_argument_group("prediction settings (same as chai-lab fold, with the same defaults)")
    for k in FOLD_KEYS:
        flag = STOCK_FLAGS[k]
        if k in BOOL_KEYS:
            g.add_argument(
                flag,
                dest=k,
                nargs="?",
                const=True,
                default=None,
                type=_flag_bool,
                metavar="BOOL",
                help=f"Chai-1 run_inference argument {k}. Default: {d[k]}.",
            )
            g.add_argument("--no-" + flag[2:], dest=k, action="store_false", default=None, help=f"{k}=False")
        elif k in STR_KEYS:
            g.add_argument(
                flag,
                dest=k,
                type=str,
                default=None,
                metavar="URL",
                help=f"Chai-1 run_inference argument {k}. Default: {d[k]}.",
            )
        elif k in PATH_KEYS:
            g.add_argument(
                flag,
                dest=k,
                type=absolute,
                default=None,
                metavar="PATH",
                help=f"Chai-1 run_inference argument {k}. Default: {d[k]}.",
            )
        else:
            g.add_argument(
                flag,
                dest=k,
                type=int,
                default=None,
                metavar="N",
                help=f"Chai-1 run_inference argument {k}. Default: {d[k]}.",
            )
    g.add_argument("--device", dest="device", default=None, metavar="DEV", help="Device to run on, in every mode. Default: cuda:0.")


def fold_flags(values: Dict[str, object]) -> List[str]:
    out: List[str] = []
    for k in FOLD_KEYS:
        if k not in values:
            continue
        v = values[k]
        if k in BOOL_KEYS:
            out.append(STOCK_FLAGS[k] if v else "--no-" + STOCK_FLAGS[k][2:])
        elif k in STR_KEYS or k in PATH_KEYS:
            out += [STOCK_FLAGS[k], str(v)]
        else:
            out += [STOCK_FLAGS[k], str(int(v))]
    return out


def from_values(given: Dict[str, object], device: Optional[str] = None) -> dict:
    """Build the settings record, using upstream defaults for keys not given."""
    unknown = [k for k in given if k not in FOLD_KEYS]
    if unknown:
        raise KeyError(f"unknown run_inference fold keywords: {unknown} (expected one of: {', '.join(FOLD_KEYS)})")
    d = library_defaults()
    fold = dict(d)
    for k, v in given.items():
        fold[k] = bool(v) if k in BOOL_KEYS else (str(v) if k in STR_KEYS or k in PATH_KEYS else int(v))
    non_default = {k: fold[k] for k in FOLD_KEYS if fold[k] != d[k]}
    return {
        "fold": fold,
        "non_default": non_default,
        "flags": fold_flags(non_default),
        "device": (str(device) if device is not None else None),
    }


def from_args(ns) -> dict:
    return from_values(
        {k: getattr(ns, k) for k in FOLD_KEYS if getattr(ns, k, None) is not None}, device=getattr(ns, "device", None)
    )


def label(st: dict) -> str:
    """Return a comma-separated label of the non-default settings, or "stock" if none."""
    nd = st.get("non_default") or {}
    return "stock" if not nd else ",".join(f"{k}={nd[k]}" for k in FOLD_KEYS if k in nd)


def seeds_for(cli_seeds: Optional[List[int]], item_seeds: Optional[List[int]]) -> Optional[List[int]]:
    """Return the command-line seeds, else the item's seeds, else None."""
    for s in (cli_seeds, item_seeds):
        if s:
            return [int(x) for x in s]
    return None


def to_driver_run_kw(st: dict) -> Dict[str, object]:
    """Build the driver's RUN_KW, defaulting the device to cuda:0."""
    f = st["fold"]
    out = {k: f[k] for k in DRIVER_RUN_KW_KEYS if k in f}
    out["device"] = st.get("device") or "cuda:0"
    return out


def parse_seeds(text: Optional[str]) -> Optional[List[int]]:
    if text is None or str(text).strip() == "":
        return None
    return [int(x) for x in str(text).replace(";", ",").split(",") if x.strip() != ""]
