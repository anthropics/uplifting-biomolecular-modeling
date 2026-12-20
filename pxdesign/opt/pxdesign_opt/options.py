"""Upstream's `pxdesign infer` options, with upstream's names and defaults.

Defaults follow `runner/cli.py:88-131`, `configs/configs_infer.py:21-31` and
`configs/configs_base.py:60-62`. Boolean options are parsed as in `get_bool_value`,
`protenix/config/extend_types.py:48-55`.

Protenix reads `LAYERNORM_TYPE` at import, so set it before importing Protenix.
"""

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .stamps import FALSE_WORDS, TRUE_WORDS, option_value

OPTION_ORDER = (
    "N_step", "N_sample", "dtype", "eta_type", "eta_min", "eta_max", "num_workers", "use_msa", "use_fast_ln",
)
INT_OPTIONS = ("N_step", "N_sample", "num_workers")
BOOL_OPTIONS = ("use_msa", "use_fast_ln")
LAYERNORM_ENV = "LAYERNORM_TYPE"
LAYERNORM_VALUE = "fast_layernorm"  # Must match configs/<gpu>.env. Any other value selects the non-fused LayerNorm.


def _pins_path() -> str:
    from .stack import tree_home

    return os.path.join(tree_home(), "stock", "PINS.json")


def read_pins(path: Optional[str] = None) -> dict:
    with open(path or _pins_path(), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _word(v) -> str:
    if v is True:
        return "true"
    if v is False:
        return "false"
    return str(v)


def bool_word(v: str) -> str:
    """Parse a boolean as upstream's `get_bool_value` does, returning "true" or "false"."""
    import argparse

    w = str(v).strip().lower()
    if w in TRUE_WORDS:
        return "true"
    if w in FALSE_WORDS:
        return "false"
    raise argparse.ArgumentTypeError(
        f"invalid boolean value {v!r}, expected one of {'|'.join(TRUE_WORDS)} or {'|'.join(FALSE_WORDS)}"
    )


def defaults(pins: Optional[dict] = None) -> Dict[str, str]:
    cd = (pins or read_pins())["cli_defaults"]
    return {k: _word(cd[k]) for k in OPTION_ORDER}


_PRINT_DEFAULTS = """
import click, json, os, pathlib, sys
from pxdesign.configs import configs_infer
from pxdesign.runner.cli import infer

found = dict(configs_infer.inference_configs)
seeds = found["seeds"] if isinstance(found["seeds"], list) else getattr(found["seeds"], "value", None)
for option in infer.params:
    if isinstance(default := option.get_default(click.Context(infer)), (str, int, float, pathlib.Path)):
        found.update((name.lstrip("-"), default) for name in option.opts)
original = pathlib.Path(configs_infer.__file__).resolve().parents[2] / "release_data/checkpoint"
folder = str(found["load_checkpoint_dir"])
usable = os.path.isfile(f"{folder}/{sys.argv[1] or found['model_name']}.pt")
found["ckpt_dir"] = folder if folder != str(original) and usable else None
# A flag that the user added may choose the seeds or the model, so report both as unedited.
if any(word.startswith((*option.opts, *option.secondary_opts)) for option in infer.params for word in sys.argv[2:]):
    seeds, found["model_name"] = None, "pxdesign_v0.1.0"
found["seeds"] = ",".join(map(str, seeds or ())) or None
print("\\nDEFAULTS", json.dumps({k: v for k, v in found.items() if isinstance(v, (str, int, float))}))
"""


def edited_defaults(pins: dict, env: dict, extra: list) -> Dict[str, str]:
    """Return options whose default differs in the installed PXDesign."""
    typed_name = option_value(extra, "model_name") or ""
    said = subprocess.run(
        [sys.executable, *["-s"] * sys.flags.no_user_site, "-c", _PRINT_DEFAULTS, typed_name, *extra],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
    ).stdout.partition(b"\nDEFAULTS ")[2]
    if not said:
        return {}
    found = {k: _word(v) for k, v in json.loads(said.splitlines()[0]).items()}
    original = dict(defaults(pins), ckpt_dir=None, seeds=None, model_name=pins["weights"]["model_name"])
    return {k: found[k] for k, pinned in original.items() if found.get(k, pinned) != pinned}


@dataclass(frozen=True)
class Options:
    values: Dict[str, str]
    given: Dict[str, str]
    seeds: Tuple[int, ...]  # Empty means upstream derives a seed from the clock.
    defaults: Dict[str, str] = field(default_factory=dict)

    def argv(self) -> List[str]:
        out: List[str] = []
        for k in OPTION_ORDER:
            out += [f"--{k}", self.values[k]]
        return out

    def seeds_arg(self) -> Optional[str]:
        return ",".join(str(s) for s in self.seeds) if self.seeds else None

    def as_dict(self) -> dict:
        return {
            "values": dict(self.values),
            "given": dict(self.given),
            "defaults": dict(self.defaults),
            "seeds": list(self.seeds),
            "argv": self.argv(),
        }


def resolve(
    *,
    N_step=None,
    N_sample=None,
    dtype=None,
    eta_type=None,
    eta_min=None,
    eta_max=None,
    num_workers=None,
    use_msa=None,
    use_fast_ln=None,
    seeds=None,
    pins: Optional[dict] = None,
) -> Options:
    base = defaults(pins)
    given_raw = {
        "N_step": N_step,
        "N_sample": N_sample,
        "dtype": dtype,
        "eta_type": eta_type,
        "eta_min": eta_min,
        "eta_max": eta_max,
        "num_workers": num_workers,
        "use_msa": use_msa,
        "use_fast_ln": use_fast_ln,
    }
    given = {
        k: (bool_word(v) if k in BOOL_OPTIONS and not isinstance(v, bool) else _word(v))
        for k, v in given_raw.items()
        if v is not None
    }
    values = dict(base, **given)
    sd: Tuple[int, ...] = ()
    if seeds not in (None, "", ()):
        sd = tuple(int(s) for s in (seeds.split(",") if isinstance(seeds, str) else seeds))
        given["seeds"] = ",".join(str(s) for s in sd)
    return Options(values=values, given=given, seeds=sd, defaults=base)


def apply_layernorm_env(opts: "Options", env) -> None:
    """Set or remove `LAYERNORM_TYPE` in `env` according to `--use_fast_ln`."""
    if opts.values["use_fast_ln"] == "true":
        env[LAYERNORM_ENV] = LAYERNORM_VALUE
    else:
        env.pop(LAYERNORM_ENV, None)


def add_arguments(ap) -> None:
    """Add upstream's option flags to an argparse parser."""
    for k in OPTION_ORDER:
        if k in INT_OPTIONS:
            ap.add_argument(f"--{k}", type=int, default=None)
        elif k in BOOL_OPTIONS:
            ap.add_argument(f"--{k}", type=bool_word, default=None, metavar="|".join(("true", "false")))
        elif k == "dtype":
            ap.add_argument(f"--{k}", type=str.lower, choices=("fp32", "bf16"), default=None)
        else:
            ap.add_argument(f"--{k}", default=None)
    ap.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated list of seeds. If not set, PXDesign derives one seed from the clock.",
    )


def from_args(args, pins: Optional[dict] = None) -> Options:
    return resolve(**{k: getattr(args, k, None) for k in OPTION_ORDER}, seeds=getattr(args, "seeds", None), pins=pins)


def given_argv(opts: Options) -> List[str]:
    """Return the explicitly set options as command-line flags."""
    out: List[str] = ["--seeds", opts.seeds_arg()] if opts.seeds else []
    for k in OPTION_ORDER:
        if k in opts.given:
            out += [f"--{k}", opts.given[k]]
    return out
