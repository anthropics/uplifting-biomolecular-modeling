"""Pass upstream `opendde pred` flags through unchanged.

`--dtype bf16` and `LAYERNORM_TYPE=fast_layernorm` are applied unless the caller sets them.
"""

from __future__ import annotations

import json
import os
import random
from collections import namedtuple

UPSTREAM = {
    "cycle": ("-c", 705),
    "step": ("-p", 706),
    "sample": ("-e", 707),
    "dtype": (None, 710),
    "model_name": ("-n", 725),
    "use_msa": (None, 737),
    "use_template": (None, 785),
    "use_rna_msa": (None, 791),
    "need_atom_confidence": (None, 804),
    "trimul_kernel": (None, 749),
    "triatt_kernel": (None, 755),
    "seeds": ("-s", 699),
}
FLAGS = tuple(UPSTREAM)
DIMS = ("cycle", "step", "sample", "use_msa")
KERNEL_KNOBS = {"triatt_kernel": "cueq_triatt", "trimul_kernel": "cueq_trimul"}
KERNEL_AUTO = "auto"
BASE_DTYPE = "bf16"
LN_ENV = "LAYERNORM_TYPE"
STOCK_ENV = {LN_ENV: "fast_layernorm"}  # Read once when upstream's triangular layers are imported.
STOCK_BASE = "bf16_fastln"


def cli_defaults(tree: str) -> dict:
    """Return upstream's `pred` defaults, as in runner/batch_inference.py:692-913."""
    with open(os.path.join(tree, "stock", "PINS.json")) as fh:
        return json.load(fh).get("cli_defaults", {})


def _spell(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return "" if v is None else str(v)


def add_arguments(p, tree: str | None = None) -> None:
    defaults = cli_defaults(tree) if tree else {}
    for flag, (short, line) in UPSTREAM.items():
        names = [f"--{flag}"] + ([short] if short else [])
        d = defaults.get(flag)
        dtext = "the input JSON's modelSeeds, else a random seed" if flag == "seeds" and d is None else _spell(d)
        if flag == "dtype":
            dtext = f"{BASE_DTYPE} (the original OpenDDE default is {_spell(d) or 'fp32'})"
        p.add_argument(
            *names,
            dest=flag,
            default=None,
            metavar=flag.upper(),
            help=f"Passed unchanged to `opendde pred {names[0]}`. Default: {dtext}",
        )


def stated(a, extra: list[str] | None = None) -> dict:
    out = {}
    for f in FLAGS:
        v = getattr(a, f, None)
        if v is None and extra:
            v = _last(list(extra), f)
        if v is not None:
            out[f] = str(v)
    return out


def stock_knobs(st: dict) -> dict:
    return {f: st[f] for f in KERNEL_KNOBS if st.get(f) not in (None, "", KERNEL_AUTO)}


def stated_in(argv: list[str]) -> dict:
    out = {}
    toks = list(argv or [])
    for i, tok in enumerate(toks):
        for f in KERNEL_KNOBS:
            if tok == f"--{f}" and i + 1 < len(toks):
                out[f] = str(toks[i + 1])
            elif tok.startswith(f"--{f}="):
                out[f] = tok.split("=", 1)[1]
    return out


def stated_args(a) -> list[str]:
    out: list[str] = []
    for f, v in stated(a).items():
        out += [f"--{f}", v]
    return out


def _last(extra: list[str], flag: str):
    """Return the last pass-through value of `flag`, since click also uses the last occurrence."""
    short = UPSTREAM[flag][0]
    val = None
    for i, tok in enumerate(extra):
        if (tok == f"--{flag}" or (short and tok == short)) and i + 1 < len(extra):
            val = extra[i + 1]
        elif tok.startswith(f"--{flag}="):
            val = tok.split("=", 1)[1]
        elif short and tok.startswith(short) and len(tok) > len(short):
            # Click reads text attached to a short option as its value, as in `-e1`.
            val = tok[len(short) :]
    return val


def effective(a, extra: list[str] | None = None, tree: str | None = None) -> dict:
    defaults = dict(cli_defaults(tree) if tree else {}, dtype=BASE_DTYPE)
    st = stated(a, extra)
    return {f: (st[f] if f in st else _spell(defaults.get(f))) for f in FLAGS}


def base_args(a, extra: list[str] | None = None) -> list[str]:
    return [] if "dtype" in stated(a, extra) else ["--dtype", BASE_DTYPE]


RUNSEED_SPACE = (1, 65536)  # Upstream's random seed range, as in runner/inference.py `_resolve_job_seed_schedule`.
RUNSEED_SOURCES = ("cli", "json", "drawn")
RunSeed = namedtuple("RunSeed", "value source args")


def run_seed(st: dict, jobs: list, n_gpu: int, draw=None) -> RunSeed:
    """Choose the seeds for a multi-GPU run so the ranks don't each draw their own.

    Raises ValueError if only some jobs have `modelSeeds` and `--seeds` is unset.
    """
    if "seeds" in st:
        return RunSeed(st["seeds"], "cli", [])
    n = len(jobs or [])
    missing = sum(1 for j in (jobs or []) if not j.get("modelSeeds"))
    if n and missing == 0:
        return RunSeed(None, "json", [])
    if missing < n:
        raise ValueError(
            f"runseed: {missing} of {n} jobs have no modelSeeds. With --n_gpu {int(n_gpu)}, pass --seeds or set "
            "modelSeeds for every job"
        )
    v = int(draw() if draw is not None else random.randint(*RUNSEED_SPACE))
    return RunSeed(v, "drawn", ["--seeds", str(v)])


def run_seed_fields(seed: RunSeed) -> str:
    return f"runseed={'-' if seed.value is None else seed.value} source={seed.source}"


def fields(eff: dict, st: dict) -> str:
    names = ",".join(st) if st else "upstream_defaults"
    return f"flags={names} dims=" + ",".join(f"{k}:{eff.get(k, '')}" for k in DIMS)


def describe(eff: dict, st: dict, tree: str | None = None, environ=None) -> dict:
    env = os.environ if environ is None else environ
    src = (cli_defaults(tree).get("source") if tree else None) or "stock/PINS.json cli_defaults"
    return {
        "stated": dict(st),
        "effective": dict(eff),
        "defaults_source": src,
        "base": STOCK_BASE,
        "stock_env": {k: env.get(k, v) for k, v in STOCK_ENV.items()},
    }


def ln_requested(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(LN_ENV) == STOCK_ENV[LN_ENV]


def stock_env(environ=None) -> dict:
    env = os.environ if environ is None else environ
    return {k: v for k, v in STOCK_ENV.items() if env.get(k) in (None, "")}


def stock_env_notes(environ=None) -> list[str]:
    env = os.environ if environ is None else environ
    return [
        f"NOTE {k}={env.get(k)!r} is set, running as requested. The default for every mode "
        f"(exact, fast, big) is {k}={v}"
        for k, v in STOCK_ENV.items()
        if env.get(k) not in (None, "", v)
    ]


def apply_stock_env(environ=None) -> dict:
    env = os.environ if environ is None else environ
    out = stock_env(env)
    env.update(out)
    return out


def dtype_note(dtype: str | None, mode: str | None = None) -> str | None:
    d = (dtype or BASE_DTYPE).lower()
    if d == BASE_DTYPE:
        return None
    m = (mode or "off").lower()
    where = "in off mode" if m == "off" else f"in {m} mode"
    return (
        f"NOTE --dtype {d} requested {where}, running as requested. The default for every mode (exact, fast, big) is "
        f"--dtype {BASE_DTYPE} with {LN_ENV}={STOCK_ENV[LN_ENV]}"
    )


def upstream_layernorm_word() -> str | None:
    """Return "torch" if upstream's triangular layers were imported without fast LayerNorm."""
    import sys

    m = sys.modules.get("opendde.model.triangular.layers")
    if m is None or getattr(m, "_use_fast_layer_norm", None) is None:
        return None
    return None if m._use_fast_layer_norm else "torch"
