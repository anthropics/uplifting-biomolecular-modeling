"""Modes and how each resolves to the design driver's environment and flags.

Each mode names a `run_arm` command line in `ROWS`, which `resolve()` parses.
"""

import os
import shlex
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .registry import LEVERS, WIRED

WORDS: Tuple[str, ...] = ("fast", "exact", "big", "off")
TIER_WORDS: Tuple[str, ...] = ("fast", "big")
DEFAULT_MODE = "fast"
DRIVER_RELPATH = os.path.join("tools", "public_design_run.py")
AUTOTUNE_FILENAME = "xla_autotune_results.pb"  # Must match the file name in `opt_core.jax_design.pcc`.

# Environment and flags for the design driver, keyed by tag.
ROWS: Dict[str, dict] = {
    "B_p1populate_p2": {
        "phase": "populate",
        "text": (
            'run_arm B_p1populate_p2 "JAX_COMPILATION_CACHE_DIR=$C1 JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 '
            'JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0 '
            'XLA_FLAGS=--xla_gpu_dump_autotune_results_to=$C1/xla_autotune_results.pb" --seed 0 --weights fastinit '
            '--features-in "$F1" --features-sha "$FSHA"'
        ),
    },
    "C_p1warm_p2": {
        "phase": "warm",
        "text": (
            'run_arm C_p1warm_p2 "JAX_COMPILATION_CACHE_DIR=$C1 JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 '
            'JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0 '
            'XLA_FLAGS=--xla_gpu_load_autotune_results_from=$C1/xla_autotune_results.pb" --seed 0 --weights fastinit '
            '--features-in "$F1" --features-sha "$FSHA"'
        ),
    },
    "A_stock1": {"phase": "stock", "text": 'run_arm A_stock1 "" --seed 0 --features-out "$F1"'},
    "D_stock2": {"phase": "stock", "text": 'run_arm D_stock2 "" --seed 0 --features-in "$F1" --features-sha "$FSHA"'},
    "T_fast": {
        "phase": "cache",
        "text": 'run_arm T_fast "JAX_COMPILATION_CACHE_DIR=$C1 JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0" --seed 0 --weights fastinit --levers fast',
    },
    "U_big": {
        "phase": "cache",
        "text": (
            'run_arm U_big "JAX_COMPILATION_CACHE_DIR=$C1 JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 '
            'JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0" --seed 0 --weights fastinit --levers big'
        ),
    },
}
KIT_MODES: Dict[str, dict] = {  # Per-mode optimizations, pinned settings and `ROWS` tags.
    "fast": {
        "levers": ("P1", "P2", "E1", "P6", "K1", "E10", "F6", "F8", "F9", "P7"),
        "row": "T_fast",
        "specs": {"K1": "fast", "P7": "pf+msa", "F8": "fast"},
        "populate": None,
        "klass": "fast",
        "promise": "small numerical differences from the original",
    },
    "exact": {
        "levers": ("P1", "P2", "P3"),
        "row": "C_p1warm_p2",
        "specs": {},
        "populate": "B_p1populate_p2",
        "klass": "exact",
        "promise": "after warm, designs repeat bit for bit in the same environment and GPU type",
    },
    "big": {
        "levers": ("P1", "P2", "E1", "P6", "K1", "E10", "F6", "F8", "F9", "P5", "P7"),
        "row": "U_big",
        "specs": {"K1": "big", "P5": "pf8+sub", "P7": "pf+msa", "F8": "big"},
        "populate": None,
        "klass": "big",
        "promise": "lowest GPU memory, with small numerical differences as in fast",
    },
    # `features_row` replaces `row` when a features file is given.
    "off": {
        "levers": (),
        "row": "A_stock1",
        "specs": {},
        "populate": None,
        "features_row": "D_stock2",
        "klass": None,
        "promise": "stock",
    },
}
MODES: Tuple[str, ...] = tuple(w for w in WORDS if KIT_MODES[w]["row"] is not None)
NOT_WIRED: Tuple[str, ...] = tuple(w for w in TIER_WORDS if w not in MODES)
assert set(WORDS) == set(KIT_MODES) and DEFAULT_MODE in MODES and "off" in MODES
assert set(l for km in KIT_MODES.values() for l in km["levers"]) == set(WIRED)
assert all(
    bool([l for l in KIT_MODES[w]["levers"] if LEVERS[l].route == "install"]) == (w in MODES) for w in TIER_WORDS
)
assert all(
    set(KIT_MODES[w].get("specs", {})) <= {l for l in KIT_MODES[w]["levers"] if LEVERS[l].route == "install"}
    and all(isinstance(v, str) and v for v in KIT_MODES[w].get("specs", {}).values())
    for w in KIT_MODES
)
TIER_QOL: Tuple[str, ...] = tuple(
    l for l in KIT_MODES["exact"]["levers"] if LEVERS[l].klass == "qol" and "$F1" not in (LEVERS[l].flag or "")
)
BIG_EXCLUDES: Tuple[str, ...] = ()
BIG_SPECS_DIFFER: Tuple[str, ...] = ()
TIER_FOLLOWING: Tuple[str, ...] = ("K1", "F8")  # Optimizations whose pinned setting is the mode name.
assert all(LEVERS[l].route == "install" or l in TIER_QOL for w in TIER_WORDS for l in KIT_MODES[w]["levers"])
assert all(set(TIER_QOL) <= set(KIT_MODES[w]["levers"]) for w in TIER_WORDS if w in MODES)
assert (
    "fast" not in MODES
    or "big" not in MODES
    or set(KIT_MODES["fast"]["levers"]) - set(BIG_EXCLUDES) <= set(KIT_MODES["big"]["levers"])
)
assert (
    "fast" not in MODES
    or "big" not in MODES
    or all(
        KIT_MODES["big"]["specs"].get(l) == v
        for l, v in KIT_MODES["fast"]["specs"].items()
        if l not in BIG_EXCLUDES + BIG_SPECS_DIFFER + TIER_FOLLOWING
    )
)
assert all(
    KIT_MODES[w]["specs"].get(l) == KIT_MODES[w]["klass"]
    for w in TIER_WORDS
    if w in MODES
    for l in TIER_FOLLOWING
    if l in KIT_MODES[w]["levers"]
)


def not_wired_reason(word: str) -> str:
    """Return the error text for a known but unimplemented mode."""
    return f"mode {word!r} is not available. Choose from {', '.join(MODES)}"


def unknown_mode_message(value: str) -> str:
    v = (value or "").strip().lower()
    if v in NOT_WIRED:
        return f"unknown mode {value!r}: {not_wired_reason(v)}"
    return f"unknown mode {value!r}; expected one of {MODES}"


def install_levers_of(mode: str) -> Tuple[str, ...]:
    """Return the mode's optimizations whose `route` is `install`, in listed order."""
    return tuple(l for l in KIT_MODES[mode]["levers"] if LEVERS[l].route == "install")


def levers_words(mode: str) -> str:
    sp = KIT_MODES[mode].get("specs", {})
    return " + ".join(l + (f" (`{sp[l]}`)" if l in sp else "") for l in KIT_MODES[mode]["levers"])


def specs_of(mode: str) -> dict:
    """Return the settings that the mode pins for its optimizations."""
    return dict(KIT_MODES[mode].get("specs", {}))


P1_FORMS = ("pinned", "transparent")


def p1_form(mode: str) -> Optional[str]:
    """Return the mode's compilation cache type: "pinned", "transparent" or None.

    "pinned" also uses a fixed set of autotune results.
    """
    km = KIT_MODES[mode]
    if not any(LEVERS[l].route == "env" and l == "P1" for l in km["levers"]):
        return None
    return "pinned" if km.get("populate") else "transparent"


def parse_row(text: str) -> dict:
    """Parse a `run_arm TAG "ENV" ARGS...` line into its tag, environment and args."""
    words = shlex.split(text)
    if len(words) < 3 or words[0] != "run_arm":
        raise ValueError(f"not a run_arm line: {text!r}")
    tag, envs, args = words[1], words[2], words[3:]
    env = {}
    for a in envs.split():
        k, _, v = a.partition("=")
        env[k] = v
    return {"tag": tag, "env": env, "args": args}


def substitute(
    value: str, cache_dir: Optional[str] = None, features: Optional[str] = None, features_sha: Optional[str] = None
) -> str:
    """Replace `$C1`, `$F1` and `$FSHA` with the cache directory, features path and its SHA-256."""
    out = value
    for ph, val in (("$C1", cache_dir), ("$F1", features), ("$FSHA", features_sha)):
        if ph in out:
            if val is None:
                raise ValueError(f"this mode's settings need a value for {ph}, but none was given")
            out = out.replace(ph, str(val))
    return out


@dataclass(frozen=True)
class Resolution:
    mode: str
    row: str
    levers: Tuple[str, ...]
    env: Dict[str, str]
    flags: List[str]
    populate_row: Optional[str] = None
    notes: Tuple[str, ...] = field(default_factory=tuple)
    levers_off: Tuple[str, ...] = field(default_factory=tuple)
    aside: Dict[str, str] = field(default_factory=dict)


def drop_flag(args: List[str], flag_text: str) -> List[str]:
    """Return `args` without the token sequence in `flag_text`.

    Call this before substituting placeholders, because some registry flags contain `$F1` and `$FSHA`.
    """
    toks = shlex.split(flag_text)
    n = len(toks)
    for i in range(len(args) - n + 1):
        if args[i : i + n] == toks:
            return args[:i] + args[i + n :]
    return list(args)


DRIVER_ONLY = "driver_only"
ASIDE_WORDS = {DRIVER_ONLY: "only `mosaic-opt design` can use it"}


def resolve(
    mode: str,
    cache_dir: Optional[str] = None,
    features: Optional[str] = None,
    features_sha: Optional[str] = None,
    phase: str = "warm",
    levers_off: Tuple[str, ...] = (),
    p1_aside: Optional[str] = None,
    aside: Optional[Dict[str, str]] = None,
) -> Resolution:
    """Expand a mode into the design driver's environment and flags."""
    mode = (mode or "").strip().lower()
    if mode not in MODES:
        raise ValueError(unknown_mode_message(mode))
    km = KIT_MODES[mode]
    unknown = [l for l in levers_off if l not in LEVERS]
    if unknown:
        raise ValueError(f"unknown optimization in levers_off: {','.join(unknown)} (choose from {','.join(LEVERS)})")
    tag = km["populate"] if (phase == "populate" and km["populate"]) else km["row"]
    if features and km.get("features_row"):
        tag = km["features_row"]
    row = ROWS[tag]
    parsed = parse_row(row["text"])
    off = tuple(l for l in km["levers"] if l in levers_off)
    aside = {
        l: str(why)
        for l, why in {**({"P1": p1_aside} if p1_aside else {}), **(aside or {})}.items()
        if l in km["levers"] and l not in off
    }
    gone = set(off) | set(aside)
    drop_env = {k for l in gone for k in LEVERS[l].env}
    env = {k: substitute(v, cache_dir, features, features_sha) for k, v in parsed["env"].items() if k not in drop_env}
    args = parsed["args"]
    for l in gone:
        if LEVERS[l].route == "flag" and LEVERS[l].flag:
            args = drop_flag(args, LEVERS[l].flag)
    # The caller supplies its own `--seed` and `--features-out`.
    flags: List[str] = []
    skip = 0
    for i, a in enumerate(args):
        if skip:
            skip -= 1
            continue
        if a in ("--seed", "--features-out"):
            skip = 1
            continue
        flags.append(substitute(a, cache_dir, features, features_sha))
    notes: Tuple[str, ...] = ()
    if km["populate"] and phase == "warm" and "P1" not in gone:
        notes = ("loads the autotuning results that warm saved for these inputs",)
    if aside:
        notes = notes + tuple(f"{l} is not used: {ASIDE_WORDS.get(why, why)}" for l, why in aside.items())
    if off:
        notes = notes + (f"switched off by MODEL_OPT_LEVERS_OFF: {','.join(off)}",)
    return Resolution(
        mode=mode,
        row=tag,
        levers=tuple(l for l in km["levers"] if l not in gone),
        env=env,
        flags=flags,
        populate_row=km["populate"] if mode != "off" else None,
        notes=notes,
        levers_off=off,
        aside=aside,
    )


def describe_line(res: Resolution) -> str:
    aside = ",".join(l + (f":{why}" if why in ASIDE_WORDS else "") for l, why in res.aside.items())
    return (
        res.row
        + (f"[{','.join(res.levers)}]" if res.levers else "[stock]")
        + (f"-off[{','.join(res.levers_off)}]" if res.levers_off else "")
        + (f"-aside[{aside}]" if res.aside else "")
    )


for _tag, _row in ROWS.items():
    _owners = {
        k
        for w, km in KIT_MODES.items()
        if _tag in (km["row"], km.get("populate"), km.get("features_row"))
        for l in km["levers"]
        for k in LEVERS[l].env
    }
    assert set(parse_row(_row["text"])["env"]) <= _owners, (_tag, sorted(set(parse_row(_row["text"])["env"]) - _owners))
for _w in MODES:
    _f = p1_form(_w)
    _vals = list(parse_row(ROWS[KIT_MODES[_w]["row"]]["text"])["env"].values())
    assert (
        (_f is None) == (not _vals)
        and (_f is None or any("$C1" in v for v in _vals))
        and (_f == "pinned") == any(AUTOTUNE_FILENAME in v for v in _vals)
    ), (_w, _f, _vals)


def gpu_slug(name: Optional[str]) -> str:
    from opt_core.jax_design import pcc

    return pcc.gpu_slug(name or "unknown-gpu")


def jit_cache_key(
    jax_version: Optional[str] = None,
    jaxlib_version: Optional[str] = None,
    plugin_version: Optional[str] = None,
    gpu_name: Optional[str] = None,
) -> str:
    """Return the JAX compilation cache key for the given or installed JAX versions and GPU.

    Raises `pcc.PccError` if any part is missing, since a guessed key could reuse a cache built for
    other versions.
    """
    from opt_core.jax_design import pcc

    return pcc.key(jax_version, jaxlib_version, plugin_version, gpu_name)
