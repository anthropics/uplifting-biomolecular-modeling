"""Overlay a mode's runner-yaml settings on the user's `--runner-yaml` and report overrides."""

import os
import sys
from typing import List, Optional, Tuple

from . import restart

TAG = "openfold3-opt"
EXECUTION_SECTIONS = ("pl_trainer_args", "model_update")
# Flags for upstream's optional attention and triangle kernels.
KERNEL_EVAL_FLAGS = (
    "use_deepspeed_evo_attention",
    "use_cueq_triangle_kernels",
    "use_triton_triangle_kernels",
    "use_lma",
)
EVAL_PATH = ("model_update", "custom", "settings", "memory", "eval")
PRESETS_PATH = ("model_update", "presets")  # Merged as an ordered union rather than replaced.
COMPOSED_PREFIX = "runner_composed_"
CALLERS_PREFIX = "runner_callers_"
MISSING = "unset"


def line_pins(line, member: str) -> dict:
    """Return the runner-yaml keys that a mode overrides.

    Modes with CUDA graphs, except `exact`, also disable upstream's optional kernels at eval.
    """
    import copy
    from . import modes

    doc = _load(member)
    pins: dict = {s: copy.deepcopy(doc[s]) for s in EXECUTION_SECTIONS if isinstance(doc.get(s), dict)}
    if line is not None and modes.line_graphed(line) and not modes.stock_kernel_line(line):
        node = pins
        for key in EVAL_PATH:
            node = node.setdefault(key, {})
        for flag in KERNEL_EVAL_FLAGS:
            node.setdefault(flag, False)
    return pins


def deep_overlay(base, top, _path: Tuple[str, ...] = ()):
    """Overlay `top` on `base`, merging dicts, and return (merged, overrides, added)."""
    import copy

    out = dict(base) if isinstance(base, dict) else {}
    overrides: List[tuple] = []
    added: List[tuple] = []
    for k, v in top.items():
        p = _path + (str(k),)
        if isinstance(v, dict):
            if isinstance(out.get(k), dict):
                sub, o, a = deep_overlay(out[k], v, p)
                overrides.extend(o)
                added.extend(a)
                out[k] = sub
            elif k in out and out[k] is not None:
                overrides.append((".".join(p), out[k], v))
                out[k] = copy.deepcopy(v)
            else:
                added.extend(_leaves(v, p))
                out[k] = copy.deepcopy(v)
        else:
            if p == PRESETS_PATH and isinstance(v, list) and isinstance(out.get(k), list):
                v = list(out[k]) + [x for x in v if x not in out[k]]
            if k in out:
                if out[k] != v:
                    overrides.append((".".join(p), out[k], v))
            else:
                added.append((".".join(p), v))
            out[k] = v
    return out, overrides, added


def _leaves(doc, path: Tuple[str, ...] = ()) -> List[tuple]:
    if isinstance(doc, dict) and doc:
        out = []
        for k, v in doc.items():
            out.extend(_leaves(v, path + (str(k),)))
        return out
    return [(".".join(path), doc)]


def execution_leaves(doc) -> dict:
    out = {}
    for section in EXECUTION_SECTIONS:
        if isinstance(doc, dict) and section in doc:
            for k, v in _leaves(doc[section], (section,)):
                out[k] = v
    return out


def member_differences(caller_doc, member_doc, pinned=()) -> Tuple[List[tuple], List[tuple]]:
    """Compare the caller's trainer and model settings with the mode's, ignoring `pinned` keys."""
    mine, member = execution_leaves(caller_doc), execution_leaves(member_doc)
    pinned = set(pinned)
    kept = [
        (k, v, member.get(k, MISSING))
        for k, v in mine.items()
        if k not in pinned and (k not in member or member[k] != v)
    ]
    absent = [(k, v) for k, v in member.items() if k not in pinned and k not in mine]
    return kept, absent


def difference_words(kept, absent) -> List[str]:
    words = []
    if kept:
        words.append(
            "keys in your runner yaml that differ from the mode's, kept as written: "
            + ", ".join(f"{k}={_word(v)} (mode's value: {_word(m) if m != MISSING else MISSING})" for k, v, m in kept)
        )
    if absent:
        words.append(
            "keys set in the mode's runner yaml but not in yours use OpenFold3's defaults: "
            + ", ".join(f"{k} (mode's value: {_word(v)})" for k, v in absent)
        )
    return words


def override_words(route: str, overrides, added) -> List[str]:
    words = []
    if overrides:
        words.append(
            f"{route} mode overrides runner-yaml keys: "
            + "; ".join(f"{k} ({_word(old)} -> {_word(new)})" for k, old, new in overrides)
        )
    if added:
        words.append(
            f"{route} mode sets runner-yaml keys that your yaml does not set: "
            + ", ".join(f"{k}={_word(v)}" for k, v in added)
        )
    return words


def note(words: List[str]) -> None:
    sys.stderr.write(f"[{TAG}] note: " + "; ".join(words) + "\n")
    sys.stderr.flush()


def as_given_note(home: str, caller: str, route: str = "off") -> None:
    note(
        [
            (
                f"runner yaml {_rel(home, caller)} used as given in {route} mode (keys it does not set use "
                "OpenFold3's defaults, not the values from this mode's default runner yaml)"
            )
        ]
    )


def merge_callers(home: str, callers: List[str], out_dir: str) -> str:
    """Merge several runner yamls in argv order, later ones winning, into one file."""
    callers = [c for c in callers if c]
    if not callers:
        raise ValueError("merge_callers: no runner yaml given")
    if len(callers) == 1:
        return callers[0]
    import yaml

    doc: dict = {}
    words = [
        (
            f"merging runner yamls {', '.join(_rel(home, c) for c in callers)} in command-line order (later "
            "files override earlier ones)"
        )
    ]
    for c in callers:
        doc, overrides, _added = deep_overlay(doc, _load(c))
        if overrides:
            words.append(
                f"{_rel(home, c)} overrides: "
                + "; ".join(f"{k} ({_word(old)} -> {_word(new)})" for k, old, new in overrides)
            )
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, f"{CALLERS_PREFIX}{len(callers)}_{os.path.basename(callers[-1])}")
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(
            f"# {len(callers)} runner yamls merged in command-line order "
            f"({', '.join(_rel(home, c) for c in callers)}); written by openfold3_opt.runner_yaml.merge_callers\n"
        )
        fh.write(yaml.safe_dump(doc, default_flow_style=False, sort_keys=False))
    note(words + [f"-> {dst}"])
    return dst


def _load(path: str) -> dict:
    import yaml

    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    if doc is None:
        return {}
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: runner yaml must be a mapping, got {type(doc).__name__}")
    return doc


def _rel(home: str, path: str) -> str:
    return os.path.relpath(path, home) if path.startswith(os.path.join(home, "")) else path


def _word(v) -> str:
    return "null" if v is None else repr(v)


def compose(home: str, caller: str, member: str, pins: dict, out_dir: Optional[str], route: str) -> Tuple[str, dict]:
    """Overlay the mode's keys on the caller's yaml and return (path, record)."""
    doc = _load(caller)
    merged, overrides, added = deep_overlay(doc, pins)
    if (".".join(PRESETS_PATH), ["low_mem"], ["low_mem", "predict"]) in overrides:
        restart._warn(
            "the kit adds the predict preset after low_mem, so offloading starts only above 2,800 tokens. "
            "For all sizes, use presets: [predict, low_mem]."
        )
    pinned = [k for k, _ in _leaves(pins)] if pins else []
    kept, absent = member_differences(doc, _load(member), pinned)
    record = {
        "caller": caller,
        "member": member,
        "overrides": [[k, old, new] for k, old, new in overrides],
        "added": [[k, v] for k, v in added],
        "kept": [[k, v, m] for k, v, m in kept],
        "absent": [[k, v] for k, v in absent],
    }
    if not overrides and not added:  # Nothing changed, so reuse the caller's file.
        note(
            [
                (
                    f"runner yaml {_rel(home, caller)} already sets every key of the {route} mode configuration "
                    f"({_rel(home, member)}) and is used unchanged"
                )
            ]
            + difference_words(kept, absent)
        )
        return caller, record
    if not out_dir:
        raise ValueError("compose: an output directory is required to write the composed runner yaml")
    import yaml

    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, COMPOSED_PREFIX + os.path.basename(caller))
    note(
        [
            (
                f"runner yaml {_rel(home, caller)} merged with the {route} mode configuration "
                f"({_rel(home, member)}), written to {dst}"
            )
        ]
        + override_words(route, overrides, added)
        + difference_words(kept, absent)
    )
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(
            f"# {_rel(home, caller)} merged with the mode configuration ({_rel(home, member)}), whose keys take "
            "precedence; written by openfold3_opt.runner_yaml.compose\n"
        )
        fh.write(yaml.safe_dump(merged, default_flow_style=False, sort_keys=False))
    record["composed"] = dst
    return dst, record
