"""Convert a target entry file into Hydra overrides for upstream."""

from __future__ import annotations

import contextlib
import json
import os
import re
from typing import List, Tuple

KEY_ORDER = ("source", "target_filename", "target_path", "target_input", "hotspot_residues", "binder_length", "pdb_id")
TARGET_CFG = "generation.target_dict_cfg"
TASK_KEY = "generation.task_name"


class InputError(ValueError):
    """Raised when an entry file cannot be loaded or converted."""


def absolute(path) -> str:
    """Return an absolute path, resolving '..' after a symlink as open() does."""
    if os.path.realpath(found := os.path.abspath(path)) != os.path.realpath(path):
        head, up, rest = f"{path}/".rpartition("/../")
        found = os.path.abspath(os.path.join(os.path.realpath(head + up), rest.lstrip("/")))
    if os.path.exists(path) and not (os.path.exists(found) and os.path.samefile(path, found)):
        raise InputError(f"can't resolve {path}. Use a path without '..'")
    return found


def _unique(pairs) -> dict:
    """Return `dict(pairs)`, raising ValueError if a key is repeated."""
    keys = [key for key, _ in pairs]
    if repeated := [key for key in keys if keys.count(key) > 1]:
        raise ValueError(f"the key {repeated[0]!r} appears more than once")
    return dict(pairs)


def _load(path: str) -> dict:
    if not os.path.isfile(path):
        raise InputError(f"--input {path}: no such file")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if path.endswith((".yaml", ".yml")):
        try:
            import yaml
        except ImportError:
            raise InputError(f"--input {path}: reading YAML requires PyYAML. Install it, or use a JSON file") from None

        class Loader(yaml.SafeLoader):
            def compose_mapping_node(self, anchor):
                node = super().compose_mapping_node(anchor)
                _unique([(key.value, None) for key, _ in node.value if key.value != "<<"])
                return node

        try:
            return yaml.load(text, Loader)
        except Exception as e:
            raise InputError(f"--input {path}: not valid YAML ({e})") from None
    try:
        return json.loads(text, object_pairs_hook=_unique)
    except ValueError as e:
        raise InputError(f"--input {path}: not valid JSON ({e})") from None


def load_entry(path: str) -> Tuple[str, dict]:
    """Return (item, entry), resolving a relative `target_path` against the file's directory."""
    doc = _load(absolute(path))
    if isinstance(doc, dict) and set(doc) == {"target_dict_cfg"} and isinstance(doc["target_dict_cfg"], dict):
        doc = doc["target_dict_cfg"]
    if not isinstance(doc, dict) or len(doc) != 1:
        raise InputError(
            f"--input {path}: expected exactly one top-level key (the target name), but found "
            f"{sorted(map(str, doc)) if isinstance(doc, dict) else type(doc).__name__}"
        )
    ((item, entry),) = doc.items()
    item = str(item)
    if not item.strip():
        raise InputError(f"--input {path}: the target name is empty")
    if not isinstance(entry, dict):
        raise InputError(
            f"--input {path}: the value of {item!r} must be a dictionary of target settings, such as target_path"
        )
    tp = entry.get("target_path")
    if isinstance(tp, str) and tp and not os.path.isabs(tp):
        entry = dict(entry, target_path=absolute(os.path.join(os.path.dirname(path), tp)))
    if is_text := item in doc:
        item = item.replace(".", "_")  # Hydra would split the name at a dot.
    with contextlib.suppress(Exception):  # The run itself reports a name that Hydra can't parse.
        from hydra.core.override_parser.overrides_parser import OverridesParser

        if is_text and not isinstance(OverridesParser.create().parse_override(f"name={item}").value(), str):
            item = f"target_{item}"  # Hydra would read a name such as 1e5 as a number.
    return item, dict(entry)


def render(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    # Hydra unescapes only backslash runs before a quote, so double those runs and escape quotes.
    if isinstance(value, str):
        return (
            "'" + re.sub(r"(?<!\\)(\\*)('|\Z)", lambda m: m.group(1) * 2 + ("\\'" if m.group(2) else ""), value) + "'"
        )
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(render(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}:{render(v)}" for k, v in value.items()) + "}"
    raise InputError(
        f"the value {value!r} has an unsupported type ({type(value).__name__}). Put it in quotes to pass it as text"
    )


def ordered_keys(entry: dict) -> List[str]:
    return [k for k in KEY_ORDER if k in entry] + [k for k in entry if k not in KEY_ORDER]


def overrides(item: str, entry: dict) -> List[str]:
    """Return Hydra overrides that pass the entry to upstream.

    The entry is merged as one dict because an item name that starts with a digit cannot appear in a
    Hydra key path.
    """
    body = ",".join(f"{k}:{render(entry[k])}" for k in ordered_keys(entry))
    return [f"++{TASK_KEY}={item}", f"++{TARGET_CFG}={{{item}:{{{body}}}}}"]


def binder_length(entry: dict):
    bl = entry.get("binder_length")
    if isinstance(bl, (list, tuple)) and bl:
        return bl[-1]
    return bl if isinstance(bl, int) else None
