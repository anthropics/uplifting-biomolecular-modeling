"""Parse run_alphafold.py flags and read their defaults from the upstream source."""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

# Upstream's attention implementation flag, as in run_alphafold.py:389-402.
FLASH_FLAG_NAME = "flash_attention_implementation"
# Model configuration flags, as in upstream's run_alphafold.py:402-407, 408-413 and 389-401.
STOCK_FLAG_NAMES = ("num_recycles", "num_diffusion_samples", FLASH_FLAG_NAME)
BOOLEAN_FLAG_NAMES = (
    "compress_large_output_files", "fix_standalone_glycans", "force_output_dir", "nojit", "of3_weights",
    "output_writer", "resolve_msa_overlaps", "run_data_pipeline", "run_inference", "save_distogram", "save_embeddings",
    "save_terms_of_use", "use_msa_server",
)
CACHE_FLAG_NAME = "cache_dir"
EMPTY_CACHE_FLAG = f"--{CACHE_FLAG_NAME}="
CWD_JAX_CACHE = "<output_dir>/jax"
FIXED_SEEDS = (1,)
STOCK_SOURCE_RELPATH = os.path.join("stock", "src", "run_alphafold.py")
_DEFINE_RX = re.compile(
    r"flags\.DEFINE_\w+\(\s*'(?P<name>\w+)'\s*,\s*(?:default\s*=\s*)?(?P<default>'[^']*'|[-\w.]+)", re.S
)


def upstream_defaults(tree: Optional[str] = None, names: Tuple[str, ...] = STOCK_FLAG_NAMES) -> Dict[str, str]:
    from .stack import tree_home

    path = os.path.join(tree or tree_home(), STOCK_SOURCE_RELPATH)
    with open(path, encoding="utf-8") as f:
        src = f.read()
    found = {
        m.group("name"): m.group("default").strip("'") for m in _DEFINE_RX.finditer(src) if m.group("name") in names
    }
    missing = [n for n in names if n not in found]
    if missing:
        raise RuntimeError(f"{path}: flags {missing} not found. The file may have been edited")
    return {n: found[n] for n in names}


def default_in(argv: List[str], name: str) -> str:
    """Return an int flag's default from the possibly edited script being run, else upstream's."""
    for script in (word for word in argv[1:] if word.endswith(".py") and os.path.isfile(word)):
        with open(script, encoding="utf-8") as f:
            for found in _DEFINE_RX.finditer(f.read()):
                if found["name"] == name and found["default"].isdigit():
                    return found["default"]
    return upstream_defaults()[name]


BUCKETS_FLAG_NAME = "buckets"
_DEFINE_LIST_RX = re.compile(
    r"flags\.DEFINE_list\(\s*'(?P<name>\w+)'\s*,\s*(?:#[^\n]*\n\s*)*\[(?P<items>[^\]]*)\]", re.S
)


def upstream_buckets(tree: Optional[str] = None) -> List[int]:
    from .stack import tree_home

    path = os.path.join(tree or tree_home(), STOCK_SOURCE_RELPATH)
    with open(path, encoding="utf-8") as f:
        src = f.read()
    for m in _DEFINE_LIST_RX.finditer(src):
        if m.group("name") == BUCKETS_FLAG_NAME:
            items = [t.strip().strip("'\"") for t in m.group("items").replace("\n", " ").split(",") if t.strip()]
            out = [int(t) for t in items]
            if not out or out != sorted(out):
                raise RuntimeError(
                    f"{path}: --{BUCKETS_FLAG_NAME} default {out} is empty or not increasing. The "
                    "file may have been edited"
                )
            return out
    raise RuntimeError(
        f"{path}: flags.DEFINE_list('{BUCKETS_FLAG_NAME}', [...]) not found. The file may have been edited"
    )


def stated(tokens: List[str], names: Tuple[str, ...] = STOCK_FLAG_NAMES) -> List[str]:
    """Return the caller's tokens that set any of `names`, in order."""
    flags = [t for t in tokens if t.split("=", 1)[0] in {"--" + n for n in names}]
    return flags + ["--jax_backend=cpu"] * on_cpu(tokens)


def flag_value(tokens: List[str], name: str) -> Optional[str]:
    for t in tokens:
        if t == name:
            return "true"
        if t.startswith(name + "="):
            return t.split("=", 1)[1]
    return None


def flag_false(tokens: List[str], name: str) -> bool:
    """Return True if the last setting of boolean flag `name` turns it off.

    Pass `name` without leading dashes, unlike `flag_value` and `flag_int`.
    """
    off = False
    for t in tokens:
        if t == f"--no{name}":
            off = True
        elif t == f"--{name}" or t.startswith(f"--{name}="):
            v = t.split("=", 1)[1].strip().lower() if "=" in t else "true"
            off = v in ("false", "0", "no", "f", "n")
    return off


def spelled_out(tokens, in_file: bool = False) -> List[str]:
    """Expand --flagfile and normalize single-dash flags."""
    plain, typed, tokens = [], [], (t for t in tokens if t != "--")
    for token in tokens:
        token = re.sub(r"^-(?=[a-z]\w+(=|$))", "--", token)
        name, equals, file = token.partition("=")
        if name == "--flagfile":
            if not equals and (file := next(tokens, None)) is None:
                raise OSError("no file was given")
            with open(os.path.expanduser(file) or os.devnull) as f:
                plain += spelled_out(
                    (line.strip() for line in f if line.strip() and not line.startswith(("#", "//"))), True
                )
            plain += [word for word in typed if "use_msa_server" not in word] + ["--nouse_msa_server"] * flag_false(
                typed, "use_msa_server"
            )
        else:
            if not in_file and (
                name in ("--use_msa_server", "--nouse_msa_server", "--msa_server_url")
                or plain[-1:] == ["--msa_server_url"]
            ):
                typed.append(token)
            plain.append(token)
    return plain


def refuse_stray_values(tokens: List[str]) -> None:
    """Reject a stray argument after a boolean flag."""
    for flag, word in zip(tokens, tokens[1:]):
        if (found := re.fullmatch(f"--?(?:no)?({'|'.join(BOOLEAN_FLAG_NAMES)})", flag)) and not re.match(
            "(?i)--?[a-z]|(true|yes|1)$", word
        ):
            raise ValueError(
                f"unexpected {word!r} after {flag}. Write --{found[1]} alone to turn it on, or "
                f"--no{found[1]} alone to turn it off"
            )


def on_cpu(tokens: List[str]) -> bool:
    return re.findall(r"--jax_backend[= ](\w+)", " ".join(tokens).lower())[-1:] == ["cpu"]


def uses_msa_server(tokens: List[str]) -> bool:
    return not flag_false(["--nouse_msa_server", *tokens], "use_msa_server")


def expected_levers(levers: List[str], tokens: List[str]) -> List[str]:
    """Leave out optimizations these flags turn off, such as prefetching during MSA search."""
    searches = uses_msa_server(tokens) or not flag_false(["--norun_data_pipeline", *tokens], "run_data_pipeline")
    idle = {
        "L1": searches or flag_int(tokens, "--featurisation_workers") == 0,
        "WRITER": flag_false(tokens, "output_writer"),
    }
    return [lever for lever in levers if not idle.get(lever)]


def flag_int(tokens: List[str], name: str) -> Optional[int]:
    """Return the last value of flag `name` as an int, or None if absent or invalid."""
    val: Optional[str] = None
    for i, t in enumerate(tokens):
        if t.startswith(name + "="):
            val = t.split("=", 1)[1]
        elif t == name and i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
            val = tokens[i + 1]
    if val is None:
        return None
    try:
        return int(val)
    except ValueError:
        return None
