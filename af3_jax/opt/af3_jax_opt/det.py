"""Log the autotune caches that make outputs deterministic.

Outputs are bit-identical only across runs with the same autotune cache, GPU model, JAX version
and settings.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from typing import List, Optional, Sequence


def _walk(root: str) -> List[str]:
    out = []
    for d, _, fs in os.walk(root):
        for f in fs:
            out.append(os.path.relpath(os.path.join(d, f), root))
    return sorted(out)


def cache_digest(cache_dir: Optional[str]) -> Optional[dict]:
    """Hash all files in the cache directory, or return None if it is missing."""
    if not cache_dir or not os.path.isdir(cache_dir):
        return None
    from .stack import sha256_file

    files = _walk(cache_dir)
    h = hashlib.sha256()
    for rel in files:
        p = os.path.join(cache_dir, rel)
        with contextlib.suppress(OSError):  # Another run can rename a file meanwhile.
            h.update(f"{rel}\0{os.path.getsize(p)}\0{sha256_file(p)}\n".encode())
    return {"dir": cache_dir, "files": len(files), "sha256": h.hexdigest()}


XLA_CACHES_ENV = "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"
# XLA per-fusion autotune results, as in jax/_src/compiler.py get_compile_options.
AUTOTUNE_SUBDIR = os.path.join("jax", "xla_gpu_per_fusion_autotune_cache_dir")
AUTOTUNE_WORD = "xla_gpu_per_fusion_autotune_cache_dir"


def xla_caches_state(environ: Optional[dict] = None) -> dict:
    """Report whether the persistent cache will store XLA's per-fusion autotune results."""
    env = os.environ if environ is None else environ
    if XLA_CACHES_ENV not in env:
        return {"word": "default", "carried": True}
    v = str(env[XLA_CACHES_ENV]).strip()
    return {"word": v or "blank", "carried": v == "all" or AUTOTUNE_WORD in v}


def autotune_entries(cache_dir: Optional[str]) -> Optional[int]:
    d = os.path.join(cache_dir, AUTOTUNE_SUBDIR) if cache_dir else None
    if not d or not os.path.isdir(d):
        return None
    return sum(1 for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)))


def detclass_line(cache_dir: Optional[str], environ: Optional[dict] = None) -> str:
    """Format the log line on whether the cache holds XLA autotune results."""
    from .report import line

    st = xla_caches_state(environ)
    n = autotune_entries(cache_dir)
    note = (
        None
        if st["carried"]
        else (
            f"exact==off_not_expected({XLA_CACHES_ENV}={st['word']}"
            ":the_class_cannot_carry_XLA_autotune_results;unset_it)"
        )
    )
    return line(
        "DETCLASS",
        carrier="xla_autotune_results",
        dir=os.path.join(cache_dir, AUTOTUNE_SUBDIR) if cache_dir else None,
        entries=n if n is not None else "absent",
        xla_caches=st["word"],
        state="carried" if st["carried"] else "not_carried",
        note=note,
    )


TOKAMAX_TABLE = "tokamax_autotune.json"  # Tokamax autotuning table, as in run_alphafold.py _autotune_cache_path.
# Tokamax fallback for shapes missing from the autotuning table, as in tokamax/_src/config.py.
TOKAMAX_POLICY_FLAG = "tokamax_autotuning_cache_miss_fallback"
TOKAMAX_POLICY_DEFAULT = "heuristics"
TOKAMAX_RX = {
    "loaded": re.compile(r"^Loading tokamax autotune cache from (?P<path>\S+)"),
    "saved": re.compile(r"^Tokamax autotune cache saved to (?P<path>\S+)"),
    "unavailable": re.compile(r"^Tokamax autotune unavailable \((?P<exc>\w+)"),
}


def tokamax_table_path(cache_dir: Optional[str]) -> Optional[str]:
    return os.path.join(cache_dir, TOKAMAX_TABLE) if cache_dir else None


def tokamax_table(cache_dir: Optional[str]) -> dict:
    from .stack import sha256_file

    path = tokamax_table_path(cache_dir)
    out = {"path": path, "present": bool(path and os.path.isfile(path)), "bytes": None, "sha256": None, "entries": None}
    if out["present"]:
        out["bytes"], out["sha256"] = os.path.getsize(path), sha256_file(path)
        try:
            with open(path, encoding="utf-8") as f:
                doc = json.load(f)
            out["entries"] = len(doc.get("data") or []) if isinstance(doc, dict) else None
        except (ValueError, OSError):
            out["entries"] = None
    return out


def tokamax_policy(argv: Sequence[str]) -> str:
    """Return the tokamax cache-miss fallback from argv, else tokamax's default."""
    val = TOKAMAX_POLICY_DEFAULT
    for i, t in enumerate(argv):
        if t.startswith(f"--{TOKAMAX_POLICY_FLAG}="):
            val = t.split("=", 1)[1]
        elif t == f"--{TOKAMAX_POLICY_FLAG}" and i + 1 < len(argv):
            val = argv[i + 1]
    return val


def is_tokamax_line(ln: str) -> bool:
    return any(rx.match(ln.strip()) for rx in TOKAMAX_RX.values())


def tokamax_account(before: dict, after: dict, lines: Sequence[str], argv: Sequence[str]) -> dict:
    if after.get("present"):
        state = (
            ("loaded" if before.get("sha256") == after.get("sha256") else "rewritten")
            if before.get("present")
            else "written"
        )
    else:
        state = "absent"
    autotune = "none"
    for ln in lines:
        for name, rx in TOKAMAX_RX.items():
            m = rx.match(ln.strip())
            if m:
                autotune = f"unavailable:{m.group('exc')}" if name == "unavailable" else name
    return {
        "path": after.get("path") or before.get("path"),
        "state": state,
        "entries": after.get("entries"),
        "sha256": after.get("sha256"),
        "sha256_before": before.get("sha256"),
        "bytes": after.get("bytes"),
        "policy": tokamax_policy(argv),
        "autotune": autotune,
    }


def tokamax_line(acc: dict) -> str:
    from .report import line

    return line(
        "TOKAMAX",
        table=acc.get("path") or "none",
        state=acc["state"],
        entries=acc["entries"] if acc.get("entries") is not None else "na",
        sha256=(acc.get("sha256") or "none")[:16],
        policy=acc["policy"],
        autotune=acc["autotune"],
    )


CACHEKEY_RX = re.compile(r"^\[af3-jax-opt\] CACHEKEY accelerator=(?P<word>\S+) jax=(?P<jax>\S+)")
CACHE_KEY_DEFAULT = "topology"


def is_cachekey_line(ln: str) -> bool:
    return bool(CACHEKEY_RX.match(ln.strip()))


def cache_key_word(lines: Sequence[str]) -> str:
    """Return the cache key's accelerator component parsed from the log lines."""
    for ln in lines:
        m = CACHEKEY_RX.match(ln.strip())
        if m:
            return m.group("word")
    return CACHE_KEY_DEFAULT


def cache_line(cache_dir: Optional[str], when: str, key: Optional[str] = None) -> str:
    from .report import line

    d = cache_digest(cache_dir)
    extra = {"cache_key": key} if key else {}
    if not d:
        return line("CACHE", when=when, dir=cache_dir, state="absent", **extra)
    return line("CACHE", when=when, dir=cache_dir, files=d["files"], sha256=d["sha256"][:16], **extra)
