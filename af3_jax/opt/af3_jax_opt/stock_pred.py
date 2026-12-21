"""Build model command lines, and check that mode `off` enables no optimizations."""

from __future__ import annotations

import os
import re
import subprocess
from typing import Callable, List, Optional, Tuple

from opt_core import process as _process
from . import modes as _modes, settings as _settings, variants as _variants
from .stack import pins, repo_dir, venv_python


def caller_cache_dir(user_args: Optional[List[str]]) -> Optional[str]:
    """Return the last `--cache_dir` value in user_args, or None."""
    return effective_flag(list(user_args or []), _settings.CACHE_FLAG_NAME)[0]


def cache_flags(script: str, cache_dir: Optional[str], user_args: Optional[List[str]] = None) -> List[str]:
    if script != _modes.STOCK_SCRIPT:
        return [f"--{_settings.CACHE_FLAG_NAME}={cache_dir}"]
    return [] if caller_cache_dir(user_args) is not None else [_settings.EMPTY_CACHE_FLAG]


def compose(
    variant: str,
    cache_dir: Optional[str],
    user_args: Optional[List[str]] = None,
    script: str = _modes.STOCK_SCRIPT,
    mode_flags: Optional[List[str]] = None,
    launcher: Optional[List[str]] = None,
    py: Optional[str] = None,
    model_dir: Optional[str] = None,
) -> List[str]:
    """Build the model process argv, with the caller's flags last so they win."""
    needless = _settings.flag_false(user_args or [], "run_inference") and not _variants.params_dir(
        variant, model_dir=model_dir
    )
    weights = [] if needless else _variants.model_flags(variant, model_dir=model_dir)
    argv = [
        py or venv_python(), *(launcher or []), os.path.join(repo_dir(), script), *_modes.common_flags(),
        *cache_flags(script, cache_dir, user_args), *weights, *(mode_flags or []), *(user_args or []),
    ]
    return argv


def effective_flag(argv: List[str], name: str) -> Tuple[Optional[str], int]:
    """Return (value, count) of `--<name>`, using the last occurrence as absl does."""
    flag = f"--{name}"
    vals = []
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            vals.append(argv[i + 1])
        elif tok.startswith(flag + "="):
            vals.append(tok.split("=", 1)[1])
    return (vals[-1] if vals else None), len(vals)


def effective_buckets(argv: List[str], tree: Optional[str] = None) -> dict:
    """Return the effective padding buckets and their source."""
    val, n = effective_flag(argv, _settings.BUCKETS_FLAG_NAME)
    if val is None:
        return {"buckets": list(_settings.upstream_buckets(tree)), "source": "fork_default", "occurrences": 0}
    last = [int(t) for t in val.split(",") if t.strip()]
    mode_lists = {
        tuple(int(t) for t in f.split("=", 1)[1].split(","))
        for md in _modes.PAD_POLICY
        for f in _modes.pad_flags(md, tree)
    }
    return {"buckets": last, "source": "mode" if n == 1 and tuple(last) in mode_lists else "caller", "occurrences": n}


def effective_flash_impl(argv: List[str], tree: Optional[str] = None) -> dict:
    val, n = effective_flag(argv, _settings.FLASH_FLAG_NAME)
    if val is None:
        return {
            "impl": _settings.upstream_defaults(tree, (_settings.FLASH_FLAG_NAME,))[_settings.FLASH_FLAG_NAME],
            "source": "fork_default",
            "occurrences": 0,
        }
    return {"impl": val, "source": "line", "occurrences": n}


def buckets_line(eff: dict) -> str:
    from .report import line

    return line(
        "BUCKETS",
        buckets=",".join(str(b) for b in eff["buckets"]),
        source=eff["source"],
        occurrences=eff["occurrences"],
    )


def proof(env: dict, argv: List[str]) -> dict:
    prefixes = tuple(pins().get("stock_proof", {}).get("must_be_absent_prefixes", ["AF3_JAX_"]))
    present = sorted(k for k in env if k.startswith(prefixes))
    script = os.path.basename(argv[1]) if len(argv) > 1 else None
    exact_flags = _modes.exact_only(argv)
    ok = not present and script == _modes.STOCK_SCRIPT and not exact_flags
    return {
        "prefixes": list(prefixes),
        "env_present": present,
        "script": script,
        "exact_only_flags": exact_flags,
        "ok": ok,
    }


def proof_line(p: dict) -> str:
    from .report import line

    return line(
        "STOCK",
        script=p["script"],
        env_prefixes_absent=",".join(p["prefixes"]),
        env_present=p["env_present"] or "none",
        exact_only_flags=p["exact_only_flags"] or "none",
        proof="ok" if p["ok"] else "FAILED",
    )


def run_logged(argv: List[str], env: dict, cwd: str, on_line: Callable[[str], None]) -> int:
    """Run argv to completion, streaming each output line to on_line."""
    if _settings.uses_msa_server(argv):  # The search needs requests, which is installed in its own folder.
        code = "import sys; print('msa_client=' + sys.prefix + '/msa_client')"
        said = subprocess.run([argv[0], "-I", "-c", code], stdin=subprocess.DEVNULL, capture_output=True).stdout
        client = re.findall("msa_client=(/.*msa_client)", os.fsdecode(said))
        env = {**env, "PYTHONPATH": os.pathsep.join(filter(None, [env.get("PYTHONPATH"), *client]))}
    return _process.run_logged(list(argv), timeout_s=None, on_line=on_line, env=env, cwd=cwd).rc
