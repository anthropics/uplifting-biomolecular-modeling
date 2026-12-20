"""Exit codes and stderr log-line formatting for the kits."""

from __future__ import annotations

import atexit
import json
import os
import re
import sys
from typing import Callable, Mapping, Optional, Sequence

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = 0, 1, 2, 3  # EXIT_FAIL also covers incomplete runs.

# Default log messages for when only some optimizations are active.
PARTIAL_REFUSED = (
    "{prefix} NOT ACTIVE: partial activation — {detail}; exit "
    + str(EXIT_NOT_ACTIVE)
    + " (--allow-partial records and proceeds)"
)
PARTIAL_ALLOWED = "{prefix} PARTIAL allowed: {detail} (--allow-partial, recorded)"


def prefix(tag: str) -> str:
    return f"[{tag}]"


def join(items) -> str:
    """Join items with commas, or return `none` if empty."""
    if not items:
        return "none"
    if isinstance(items, (str, bytes)):
        return str(items)
    return ",".join(str(x) for x in items)


def kv(*pairs, **fields) -> str:
    """Format fields as `k=v` pairs, positional pairs first."""
    out = []
    for k, v in list(pairs) + list(fields.items()):
        if v is None:
            s = "none"
        elif isinstance(v, (list, tuple, set, frozenset)):
            s = join(list(v))
        elif isinstance(v, dict):
            s = ",".join(f"{a}:{b}" for a, b in v.items()) or "none"
        else:
            s = str(v)
        out.append(f"{k}={s}")
    return " ".join(out)


def line(prefix_: str, verb: str, *pairs, **fields) -> str:
    """Format a log line `<prefix> <VERB> k=v ...`."""
    body = kv(*pairs, **fields)
    return f"{prefix_} {verb}" + (" " + body if body else "")


_BLANKS = re.compile(r"\s+")


def _token(x) -> str:
    s = "none" if x is None else str(x).strip()
    return _BLANKS.sub("_", s) or "none"


def word(key: str, value=None, *parts) -> str:
    """Format a `key=value(part,...)` token, replacing whitespace with `_`."""
    body = _token(value)
    if parts:
        body += "(" + ",".join(_token(p) for p in parts) + ")"
    return f"{_token(key)}={body}"


def words_of(*items) -> list:
    out: list = []

    def add(x):
        if x is None:
            return
        if isinstance(x, str):
            if x and x not in out:
                out.append(x)
            return
        w = getattr(x, "words", None)
        if w is not None and not isinstance(x, Mapping):
            add(list(w() if callable(w) else w))
            return
        if isinstance(x, Mapping):
            add(list(x.get("words") or []))
            return
        for y in x:
            add(y)

    for it in items:
        add(it)
    return out


def with_words(text: str, words=None) -> str:
    ws = words_of(words)
    return text + (" " + " ".join(ws) if ws else "")


LEVER = "LEVER"
LEVER_STATES = ("on", "off", "skipped")
LEVER_ORIGINS = ("core", "kit")


def lever_line(
    tag: str, name: str, state: str, *pairs, reason=None, impl=None, origin=None, strategy=None, **fields
) -> str:
    """Format a per-optimization `LEVER` log line.

    `state=skipped` requires `reason`. Values may not contain whitespace, except paths, where it
    becomes %20.
    """
    if state not in LEVER_STATES:
        raise ValueError(f"lever_line: state must be one of {'|'.join(LEVER_STATES)}, not {state!r}")
    if state == "skipped" and not reason:
        raise ValueError(f"lever_line: optimization {name!r} with state=skipped needs a reason")
    rest = []
    for k, v in pairs:
        if k == "impl":
            impl = v if impl is None else impl
        elif k == "origin":
            origin = v if origin is None else origin
        elif k == "strategy":
            strategy = v if strategy is None else strategy
        elif k in ("name", "state", "reason"):
            raise ValueError(f"lever_line: {k!r} is a reserved key, pass it as its own argument")
        else:
            rest.append((k, v))
    if impl is None or str(impl) == "":
        raise ValueError(f"lever_line: optimization {name!r} needs impl=<module or kernel@version>")
    if origin not in LEVER_ORIGINS:
        raise ValueError(
            f"lever_line: optimization {name!r}: origin must be one of {'|'.join(LEVER_ORIGINS)}, got {origin!r}"
        )
    if strategy is not None:
        strategy_form(str(strategy))
    head = (
        [("name", name), ("state", state)]
        + ([("reason", reason)] if reason is not None else [])
        + [("impl", impl), ("origin", origin)]
    )
    if strategy is not None:
        head.append(("strategy", strategy))
    all_pairs = head + rest + list(fields.items())
    for at, (k, v) in enumerate(all_pairs):
        text = kv((k, v))
        if os.sep in text:  # Encode spaces in paths as %20.
            all_pairs[at] = k, re.sub(r"\s", "%20", text[len(f"{k}=") :])
        elif any(c.isspace() for c in text):
            raise ValueError(
                f"lever_line: optimization {name!r}: the value of {k!r} contains whitespace ({text!r}), "
                "values must be single tokens"
            )
    return line(prefix(tag), LEVER, *all_pairs)


STRATEGY_FORMS = ("F<k>.<name>", "LOCAL.<name>")
_STRATEGY_RX = re.compile(r"(?:F[0-9]+|LOCAL)\.\S+")


def strategy_form(sid: str) -> str:
    if _STRATEGY_RX.fullmatch(str(sid)):
        return str(sid)
    raise ValueError(f"lever_line: strategy {sid!r} is not a strategy id ({' | '.join(STRATEGY_FORMS)})")


def emit(text: str, stream=None) -> str:
    s = stream or sys.stderr
    s.write(text + "\n")
    s.flush()
    return text


def dump(rep) -> str:
    return json.dumps(rep, indent=1, sort_keys=True, default=str)


def gpu_label(gpu) -> str:
    if isinstance(gpu, Mapping):
        name = gpu.get("name")
        sm = gpu.get("sm")
        if sm in (None, "") and gpu.get("cc"):
            sm = "sm" + str(gpu["cc"]).replace(".", "")
        if not name:
            return "none"
        if sm in (None, ""):
            return str(name)
        sm = str(sm)
        return f"{name}({sm})" if sm.startswith("sm") else f"{name}(sm{sm})"
    return str(gpu) if gpu else "none"


def not_active_line(tag: str, reason: str, head: Optional[str] = None) -> str:
    return f"{prefix(tag)} NOT ACTIVE: {reason}" + (f" ({head})" if head else "")


def allow_partial(flag, env_name: str, environ: Optional[Mapping[str, str]] = None) -> bool:
    environ = os.environ if environ is None else environ
    return bool(flag) or (environ.get(env_name) or "").strip() == "1"


def verdict(rc: int, rep: Optional[Mapping], allow_partial: bool, incomplete: Optional[str] = None) -> dict:
    """Compute a finished run's final exit code and return it with summary fields."""
    rep = rep or {}
    partial = list(rep.get("partial") or [])
    code = int(rc)
    if code == EXIT_OK and incomplete:
        code = EXIT_FAIL
    elif code == EXIT_OK and partial and not allow_partial:
        code = EXIT_NOT_ACTIVE
    return {
        "exit_code": code,
        "partial": partial,
        "gated": list(rep.get("gated") or []),
        "allow_partial": bool(allow_partial),
        "incomplete": incomplete,
        "words": words_of(rep.get("words")),
    }


def partial_detail(v: Mapping, reasons: Optional[Mapping] = None) -> str:
    why = "; ".join(f"{n}: {(reasons or {}).get(n) or 'no reason recorded'}" for n in v["partial"])
    return f"levers={join(v['partial'])} ({why})"


def partial_line(tag: str, v: Mapping, reasons: Optional[Mapping] = None) -> Optional[str]:
    """Return the partial-activation line to print, or None."""
    if not v["partial"]:
        return None
    detail = partial_detail(v, reasons)
    if v["allow_partial"]:
        return PARTIAL_ALLOWED.format(prefix=prefix(tag), detail=detail)
    if v["exit_code"] == EXIT_NOT_ACTIVE:
        return PARTIAL_REFUSED.format(prefix=prefix(tag), detail=detail)
    return None


def log_once(rep: Optional[dict], line: str, stream=None) -> str:
    if not (rep or {}).get("logged"):
        print(line, file=stream or sys.stderr, flush=True)
        if rep is not None:
            rep["logged"] = True
    return line


_TALLIES: dict = {}
_VERBOSE_ONLY: set = set()
_PROBLEM = re.compile(
    r"PARTIAL|GATE_REFUSED|[a-z]Error\b|Exception\b|state=(refused|failed|error|fallback)| gate=(refused|FAIL)"
    r"|(error|fail|failed|failure|mismatch|gates_refused|graph_fallback)s?['\"]?[=:] ?(?!0|[nN]one|null|[fF]alse|<0|\{\}|\[\]|-)\S"
    r"|(reason|fallback|_by|aside)=[^\s=]*(fail|error|cannot_run|card_off|unavailable|no_prebuilt|not_recorded|arch:|no-cell)(?!\w*=)"
    r"|no_sampler_graph|refused:exactln|dit_attn=\S*(refused|not_served):|reason=num_workers0| partial=1"
    r"|reason=(fallback|fell_back|unsupported_card|mismatch|missing|not_applied|route_check|nothing_wrapped)")
_TALLIES_PRINTED: set = set()

TALLY_IDENTITY_KEYS = ("installed", "armed", "active", "mode", "state", "n_gpu", "rank", "group")
TALLY_VALUE_CHARS = 40


def _tally_scalar(v, limit: int = TALLY_VALUE_CHARS) -> str:
    s = "none" if v is None else str(v)
    return s if len(s) <= limit else s[: max(1, limit - 1)] + "…"


def tally_fields(
    stats: dict, *, identity_keys: Sequence[str] = TALLY_IDENTITY_KEYS, max_fields: Optional[int] = None
) -> list:
    """Format per-module counters as `module={k=v,...}`, identity keys first."""
    out = []
    for mod, d in (stats or {}).items():
        if not isinstance(d, dict):
            out.append(f"{mod}={_tally_scalar(d)}")
            continue
        ident = [k for k in identity_keys if k in d]
        rest = sorted(k for k in d if k not in ident)
        keys = ident + rest
        shown = keys if max_fields is None else keys[: max(0, int(max_fields))]
        parts = []
        for k in shown:
            v = d[k]
            if isinstance(v, dict):
                parts.append(f"{k}=<{len(v)}keys>")
            elif isinstance(v, (list, tuple, set, frozenset)):
                parts.append(f"{k}=<{len(v)}items>")
            else:
                parts.append(f"{k}={_tally_scalar(v)}")
        if len(shown) < len(keys):
            parts.append(f"…+{len(keys) - len(shown)}")
        out.append(f"{mod}={{" + ",".join(parts) + "}")
    return out


def exit_tally_line(tag: str, fields: Optional[str], pid: Optional[int] = None, source: str = "memory") -> str:
    pid = os.getpid() if pid is None else pid
    if fields:
        return f"{prefix(tag)} EXIT pid={pid} source={source} {fields}"
    return (
        f"{prefix(tag)} EXIT pid={pid} no optimization counters: the kit's optimization modules were "
        "never loaded in this process"
    )


def is_shown(line: str) -> bool:
    """Return True if MODEL_OPT_VERBOSE=1 or the line reports a problem."""
    return os.environ.get("MODEL_OPT_VERBOSE") == "1" or bool(_PROBLEM.search(line))


def print_status(*lines: str) -> None:
    sys.stderr.write("".join(line + "\n" for line in lines if is_shown(line)))


def _print_exit_tally(tag: str, line_of: Callable[[], str]) -> None:
    _TALLIES_PRINTED.add(tag)
    try:
        line = line_of()
        if tag in _VERBOSE_ONLY:
            line = "\n".join(filter(is_shown, line.split("\n")))
        if not line:
            return
    except Exception as e:  # noqa: BLE001
        line = f"{prefix(tag)} EXIT tally failed: {e!r}"
    try:
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


def forced_exit(code: int) -> None:
    """Print any unprinted EXIT counter lines, flush, then call `os._exit(code)`.

    Other atexit hooks do not run.
    """
    for tag, line_of in reversed(list(_TALLIES.items())):
        if tag not in _TALLIES_PRINTED:
            _print_exit_tally(tag, line_of)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    os._exit(int(code))


def register_exit_tally(tag: str, line_of: Callable[[], str], verbose_only: bool = False) -> bool:
    """Print the kit's EXIT line at interpreter exit, once per tag.

    atexit hooks run in LIFO order, so register first to print last.
    """
    if tag in _TALLIES:
        return False
    _TALLIES[tag] = line_of
    if verbose_only:  # Print only if the line reports a problem or MODEL_OPT_VERBOSE=1.
        _VERBOSE_ONLY.add(tag)
    atexit.register(_print_exit_tally, tag, line_of)
    return True
