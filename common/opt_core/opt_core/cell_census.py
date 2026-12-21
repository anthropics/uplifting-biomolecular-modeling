"""Process-wide record of the kernel each dispatcher chose per call shape and dtype.

Set OPT_CORE_CELL_CENSUS to a file or directory to write a JSON dump at exit.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional

__all__ = [
    "ENV_FILE", "ENV_PRINT", "OUTCOMES", "ALERT_OUTCOMES", "TOKEN_WORDS", "KEY_FIELDS", "TOKEN_RE", "EXIT_TAG",
    "record", "set_context", "context", "table", "tokens", "alerts", "dump", "reset", "write", "cell_census_dump",
    "clean", "bucket_word", "nearest", "Nearest", "exit_lines", "EXIT_MAX_TOKENS", "SIBLING_NOTE",
    "EXACT_VOUCH_WORD", "sibling_note",
]

ENV_FILE = "OPT_CORE_CELL_CENSUS"
ENV_PRINT = "OPT_CORE_CELL_CENSUS_PRINT"
OUTCOMES = ("cell_hit", "inherited", "named_fallback", "stock", "opt_in")
ALERT_OUTCOMES = ("inherited", "named_fallback")  # Outcomes printed as they occur when OPT_CORE_CELL_CENSUS_PRINT=1.
# Regex for the reasons that mean a kernel is broken, and not merely unsuited to a call.
_BROKEN = (
    "_failed|:error:|missing_on_disk|cannot_load|cannot_be_used|digest:|payload:|loadcheck|members:_none|:carry "
    "|no_prebuilt:[^ ]*:triattn_"  # An attention library shipped for this PyTorch version is missing.
    "|:driver[: ]|CUDA_ERROR"  # The GPU driver is too old for a kernel, or rejected it.
    # A triangle multiplication kernel is missing, didn't load or build, or failed its self-test.
    "|no_sm_(80|90a)_member|v4:none|probe-failed|esm_v61:(prebuilt|gate):|native[^ ]*:(manifest|no_kernel|vectors):"
    "|(native|v4|tx_sm90a)[^ ]*:import:(?!cuequivariance)"
    "|no_cubin:(?!sm_90a[^ ]*384[^ ]*f32z)"  # No H100 kernel is shipped for float32 at width 384.
    "|no_prebuilt:[^ ]*[(]([A-Za-z]*Error|TrimulTxUnavailable:(?!no_prebuilt))"
)
TOKEN_WORDS = {
    "inherited": "UNCOVERED_CELL",
    "named_fallback": "NAMED_FALLBACK",
    "cell_hit": "CELL_HIT",
    "stock": "STOCK_CELL",
    "opt_in": "OPT_IN",
}
KEY_FIELDS = ("provider", "cc", "stack", "dtype", "shape", "bucket", "form", "word")
CONTEXT_AXES = ("engine", "mode", "card", "size")
# Marks a kernel choice tuned for the same compute capability but a different GPU or library version.
SIBLING_NOTE = "inherited_stack(measured_on=%s)"
# Rejection reason for an exact kernel not verified on the current GPU and library versions.
EXACT_VOUCH_WORD = "exact_vouch_not_recorded"
TOKEN_RE = re.compile(
    r"^(UNCOVERED_CELL|NAMED_FALLBACK|CELL_HIT|STOCK_CELL|OPT_IN):"
    r"([a-z0-9_]+)\|cc([^| ]+)\|([^| ]+)\|([^| ]+)\|([^| ]+)\|([^| ]+)\|([^| ]+)"
    r" word=(\S+)(?: refused=(\S+))? served=(\S+)(?: (?:nearest|cell)=(\S+))?(?: note=(\S+))?$"
)
SCHEMA = "opt_core.cell_census/1"
EXIT_TAG = "opt_core/cells"
EXIT_VERB = "CELLS"
EXACT_CLASSES = ("exact", "bitwise", "stock")  # Numerics classes treated as exact.

_LOCK = threading.Lock()
_ENTRIES: Dict[tuple, Dict[str, Any]] = {}
_CONTEXT: Dict[str, Any] = {}
_STATE: Dict[str, Any] = {"t0": None, "atexit": False, "seq": 0, "errors": 0, "written": None}


def clean(value: Any, limit: int = 96, keep_bar: bool = False) -> str:
    """Return `value` as one whitespace-free field, with '|' replaced unless `keep_bar`."""
    if value is None:
        return "-"
    s = str(value).strip()
    if not s:
        return "-"
    s = re.sub(r"\s+", "_", s)
    if not keep_bar:
        s = s.replace("|", "/")
    return s[:limit]


def bucket_word(n: Any, cell_id: Optional[str] = None, inside: bool = True) -> str:
    """Return a size label, such as `N<=800` inside a bucket or `N=3000` outside one."""
    if inside and cell_id:
        for part in str(cell_id).split("|"):
            if part.startswith("N<="):
                return part.split("+")[0]
    return "N=%s" % ("-" if n is None else clean(n, 24))


def _key_of(provider: str, key: Mapping[str, Any]) -> Dict[str, str]:
    out = {"provider": clean(provider, 32).lower()}
    for f in KEY_FIELDS[1:]:
        out[f] = clean(key.get(f) if isinstance(key, Mapping) else None, 96)
    if out["cc"].startswith("cc"):
        out["cc"] = out["cc"][2:] or "-"
    return out


def _token(e: Mapping[str, Any]) -> str:
    head = "%s:%s|cc%s|%s|%s|%s|%s|%s word=%s" % (
        TOKEN_WORDS[e["outcome"]], e["provider"], e["cc"], e["stack"], e["dtype"], e["shape"],
        e["bucket"], e["form"], e["word"],
    )
    if e["outcome"] == "named_fallback":
        line = "%s refused=%s served=%s" % (head, e["refused"] or "-:-", e["served"])
    elif e["outcome"] == "inherited":
        line = "%s served=%s nearest=%s" % (head, e["served"], e["cell"] or "none")
    else:
        line = "%s served=%s cell=%s" % (head, e["served"], e["cell"] or "none")
    if e.get("note") and e["note"] != "-":
        line += " note=%s" % e["note"]
    return line


def set_context(**kw: Any) -> Dict[str, Any]:
    """Merge run labels into the context that new entries carry. None removes a label."""
    with _LOCK:
        for k, v in kw.items():
            if v is None:
                _CONTEXT.pop(k, None)
            else:
                _CONTEXT[str(k)] = v if isinstance(v, (int, float, bool)) else str(v)
        return dict(_CONTEXT)


def context() -> Dict[str, Any]:
    with _LOCK:
        return dict(_CONTEXT)


def _print_level() -> int:
    v = os.environ.get(ENV_PRINT, "")
    return 2 if v == "2" else (1 if v == "1" else (-1 if v == "0" else 0))


def _arm_atexit() -> None:
    """Register the exit hook that writes the dump and prints a summary.

    Prefer `report.register_exit_tally` because `report.forced_exit` skips plain atexit hooks.
    """
    if _STATE["atexit"]:
        return
    _STATE["atexit"] = True
    if _print_level() < 0:  # With OPT_CORE_CELL_CENSUS_PRINT=0, print nothing but still write any requested dump.
        if os.environ.get(ENV_FILE):
            atexit.register(write)
        return
    try:
        from . import report as _report

        _report.register_exit_tally(EXIT_TAG, _exit_text)
    except Exception:
        atexit.register(_atexit_print)


def is_failure(refused: str) -> bool:
    """Return whether a refusal means a broken kernel, and not a tile that is too large or a GPU that is busy."""
    passing = "OutOfResources|OUT_OF_MEMORY|DEVICE_UNAVAILABLE"
    return bool(re.search(_BROKEN, clean(refused, 128) + " ")) and not re.search(passing, refused)


def record(
    provider: str,
    key: Mapping[str, Any],
    outcome: str,
    served_row: Any,
    cell_id: Optional[str] = None,
    note: str = "",
    refused: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Record how a dispatcher resolved one call key, without ever raising.

    Returns a copy of the entry, or None if it could not be recorded.
    """
    try:
        if outcome not in OUTCOMES:
            outcome = "opt_in" if outcome is None else clean(outcome, 24)
            if outcome not in OUTCOMES:
                _STATE["errors"] += 1
                return None
        k = _key_of(provider, key)
        kt = tuple(k[f] for f in KEY_FIELDS)
        served = clean(served_row, 64)
        cell = None if cell_id is None else clean(cell_id, 128, keep_bar=True)
        ref = None if refused is None else clean(refused, 128)
        nt = clean(note, 160) if note else ""
        with _LOCK:
            e = _ENTRIES.get(kt)
            if (
                e is not None
                and e["outcome"] == outcome
                and e["served"] == served
                and e["cell"] == cell
                and e["refused"] == ref
            ):
                e["n"] += 1
                return dict(e)
            was = (e and e["refused"]) or ""
            if is_failure(was):  # Keep a copy of a failure that this record replaces.
                _ENTRIES[kt + (was,)] = dict(e)
            _ENTRIES.pop(kt + (ref,), None)
            now = time.time()
            if _STATE["t0"] is None:
                _STATE["t0"] = now
            _STATE["seq"] += 1
            if e is None:
                e = dict(k)
                e.update(
                    outcome=outcome,
                    served=served,
                    cell=cell,
                    refused=ref,
                    note=nt,
                    n=1,
                    revised=0,
                    seq=_STATE["seq"],
                    t=round(now - _STATE["t0"], 3),
                    context=dict(_CONTEXT),
                )
            else:
                e.update(
                    outcome=outcome,
                    served=served,
                    cell=cell,
                    refused=ref,
                    note=nt,
                    n=e["n"] + 1,
                    revised=e["revised"] + 1,
                    seq=_STATE["seq"],
                    context=dict(_CONTEXT),
                )
            e["token"] = _token(e)
            _ENTRIES[kt] = e  # Store it last, so an interrupt can't leave an entry without its token.
            out = dict(e)
            _arm_atexit()
        lvl = _print_level()
        if lvl >= 2 or (lvl == 1 and outcome in ALERT_OUTCOMES):
            print(out["token"], file=sys.stderr, flush=True)
        return out
    except Exception:
        _STATE["errors"] = int(_STATE.get("errors", 0) or 0) + 1
        return None


class Nearest(tuple):
    """(cell_id, relation, why) returned by `nearest`."""

    __slots__ = ()

    def __new__(cls, cell_id, relation, why):
        return tuple.__new__(cls, (cell_id, relation, why))

    cell_id = property(lambda self: self[0])
    relation = property(lambda self: self[1])
    why = property(lambda self: self[2])


def _is_exact_class(cls: Any) -> bool:
    return str(cls or "").lower().startswith(EXACT_CLASSES)


def _cls_ok(query_cls: Any, cand_cls: Any) -> bool:
    if not _is_exact_class(query_cls):
        return True
    c = str(cand_cls or "").lower()
    return bool(c) and c.startswith(EXACT_CLASSES)


def _vouched_on(c: Mapping[str, Any]) -> List[Any]:
    """Return the library versions that table entry `c` was verified on."""
    v = c.get("vouched_on")
    if v is None:
        v = c.get("stack")
    if v is None:
        return []
    return list(v) if isinstance(v, (list, tuple, set, frozenset)) else [v]


def nearest(query: Mapping[str, Any], candidates: Iterable[Mapping[str, Any]]) -> Nearest:
    """Pick the smallest compatible table entry that covers the query's size, else the largest.

    For exact numerics, accept only entries verified as exact on the query's library versions.
    """
    try:
        n = int(query.get("n"))
    except (TypeError, ValueError):
        return Nearest(None, None, "n:unparsable")
    pool = [c for c in candidates if isinstance(c, Mapping) and c.get("id") is not None]
    if not pool:
        return Nearest(None, None, "family:empty")
    for guard in ("cc", "dtype", "cls", "vouch", "form", "shape"):
        if guard == "cls":
            kept = [c for c in pool if _cls_ok(query.get("cls"), c.get("cls"))]
        elif guard == "vouch":
            if not _is_exact_class(query.get("cls")):
                continue
            st = query.get("stack")
            want = clean(st, 96, keep_bar=True) if st not in (None, "") else None
            kept = (
                []
                if want is None
                else [c for c in pool if want in {clean(v, 96, keep_bar=True) for v in _vouched_on(c)}]
            )
            if not kept:
                return Nearest(None, None, "vouch:%s" % (clean(st, 48) if want is not None else "stack_unknown"))
        else:
            want = clean(query.get(guard), 96, keep_bar=True)
            kept = [c for c in pool if clean(c.get(guard), 96, keep_bar=True) == want]
        if not kept:
            return Nearest(None, None, "%s:%s" % (guard, clean(query.get(guard), 48)))
        pool = kept
    sized = []
    for c in pool:
        try:
            sized.append((int(c.get("size")), c))
        except (TypeError, ValueError):
            continue
    if not sized:
        return Nearest(None, None, "size:none_measured")
    at_or_above = sorted((sz, str(c["id"])) for sz, c in sized if sz >= n)
    if at_or_above:
        return Nearest(at_or_above[0][1], "covered", "bucket:N<=%d" % at_or_above[0][0])
    best = sorted(((abs(sz - n), -sz, str(c["id"])) for sz, c in sized))[0]
    return Nearest(best[2], "nearest_size", "nearest:N<=%d" % -best[1])


def table() -> List[Dict[str, Any]]:
    """Return copies of all entries in first-recorded order."""
    with _LOCK:
        return [dict(e) for e in _ENTRIES.values()]


def tokens(outcomes: Optional[Iterable[str]] = None) -> List[str]:
    """Return each entry's log line, optionally filtered by outcome."""
    keep = None if outcomes is None else set(outcomes)
    return [e["token"] for e in table() if keep is None or e["outcome"] in keep]


def alerts() -> List[str]:
    """Return the UNCOVERED_CELL and NAMED_FALLBACK lines."""
    return tokens(ALERT_OUTCOMES)


def reset() -> None:
    """Forget all entries and the context. Dispatcher caches are not cleared."""
    with _LOCK:
        _ENTRIES.clear()
        _CONTEXT.clear()
        _STATE.update(t0=None, seq=0, written=None)


def _counts(entries: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    c = {o: 0 for o in OUTCOMES}
    for e in entries:
        c[e["outcome"]] = c.get(e["outcome"], 0) + 1
    return c


def dump(fmt: str = "json") -> str:
    """Return the recorded entries as JSON or TSV text."""
    rows = table()
    if fmt == "tsv":
        cols = (
            list(KEY_FIELDS)
            + ["outcome", "served", "cell", "refused", "note", "n", "revised"]
            + list(CONTEXT_AXES)
            + ["token"]
        )
        lines = ["\t".join(cols)]
        for e in rows:
            ctx = e.get("context") or {}
            vals = [str(e.get(c, "")) if c not in CONTEXT_AXES else str(ctx.get(c, "")) for c in cols]
            lines.append("\t".join("" if v == "None" else v for v in vals))
        return "\n".join(lines) + "\n"
    if fmt != "json":
        raise ValueError("fmt must be 'json' or 'tsv' (got %r)" % (fmt,))
    doc = {
        "schema": SCHEMA,
        "pid": os.getpid(),
        "context": context(),
        "counts": _counts(rows),
        "errors": int(_STATE.get("errors", 0) or 0),
        "tokens": [e["token"] for e in rows],
        "alerts": [e["token"] for e in rows if e["outcome"] in ALERT_OUTCOMES],
        "entries": rows,
    }
    return json.dumps(doc, indent=1, sort_keys=False, default=str) + "\n"


def cell_census_dump(fmt: str = "json") -> str:
    return dump(fmt)


def _target_path(value: str) -> str:
    if value.endswith(("/", os.sep)) or os.path.isdir(value):
        return os.path.join(value, "cell_census.%d.json" % os.getpid())
    return value


def write(path: Optional[str] = None) -> Optional[str]:
    """Atomically write the JSON dump to `path` or $OPT_CORE_CELL_CENSUS. Never raises."""
    value = path or os.environ.get(ENV_FILE)
    if not value:
        return None
    try:
        target = _target_path(str(value))
        d = os.path.dirname(os.path.abspath(target))
        if d and not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
        tmp = target + ".tmp%d" % os.getpid()
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(dump("json"))
        os.replace(tmp, target)
        _STATE["written"] = target
        return target
    except Exception as e:  # Runs at exit, so report instead of raising.
        print("opt_core.cell_census: could not write %r: %s: %s" % (value, type(e).__name__, e), file=sys.stderr)
        return None


EXIT_MAX_TOKENS = 400  # Maximum number of alerts printed at exit.


def exit_lines(max_tokens: Optional[int] = EXIT_MAX_TOKENS) -> List[str]:
    """Return the exit summary line and up to `max_tokens` alert lines."""
    rows = table()
    c = _counts(rows)
    ctx = context()
    al = [e["token"] for e in rows if e["outcome"] in ALERT_OUTCOMES]
    head = "[opt_core] %s pid=%d keys=%d %s alerts=%d dump=%s" % (
        EXIT_VERB,
        os.getpid(),
        len(rows),
        " ".join("%s=%d" % (o, c[o]) for o in OUTCOMES),
        len(al),
        _STATE.get("written") or "none",
    )
    if ctx:
        head += " context=" + ",".join("%s:%s" % (k, clean(v, 32)) for k, v in ctx.items())
    if max_tokens is not None and len(al) > int(max_tokens):
        rest = len(al) - int(max_tokens)
        al = al[: int(max_tokens)] + [
            "[opt_core] %s pid=%d more=%d (the full list is in the dump and in opt_core.cell_census.alerts())"
            % (EXIT_VERB, os.getpid(), rest)
        ]
    return [head] + al


def _exit_text() -> str:
    """Write the dump if configured and return the text to print at exit."""
    write()
    lines = exit_lines()
    if os.environ.get("MODEL_OPT_VERBOSE") == "1" or _print_level() > 0:
        return "\n".join(lines)
    lines = alerts()  # Unlike the summary above, this list isn't truncated.
    failed = [line for line in lines if re.match(f"NAMED_FALLBACK:.*({_BROKEN})", line)][:EXIT_MAX_TOKENS]
    if failed:
        return "\n".join(["[opt_core] WARNING: these GPU kernels failed, so slower ones were used:", *failed])
    routine = "no_family|no_row|exact_vouch_below|fast_layernorm_ext|aten_rowwise_path|needs_triton_gluon"
    if any(re.match(f"NAMED_FALLBACK:(?!.*({routine}))", line) for line in lines):
        return (
            "[opt_core] NOTE some operations couldn't use the fastest GPU kernel, which is normal for some inputs "
            "and GPUs. Set MODEL_OPT_VERBOSE=1 for details."
        )
    return ""


def _atexit_print() -> None:
    try:
        text = _exit_text()
        if text:
            sys.stderr.write(text + "\n")
            sys.stderr.flush()
    except Exception:
        pass


def sibling_note(measured_on: Any, extra: str = "") -> str:
    return (SIBLING_NOTE % clean(measured_on, 96)) + ((";" + extra) if extra else "")
