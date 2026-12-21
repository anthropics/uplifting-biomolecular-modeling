"""Fused triangle multiplication for the channel-major path in `trimul_layout`.

Each call runs a fused Pallas kernel or falls back to plain XLA. Results are not bit-identical
to upstream's.
"""

from typing import Any, Dict

LEVER = "F8"
NAME = "trimul_fused"
MODULE = "mosaic.fast.trimul_fused"
KLASS = "fast"
LAYOUT_MODULE = "mosaic.fast.trimul_layout"  # Provides the `set_body` hook used here.
OP_MODULE = "mosaic.fast.trimul_provider"
SETTING = "fast"
WORDS = ("fast", "big")
SPEC_WORDS = "'stock' | 'off' (F6's XLA body) | " + " | ".join(repr(w) for w in WORDS)
ENV_REQUIRED: Dict[str, str] = {}
EXPECTED_FALLBACKS = ()

STATE: Dict[str, Any] = {
    "installed": False,
    "spec": None,
    "on": False,
    "ledger": None,
    "probe": "unprobed",
    "op_version": "none",
    "word": "none",
    "probe_facts": "none",
}


class Refusal(RuntimeError):
    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        super().__init__(f"{LEVER} {NAME}: {reason}" + (f" — {detail}" if detail else ""))


def _import(name: str):
    import importlib

    return importlib.import_module(name)


def _layout():
    try:
        return _import(LAYOUT_MODULE)
    except ImportError as e:
        raise Refusal("needs_F6", f"{LAYOUT_MODULE} not importable: {e}") from None


def _op():
    try:
        return _import(OP_MODULE)
    except ImportError as e:
        raise Refusal("op_missing", f"{OP_MODULE} is not in the installed mosaic ({type(e).__name__}: {e})") from None


def _ledger():
    from opt_core.counters import Ledger

    return Ledger(f"{LEVER}.{NAME}", impl=MODULE, origin="kit", expected=tuple(EXPECTED_FALLBACKS))


def parse(spec):
    """Parse a mode spec. None means SETTING, and 'off' disables the fused op."""
    word = SETTING if spec is None else str(spec).strip().lower()
    if word in ("stock", "off"):
        return {"on": False, "spec": "stock", "word": None}
    if word in WORDS:
        return {"on": True, "spec": word, "word": word}
    raise Refusal("unknown_spec", f"{spec!r}; words: {SPEC_WORDS}")


def _token(v) -> str:
    """Format a value as one whitespace-free token for log lines."""
    if v is None:
        return "none"
    if isinstance(v, dict):
        return "+".join(f"{_token(k)}:{_token(x)}" for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))) or "none"
    if isinstance(v, (list, tuple, set, frozenset)):
        return "+".join(_token(x) for x in (sorted(v, key=str) if isinstance(v, (set, frozenset)) else v)) or "none"
    s = "_".join(str(v).split())
    return s if s else "none"


def _body(module, x, mask, direction):
    """Count the call, then run the fused op."""
    L = STATE["ledger"]
    if L is not None:
        lead = x.shape[:-3]
        batch = 1
        for d in lead:
            batch *= int(d)
        L.serve(f"{direction}:B{batch}xN{x.shape[-2]}xC{x.shape[-1]}")
    return STATE["op"].trimul(module, x, mask, direction)


_body.__serves_dtypes__ = ("float32", "bfloat16")  # Tells `halfpair` that this body supports both float32 and bfloat16.


def install():
    STATE["installed"] = True


def installed() -> bool:
    return bool(STATE["installed"])


def uninstall():
    if STATE["on"]:
        try:
            _layout().set_body(None)
        except Exception:  # noqa: BLE001  # If `trimul_layout` was uninstalled first, its body is already reset.
            pass
    op = STATE.pop("op", None)
    if op is not None and callable(getattr(op, "reset", None)):
        op.reset()
    STATE.update(
        installed=False,
        spec=None,
        on=False,
        ledger=None,
        probe="unprobed",
        op_version="none",
        word="none",
        probe_facts="none",
    )


def configure(spec=None) -> Dict[str, Any]:
    """Switch the `trimul_layout` body to the fused op, or back to XLA."""
    cfg = parse(spec)
    if not installed():
        raise Refusal("not_installed", f"configure({spec!r}) before install()")
    T = _layout()
    if cfg["on"]:
        if not (T.installed() and T.STATE.get("on")):
            raise Refusal("needs_F6", "F8 needs F6, so install and turn on F6 first")
        op = _op()
        probe = getattr(op, "probe", None)
        try:
            verdict = probe() if callable(probe) else {"ok": True, "kind": "no_probe"}
        except Exception as e:  # noqa: BLE001
            verdict = {
                "ok": False,
                "kind": _token(getattr(e, "kind", None) or getattr(e, "reason", None) or type(e).__name__),
            }
        ok = bool(verdict.get("ok")) if isinstance(verdict, dict) else bool(verdict)
        reason = (
            _token(verdict.get("kind") or verdict.get("reason") or ("ok" if ok else "unknown"))
            if isinstance(verdict, dict)
            else ("ok" if ok else "unknown")
        )
        STATE["probe"] = "ok" if ok else reason
        STATE["probe_facts"] = (
            _token({k: v for k, v in verdict.items() if k not in ("ok", "kind", "reason", "version")})
            if isinstance(verdict, dict)
            else "none"
        )
        if not ok:
            raise Refusal(f"probe_failed:{reason}", f"{OP_MODULE}.probe() = {verdict!r}")
        if callable(getattr(op, "reset", None)):
            op.reset()
        try:
            op.configure(word=cfg["word"])
        except Exception as e:  # noqa: BLE001
            raise Refusal(
                f"op_refused:{_token(getattr(e, 'kind', None) or getattr(e, 'reason', None) or type(e).__name__)}",
                str(e),
            ) from None
        STATE["op"] = op
        STATE["op_version"] = _token(getattr(op, "VERSION", "unversioned"))
        T.set_body(_body, cfg["word"])
        STATE.update(spec=cfg["spec"], on=True, word=cfg["word"], ledger=_ledger())
    else:
        if T.installed() and T.STATE.get("body") is _body:
            T.set_body(None)
        op = STATE.pop("op", None)
        if op is not None and callable(getattr(op, "reset", None)):
            op.reset()
        STATE.update(spec=cfg["spec"], on=False, ledger=None, word="none")
    return describe()


def serves_dtypes():
    return tuple(getattr(_body, "__serves_dtypes__", ())) if STATE["on"] else ()


def _op_loaded():
    """Return the op module if already imported, so reading counters never imports it."""
    import sys

    return sys.modules.get(OP_MODULE)


def _op_words() -> Dict[str, Any]:
    """Summarize the op's call counters as flat fields."""
    op = _op_loaded()
    empty = {
        "kernel_calls": 0,
        "xla_calls": 0,
        "op_calls": 0,
        "rows": "none",
        "cells": "none",
        "op_bodies": "none",
        "op_traces": "none",
    }
    if op is None or not callable(getattr(op, "census", None)):
        return empty
    try:
        cen = dict(op.census() or {})
    except Exception:  # noqa: BLE001
        return dict(empty, op_bodies="unread")
    return {
        "kernel_calls": int(cen.get("kernel_calls", 0)),
        "xla_calls": int(cen.get("xla_calls", 0)),
        "op_calls": int(cen.get("calls", sum((cen.get("words") or {}).values()))),
        "rows": _token(cen.get("rows") or None),
        "cells": _token(cen.get("cells") or None),
        "op_bodies": _token(cen.get("words") or None),
        "op_traces": _token(cen.get("traces") or None),
    }


def describe() -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "lever": LEVER,
        "lever_name": NAME,
        "module": MODULE,
        "klass": KLASS,
        "on": int(bool(STATE["on"])),
        "spec": STATE["spec"] or "stock",
        "word": _token(STATE["word"]) if STATE["on"] else "none",
        "installed": int(installed()),
        "impl": MODULE,
        "origin": "kit",
        "op": OP_MODULE,
        "op_version": _token(STATE["op_version"]),
        "probe": _token(STATE["probe"]),
        "probe_facts": _token(STATE["probe_facts"]),
        "body": _token(STATE["word"]) if STATE["on"] else "xla",
        "layout_lever": "F6",
        **_op_words(),
    }
    L = STATE["ledger"]
    if L is not None:
        for k, v in L.fields().items():
            if k in ("name", "state", "tag", "reason", "impl", "origin"):
                continue
            out[k] = (
                v
                if isinstance(v, (int, float)) and not isinstance(v, bool)
                else (int(v) if isinstance(v, bool) else _token(v))
            )
    return out


def emit_line(tag: str = "") -> str:
    from opt_core.report import emit, lever_line

    L = STATE["ledger"]
    if L is None or not STATE["on"]:
        return emit(
            lever_line(
                tag,
                f"{LEVER}.{NAME}",
                "off",
                reason="not_configured" if not installed() else "mode_stock",
                impl=MODULE,
                origin="kit",
            )
        )
    w = _op_words()
    return emit(
        L.line(
            tag,
            body=_token(STATE["word"]),
            word=_token(STATE["word"]),
            op_version=_token(STATE["op_version"]),
            kernel_calls=w["kernel_calls"],
            xla_calls=w["xla_calls"],
            rows=w["rows"],
            cells=w["cells"],
        )
    )


def gate():
    """Raise if the optimization is installed but unused, or has inconsistent counters."""
    L = STATE["ledger"]
    if L is None or not STATE["on"]:
        if installed():
            raise Refusal("not_configured", f"{LEVER} is installed, but was not turned on with configure()")
        return
    g = L.gate(f"{LEVER}.{NAME}")
    if not g.ok:
        raise Refusal("lever_gate", str(g.reason))
    if L.served == 0:
        raise Refusal("nothing_served", f"{LEVER} is on, but no triangle multiplication used it")
    w = _op_words()
    if w["op_calls"] and w["kernel_calls"] + w["xla_calls"] != w["op_calls"]:
        raise Refusal(
            "op_census_open",
            f"call counts don't add up: {w['op_calls']} in total, but {w['kernel_calls']} used the kernels and "
            f"{w['xla_calls']} used XLA",
        )
