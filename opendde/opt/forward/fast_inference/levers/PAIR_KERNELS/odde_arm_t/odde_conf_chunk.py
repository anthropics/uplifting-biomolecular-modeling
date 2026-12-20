"""Tell `odde_arm_t` which triangle-attention calls come from the confidence head.

Each `mha` module gets its own hooks because the offload path bypasses the pair stack's forward.
"""

import atexit
import json
import os
import sys
import weakref

__version__ = "0.1.0"

PATHS = ("module", "offload_rows")
COUNTS = {
    "version": __version__, "bound": 0, "models": 0, "calls": 0, "blocks": 0,
    "paths": {}, "core": {}, "stock": {}, "unmarked": {}, "rows": {}, "module_chunks": 0, "errors": {},
}
_BOUND = weakref.WeakSet()  # Pair stacks already hooked.
_HOOKS = []
_STACK = []


def _log(msg):
    print(f"[odde_conf_chunk] {msg}", file=sys.stderr, flush=True)


def _bump(key, sub=None, n=1):
    if sub is None:
        COUNTS[key] = int(COUNTS.get(key) or 0) + n
    else:
        d = COUNTS.setdefault(key, {})
        d[sub] = int(d.get(sub) or 0) + n


def _arm():
    return sys.modules.get("odde_arm_t")


def _form(args, kwargs):
    """Return (n_rows, n_keys) from q_x of shape [*, n_rows, n_keys, c]."""
    q = (kwargs or {}).get("q_x")
    if q is None and args:
        q = args[0]
    try:
        return (int(q.shape[-3]) if q.dim() >= 3 else 1), int(q.shape[-2])
    except Exception:  # noqa: BLE001
        return None, None


def _pre(mod, args, kwargs=None):
    A = _arm()
    st = getattr(A, "STATE", None)
    c = getattr(A, "COUNTS", None) or {}
    path = "module" if (st is not None and int(st.get("in_conf") or 0) > 0) else "offload_rows"
    rows, keys = _form(args, kwargs)
    _STACK.append((path, int(c.get("att_conf_calls") or 0), int(c.get("att_conf_prov_calls") or 0), rows, keys))
    if st is not None:
        st["in_conf"] = int(st.get("in_conf") or 0) + 1
    return None


def _post(mod, args, *rest):
    A = _arm()
    st = getattr(A, "STATE", None)
    if st is not None and int(st.get("in_conf") or 0) > 0:
        st["in_conf"] -= 1
    if not _STACK:
        _bump("errors", "unpaired_post")
        return None
    path, calls0, prov0, rows, keys = _STACK.pop()
    c = getattr(A, "COUNTS", None) or {}
    _bump("calls")
    _bump("paths", path)
    if path == "offload_rows":
        _bump("blocks")
    elif rows is not None and keys is not None and rows < keys:
        _bump("module_chunks")
    if int(c.get("att_conf_prov_calls") or 0) > prov0:
        _bump("core", path)
        if path == "offload_rows" and rows is not None:
            _bump("rows", rows)
    elif int(c.get("att_conf_calls") or 0) > calls0:
        _bump("stock", path)
    else:
        _bump("unmarked", path)
    return None


def bind(model) -> dict:
    """Hook each triangle-attention `mha` in the confidence head's pair stack. Idempotent."""
    stack = getattr(getattr(model, "confidence_head", None), "pairformer_stack", None)
    if stack is None:
        COUNTS["errors"]["bind"] = "model has no confidence_head.pairformer_stack"
        return {"bound": 0, "reason": COUNTS["errors"]["bind"]}
    if stack in _BOUND:
        return {"bound": COUNTS["bound"], "already": True}
    n = 0
    for blk in list(getattr(stack, "blocks", None) or []):
        for name in ("tri_att_start", "tri_att_end"):
            mha = getattr(getattr(blk, name, None), "mha", None)
            if mha is None or not hasattr(mha, "register_forward_pre_hook"):
                continue
            try:
                _HOOKS.append(mha.register_forward_pre_hook(_pre, with_kwargs=True))
            except TypeError:  # torch < 2.0 lacks `with_kwargs`, so fall back to a positional-only pre-hook.
                _HOOKS.append(mha.register_forward_pre_hook(lambda m, a: _pre(m, a, None)))
            try:
                # Decrement `in_conf` even if the forward raises.
                _HOOKS.append(mha.register_forward_hook(_post, always_call=True))
            except TypeError:
                _HOOKS.append(mha.register_forward_hook(_post))
            n += 1
    _BOUND.add(stack)
    COUNTS["bound"] += n
    COUNTS["models"] += 1
    if n == 0:
        COUNTS["errors"]["bind"] = "confidence_head.pairformer_stack has no blocks[*].tri_att_{start,end}.mha"
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            f"added hooks to {n} triangle-attention modules in the confidence head's pair stack "
            f"({len(list(getattr(stack, 'blocks', None) or []))} blocks) for the triattn_conf optimization"
        )
    return {"bound": n}


def unbind():
    for h in _HOOKS:
        try:
            h.remove()
        except Exception:  # noqa: BLE001
            pass
    _HOOKS.clear()
    _BOUND.clear()
    _STACK.clear()
    COUNTS["bound"] = 0
    COUNTS["models"] = 0


def reset_counts():
    for k in ("calls", "blocks", "module_chunks"):
        COUNTS[k] = 0
    for k in ("paths", "core", "stock", "unmarked", "rows"):
        COUNTS[k] = {}


def describe() -> dict:
    rows = dict(
        sorted(((int(k), int(v)) for k, v in (COUNTS.get("rows") or {}).items()), key=lambda kv: (-kv[1], kv[0]))
    )
    return {
        "version": __version__,
        "bound": int(COUNTS.get("bound") or 0),
        "calls": int(COUNTS.get("calls") or 0),
        "blocks": int(COUNTS.get("blocks") or 0),
        "paths": dict(COUNTS.get("paths") or {}),
        "core": dict(COUNTS.get("core") or {}),
        "stock": dict(COUNTS.get("stock") or {}),
        "unmarked": dict(COUNTS.get("unmarked") or {}),
        "rows": rows,
        "module_chunks": int(COUNTS.get("module_chunks") or 0),
        "errors": {k: str(v)[:160] for k, v in (COUNTS.get("errors") or {}).items()},
    }


def conf_path() -> str | None:
    """Return the path that ran the confidence head's triangle attention, or None."""
    p = COUNTS.get("paths") or {}
    if p.get("offload_rows"):
        if (COUNTS.get("core") or {}).get("offload_rows"):
            return "offload_rows_core"
        if (COUNTS.get("stock") or {}).get("offload_rows"):
            return "offload_rows_stock"
        return "offload_rows_unmarked"
    if p.get("module"):
        return "module"
    return None


if not getattr(sys, "_odde_conf_chunk_atexit", False):  # Register the exit log only once per process.
    sys._odde_conf_chunk_atexit = True
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        atexit.register(
            lambda: _log(
                "COUNTS@exit "
                + json.dumps(
                    sys.modules[__name__].describe() if hasattr(sys.modules.get(__name__), "describe") else describe(),
                    default=str,
                    sort_keys=True,
                )
            )
        )
