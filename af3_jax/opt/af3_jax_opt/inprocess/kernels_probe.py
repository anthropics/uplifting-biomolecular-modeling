"""Report which tokamax kernels a model process actually uses.

Wraps the attention and GLU entry points in pass-through counters, prints the resolved
implementations at the first call, and may exit if they contradict OPT_KERNELS_EXPECT. The GLU
fallback chain follows gated_linear_unit/api.py:105-107.

Import only the standard library at module level.
"""

import os
import sys
import threading

PREFIX = "[af3-jax-opt]"
ENV_EXPECT = "OPT_KERNELS_EXPECT"  # Expected values as `k=v;k=v`.
EXIT_REFUSED = 5
REFUSE_GRACE_S = 60.0  # Grace period in seconds before a forced exit.
STOCK_MODULES = "alphafold3.model.network.modules"
# Values must match those returned by `kernels.site_owner`, or the probe rejects the run.
SITE_CLASSES = {
    ("af3_pallas_levers", "_TokamaxProxy"): "attncfg",
    ("af3_pallas_levers", "TriangleMultiplication"): "glut",
    ("patch", "FlashGridSelfAttention"): "fpf",
    ("patch", "FlashTriangleMultiplication"): "fpf",
}
READING_KEYS = (
    "flag", "dpa_site", "triatt_site", "trimul_site", "transition_site", "attn_impls", "attn_class", "attn_supported",
    "glu_impls", "glu_chain", "glu_head", "tokamax", "jax", "backend", "device", "cc", "xla_flags", "prealloc",
    "mem_fraction", "first", "pid",
)

_LOCK = threading.Lock()
_STATE = {"armed": False, "fired": False, "dpa": {}, "glu": {}, "lines": 0}


def parse_expect(text):
    out = {}
    for tok in (text or "").split(";"):
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def verdict(reading, expect):
    """Return reasons why `reading` contradicts `expect`, empty if none."""
    reasons = []
    for k, want in expect.items():
        got = str(reading.get(k, "unread"))
        if k == "attn_class":
            if got in ("absent", "unread"):
                reasons.append(
                    f"flash_impl absent: tokamax has no implementation {reading.get('flag')!r} "
                    f"(IMPLEMENTATIONS={reading.get('attn_impls')})"
                )
            continue
        if k.endswith("_site"):
            got = got.split("+", 1)[0]
        if got != str(want):
            reasons.append(f"{k}: expected {want} got {got}")
    return reasons


def _site_word(obj, stock_name):
    """Return a label naming the underlying class and any wrappers."""
    wrappers, seen = [], set()
    # Check only the object's own `__wrapped__`, since subclasses inherit their base's.
    while (
        "__wrapped__" in getattr(obj, "__dict__", {})
        and obj.__dict__["__wrapped__"] is not obj
        and id(obj) not in seen
        and len(wrappers) < 6
    ):
        seen.add(id(obj))
        wrappers.append("w:" + str(getattr(obj, "__qualname__", type(obj).__qualname__)).split(".")[-1])
        obj = obj.__dict__["__wrapped__"]
    base = _base_site_word(obj, stock_name)
    return base + ("+" + "+".join(wrappers) if wrappers else "")


def _base_site_word(obj, stock_name):
    mod = getattr(obj, "__module__", None) or type(obj).__module__
    qn = getattr(obj, "__qualname__", None) or type(obj).__qualname__
    if mod == STOCK_MODULES and qn == stock_name:
        return "stock"
    word = SITE_CLASSES.get((str(mod).split(".")[-1], str(qn).split(".")[-1]))
    if word:
        return word
    return f"other:{mod}.{qn}".replace(" ", "")


def _dpa_site_word(M):
    tk = getattr(M, "tokamax", None)
    if tk is None:
        return "unread"
    if type(tk).__name__ == "module" and getattr(tk, "__name__", "") == "tokamax":
        return "tokamax"
    t = type(tk)
    if t.__module__ == "af3_pallas_levers" and t.__name__ == "_TokamaxProxy":
        return "attncfg"
    return f"other:{t.__module__}.{t.__qualname__}".replace(" ", "")


def impl_name(impl):
    if impl is None:
        return "None"
    if isinstance(impl, str):
        return impl
    if isinstance(impl, (list, tuple)):
        return "seq:" + "/".join(impl_name(i) for i in impl)
    cfg = getattr(impl, "config", None)
    extra = ""
    if cfg is not None:
        fields = [f for f in ("block_q", "block_k", "num_warps", "num_stages") if hasattr(cfg, f)]
        if fields:
            # No commas, since the call-count line is comma-separated.
            extra = "(" + "x".join(str(getattr(cfg, f)) for f in fields) + ")"
    return f"obj:{type(impl).__name__}{extra}"


def read(first, tk):
    r = {"first": first, "pid": os.getpid()}

    def safe(key, fn):
        try:
            r[key] = fn()
        except Exception as e:  # noqa: BLE001
            r[key] = f"unread:{type(e).__name__}"

    def flag():
        from absl import flags

        try:
            return str(flags.FLAGS["flash_attention_implementation"].value)
        except Exception as e:  # noqa: BLE001
            return f"unread:{type(e).__name__}"

    safe("flag", flag)
    M = sys.modules.get(STOCK_MODULES)
    if M is None:
        for k in ("dpa_site", "triatt_site", "trimul_site", "transition_site"):
            r[k] = "unread:modules_not_imported"
    else:
        safe("dpa_site", lambda: _dpa_site_word(M))
        safe("triatt_site", lambda: _site_word(getattr(M, "GridSelfAttention"), "GridSelfAttention"))
        safe("trimul_site", lambda: _site_word(getattr(M, "TriangleMultiplication"), "TriangleMultiplication"))
        safe("transition_site", lambda: _site_word(getattr(M, "TransitionBlock"), "TransitionBlock"))

    def attn():
        from tokamax._src.ops.attention import api as A

        impls = dict(A.IMPLEMENTATIONS)
        r["attn_impls"] = ",".join(sorted(impls))
        cls = impls.get(str(r.get("flag")))
        r["attn_class"] = type(cls).__name__ if cls is not None else "absent"
        if cls is None:
            r["attn_supported"] = "0"
        else:
            import jax

            r["attn_supported"] = "1" if cls.supported_on(jax.devices()[0]) else "0"
        return None

    safe("_attn", attn)
    r.pop("_attn", None)

    def glu():
        from tokamax._src.ops.gated_linear_unit import api as G
        from tokamax._src import gpu_utils

        r["glu_impls"] = ",".join(sorted(G.IMPLEMENTATIONS))
        # Tokamax's fallback chain (tokamax gated_linear_unit/api.py:105-107, verbatim rule).
        chain = [i for i in G._DEFAULT_IMPLEMENTATION if not (i == "triton" and not gpu_utils.has_triton_support())]
        r["glu_chain"] = ",".join(chain) or "none"
        r["glu_head"] = chain[0] if chain else "none"
        return None

    safe("_glu", glu)
    r.pop("_glu", None)
    safe(
        "tokamax",
        lambda: getattr(tk, "__version__", None) or __import__("importlib.metadata").metadata.version("tokamax"),
    )

    def jaxinfo():
        import jax

        r["jax"] = jax.__version__
        r["backend"] = jax.default_backend()
        d = jax.devices()[0]
        r["device"] = str(getattr(d, "device_kind", "?")).replace(" ", "_")
        r["cc"] = str(getattr(d, "compute_capability", "n/a"))
        return None

    safe("_jax", jaxinfo)
    r.pop("_jax", None)
    r["xla_flags"] = (os.environ.get("XLA_FLAGS") or "unset").replace(" ", "|")
    r["prealloc"] = os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "unset")
    r["mem_fraction"] = os.environ.get("XLA_CLIENT_MEM_FRACTION", os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", "unset"))
    for k in READING_KEYS:
        r.setdefault(k, "unread")
    return r


def format_line(tag, fields):
    return " ".join([PREFIX, tag] + [f"{k}={v}" for k, v in fields.items() if v is not None])


def _emit(text):
    try:
        sys.stderr.write(text + "\n")
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


def _first_call(first, tk):
    """Print the probe line once, and exit if it contradicts OPT_KERNELS_EXPECT."""
    with _LOCK:
        if _STATE["fired"]:
            return
        _STATE["fired"] = True
    reading = read(first, tk)
    expect = parse_expect(os.environ.get(ENV_EXPECT, ""))
    reasons = verdict(reading, expect) if expect else []
    fields = {k: reading[k] for k in READING_KEYS}
    fields["expect"] = ";".join(f"{k}={v}" for k, v in expect.items()) or "none"
    fields["verdict"] = ("REFUSED:" + "|".join(x.replace(" ", "_") for x in reasons)) if reasons else "ok"
    _STATE["lines"] += 1
    _emit(format_line("KERNELS-PROBE", fields))
    # Keep running if the only mismatches are these two sites using upstream code.
    if not all(
        x.startswith(("dpa_site", "trimul_site")) and x.endswith((" got stock", " got tokamax")) for x in reasons
    ):
        _emit(
            f"{PREFIX} KERNELS REFUSED in pid {os.getpid()}: "
            + "; ".join(reasons)
            + f". These aren't the kernels that this mode needs, so the run stops; exit {EXIT_REFUSED}"
        )
        refuse_exit()


class KernelsRefused(SystemExit):
    """SystemExit raised when the kernels in use contradict OPT_KERNELS_EXPECT."""


def refuse_exit():
    """Terminate multiprocessing children, schedule a forced exit, and raise KernelsRefused.

    The forced exit still ends the process if something swallows the SystemExit.
    """
    try:
        import multiprocessing

        for ch in multiprocessing.active_children():
            try:
                ch.terminate()
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    t = threading.Timer(REFUSE_GRACE_S, lambda: os._exit(EXIT_REFUSED))
    t.daemon = True
    t.start()
    raise KernelsRefused(EXIT_REFUSED)


def _wrap(tk, name, key):
    orig = getattr(tk, name)
    if getattr(orig, "_kernels_probe_wrapped", False):
        return

    def counted(*a, **kw):
        word = impl_name(kw.get("implementation"))
        with _LOCK:
            _STATE[key][word] = _STATE[key].get(word, 0) + 1
        if not _STATE["fired"]:
            _first_call(key, tk)
        return orig(*a, **kw)

    counted._kernels_probe_wrapped = True
    counted.__wrapped__ = orig
    counted.__name__ = getattr(orig, "__name__", name)
    counted.__doc__ = getattr(orig, "__doc__", None)
    setattr(tk, name, counted)


def arm(tk):
    with _LOCK:
        if _STATE["armed"]:
            return
        _STATE["armed"] = True
    for name, key in (("dot_product_attention", "dpa"), ("gated_linear_unit", "glu")):
        try:
            _wrap(tk, name, key)
        except Exception as e:  # noqa: BLE001
            _emit(f"{PREFIX} KERNELS-PROBE NOTE: could not wrap tokamax.{name}: {e!r} (its calls won't be counted)")


def _census():
    if not _STATE["armed"]:
        return
    fmt = lambda d: ",".join(f"{k}:{v}" for k, v in sorted(d.items())) or "none"
    _emit(
        format_line(
            "KERNELS-CENSUS",
            {
                "pid": os.getpid(),
                "dpa_calls": fmt(_STATE["dpa"]),
                "glu_calls": fmt(_STATE["glu"]),
                "probe_lines": _STATE["lines"],
            },
        )
    )


HOOKS = {"tokamax": lambda m: arm(m)}


class _TokamaxHook:
    """Meta-path finder that installs the call counters when tokamax is imported."""

    _busy = False

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in HOOKS or _TokamaxHook._busy:
            return None
        _TokamaxHook._busy = True
        try:
            import importlib.util

            spec = importlib.util.find_spec(fullname)
        finally:
            _TokamaxHook._busy = False
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        loader = spec.loader
        exec_module = loader.exec_module

        def exec_then_arm(module):
            exec_module(module)
            if module.__name__ in HOOKS:
                try:
                    HOOKS[module.__name__](module)
                except Exception as e:  # noqa: BLE001
                    _emit(
                        f"{PREFIX} KERNELS-PROBE NOTE: could not set up the kernel check for {module.__name__}: {e!r}"
                    )

        try:
            loader.exec_module = exec_then_arm
        except Exception as e:  # noqa: BLE001
            _emit(f"{PREFIX} KERNELS-PROBE NOTE: could not set up the kernel check for tokamax: {e!r}")
        return spec


def boot(loader="sitecustomize"):
    """If OPT_KERNELS_EXPECT is set, install the tokamax hook and an exit-time call-count report."""
    try:
        if ENV_EXPECT not in os.environ:
            return False
        for name, fn in HOOKS.items():
            if name in sys.modules:
                fn(sys.modules[name])
        if any(name not in sys.modules for name in HOOKS):
            sys.meta_path.insert(0, _TokamaxHook())
        import atexit

        atexit.register(_census)
        return True
    except Exception as e:  # noqa: BLE001
        _emit(f"{PREFIX} KERNELS-PROBE REFUSED: boot ({loader}): {e!r}; the kernels cannot be checked")
        return False
