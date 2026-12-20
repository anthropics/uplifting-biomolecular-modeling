"""Count which cuEquivariance kernels upstream BoltzGen's triangle ops run on.

The triangle attention and triangle multiplicative update dispatch functions of
cuequivariance_ops_torch, and their reference implementations, are wrapped with pass-through
counters that show directly whether a call took the reference path. At interpreter exit, a KERNELS
line and, if CUDA was used, a PEAK line are printed to stderr.

The library routes some calls to its own PyTorch reference implementations BY ITS OWN RULES
(`cuequivariance_ops_torch` 0.11 `triangle_attention.py`: query length `S_qo <=
CUEQ_TRIATTN_FALLBACK_THRESHOLD` (env, default 100, inclusive), a hidden dimension its kernels do
not take, an empty attention; `triangle_multiplicative_update.py`: sequence length
`<= CUEQ_TRIMUL_FALLBACK_THRESHOLD` (env, default 100) in eager mode).

WHY it did (and so whether the call is `byrule` or a `fallback`) is read off the call's shapes
against the library's own rule: the thresholds are the values the library module itself read
(its `_fallback_threshold()` / `CUEQ_TRIMUL_FALLBACK_THRESHOLD`), the triangle attention's
hidden-dimension and empty-tensor rules are mirrored from the library's `triangle_attention.py`;
a reference call no mirrored rule explains is a `fallback`, so
a library whose rules moved reads as named fallbacks, never as silence.
"""

from __future__ import annotations

import atexit
import os
import platform
import re
import sys
import threading
from typing import Dict, Iterable, List, Optional, Tuple

from . import TAG, print_fresh, shown


def is_oom(e) -> bool:
    """Return whether `e` is an out-of-memory error.

    `opt_core` is imported lazily because this module loads at interpreter start.
    """
    from opt_core.oom import is_oom as _is_oom

    return _is_oom(e)


# Environment variable whose payload enables call counting in a child process at startup.
ENV_KERNELS = "BOLTZGEN_OPT_KERNELS"
LINE_VERB = "KERNELS"
ACCELERATORS: Tuple[str, ...] = ("cueq_triatt", "cueq_trimul")
ROUTES: Tuple[str, ...] = ("default", "exact", "fast", "big")  # Mode `off` maps to `default`.
WORD_KINDS: Tuple[str, ...] = ("engaged", "off-by-route", "absent", "fallback", "n/a-upstream")
# Pipeline steps whose network has no cuEquivariance call site.
KERNEL_FREE_STEPS: Tuple[str, ...] = ("inverse_folding",)
LIB_PACKAGE = "cuequivariance_ops_torch"
LIB_TRIATT = "cuequivariance_ops_torch.triangle_attention"
LIB_TRIMUL = "cuequivariance_ops_torch.triangle_multiplicative_update"
FRONT_END = "cuequivariance_torch.primitives.triangle"  # Module that upstream's call sites import at call time.
LINE_RE = re.compile(r"^\[" + re.escape(TAG) + r" (?P<mode>\S+)\] " + LINE_VERB + r" (?P<body>route=.*)$")
PEAK_RE = re.compile(
    r"^\["
    + re.escape(TAG)
    + r" (?P<mode>\S+)\] PEAK item=(?P<item>\S+) alloc_gib=(?P<alloc_gib>[0-9.]+) reserved_gib=(?P<reserved_gib>[0-9.]+)$"
)
# Module whose `Boltz.predict_step` is wrapped to record TF32 settings.
UPSTREAM_MODEL_MODULE = "boltzgen.model.models.boltz"
WORD_RE = re.compile(r"^(?P<kind>engaged|off-by-route|absent|fallback|n/a-upstream)(?::(?P<detail>.*))?$")
MAX_REASONS = 6

_LOCK = threading.Lock()
_STATE: Dict[str, object] = {
    "armed": None,
    "installed": False,
    "printed": False,
    "facts": {},
    "absent": {},
    "print_if_unused": True,
    "observer_wrapped": False,
    "stack_seen": {"tf32": [], "cudnn_tf32": []},
}
_COUNTS: Dict[str, Dict[str, Dict[str, int]]] = {a: {"served": {}, "byrule": {}, "fallback": {}} for a in ACCELERATORS}
_TLS = threading.local()


def route_of(mode: str) -> str:
    return "default" if mode == "off" else mode


def payload(
    mode: str,
    expect: str,
    step: Optional[str] = None,
    item: Optional[str] = None,
    seed: Optional[int] = None,
    route: Optional[str] = None,
) -> str:
    """Build the payload for `ENV_KERNELS`."""
    route = route_of(mode) if route is None else route
    if route not in ROUTES:
        raise ValueError(f"route {route!r} is not one of {ROUTES}")
    parts = [f"mode={mode}", f"route={route}", f"expect={expect}"]
    if step:
        parts.append(f"step={step}")
    if item:
        parts.append(f"item={_clean(item)}")
    if seed is not None:
        parts.append(f"seed={int(seed)}")
    return ",".join(parts)


def parse_payload(text: str) -> Dict[str, str]:
    out = {}
    for part in (text or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    for k in ("mode", "route", "expect"):
        if k not in out:
            raise ValueError(f"{ENV_KERNELS} payload is missing {k!r}: {text!r}")
    return out


UPSTREAM_PACKAGE = "boltzgen"


def _others_spec(finder, fullname, path, target):
    """Return the spec that the other meta-path finders resolve for `fullname`."""
    for other in sys.meta_path:
        if other is finder:
            continue
        try:
            spec = other.find_spec(fullname, path, target)
        except Exception:
            spec = None
        if spec is not None:
            return spec
    return None


class _Hook:
    """Meta-path finder that calls `after(module)` once module `name` has been imported."""

    def __init__(self, name, after):
        self.name, self.after = name, after

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.name:
            return None
        spec = _others_spec(self, fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader, self, self.after)
        return spec

    def retire(self):
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass


class _Finder(_Hook):
    """Meta-path finder that installs the counters when cuequivariance_ops_torch is imported.

    With `early`, install them at the first import of `boltzgen` and then call `on_early`.
    """

    def __init__(self, early: bool = False, on_early=None):
        super().__init__(LIB_PACKAGE, install)
        self.early, self.on_early, self._fired_early = early, on_early, False

    def find_spec(self, fullname, path=None, target=None):
        if self.early and not self._fired_early and fullname == UPSTREAM_PACKAGE and not _STATE["installed"]:
            self._fired_early = True
            install(None)
            if self.on_early is not None:
                self.on_early()
            return None  # Let upstream's package load through the other finders.
        return super().find_spec(fullname, path, target)


class _Loader:
    def __init__(self, inner, finder, after):
        self.inner, self.finder, self.after = inner, finder, after

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.finder.retire()
        module.__spec__.loader = self.inner
        module.__loader__ = self.inner
        self.inner.exec_module(module)
        self.after(module)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def armed() -> Optional[Dict[str, str]]:
    return _STATE["armed"]  # type: ignore[return-value]


def arm(
    text: str, eager: bool = False, early: bool = False, on_early=None, print_if_unused: bool = True
) -> Dict[str, str]:
    """Enable call counting from a payload and print the KERNELS line at exit."""
    p = parse_payload(text)
    with _LOCK:
        if _STATE["armed"] is not None:
            return _STATE["armed"]  # type: ignore[return-value]
        _STATE["armed"] = p
        _STATE["print_if_unused"] = bool(print_if_unused)
    atexit.register(print_line)
    arm_call_observer()
    if LIB_PACKAGE in sys.modules:
        install(sys.modules[LIB_PACKAGE])
        if on_early is not None:
            on_early()
    elif eager:
        install(None)
    else:
        sys.meta_path.insert(0, _Finder(early=early, on_early=on_early))
    return p


def disarm_finder() -> None:
    """Remove any pending import hook that would install the counters."""
    for f in list(sys.meta_path):
        if isinstance(f, _Finder):
            f.retire()


def install(pkg=None) -> dict:
    """Wrap the library's dispatch and reference functions with counters."""
    with _LOCK:
        if _STATE["installed"]:
            return dict(_STATE["facts"])  # type: ignore[arg-type]
        _STATE["installed"] = True
    facts: Dict[str, object] = {}
    _peak_reset()
    if pkg is None:
        try:
            import torch  # noqa: F401  # Import torch first so the extension can find its CUDA libraries.
            import importlib

            pkg = importlib.import_module(LIB_PACKAGE)
        except Exception as e:  # Any import failure except out-of-memory marks the library absent.
            if is_oom(e):
                raise
            why = f"import {LIB_PACKAGE} failed: {type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
            for a in ACCELERATORS:
                _STATE["absent"][a] = why  # type: ignore[index]
            _STATE["facts"] = facts
            return facts
    facts["version"] = str(getattr(pkg, "__version__", "?"))
    facts["build"] = build_tag()
    facts["caps"] = capabilities(pkg)
    facts["cc"] = device_cc()
    ta = sys.modules.get(LIB_TRIATT)
    tm = sys.modules.get(LIB_TRIMUL)
    # Triangle attention: wrap the package attribute and its reference implementation.
    f = getattr(pkg, "triangle_attention", None)
    if ta is None or not callable(f) or not hasattr(ta, "_triangle_attention_torch"):
        _STATE["absent"]["cueq_triatt"] = (
            f"{LIB_PACKAGE}.triangle_attention is not the library's dispatch function (module {LIB_TRIATT} "
            f"{'absent' if ta is None else 'is missing _triangle_attention_torch'})"
        )  # type: ignore[index]
    else:
        facts["triatt_threshold"] = int(getattr(ta, "CUEQ_TRIATTN_FALLBACK_THRESHOLD", -1))
        facts["triatt_bound"] = (
            f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', getattr(f, '__name__', '?'))}"
        )
        pkg.triangle_attention = _wrap_triatt(f, ta)
        if getattr(ta, "triangle_attention", None) is f:
            ta.triangle_attention = pkg.triangle_attention
        ta._triangle_attention_torch = _wrap_reference("cueq_triatt", ta._triangle_attention_torch)
    # The package binds `triangle_multiplicative_update` to a stub if its Triton components fail to import.
    g = getattr(pkg, "triangle_multiplicative_update", None)
    if (
        tm is None
        or not callable(g)
        or getattr(g, "__module__", None) != LIB_TRIMUL
        or not hasattr(tm, "_tri_mul_torch")
    ):
        exc = getattr(pkg, "IMPORT_EXCEPTION", None)
        tail = (str(exc).strip().splitlines() or ["?"])[-1][:160] if exc else "module not found"
        _STATE["absent"]["cueq_trimul"] = (
            f"{LIB_PACKAGE}.triangle_multiplicative_update is not the library's kernel dispatch ({tail})"  # type: ignore[index]
        )
    else:
        facts["trimul_threshold"] = int(getattr(tm, "CUEQ_TRIMUL_FALLBACK_THRESHOLD", -1))
        facts["trimul_bound"] = f"{g.__module__}.{getattr(g, '__qualname__', g.__name__)}"
        pkg.triangle_multiplicative_update = _wrap_trimul(g, tm)
        if getattr(tm, "triangle_multiplicative_update", None) is g:
            tm.triangle_multiplicative_update = pkg.triangle_multiplicative_update
        tm._tri_mul_torch = _wrap_reference("cueq_trimul", tm._tri_mul_torch)
    fe = sys.modules.get(FRONT_END)
    facts["front_end"] = "imported" if fe is not None else "not-yet-imported"
    _STATE["facts"] = facts
    return facts


def build_tag() -> str:
    """Return the CUDA build suffix of the installed cuEquivariance ops package."""
    try:
        import importlib.metadata as md

        names = sorted(
            {
                (d.metadata["Name"] or "")
                for d in md.distributions()
                if (d.metadata["Name"] or "").lower().replace("_", "-").startswith("cuequivariance-ops-torch")
            }
        )
    except Exception:
        names = []
    if not names:
        return "unknown-build"
    tags = [n.lower().replace("_", "-")[len("cuequivariance-ops-torch") :].lstrip("-") or "unsuffixed" for n in names]
    return "+".join(tags)


def capabilities(pkg) -> Dict[str, Optional[bool]]:
    """Return the library's `has_<arch>_support` flags for sm100f, sm107f and sm120f."""
    out: Dict[str, Optional[bool]] = {}
    ext = getattr(pkg, "_ext", None) or sys.modules.get(LIB_PACKAGE + "._ext")
    for name in ("sm100f", "sm107f", "sm120f"):
        fn = getattr(ext, f"has_{name}_support", None) if ext is not None else None
        try:
            out[name] = bool(fn()) if callable(fn) else None
        except Exception:
            out[name] = None
    return out


def device_cc() -> Optional[Tuple[int, int]]:
    try:
        import torch

        if torch.cuda.is_initialized():
            return tuple(torch.cuda.get_device_capability(0))  # type: ignore[return-value]
    except Exception:
        pass
    return None


def _bump(accel: str, kind: str, key: str) -> None:
    with _LOCK:
        d = _COUNTS[accel][kind]
        if key in d or len(d) < 64:
            d[key] = d.get(key, 0) + 1
        else:
            d["…"] = d.get("…", 0) + 1


def _wrap_reference(accel: str, ref):
    def reference(*args, **kwargs):
        _TLS.__dict__[accel] = getattr(_TLS, accel, 0) + 1
        return ref(*args, **kwargs)

    reference.__wrapped__ = ref  # type: ignore[attr-defined]
    reference._boltzgen_opt_census = accel  # type: ignore[attr-defined]
    return reference


def _triatt_rule(q, ta) -> Optional[str]:
    """Return the library's reason for sending a triangle attention call to its reference path.

    Returns None when the call is kernel-eligible. This mirrors `triangle_attention.py` of
    cuequivariance_ops_torch 0.11: the threshold on S_qo, the hidden-dimension rules.
    """
    try:
        import torch

        s_qo, hidden = int(q.shape[3]), int(q.shape[-1])
        thr = (
            int(ta._fallback_threshold())
            if hasattr(ta, "_fallback_threshold")
            else int(getattr(ta, "CUEQ_TRIATTN_FALLBACK_THRESHOLD", 100))
        )
        dtype = q.dtype
        if torch.is_autocast_enabled():
            try:
                dtype = torch.get_autocast_dtype("cuda")
            except Exception:
                pass
        if int(q.shape[3]) == 0 or (len(q.shape) > 3 and 0 in tuple(q.shape)):
            return "empty"
        if dtype in (torch.float16, torch.bfloat16):
            if hidden % 8 != 0 or hidden > 256:
                return f"hidden_dim={hidden}(16-bit rule)"
        elif dtype == torch.float32:
            if hidden > 32 or hidden % 4 != 0:
                return f"hidden_dim={hidden}(fp32 rule)"
        else:
            return f"dtype={dtype}"
        if hidden < 32:
            thr = max(thr, 200)
        if s_qo <= thr:
            return f"s_qo<={thr}"
        return None
    except Exception as e:
        return f"unparsed({type(e).__name__})"


def _wrap_triatt(f, ta):
    def triangle_attention(q, *args, **kwargs):
        before = getattr(_TLS, "cueq_triatt", 0)
        out = f(q, *args, **kwargs)
        if getattr(_TLS, "cueq_triatt", 0) > before:
            why = _triatt_rule(q, ta)
            if why is None:
                _bump("cueq_triatt", "fallback", f"reference@s_qo={_dim(q, 3)}")
            else:
                _bump("cueq_triatt", "byrule", why)
        else:
            _bump("cueq_triatt", "served", _triatt_backend(ta, q, args, kwargs))
        return out

    triangle_attention.__wrapped__ = f  # type: ignore[attr-defined]
    triangle_attention._boltzgen_opt_census = "cueq_triatt"  # type: ignore[attr-defined]
    for k in ("__doc__", "__module__", "__qualname__"):
        try:
            setattr(triangle_attention, k, getattr(f, k))
        except Exception:
            pass
    return triangle_attention


def _triatt_backend(ta, q, args, kwargs) -> str:
    """Return the forward backend the library selects for a kernel call."""
    try:
        k = args[0] if args else kwargs.get("k")
        mask = args[3] if len(args) > 3 else kwargs.get("mask")
        sel = getattr(ta, "_select_forward_backend", None)
        if sel is None or k is None:
            return "kernel"
        backend, _cc = sel(q, k, mask, None)
        return str(getattr(backend, "name", backend)).lower()
    except Exception:
        return "kernel"


def _wrap_trimul(g, tm):
    def triangle_multiplicative_update(x, *args, **kwargs):
        before = getattr(_TLS, "cueq_trimul", 0)
        out = g(x, *args, **kwargs)
        if getattr(_TLS, "cueq_trimul", 0) > before:
            thr = int(getattr(tm, "CUEQ_TRIMUL_FALLBACK_THRESHOLD", 100))
            seq = _dim(x, -2)
            if isinstance(seq, int) and seq <= thr:
                _bump("cueq_trimul", "byrule", f"seq<={thr}")
            else:
                _bump("cueq_trimul", "fallback", f"reference@seq={seq}")
        else:
            _bump("cueq_trimul", "served", "triton")
        return out

    triangle_multiplicative_update.__wrapped__ = g  # type: ignore[attr-defined]
    triangle_multiplicative_update._boltzgen_opt_census = "cueq_trimul"  # type: ignore[attr-defined]
    for k in ("__doc__", "__module__", "__qualname__"):
        try:
            setattr(triangle_multiplicative_update, k, getattr(g, k))
        except Exception:
            pass
    return triangle_multiplicative_update


def _dim(t, i):
    try:
        return int(t.shape[i])
    except Exception:
        return "?"


def arm_call_observer() -> bool:
    """Wrap `Boltz.predict_step` now if its module is loaded, else on import. Idempotent."""
    m = sys.modules.get(UPSTREAM_MODEL_MODULE)
    if m is not None:
        return install_call_observer(m)
    if not _STATE["observer_wrapped"] and not any(
        isinstance(f, _Hook) and f.name == UPSTREAM_MODEL_MODULE for f in sys.meta_path
    ):
        sys.meta_path.insert(0, _Hook(UPSTREAM_MODEL_MODULE, install_call_observer))
    return bool(_STATE["observer_wrapped"])


def install_call_observer(module=None) -> bool:
    """Wrap `Boltz.predict_step` to record TF32 settings. Idempotent."""
    module = module if module is not None else sys.modules.get(UPSTREAM_MODEL_MODULE)
    cls = getattr(module, "Boltz", None) if module is not None else None
    f = getattr(cls, "predict_step", None) if cls is not None else None
    if not callable(f):
        return False
    with _LOCK:
        if _STATE["observer_wrapped"] or getattr(f, "_boltzgen_opt_census", None) == "observer":
            _STATE["observer_wrapped"] = True
            return True
        cls.predict_step = _wrap_predict_step(f)
        _STATE["observer_wrapped"] = True
    for h in list(sys.meta_path):
        if isinstance(h, _Hook) and h.name == UPSTREAM_MODEL_MODULE:
            h.retire()
    return True


def _wrap_predict_step(f):
    def predict_step(self, *args, **kwargs):
        _see_stack_state()
        return f(self, *args, **kwargs)

    predict_step.__wrapped__ = f  # type: ignore[attr-defined]
    predict_step._boltzgen_opt_census = "observer"  # type: ignore[attr-defined]
    for k in ("__doc__", "__module__", "__qualname__", "__name__"):
        try:
            setattr(predict_step, k, getattr(f, k))
        except Exception:
            pass
    return predict_step


def _see_stack_state() -> None:
    """Record the TF32 settings that a `predict_step` call runs under."""
    t = sys.modules.get("torch")
    if t is None:
        return
    try:
        tf32 = f"{int(bool(t.backends.cuda.matmul.allow_tf32))}/{t.get_float32_matmul_precision()}"
        cudnn = str(int(bool(t.backends.cudnn.allow_tf32)))
    except Exception:
        return
    with _LOCK:
        seen = _STATE["stack_seen"]  # type: ignore[assignment]
        if tf32 not in seen["tf32"]:
            seen["tf32"].append(tf32)
        if cudnn not in seen["cudnn_tf32"]:
            seen["cudnn_tf32"].append(cudnn)


def counts() -> Dict[str, Dict[str, Dict[str, int]]]:
    with _LOCK:
        return {a: {k: dict(v) for k, v in kinds.items()} for a, kinds in _COUNTS.items()}


# Matches a reason from absent() if the library, or its Triton part, failed to import.
FAILED_IMPORT = r"import \w+ failed|\S+ is not the library's kernel dispatch \((?!module not found)"


def absent() -> Dict[str, str]:
    """Return `{name: reason}` for unavailable cuEquivariance kernels."""
    with _LOCK:
        return dict(_STATE["absent"])  # type: ignore[arg-type]


def _reasons(d: Dict[str, int]) -> str:
    items = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))
    body = "+".join(f"{k}:{v}" for k, v in items[:MAX_REASONS])
    if len(items) > MAX_REASONS:
        body += f"+…:{sum(v for _, v in items[MAX_REASONS:])}"
    return body


def word(
    accel: str,
    expect: str,
    facts: dict,
    absent: Dict[str, str],
    census: Dict[str, Dict[str, int]],
    step: Optional[str] = None,
) -> str:
    """Summarize one triangle op's calls as a status string for the KERNELS line."""
    if accel in absent:
        return f"absent:{_clean(absent[accel])}"
    served, byrule, fallback = census["served"], census["byrule"], census["fallback"]
    n_s, n_b, n_f = sum(served.values()), sum(byrule.values()), sum(fallback.values())
    ver = f"{facts.get('version', '?')}-{facts.get('build', '?')}"
    if expect.startswith("off"):
        if n_s + n_b + n_f == 0:
            return f"off-by-route:use_kernels=False({_clean(expect[4:])})"
        return f"fallback:calls-under-use_kernels=False[served={n_s},byrule={n_b},fallback={n_f}]"
    if n_f:
        return f"fallback:{_clean(_reasons(fallback))}[served={n_s},byrule={n_b},fallback={n_f}]"
    if n_s + n_b == 0:
        if step in KERNEL_FREE_STEPS:
            return f"n/a-upstream:step={step}(inverse-fold network: no trunk, no call site)"
        return (
            "fallback:no-call(the model never reached the library: use_kernels off in the step "
            "config, or no forward ran)"
        )
    backend = "+".join(sorted(served)) if served else "none"
    cc = facts.get("cc")
    sm = f"-sm{cc[0]}{cc[1]}" if cc else ""
    tail = f"[served={n_s},byrule={n_b}" + (f"({_clean(_reasons(byrule))})" if n_b else "") + "]"
    return f"engaged:{backend}{sm}@{ver}{tail}"


def _clean(s: str) -> str:
    return re.sub(r"\s+", "_", str(s).strip())


def line(p: Optional[Dict[str, str]] = None) -> str:
    """Return the KERNELS line of this process."""
    p = p or armed() or {"mode": "?", "route": "?", "expect": "on"}
    facts, absent = dict(_STATE["facts"], cc=device_cc()), dict(_STATE["absent"])  # type: ignore[arg-type]
    if not _STATE["installed"] and not absent:
        absent = {}
    census = counts()
    step = p.get("step") or os.environ.get("BOLTZGEN_PIPELINE_STEP") or "all"
    words = " ".join(f"{a}={word(a, p.get('expect', 'on'), facts, absent, census[a], step=step)}" for a in ACCELERATORS)
    caps = facts.get("caps") or {}
    caps_s = ",".join(f"{k}:{'?' if v is None else int(v)}" for k, v in caps.items()) or "unknown"
    cc = facts.get("cc")
    thr = f"triatt:{facts.get('triatt_threshold', '?')},trimul:{facts.get('trimul_threshold', '?')}"
    return (
        f"[{TAG} {p.get('mode')}] {LINE_VERB} route={p.get('route')} step={step} {words} "
        f"cueq={facts.get('version', '?')}-{facts.get('build', '?')} caps={caps_s} "
        f"cc={f'{cc[0]}.{cc[1]}' if cc else 'none'} thresholds={thr} compile={compile_word()} {stack_words(p)}"
    )


def compile_word() -> str:
    """Return the TorchDynamo compile status from its graph counter."""
    try:
        if "torch" not in sys.modules:
            return "unknown:torch-not-imported"
        utils = sys.modules.get("torch._dynamo.utils")
        if utils is None:
            return "off"
        n = int(utils.counters["stats"]["unique_graphs"])
        return f"engaged[graphs={n}]" if n > 0 else "off"
    except Exception as e:
        return f"unknown:{type(e).__name__}"


def _probe(read) -> str:
    try:
        v = read()
    except Exception as e:
        return f"unknown:{type(e).__name__}"
    return _clean(v) if v not in (None, "") else "none"


def stack_words(p: Optional[Dict[str, str]] = None) -> str:
    """Return versions, TF32 settings, allocator config and seed for the KERNELS line."""
    p = p or armed() or {}
    t = sys.modules.get("torch")
    with _LOCK:
        seen = {k: list(v) for k, v in _STATE["stack_seen"].items()}  # type: ignore[union-attr]
    absent = "unknown:torch-not-imported"
    torch_v = _probe(lambda: t.__version__) if t is not None else absent
    cuda_v = _probe(lambda: t.version.cuda) if t is not None else absent
    tf32 = (
        "+".join(seen["tf32"])
        if seen["tf32"]
        else (
            _probe(lambda: f"{int(bool(t.backends.cuda.matmul.allow_tf32))}/{t.get_float32_matmul_precision()}")
            if t is not None
            else absent
        )
    )
    cudnn = (
        "+".join(seen["cudnn_tf32"])
        if seen["cudnn_tf32"]
        else (_probe(lambda: str(int(bool(t.backends.cudnn.allow_tf32)))) if t is not None else absent)
    )
    alloc = _probe(lambda: os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or "unset")
    seed = _probe(lambda: str(int(p["seed"])) if p.get("seed") not in (None, "") else "?")
    return (
        f"torch={torch_v} cuda={cuda_v} py={_probe(platform.python_version)} tf32={tf32} cudnn_tf32={cudnn} "
        f"alloc_conf={alloc} seed={seed}"
    )


def _peak_reset() -> None:
    try:
        from opt_core.mem.allocator import reset_peak

        # Avoid initializing CUDA here so that user code can still pick a GPU or fork.
        if sys.modules["torch"].cuda.is_initialized():
            reset_peak()
    except Exception:
        pass


def peak_line(p: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Return the PEAK line with this process's CUDA allocator peaks.

    Returns None if CUDA was never initialized.
    """
    p = p or armed() or {}
    t = sys.modules.get("torch")
    try:
        if t is None or not t.cuda.is_available() or not t.cuda.is_initialized():
            return None
        from opt_core.mem.allocator import counters

        c = counters()
        a, r = c["max_allocated_gib"], c["max_reserved_gib"]
        if a is None or r is None:
            return None
    except Exception:
        return None
    return f"[{TAG} {p.get('mode')}] PEAK item={p.get('item') or '?'} alloc_gib={a:.2f} reserved_gib={r:.2f}"


def parse_peak_lines(lines: Iterable[str]) -> List[dict]:
    out = []
    for ln in lines:
        m = PEAK_RE.match(ln.rstrip("\n"))
        if m:
            d = m.groupdict()
            out.append(
                dict(d, alloc_gib=float(d["alloc_gib"]), reserved_gib=float(d["reserved_gib"]), raw=ln.rstrip("\n"))
            )
    return out


def print_line() -> Optional[str]:
    """Print the KERNELS line once, and the PEAK line if CUDA was used."""
    with _LOCK:
        if _STATE["printed"]:
            return None
        if not _STATE["print_if_unused"] and not _STATE["installed"] and not _STATE["absent"]:
            return None
        _STATE["printed"] = True
    try:
        text = line()
    except Exception as e:
        text = f"[{TAG} ?] {LINE_VERB} route=? census-failed:{type(e).__name__}:{_clean(e)}"
    if shown(text):
        print_fresh(text)
    peak = peak_line()
    if peak and shown(peak):
        print_fresh(peak)
    return text


def parse_lines(lines: Iterable[str]) -> List[dict]:
    """Parse every KERNELS line in `lines`."""
    out = []
    for ln in lines:
        m = LINE_RE.match(ln.rstrip("\n"))
        if not m:
            continue
        fields: Dict[str, str] = {}
        for tok in m.group("body").split(" "):
            if "=" in tok:
                k, v = tok.split("=", 1)
                fields[k] = v
        words = {a: fields.get(a, "absent:not-in-line") for a in ACCELERATORS}
        kinds = {}
        for a, w in words.items():
            wm = WORD_RE.match(w)
            kinds[a] = wm.group("kind") if wm else "unparsed"
        out.append(
            {
                "mode": m.group("mode"),
                "route": fields.get("route"),
                "step": fields.get("step"),
                "words": words,
                "kinds": kinds,
                "fields": fields,
                "raw": ln.rstrip("\n"),
            }
        )
    return out
