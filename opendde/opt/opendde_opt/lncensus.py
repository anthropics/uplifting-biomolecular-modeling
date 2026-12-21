"""Report which LayerNorm and cuEquivariance kernels upstream OpenDDE actually uses."""

from __future__ import annotations

import os
import sys

PREFIX = "[opendde-opt]"
EXTENSION = "fast_layer_norm_cuda_v2"
LAYERS = "opendde.model.triangular.layers"  # Sets `_use_fast_layer_norm` at import.
LOADER = "opendde.model.layer_norm.layer_norm"


class NotLoaded(RuntimeError):
    """Raised when `fast_layernorm` was requested but upstream did not load the extension."""


def take() -> dict:
    """Return a dict describing the requested and actual LayerNorm backend."""
    import importlib

    requested = os.environ.get("LAYERNORM_TYPE", "torch")
    out = {"requested": requested, "backend": "torch", "module": None, "reason": None}
    try:
        layers = importlib.import_module(LAYERS)
    except ModuleNotFoundError as e:
        out["backend"] = "unconfirmed"
        out["reason"] = f"absent:{e.name}"
        return out
    except Exception as e:  # noqa: BLE001
        out["reason"] = f"upstream_import:{type(e).__name__}:{e}"
        return out
    if not getattr(layers, "_use_fast_layer_norm", False):
        out["reason"] = (
            "not_requested"
            if requested != "fast_layernorm"
            else (
                "FusedLayerNorm failed to import when OpenDDE was imported, or LAYERNORM_TYPE was set "
                "after OpenDDE was imported"
            )
        )
        return out
    try:
        import time as _time

        loader = importlib.import_module(LOADER)
        _t0 = _time.perf_counter()
        # May compile the extension with ninja and nvcc, and returns None on failure.
        ext = loader._load_fast_layer_norm_cuda_v2()
        out["jit_s"] = round(_time.perf_counter() - _t0, 3)
    except Exception as e:  # noqa: BLE001
        out["reason"] = f"load:{type(e).__name__}:{e}"
        return out
    if ext is None:
        cuda = _cuda_word()
        out["reason"] = (
            f"extension {EXTENSION} unavailable ({cuda}). See the OpenDDE error above. Building it requires ninja and "
            "nvcc (pip install ninja)"
        )
        return out
    out["backend"] = EXTENSION
    out["module"] = getattr(ext, "__file__", None) or EXTENSION
    return out


def _cuda_word() -> str:
    try:
        import torch

        return (
            "cuda available"
            if torch.cuda.is_available()
            else "no CUDA device available, and OpenDDE loads the extension only on CUDA"
        )
    except Exception:  # noqa: BLE001
        return "torch unavailable"


def line(c: dict) -> str:
    s = f"{PREFIX} LAYERNORM requested={c['requested']} backend={c['backend']}"
    if c.get("module"):
        s += f" module={c['module']}"
    if c.get("reason"):
        s += f" reason={c['reason']!r}"
    if c.get("jit_s") is not None:
        s += f" jit_s={c['jit_s']}"
    return s


def census(strict: bool = True, stream=None) -> dict:
    """Check the LayerNorm backend and return its description.

    If `strict`, raise `NotLoaded` when `fast_layernorm` was requested but not loaded.
    """
    c = take()
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(line(c), file=stream or sys.stderr, flush=True)
    if strict and c["requested"] == "fast_layernorm" and c["backend"] not in (EXTENSION, "unconfirmed"):
        raise NotLoaded(
            f"LAYERNORM_TYPE=fast_layernorm was requested, but the extension could not be loaded: {c['reason']}. "
            f"Install ninja (pip install ninja) and a CUDA toolkit (nvcc) so that OpenDDE can build {EXTENSION}, or "
            "use an environment where it is already built ($TORCH_EXTENSIONS_DIR)"
        )
    return c


# Checks which cuEquivariance triangle kernels upstream uses.
#
# For triangle attention, `served` counts calls that ran the CUDA kernel, and byrule = calls the
# library routed to its torch reference path BY ITS OWN RULES
# (cuequivariance_ops_torch/triangle_attention.py:683-736: S_qo <= CUEQ_TRIATTN_FALLBACK_THRESHOLD
# (100; 200 when hidden_dim < 32) or an unsupported hidden_dim/dtype).
#
# For the triangle multiplicative update, `byrule` counts the reference path `_tri_mul_torch` taken
# when N <= CUEQ_TRIMUL_FALLBACK_THRESHOLD (100)
# (cuequivariance_ops_torch/triangle_multiplicative_update.py:352-373).
#
# These fallbacks are counted with their reasons, not rejected.
import functools as _functools

EXIT_KERNELS = 5  # Exit status when a kernel check fails the run.
KERNEL_SITES = ("cueq_triatt", "cueq_trimul")  # Upstream kernel sites that an optimization may replace.
ACCELERATORS = ("fast_layernorm",) + KERNEL_SITES
FRONT = "cuequivariance_torch.primitives.triangle"
FRONT_FUNCS = {"cueq_triatt": "triangle_attention", "cueq_trimul": "triangle_multiplicative_update"}
OPS = "cuequivariance_ops_torch"
OPS_REF = {  # Per site: (ops submodule, torch reference function, threshold constant).
    "cueq_triatt": (
        "cuequivariance_ops_torch.triangle_attention",
        "_triangle_attention_torch",
        "CUEQ_TRIATTN_FALLBACK_THRESHOLD",
    ),
    "cueq_trimul": (
        "cuequivariance_ops_torch.triangle_multiplicative_update",
        "_tri_mul_torch",
        "CUEQ_TRIMUL_FALLBACK_THRESHOLD",
    ),
}
FRONT_DIST, OPS_DIST_PREFIX = "cuequivariance-torch", "cuequivariance-ops-torch"
RUNNER_CLASS = "InferenceRunner"
# OpenDDEConfig fields holding the resolved kernel selection.
RESOLVED_ATTRS = {"cueq_triatt": "triangle_attention", "cueq_trimul": "triangle_multiplicative"}
NA_UPSTREAM = (
    "deepspeed_ds4sci", "cutlass", "flash_attn", "xformers", "trifast", "transformer_engine", "apex", "tokamax",
)
NA_REASON = "0_references_in_opendde_{ver}"
MARK = "_opendde_opt_kcensus"


class KernelsRefused(SystemExit):
    def __init__(self, line: str, problems: list):
        super().__init__(EXIT_KERNELS)
        self.line, self.problems = line, list(problems)


def _new_counts() -> dict:
    return {"front": 0, "reference": 0, "byrule": {}, "violations": 0, "violation_examples": [], "errors": 0}


K: dict = {
    "armed": False,
    "strict": True,
    "tag": None,
    "route": None,
    "expected": {},
    "stream": None,
    "presence": {},
    "probe": {},
    "resolved": None,
    "device": None,
    "counts": {s: _new_counts() for s in KERNEL_SITES},
    "layernorm": None,
    "line_printed": False,
    "printed_line": None,
    "problems": [],
    "counters_installed": False,
    "unconfirmed": None,
}


def reset() -> None:
    K.update(
        {
            "armed": False,
            "strict": True,
            "tag": None,
            "route": None,
            "expected": {},
            "stream": None,
            "presence": {},
            "probe": {},
            "resolved": None,
            "device": None,
            "counts": {s: _new_counts() for s in KERNEL_SITES},
            "layernorm": None,
            "line_printed": False,
            "printed_line": None,
            "problems": [],
            "counters_installed": False,
            "unconfirmed": None,
        }
    )


def _dist_version(name: str):
    try:
        import importlib.metadata as md

        return md.version(name)
    except Exception:  # noqa: BLE001
        return None


def _ops_dist():
    try:
        import importlib.metadata as md

        for d in md.distributions():
            n = (d.metadata.get("Name") or "").lower()
            if n.startswith(OPS_DIST_PREFIX):
                return n, d.version
    except Exception:  # noqa: BLE001
        pass
    return None, None


def presence() -> dict:
    """Import the kernels as upstream does and return their availability and versions. Never raises."""
    import importlib

    out = {"sites": {}, "front_version": _dist_version(FRONT_DIST), "opendde_version": _dist_version("opendde")}
    name, ver = _ops_dist()
    out["ops_dist"], out["ops_dist_version"] = name, ver
    out["ops_build"] = name[len(OPS_DIST_PREFIX) :].lstrip("-") if name else None  # "cu12", "cu13" or ""
    try:
        ops = importlib.import_module(OPS)
        out["ops_version"] = getattr(ops, "__version__", None) or ver
        out["ops_commit"] = getattr(ops, "__git_commit__", None)
        try:
            out["sm100f"] = bool(importlib.import_module(OPS + "._ext").has_sm100f_support())
        except Exception:  # noqa: BLE001
            out["sm100f"] = None
        out["ops_error"] = None
    except Exception as e:  # noqa: BLE001
        out["ops_version"], out["ops_commit"], out["sm100f"], out["ops_error"] = (
            None,
            None,
            None,
            f"{type(e).__name__}: {str(e)[:200]}",
        )
    for site, fn in FRONT_FUNCS.items():
        rec = {"ok": False, "func": None, "file": None, "error": None}
        try:
            mod = importlib.import_module(FRONT)
            f = getattr(mod, fn)
            real = getattr(f, "_orig", f) if getattr(f, MARK, None) else f
            rec.update(
                ok=out["ops_error"] is None,
                func=f"{FRONT}.{fn}",
                file=getattr(getattr(real, "__code__", None), "co_filename", None),
                error=None if out["ops_error"] is None else f"{OPS}: {out['ops_error']}",
            )
            sub, ref, thr = OPS_REF[site]
            m = importlib.import_module(sub)
            rec["threshold"] = getattr(m, thr, None)
            if not callable(getattr(m, ref, None)):
                rec.update(ok=False, error=f"{sub}.{ref} not found (unexpected library version)")
        except Exception as e:  # noqa: BLE001
            rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
        out["sites"][site] = rec
    try:
        import torch

        out["device_cc"] = list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None
        out["torch"] = torch.__version__
    except Exception:  # noqa: BLE001
        out["device_cc"], out["torch"] = None, None
    return out


def _byrule_reason(site: str, args: tuple, kwargs: dict):
    """Return why cuEquivariance's own rules send this call to its torch reference path.

    Returns None, marking a violation, if the rules select the kernel. The rules are replayed on the
    call's arguments.

    attention: cuequivariance_ops_torch/triangle_attention.py:683-736; trimul:
    triangle_multiplicative_update.py:352-373.
    """
    import sys as _sys

    sub, _ref, thr_name = OPS_REF[site]
    m = _sys.modules.get(sub)
    thr = getattr(m, thr_name, 100) if m is not None else 100
    x = args[0] if args else kwargs.get("q" if site == "cueq_triatt" else "x")
    try:
        if site == "cueq_trimul":
            n = int(x.shape[-2])
            return f"N<={thr}" if n <= thr else None
        s, d = int(x.size(3)), int(x.shape[-1])
        dt = str(x.dtype).replace("torch.", "")
        if dt in ("float16", "bfloat16"):
            if d > 128 or d % 8:  # (sm100f raises the bound to 256; a served call never reaches here anyway)
                return f"dims({dt},hidden={d})"
        elif dt == "float32":
            if d > 32 or d % 4:
                return f"dims({dt},hidden={d})"
        else:
            return f"dtype({dt})"
        if d < 32:
            thr = max(thr, 200)
        return f"S<={thr}" if s <= thr else None
    except Exception:  # noqa: BLE001  # Unreadable arguments count as violations.
        return None


def _wrap_front(site: str, orig):
    @_functools.wraps(orig)
    def counted(*args, **kwargs):
        c = K["counts"][site]
        c["front"] += 1
        try:
            return orig(*args, **kwargs)
        except Exception:
            c["errors"] += 1
            raise

    setattr(counted, MARK, "front")
    counted._orig = orig
    return counted


def _wrap_reference(site: str, orig):
    @_functools.wraps(orig)
    def counted(*args, **kwargs):
        c = K["counts"][site]
        c["reference"] += 1
        why = _byrule_reason(site, args, kwargs)
        if why is None:
            c["violations"] += 1
            if len(c["violation_examples"]) < 3:
                try:
                    x = args[0]
                    c["violation_examples"].append(f"shape={tuple(x.shape)},dtype={str(x.dtype).replace('torch.', '')}")
                except Exception:  # noqa: BLE001
                    c["violation_examples"].append("unreadable")
        else:
            c["byrule"][why] = c["byrule"].get(why, 0) + 1
        return orig(*args, **kwargs)

    setattr(counted, MARK, "reference")
    counted._orig = orig
    return counted


def install_counters() -> dict:
    """Wrap cuEquivariance's public triangle functions and torch reference functions with call counters."""
    import importlib

    out = {}
    for site, fn in FRONT_FUNCS.items():
        try:
            mod = importlib.import_module(FRONT)
            f = getattr(mod, fn)
            if not getattr(f, MARK, None):
                setattr(mod, fn, _wrap_front(site, f))
            sub, ref, _thr = OPS_REF[site]
            m = importlib.import_module(sub)
            r = getattr(m, ref)
            if not getattr(r, MARK, None):
                setattr(m, ref, _wrap_reference(site, r))
            out[site] = "installed"
        except Exception as e:  # noqa: BLE001
            out[site] = f"absent:{type(e).__name__}: {str(e)[:160]}"
    K["counters_installed"] = True
    return out


def probe(sites=KERNEL_SITES, device=None) -> dict:
    """Run each kernel once on a small CUDA input above the fallback thresholds.

    The probe's own calls are removed from the counters.
    """
    import importlib
    import time as _time

    out = {}
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return {s: {"ok": False, "served": False, "s": 0.0, "error": f"torch: {type(e).__name__}"} for s in sites}
    if not torch.cuda.is_available():
        return {s: {"ok": False, "served": False, "s": 0.0, "error": "no_cuda"} for s in sites}
    dev = torch.device(device or "cuda")
    for site in sites:
        snap = {
            k: (dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v))
            for k, v in K["counts"][site].items()
        }
        t0 = _time.perf_counter()
        try:
            mod = importlib.import_module(FRONT)
            f = getattr(mod, FRONT_FUNCS[site])
            g = torch.Generator(device="cpu").manual_seed(0)
            with torch.no_grad():
                if site == "cueq_triatt":
                    q = torch.randn(1, 2, 1, 128, 32, generator=g).to(dev, torch.bfloat16)
                    bias = torch.zeros(1, 1, 1, 128, 128, device=dev, dtype=torch.float32)
                    mask = torch.ones(1, 2, 1, 1, 128, device=dev, dtype=torch.bool)
                    y = f(q, q, q, bias, mask=mask, scale=1.0 / (32**0.5))
                else:
                    n, c = 104, 64
                    x = torch.randn(1, n, n, c, generator=g).to(dev, torch.bfloat16)
                    w = lambda *shape: torch.randn(*shape, generator=g).to(dev, torch.bfloat16)  # noqa: E731
                    y = f(
                        x,
                        direction="outgoing",
                        mask=torch.ones(1, n, n, device=dev, dtype=torch.bfloat16),
                        norm_in_weight=w(c),
                        norm_in_bias=w(c),
                        p_in_weight=w(2 * c, c),
                        g_in_weight=w(2 * c, c),
                        norm_out_weight=w(c),
                        norm_out_bias=w(c),
                        p_out_weight=w(c, c),
                        g_out_weight=w(c, c),
                        eps=1e-5,
                    )
                y = y[0] if isinstance(y, (tuple, list)) else y
                torch.cuda.synchronize(dev)
                finite = bool(torch.isfinite(y.float()).all().item())
            after = K["counts"][site]
            served = (
                (after["front"] - snap["front"]) >= 1 and (after["reference"] - snap["reference"]) == 0
                if K["counters_installed"]
                else None
            )
            out[site] = {
                "ok": finite and served is not False,
                "served": served,
                "s": round(_time.perf_counter() - t0, 3),
                "error": None if finite else "nonfinite_output",
            }
            if served is False and out[site]["error"] is None:
                out[site]["error"] = "reference_path_taken_above_threshold"
        except Exception as e:  # noqa: BLE001
            out[site] = {
                "ok": False,
                "served": False,
                "s": round(_time.perf_counter() - t0, 3),
                "error": f"{type(e).__name__}: {str(e)[:200]}",
            }
        K["counts"][site] = snap
    return out


def _on_runner_module(module) -> None:
    """Wrap `InferenceRunner.__init__` to record and check the resolved kernel selection."""
    cls = getattr(module, RUNNER_CLASS, None)
    if cls is None or getattr(cls.__init__, MARK, None):
        return
    init = cls.__init__

    @_functools.wraps(init)
    def __init__(self, *a, **kw):
        init(self, *a, **kw)
        try:
            cfg = getattr(self, "configs", None)
            K["resolved"] = {site: getattr(cfg, attr, None) for site, attr in RESOLVED_ATTRS.items()}
            K["resolved"]["dtype"] = getattr(cfg, "dtype", None)
            K["device"] = str(getattr(self, "device", None))
        except Exception as e:  # noqa: BLE001
            K["resolved"] = {"error": f"{type(e).__name__}: {e}"}
        enforce("runner_init")

    setattr(__init__, MARK, "init")
    cls.__init__ = __init__


def _counts_text(site: str) -> str:
    c = K["counts"][site]
    served = max(c["front"] - c["reference"], 0)
    by = sum(c["byrule"].values())
    reasons = ",".join(f"{k}:{v}" for k, v in sorted(c["byrule"].items()))
    s = f"[served={served},byrule={by}" + (f"({reasons})" if reasons else "")
    if c["violations"]:
        s += f",violations={c['violations']}"
    if c["errors"]:
        s += f",errors={c['errors']}"
    return s + "]"


def _impl_text(site: str) -> str:
    p = K["presence"] or {}
    cc = p.get("device_cc")
    backend = (f"sm{cc[0]}{cc[1]}" + ("f" if (cc[0] == 10 and p.get("sm100f")) else "")) if cc else "nodevice"
    ver = p.get("ops_version") or p.get("front_version") or "?"
    build = p.get("ops_build")
    return f"{backend}@{ver}" + (f"-{build}" if build else "")


def words() -> dict:
    """Return a status string for each entry of `ACCELERATORS`."""
    out = {}
    exp = K["expected"] or {}
    ln = K["layernorm"] or {}
    e = exp.get("fast_layernorm") or {"kind": "engaged"}
    ver = (K["presence"] or {}).get("opendde_version") or "?"
    if ln.get("backend") == EXTENSION:
        out["fast_layernorm"] = (
            f"engaged:{EXTENSION}@opendde-{ver}"
            if e["kind"] == "engaged"
            else f"fallback:engaged_where_route_defines_torch({e.get('reason')})"
        )
    elif e["kind"] == "off-by-route" and ln.get("requested", "torch") != "fast_layernorm":
        out["fast_layernorm"] = f"off-by-route:{e.get('reason')}"
    elif ln.get("backend") == "unconfirmed":
        out["fast_layernorm"] = f"absent:{ln.get('reason')}"
    else:
        out["fast_layernorm"] = "fallback:" + "_".join(str(ln.get("reason") or "not_loaded").split())[:160]
    pres = (K["presence"] or {}).get("sites") or {}
    res = K["resolved"] or {}
    for site in KERNEL_SITES:
        e = exp.get(site) or {"kind": "engaged", "resolved": "cuequivariance", "need_stack": True, "reason": None}
        p = pres.get(site) or {}
        pr = (K["probe"] or {}).get(site)
        counts = _counts_text(site) if K["counters_installed"] else ""
        if e.get("kind") == "user":  # The user set upstream's kernel flag for this site.
            out[site] = f"user:{e.get('reason')}{counts}"
        elif e.get("need_stack") and not p.get("ok"):
            out[site] = "absent:" + "_".join(str(p.get("error") or "not_importable").split())[:200]
        elif e.get("need_stack") and pr is not None and not pr.get("ok"):
            out[site] = "fallback:probe_failed:" + "_".join(str(pr.get("error")).split())[:200]
        elif (
            res
            and not res.get("error")
            and e.get("resolved")
            and res.get(site) is not None
            and res.get(site) != e["resolved"]
        ):
            out[site] = (
                f"fallback:resolved_{res.get(site)}(expected_{e['resolved']}:{e.get('reason') or 'modes_table'})"
            )
        elif K["counts"][site]["violations"]:
            out[site] = f"fallback:reference_path_where_rules_say_served{counts}"
        elif e["kind"] == "off-by-route" and K["counts"][site]["front"] > 0:
            # An optimization handled some of these calls, and cuEquivariance ran the rest.
            out[site] = f"engaged:{_impl_text(site)}{counts[:-1]};replaced={e.get('reason')}]"
        elif e["kind"] == "off-by-route":
            out[site] = f"off-by-route:{e.get('reason')}{counts}"
        else:
            out[site] = f"engaged:{_impl_text(site)}{counts}"
    return out


# For tests only: report an unconfirmed kernel status instead of rejecting the run.
TEST_UNCONFIRMED_ENV = "MODEL_OPT_TEST_KERNELS_UNCONFIRMED"


def unconfirmed_allowed() -> bool:
    return os.environ.get(TEST_UNCONFIRMED_ENV, "") == "1"


def problems_of(w: dict) -> list:
    """Return any problems found, such as missing kernels or fallbacks."""
    probs = [f"{k}={v}" for k, v in w.items() if v.startswith(("absent", "fallback"))]
    if K.get("unconfirmed"):
        return [] if unconfirmed_allowed() else [f"census=unconfirmed({K['unconfirmed']})"] + probs
    return probs


def kernels_line(w: dict | None = None) -> str:
    w = words() if w is None else w
    p = K["presence"] or {}
    tag = K["tag"] or PREFIX
    parts = [f"{tag} KERNELS route={K['route']}"]
    if K.get("unconfirmed"):
        parts.append(
            f"census=unconfirmed({K['unconfirmed']}"
            + (f";allowed_by={TEST_UNCONFIRMED_ENV}=1)" if unconfirmed_allowed() else ")")
        )
    parts += [f"{a}={w[a]}" for a in ACCELERATORS]
    parts.append(
        f"others=n/a-upstream:{','.join(NA_UPSTREAM)}({NA_REASON.format(ver=p.get('opendde_version') or '?')})"
    )
    dist = f"{FRONT_DIST}@{p.get('front_version')},{p.get('ops_dist')}@{p.get('ops_dist_version')}"
    if p.get("ops_commit"):
        dist += f"(g{str(p['ops_commit'])[:7]})"
    parts.append(f"cueq_dist={dist}")
    res = K["resolved"] or {}
    read = res and not res.get("error") and all(res.get(s) is not None for s in KERNEL_SITES)
    parts.append(
        f"resolved={res.get('cueq_trimul')},{res.get('cueq_triatt')}"
        if read
        else f"resolved={'error' if (res or {}).get('error') else 'unread'}"
    )
    thr = ",".join(f"{s.split('_')[1]}:{((p.get('sites') or {}).get(s) or {}).get('threshold')}" for s in KERNEL_SITES)
    parts.append(f"thresholds={thr}")
    if K["probe"]:
        parts.append(
            "probe_s="
            + ",".join(
                f"{s.split('_')[1]}:{(K['probe'].get(s) or {}).get('s')}" for s in KERNEL_SITES if s in K["probe"]
            )
        )
    parts.append(f"torch={p.get('torch')}")
    return " ".join(parts)


def _emit(line: str) -> None:
    # Skip printing when `RANK` is nonzero, unless this process is rejecting the run.
    if os.environ.get("RANK", "0") not in ("0", "") and not K["problems"]:
        K["line_printed"], K["printed_line"] = True, line
        return
    stream = K["stream"] or sys.stderr
    if K["problems"] or "=absent:" in line or "=fallback:" in line or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(line, file=stream, flush=True)
    K["line_printed"], K["printed_line"] = True, line


def enforce(stage: str) -> list:
    """Check kernel status now and, if strict, raise `KernelsRefused` on problems."""
    w = words()
    probs = problems_of(w)
    if probs and K["strict"] and K["armed"]:
        K["problems"] = probs
        line = kernels_line(w)
        if not K["line_printed"]:
            _emit(line)
        print(
            f"{K['tag'] or PREFIX} KERNELS ERROR: route={K['route']} at={stage} exit={EXIT_KERNELS} " + " ".join(probs),
            file=K["stream"] or sys.stderr,
            flush=True,
        )
        raise KernelsRefused(line, probs)
    return probs


def arm(
    route: str,
    expected: dict,
    *,
    tag: str = PREFIX,
    strict: bool = True,
    stream=None,
    layernorm: dict | None = None,
    do_probe: bool | None = None,
) -> dict:
    """Set up the kernel checks and run them once now.

    Call before loading weights.
    """
    from . import phase as _phase

    ln = layernorm if layernorm is not None else (K["layernorm"] or take())
    reset()
    K.update(
        {
            "armed": True,
            "strict": strict,
            "tag": tag,
            "route": route,
            "expected": dict(expected or {}),
            "stream": stream,
            "layernorm": ln,
            "unconfirmed": (ln.get("reason") if ln.get("backend") == "unconfirmed" else None),
        }
    )
    K["presence"] = presence()
    install_counters()
    need = any((expected.get(s) or {}).get("need_stack") for s in KERNEL_SITES)
    if do_probe is None:
        do_probe = need and bool((K["presence"] or {}).get("device_cc"))
    if do_probe:
        K["probe"] = probe(tuple(s for s in KERNEL_SITES if (expected.get(s) or {}).get("need_stack")))
    _phase.on_runner_module(_on_runner_module)
    import atexit

    atexit.register(_atexit)  # Run the final check even if the process exits early.
    enforce("arm")
    return dict(K)


def _atexit() -> None:
    try:
        if K["armed"] and not K["line_printed"]:
            finish()
    except (ValueError, OSError):
        pass


def excuse_slower_paths() -> list:
    """Allow a finished run whose only problems are reference-path fallbacks, and return them."""
    probs = problems_of(words()) if K["armed"] else []
    if not probs or not all("=fallback:reference_path" in prob for prob in probs):
        return []
    K["strict"] = False
    return probs


def finish(rc: int | None = None) -> int:
    """Run the final kernel check and return the exit status the caller must use."""
    if not K["armed"]:
        return rc or 0
    w = words()
    probs = problems_of(w)
    if not K["line_printed"]:
        _emit(kernels_line(w))
    elif not K["problems"] and K["printed_line"] != kernels_line(w):
        pass
    if probs and K["strict"]:
        if not K["problems"]:
            print(
                f"{K['tag'] or PREFIX} KERNELS ERROR: route={K['route']} at=exit exit={EXIT_KERNELS} "
                + " ".join(probs),
                file=K["stream"] or sys.stderr,
                flush=True,
            )
        K["problems"] = probs
        return EXIT_KERNELS
    return rc or 0


def record() -> dict:
    return {
        "route": K["route"],
        "expected": K["expected"],
        "presence": K["presence"],
        "probe": K["probe"],
        "resolved": K["resolved"],
        "counts": K["counts"],
        "words": words() if K["armed"] else {},
        "line": K["printed_line"],
        "problems": K["problems"],
    }
