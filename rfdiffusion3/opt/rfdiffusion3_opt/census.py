"""Report which torch.compile, atom attention and RMSNorm paths a run used.

Outside mode `off`, some unexpected paths stop the run with exit code 5. Other mismatches are
only reported.

The network is located as in upstream's engine.py:236-253. Token counts use upstream's own
expression (RFD3_diffusion_module.py:193-195), and the dense bias estimate is upstream's own
(attention.py:445).
"""

from __future__ import annotations

import functools
import gc
import logging
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

from ._autoload import TAG
from ._emit import emit as _emit, emit_status

PREFIX = f"[{TAG}]"
EXIT_KERNELS = 5  # Exit code when a kernel check stops the run.
# Must match routes.KERNEL_ACCELERATORS.
ACCELERATORS: Tuple[str, ...] = ("compile", "atom_attn", "cueq", "ds4sci", "rmsnorm")
STOCK_OBSERVATION = "log messages only"
# `partial`: ran for some calls and fell back on others.
KINDS: Tuple[str, ...] = ("engaged", "off-by-route", "absent", "fallback", "n/a-upstream", "partial")
UNREAD = "unread"
NETWORK_MODULE = "rfd3.model.RFD3"
ENGINE_MODULE = "rfd3.engine"
ENGINE_CLASS = "RFD3InferenceEngine"
ATTENTION_MODULE = "rfd3.model.layers.attention"
ATTENTION_LOGGER = ATTENTION_MODULE
ENGINE_LOGGER = ENGINE_MODULE
LAYER_UTILS_LOGGER = "rfd3.model.layers.layer_utils"
COMPILE_TARGETS_ATTR = "_COMPILE_TARGETS"
UNWRAP_ATTRS = ("module", "shadow", "model")
UNWRAP_DEPTH = 5
# GATHER is logged by the gather_attn optimization.
ATTENTION_PATH_RE = re.compile(r"Atom attention path: (DENSE-SDPA|SPARSE|GATHER) \((.*?)\) \[(.*?)\]")
COMPILE_SKIPPED_TEXT = "Could not locate the diffusion module; skipping torch.compile"
COMPILE_ENABLED_TEXT = "torch.compile enabled for diffusion submodules"
RMSNORM_APEX_TEXT = "Fused RMSNorm enabled!"
RMSNORM_TORCH_TEXT = "Using nn.RMSNorm instead of apex"
BATCH_CLOCK_RE = re.compile(r"Finished inference batch in ([0-9.]+) seconds")
DECISION_FUNCTION = "use_dense_sdpa_pairbias"  # Upstream's per-call dense/sparse attention decision.
# The kit's patched attention.py keeps upstream's uncached decision function under this name.
DECISION_RULE_KIT = "_use_dense_sdpa_pairbias_stock"
DECISION_FULL_PARAM = "full"
DECISION_PARAMS = ("Q", "indices", "full", "H")  # Parameter names of upstream's decision function.
PATH_REPORT_FUNCTION = "_report_attention_path"
PIN_REASON = "chosen before the first step"
# Counters in the ATTN_PATH log line, in order.
ATTN_PATH_KEYS: Tuple[str, ...] = ("atom_dense", "atom_sparse", "token_full")
ATTN_SCOPE_KEYS: Tuple[str, ...] = ("compiled", "calls_uncounted")
GRAPH_MODULE = "rfd3.model.cudagraph_sampler"
GRAPH_STATS_ATTR = "GRAPH_STATS"
DM_X_PARAM = "X_noisy_L"
DM_F_PARAM = "f"  # The features dict. Its token count follows RFD3_diffusion_module.py:193-195.
DM_TOKEN_MAP_KEY = "atom_to_token_map"
DM_KEYS_ATTR = "n_attn_keys"
ATOM_ATTENTION_CLASS = "LocalAttentionPairBias"
ATOM_ATTENTION_PARENTS: Tuple[str, ...] = ("encoder", "decoder")
GIB = float(1 << 30)
LAYER_UTILS_MODULE = "rfd3.model.layers.layer_utils"
APEX_NORM_MODULE = "apex.normalization.fused_layer_norm"
APEX_CUDA_EXT = "fused_layer_norm_cuda"
ALLOC_CONF_ENV = "PYTORCH_CUDA_ALLOC_CONF"
BATCH_KEY = "diffusion_batch_size"
DENSE_ENV = "RFD3_DENSE_SDPA_ATTENTION"
LOWMEM_ENV = "RFD3_LOW_MEMORY_MODE"
CUEQ_WORD = "n/a-upstream:dead-code(attention.py:282,use_kernel=False)"
DS4SCI_WORD = "n/a-upstream:hard-off(pairformer_layers.py:38;branch-raises:75-76)"
_TRUE = ("true", "1", "yes", "on", "y", "t")


def _gather():
    """Import the gather module lazily so that mode `off` never loads it."""
    from . import gather

    return gather


class KernelsRefused(SystemExit):
    """SystemExit with EXIT_KERNELS, raised to stop the run immediately."""

    def __init__(self, reason: str):
        super().__init__(EXIT_KERNELS)
        self.reason = reason


def kind_of(word: str) -> str:
    return (word or UNREAD).split(":", 1)[0]


def _token(text: str) -> str:
    return re.sub(r"\s+", "-", str(text).strip())


def compile_requested(tokens_or_kv) -> bool:
    """Return True if the arguments enable upstream's `compile_model`."""
    from .settings import compile_requested as _cr

    return _cr(tokens_or_kv)


def torch_version() -> str:
    t = sys.modules.get("torch")
    return getattr(t, "__version__", None) or "unknown"


def locate_net(engine):
    """Return the network holding `diffusion_module`, located as in engine.py:236-253, or None."""
    try:
        model = engine.trainer.state["model"]
    except (AttributeError, KeyError, TypeError):
        return None
    net = getattr(model, "_forward_module", model)
    for _ in range(UNWRAP_DEPTH):
        if hasattr(net, "diffusion_module"):
            return net
        for attr in UNWRAP_ATTRS:
            if hasattr(net, attr):
                net = getattr(net, attr)
                break
    return net if hasattr(net, "diffusion_module") else None


def locate_diffusion_module(engine):
    net = locate_net(engine)
    return net.diffusion_module if net is not None else None


def _qualname(obj) -> str:
    return f"{getattr(obj, '__module__', '?')}.{getattr(obj, '__qualname__', '?')}"


def census_rmsnorm(engine, net=None) -> Tuple[str, dict]:
    """Return (status, detail) for the RMSNorm class that the built network uses."""
    lu = sys.modules.get(LAYER_UTILS_MODULE)
    bound = getattr(lu, "RMSNorm_", None) if lu is not None else None
    apex_cls = getattr(sys.modules.get(APEX_NORM_MODULE), "FusedRMSNorm", None)
    torch_cls = getattr(getattr(sys.modules.get("torch"), "nn", None), "RMSNorm", None)
    ext = "+ext" if APEX_CUDA_EXT in sys.modules else ""
    detail: Dict[str, object] = {
        "bound": _qualname(bound) if bound is not None else None,
        "apex_imported": APEX_NORM_MODULE in sys.modules,
        "cuda_ext_loaded": bool(ext),
    }
    n_apex = n_torch = 0
    if net is None:
        net = locate_net(engine)
    walk = getattr(net, "modules", None)
    if callable(walk):
        try:
            for m in walk():
                if apex_cls is not None and isinstance(m, apex_cls):
                    n_apex += 1
                elif torch_cls is not None and isinstance(m, torch_cls):
                    n_torch += 1
        except (TypeError, AttributeError, RuntimeError):
            pass
    detail["apex_modules"], detail["torch_modules"] = n_apex, n_torch
    apex_ver = None
    if apex_cls is not None:
        try:
            from importlib import metadata

            apex_ver = metadata.version("apex")
        except Exception:  # noqa: BLE001
            apex_ver = "unknown"
    detail["apex_version"] = apex_ver
    tv = torch_version()
    if n_apex and n_torch:
        return f"fallback:mixed(apex={n_apex},torch={n_torch})@apex{apex_ver},torch{tv}", detail
    if n_apex:
        return f"engaged:apex.FusedRMSNorm({n_apex}-modules{ext})@apex{apex_ver}", detail
    if n_torch:
        return f"fallback:torch.nn.RMSNorm({n_torch}-modules)@torch{tv}", detail
    if apex_cls is not None and bound is apex_cls:
        return f"engaged:apex.FusedRMSNorm(bound;modules-unread{ext})@apex{apex_ver}", detail
    if torch_cls is not None and bound is torch_cls:
        return f"fallback:torch.nn.RMSNorm(bound;modules-unread)@torch{tv}", detail
    return UNREAD, detail


def _optimized_module_class():
    ef = sys.modules.get("torch._dynamo.eval_frame")
    if ef is None and "torch" in sys.modules:
        try:
            import importlib

            ef = importlib.import_module("torch._dynamo.eval_frame")
        except ImportError:
            ef = None
    return getattr(ef, "OptimizedModule", None) if ef is not None else None


def _dynamo_config():
    cfg = sys.modules.get("torch._dynamo.config")
    if cfg is None and "torch" in sys.modules:
        try:
            import importlib

            cfg = importlib.import_module("torch._dynamo.config")
        except ImportError:
            cfg = None
    return cfg


def compile_idle() -> bool:
    """Return whether falling back to upstream's sampler prevented compilation."""
    kit, sampler = kit_compile_state(), sys.modules.get(GRAPH_MODULE)
    return bool(kit and not kit.get("installs") and getattr(sampler, "GRAPH_STATS", {}).get("declined"))


def census_compile(engine) -> Tuple[str, dict]:
    """Return (status, detail) for torch.compile of the diffusion submodules."""
    detail: Dict[str, object] = {"compile_model": bool(getattr(engine, "compile_model", False))}
    targets = tuple(
        getattr(type(engine), COMPILE_TARGETS_ATTR, None) or getattr(engine, COMPILE_TARGETS_ATTR, None) or ()
    )
    detail["targets"] = list(targets)
    dm = locate_diffusion_module(engine)
    detail["diffusion_module"] = type(dm).__name__ if dm is not None else None
    om = _optimized_module_class()
    present = [n for n in targets if dm is not None and getattr(dm, n, None) is not None]
    wrapped = [n for n in present if om is not None and isinstance(getattr(dm, n), om)]
    detail["present"], detail["wrapped"] = present, wrapped
    cfg = _dynamo_config()
    disabled = bool(getattr(cfg, "disable", False)) if cfg is not None else False
    detail["dynamo_disabled"] = disabled
    ver = torch_version()
    kit = kit_compile_state()
    detail["kit_compile"] = kit
    if not detail["compile_model"]:
        if kit is not None and kit.get("RFD3_COMPILE"):
            # The kit applies torch.compile at the first rollout, so it may not be applied yet.
            if disabled:
                return "fallback:dynamo-disabled(torch._dynamo.config.disable)", detail
            if kit.get("installs"):
                if kit.get("gate"):
                    return f"fallback:kit-compile-gate({kit['gate']})", detail
                if int(kit.get("wrapped") or 0) != len(targets):
                    return f"fallback:kit-compile-not-wrapped({kit.get('wrapped')}/{len(targets)})", detail
                return (
                    (
                        f"engaged:kit:torch.compile(inductor,dynamic={_dyn(kit)};{kit.get('wrapped')}/{len(targets)}"
                        f";cache-accessors=dynamo-boundaries)@torch{ver}"
                    ),
                    detail,
                )
            return (
                f"engaged:kit:torch.compile(inductor,dynamic={_dyn(kit)};armed;{len(targets)}-targets)@torch{ver}",
                detail,
            )
        if wrapped:
            return f"fallback:wrapped-without-compile_model({len(wrapped)}/{len(targets)})", detail
        return "off-by-route:compile_model=false", detail
    if not targets:
        return f"absent:no-{COMPILE_TARGETS_ATTR}-on-{ENGINE_CLASS}", detail
    if dm is None:
        return "fallback:diffusion-module-not-located(engine.py:247-251)", detail
    if om is None:
        return "absent:torch._dynamo-not-importable", detail
    if len(wrapped) != len(targets):
        missing = [n for n in targets if n not in wrapped]
        return f"fallback:not-wrapped({len(wrapped)}/{len(targets)}:missing={','.join(missing)})", detail
    if disabled:
        return "fallback:dynamo-disabled(torch._dynamo.config.disable)", detail
    return f"engaged:torch.compile(inductor,dynamic=False;{len(wrapped)}/{len(targets)})@torch{ver}", detail


def _dyn(kit: dict) -> str:
    """Return the dynamic-shape setting: `auto`, `1` or `0`."""
    v = kit.get("dynamic")
    return v if isinstance(v, str) else ("auto" if v is None else str(int(bool(v))))


def kit_compile_state() -> Optional[dict]:
    """Return the kit's torch.compile stats, or None if they are unavailable."""
    mod = sys.modules.get("rfd3.model.hoist")
    fn = getattr(mod, "compile_describe", None) if mod is not None else None
    if not callable(fn):
        return None
    try:
        return dict(fn())
    except Exception:  # noqa: BLE001
        return None


def inductor_cache_dir(environ=None) -> str:
    """Return TORCHINDUCTOR_CACHE_DIR or torch's default.

    The default follows torch/_inductor/runtime/cache_dir_utils.py.
    """
    environ = os.environ if environ is None else environ
    d = environ.get("TORCHINDUCTOR_CACHE_DIR")
    if d:
        return d
    import getpass
    import tempfile

    try:
        user = getpass.getuser()
    except (KeyError, OSError, ImportError):
        user = "unknown"
    return os.path.join(tempfile.gettempdir(), f"torchinductor_{user}")


def inductor_cache_state(environ=None) -> str:
    """Return `warm(<dir>)` if the inductor cache is nonempty, else `cold(<dir>)`."""
    d = inductor_cache_dir(environ)
    try:
        warm = os.path.isdir(d) and any(True for _ in os.scandir(d))
    except OSError:
        warm = False
    return f"{'warm' if warm else 'cold'}({_token(d)})"


def dynamo_counters() -> dict:
    out = {"unique_graphs": None, "frames_ok": None, "frames_total": None, "graph_breaks": None, "compile_s": None}
    utils = sys.modules.get("torch._dynamo.utils")
    if utils is None:
        return out
    try:
        c = utils.counters
        out["unique_graphs"] = int(c["stats"].get("unique_graphs", 0))
        out["frames_ok"] = int(c["frames"].get("ok", 0))
        out["frames_total"] = int(c["frames"].get("total", 0))
        out["graph_breaks"] = int(sum(c["graph_break"].values()))
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    try:
        metrics = getattr(utils, "compilation_time_metrics", None) or {}
        key = next(
            (k for k in metrics if str(k).endswith("_compile.compile_inner") or str(k).endswith("compile_inner")), None
        )
        if key is not None:
            out["compile_s"] = round(float(sum(metrics[key])), 1)
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return out


def census_atom_attn_static(environ=None, device_type: Optional[str] = None) -> Optional[str]:
    """Return a status if settings or the device force sparse attention, else None.

    The checks follow upstream's attention.py:427-435.
    """
    environ = os.environ if environ is None else environ
    if environ.get(DENSE_ENV, "1") != "1":
        return f"fallback:sparse(disabled-via-{DENSE_ENV}={_token(environ.get(DENSE_ENV))})"
    if environ.get(LOWMEM_ENV, "0") == "1":
        return f"fallback:sparse(low-memory-mode,{LOWMEM_ENV}=1)"
    if device_type is not None and device_type != "cuda":
        return f"fallback:sparse(not-on-CUDA,device={_token(device_type)})"
    return None


def module_device_type(module) -> Optional[str]:
    try:
        return next(module.parameters()).device.type
    except (StopIteration, AttributeError, TypeError):
        return None


def word_of_path_record(message: str) -> Optional[Tuple[str, dict]]:
    """Parse upstream's attention path log message into (status, detail), or return None."""
    m = ATTENTION_PATH_RE.search(message or "")
    if not m:
        return None
    chosen, reason, shape = m.group(1), m.group(2), m.group(3)
    detail = {"chosen": chosen, "reason": reason, "shape": shape}
    if chosen == "DENSE-SDPA":
        impl = "F.scaled_dot_product_attention"
        mod = sys.modules.get(ATTENTION_MODULE)
        fn = getattr(mod, "dense_sdpa_pairbias_attention", None) if mod is not None else None
        if fn is not None:
            detail["bound"] = f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', '?')}"
        return f"engaged:dense-sdpa({impl})@torch{torch_version()}", detail
    if chosen == "GATHER":
        return gather_word(), dict(detail, **{"gather": _gather().describe()})
    return f"fallback:sparse({_token(reason)})", detail


def gather_word() -> str:
    """Return the `atom_attn` status for the gather_attn kernel during a run."""
    bad = _gather().unavailable_word()
    if bad is not None:
        return bad
    s = _gather().STATS
    return f"engaged:gather_attn({_token(s.get('kernel') or 'unknown')};{_gather().STRATEGY})"


def classify_decision(full, result) -> str:
    if full:
        return "token_full"
    return "atom_dense" if result else "atom_sparse"  # Gather kernel calls also count as atom_dense.


def _is_compiling_predicate():
    torch = sys.modules.get("torch")
    for path in (("compiler", "is_compiling"), ("_dynamo", "is_compiling")):
        obj = torch
        for name in path:
            obj = getattr(obj, name, None) if obj is not None else None
        if callable(obj):
            return obj
    return lambda: False


def decision_key(args: tuple, kwargs: dict, positions: Dict[str, Optional[int]]) -> Tuple[Optional[tuple], object]:
    """Return an attention call's (batch, queries, keys, heads) sizes and its `full` argument."""

    def arg(name):
        if name in kwargs:
            return kwargs[name]
        i = positions.get(name)
        return args[i] if i is not None and len(args) > i else None

    full = arg(DECISION_FULL_PARAM)
    try:
        Q, indices, H = arg("Q"), arg("indices"), arg("H")
        D, L = int(Q.shape[0]), int(Q.shape[1])
        return (D, L, int(indices.shape[-1]), int(H)), full
    except (AttributeError, TypeError, ValueError, IndexError):
        return None, full


def _with_gradients() -> bool:
    """Return True if gradients are enabled, which makes upstream always use sparse attention."""
    return getattr(sys.modules.get("torch"), "is_grad_enabled", bool)()


def counting_shim(
    fn, counts: Dict[str, int], full_index: Optional[int] = None, pins: Optional[Dict[tuple, bool]] = None, report=None
):
    """Wrap upstream's dense/sparse decision to count calls and reuse results stored in `pins`.

    While dynamo is tracing, the wrapper just calls `fn`.
    """
    import inspect

    try:
        names = list(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        names = []
    positions: Dict[str, Optional[int]] = {p: (names.index(p) if p in names else None) for p in DECISION_PARAMS}
    if full_index is not None:
        positions[DECISION_FULL_PARAM] = full_index
    is_compiling = _is_compiling_predicate()
    pins = pins if pins is not None else {}

    @functools.wraps(fn)
    def use_dense_sdpa_pairbias(*args, **kwargs):
        if is_compiling() or _with_gradients():
            return fn(*args, **kwargs)
        key, full = decision_key(args, kwargs, positions)
        if pins and not full:
            if key in pins:
                result = bool(pins[key])
                counts["pin_hits"] = counts.get("pin_hits", 0) + 1
                if callable(report):
                    D, L, k, H = key
                    est = dense_bias_bytes(D, H, L) / GIB
                    if result and _gather().active():
                        report(
                            _gather().PATH_WORD, f"{_gather().PATH_REASON}; {PIN_REASON}", f"D={D} L={L} k={k} H={H}"
                        )
                    else:
                        report(
                            "DENSE-SDPA" if result else "SPARSE",
                            f"{est:.1f} GiB bias; {PIN_REASON}" if result else f"needs {est:.1f} GiB; {PIN_REASON}",
                            f"D={D} L={L} k={k} H={H}",
                        )
                counts[classify_decision(full, result)] = counts.get(classify_decision(full, result), 0) + 1
                return result
            counts["pin_misses"] = counts.get("pin_misses", 0) + 1
        result = fn(*args, **kwargs)
        ckey = classify_decision(full, result)
        counts[ckey] = counts.get(ckey, 0) + 1
        return result

    use_dense_sdpa_pairbias._kernels_observed = True
    use_dense_sdpa_pairbias._kernels_counts = counts
    use_dense_sdpa_pairbias._kernels_pins = pins
    return use_dense_sdpa_pairbias


def apex_word() -> str:
    """Return `absent` or `present:<version>` without importing apex."""
    import importlib.util

    try:
        spec = importlib.util.find_spec("apex")
    except (ImportError, ValueError):
        spec = None
    if spec is None and "apex" not in sys.modules:
        return "absent"
    import importlib.metadata as md

    try:
        version = md.version("apex")
    except (md.PackageNotFoundError, ValueError):
        version = None
    if not version:
        version = getattr(sys.modules.get("apex"), "__version__", None)
    return f"present:{_token(version or 'unknown')}"


def stack_facts(environ=None) -> Dict[str, str]:
    """Return torch, CUDA, TF32, allocator and apex details for the KERNELS log line."""
    environ = os.environ if environ is None else environ
    torch = sys.modules.get("torch")
    if torch is None:
        tv, cuda, tf32, tf32_cudnn = "absent", "absent", "absent", "absent"
    else:
        tv = _token(getattr(torch, "__version__", None) or "unknown")
        cuda = _token(getattr(getattr(torch, "version", None), "cuda", None) or "none")
        try:
            tf32 = str(bool(torch.backends.cuda.matmul.allow_tf32))
        except AttributeError:
            tf32 = "absent"
        try:
            tf32_cudnn = str(bool(torch.backends.cudnn.allow_tf32))
        except AttributeError:
            tf32_cudnn = "absent"
    return {
        "torch": tv,
        "cuda": cuda,
        "tf32_matmul": tf32,
        "tf32_cudnn": tf32_cudnn,
        "alloc_conf": _token(environ.get(ALLOC_CONF_ENV) or "unset"),
        "apex": apex_word(),
    }


def ckpt_word(path: Optional[str]) -> str:
    """Return `<basename>@<sha256[:12]>` for the loaded checkpoint."""
    if not path:
        return UNREAD
    base = _token(os.path.basename(str(path)))
    from .registry import checkpoint_sha256, unsteady

    if os.path.isfile(path) and unsteady(str(path)):
        return f"{base}@unchecked"
    try:
        sha, _ = checkpoint_sha256(str(path))
    except OSError:
        return f"{base}@absent"
    return f"{base}@{sha[:12]}"


def kernels_line(
    route: str, mode: str, batch: Optional[str], words: Dict[str, str], extras: Optional[Dict[str, object]] = None
) -> str:
    """Format the KERNELS log line, with one status per entry in ACCELERATORS."""
    fields = [f"{PREFIX} KERNELS route={route} mode={mode}"]
    if batch is not None:
        fields.append(f"B={batch}")
    fields += [f"{a}={words.get(a) or UNREAD}" for a in ACCELERATORS]
    for k, v in (extras or {}).items():
        if v is not None:
            fields.append(f"{k}={v}")
    return " ".join(fields)


def attn_path_counts(counts: Optional[Dict[str, int]] = None) -> Dict[str, int]:
    counts = counts or {}
    return {k: int(counts.get(k, 0)) for k in ATTN_PATH_KEYS}


def attn_path_record(
    counts: Optional[Dict[str, int]] = None,
    compiled: bool = False,
    calls_uncounted: bool = False,
    preflight: Optional[List[dict]] = None,
) -> dict:
    rec: Dict[str, object] = dict(attn_path_counts(counts))
    rec.update(
        {
            "compiled": bool(compiled),
            "calls_uncounted": bool(calls_uncounted),
            "preflight": list(preflight or []),
            "pin_hits": int((counts or {}).get("pin_hits", 0)),
            "pin_misses": int((counts or {}).get("pin_misses", 0)),
        }
    )
    return rec


def attn_path_line(
    counts: Optional[Dict[str, int]] = None, compiled: bool = False, calls_uncounted: bool = False
) -> str:
    c = attn_path_counts(counts)
    return (
        f"{PREFIX} ATTN_PATH "
        + " ".join(f"{k}={c[k]}" for k in ATTN_PATH_KEYS)
        + f" compiled={int(bool(compiled))} calls_uncounted={int(bool(calls_uncounted))}"
    )


def preflight_line(route: str, pre: dict) -> str:
    tokens = pre.get("L")
    return (
        f"{PREFIX} ATTN_PREFLIGHT route={route} B={pre['B']} n_atoms={pre['n_atoms']} "
        f"L={tokens if tokens is not None else UNREAD} atom_sparse={pre['atom_sparse']} "
        f"free_gib={pre['free_gib']:.3f} est_dense_gib={pre['est_dense_gib']:.3f} "
        f"pinned={int(bool(pre.get('pinned', 0)))}"
    )


def token_count(f) -> Optional[int]:
    """Count the tokens in a features dict, following upstream's RFD3_diffusion_module.py:193-195."""
    try:
        tok_idx = f[DM_TOKEN_MAP_KEY]
        return int(tok_idx.max()) + 1
    except (TypeError, KeyError, IndexError, AttributeError, ValueError, RuntimeError):
        return None


def dense_bias_bytes(D: int, H: int, L: int) -> int:
    """Estimate the extra bytes needed by dense atom attention (upstream's formula, attention.py:445)."""
    return 2 * D * H * L * L * 2


def graph_replays() -> int:
    stats = getattr(sys.modules.get(GRAPH_MODULE), GRAPH_STATS_ATTR, None)
    if not isinstance(stats, dict):
        return 0
    return int(stats.get("captures", 0) or 0) + int(stats.get("hits", 0) or 0)


def atom_attention_heads(dm) -> List[int]:
    """Return `n_head` of each atom-level pair-bias attention module in the encoder and decoder."""
    heads: List[int] = []
    for parent in ATOM_ATTENTION_PARENTS:
        sub = getattr(dm, parent, None)
        sub = getattr(sub, "_orig_mod", sub)  # Unwrap a compiled module.
        if sub is None:
            continue
        if callable(getattr(sub, "modules", None)):
            walk = list(sub.modules())
        else:
            walk = [sub] + list(vars(sub).values()) if hasattr(sub, "__dict__") else [sub]
        for m in walk:
            if type(m).__name__ == ATOM_ATTENTION_CLASS and isinstance(getattr(m, "n_head", None), int):
                heads.append(int(m.n_head))
    return heads


SPARSE_ATOMS = 1 << 17  # Sparse attention takes fewer atoms than this at a time.
UPSTREAM_BYTES_PER_PAIR = 900  # Slightly more than upstream's initializer reserves for each pair of atoms.
CAUSES = {
    "fallback:torch.nn.RMSNorm": "the apex library couldn't be loaded. This also changes the designs",
    "fallback:sparse(low-memory": "low_memory_mode is on",
    "fallback:sparse": (
        "this input uses RFdiffusion3's sparse attention, as GPU memory is low or the input is tiny. The designs can "
        "differ from those of mode off"
    ),
}


def refusal_line(route: str, accel: str, word: str, expected_kind: str) -> str:
    if accel == "attn_preflight" and word.startswith("sparse"):
        return (
            f"{PREFIX} NOT ACTIVE: GPU memory is too low for dense attention, and this batch is "
            "too large for sparse attention to be reliable. Use a smaller diffusion_batch_size."
        )
    return (
        f"{PREFIX} NOT ACTIVE: {route} mode isn't using the GPU kernels that it needs ({accel}={word}, expected "
        f"{expected_kind}). Check the install (see STOCK.md) and that the model is unmodified, or use --mode off."
    )


def expected_kinds(route: str) -> Dict[str, str]:
    from .routes import ROUTES

    if route not in ROUTES:
        raise ValueError(f"'{route}' is not a route ({'|'.join(ROUTES)})")
    return dict(ROUTES[route].expected)


def preflight_gated(route: str) -> bool:
    from .routes import ROUTES

    return bool(getattr(ROUTES.get(route), "preflight_gate", False))


def route_enforced(route: str) -> bool:
    from .routes import ROUTES

    return bool(getattr(ROUTES.get(route), "enforce", True))


def report_only_line(route: str, accel: str, word: str, expected_kind: str) -> str:
    return f"{PREFIX} NOTE: RFdiffusion3 didn't use one of its own optimizations as expected ({accel}={word}, expected {expected_kind}). This doesn't stop the run."


def attn_pinned(route: str) -> bool:
    from .routes import ROUTES

    return bool(getattr(ROUTES.get(route), "attn_pin", False))


def mismatches(route: str, words: Dict[str, str], final: bool) -> List[Tuple[str, str, str]]:
    out = []
    for accel, kind in expected_kinds(route).items():
        word = words.get(accel)
        if word is None and not final:
            continue
        if kind_of(word or UNREAD) != kind:
            out.append((accel, word or UNREAD, kind))
    return out


class Observer:
    """Track which kernels a run used and check that they are the expected ones."""

    def __init__(self, route: str, mode: str, tokens: Optional[List[str]] = None, emit=None):
        from . import settings as _settings

        self.route, self.mode = route, mode
        kv = _settings.kv_of(tokens or [])
        self.kv: Dict[str, str] = dict(kv)
        self.batch: Optional[str] = kv.get(BATCH_KEY)
        self.ckpt_path: Optional[str] = kv.get(_settings.CKPT_KEY) if not route_enforced(route) else None
        self.words: Dict[str, str] = {"cueq": CUEQ_WORD, "ds4sci": DS4SCI_WORD}
        self.detail: Dict[str, object] = {}
        self.batch_seconds: List[float] = []
        self.items: List[dict] = []
        self.peaks: List[dict] = []
        self.attn_counts: Dict[str, int] = {k: 0 for k in ATTN_PATH_KEYS}
        self.attn_pins: Dict[tuple, bool] = {}
        self.pin = attn_pinned(route)
        self.attn_printed: Optional[str] = None
        self.preflight: List[dict] = []
        self.preflight_lines: List[str] = []
        self._preflight_seen: set = set()
        self.records: List[str] = []
        self.rmsnorm: str = UNREAD
        self.refused: Optional[dict] = None
        self.report_only: Dict[str, dict] = {}
        self.printed: Optional[str] = None
        self.engine_seen = False
        self._engine = None
        self._emit = emit or _default_emit
        self._emit_status = emit or emit_status
        self._handler = None
        self._finder = None

    def install(self) -> "Observer":
        self.detail["inductor_cache"] = inductor_cache_state()
        self._handler = _RecordHandler(self)
        for name in self._loggers():
            lg = logging.getLogger(name)
            if lg.level == logging.NOTSET or lg.level > logging.INFO:
                lg.setLevel(logging.INFO)  # Upstream logs the needed records at INFO.
            lg.addHandler(self._handler)
        if not route_enforced(self.route):  # When running unmodified upstream, attach log handlers and patch nothing.
            self.detail["observation"] = STOCK_OBSERVATION
            self.detail["batch_source"] = "line" if self.batch is not None else "upstream-default(rfdiffusion3.yaml:20)"
            if self.batch is None:
                from . import settings as _settings

                self.batch = _settings.BATCH_DEFAULT
            return self
        pending = {}
        for name, wrap in ((ENGINE_MODULE, self._wrap_engine), (ATTENTION_MODULE, self._wrap_attention)):
            mod = sys.modules.get(name)
            if mod is not None:
                wrap(mod)
            else:
                pending[name] = wrap
        if pending:
            self._finder = _ModuleFinder(pending)
            sys.meta_path.insert(0, self._finder)
        return self

    def _loggers(self) -> Tuple[str, ...]:
        return (ATTENTION_LOGGER, ENGINE_LOGGER) + (() if route_enforced(self.route) else (LAYER_UTILS_LOGGER,))

    def uninstall(self) -> None:
        if self._handler is not None:
            for name in self._loggers():
                try:
                    logging.getLogger(name).removeHandler(self._handler)
                except ValueError:
                    pass
        if self._finder is not None:
            try:
                sys.meta_path.remove(self._finder)
            except ValueError:
                pass

    def _wrap_engine(self, module) -> None:
        cls = getattr(module, ENGINE_CLASS, None)
        if cls is None or getattr(cls.initialize, "_kernels_observed", False):
            return
        from . import unfinished

        unfinished.install(cls)
        orig = cls.initialize
        observer = self

        def initialize(engine, *a, **k):
            if observer.engine_seen and not getattr(engine, "initialized_", True):
                gc.collect()  # Free weights held in a reference cycle.
            if getattr(engine, "compile_model", False):
                engine.compile_model = False
                observer._emit(f"{PREFIX} WARNING: ignoring compile_model, since the kit has its own speedups.")
            out = orig(engine, *a, **k)
            observer.after_initialize(engine)
            return out

        initialize._kernels_observed = True
        initialize.__wrapped__ = orig
        cls.initialize = initialize

    def _wrap_attention(self, module) -> None:
        from . import edits

        fn = getattr(module, DECISION_FUNCTION, None)
        if fn is None:
            return
        if edits._own(fn):  # A pin would skip the user's own rule, which may choose sparse attention at any size.
            return sparse_in_pieces(module)
        # Already wrapped, so reuse its counters instead of stacking wrappers.
        if getattr(fn, "_kernels_observed", False):
            self.attn_counts = fn._kernels_counts
            self.attn_pins = getattr(fn, "_kernels_pins", self.attn_pins)
            return
        shim = counting_shim(
            fn, self.attn_counts, pins=self.attn_pins, report=getattr(module, PATH_REPORT_FUNCTION, None)
        )
        hoist = sys.modules.get("rfd3.model.hoist")
        if hoist is not None and getattr(hoist, "COMPILE", False):
            # Keep the wrapper outside compiled graphs so that its calls are counted.
            from opt_core.capture.compile import nodynamo

            marked = nodynamo(shim, active=True)
            for attr in ("_kernels_observed", "_kernels_counts", "_kernels_pins"):
                setattr(marked, attr, getattr(shim, attr))
            shim = marked
        setattr(module, DECISION_FUNCTION, shim)
        self.detail["attn_shim"] = f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', '?')}"

    def after_initialize(self, engine) -> None:
        self.engine_seen = True
        self._engine = type(engine)  # Keep only the class so that the instance can be freed.
        if os.environ.get(LOWMEM_ENV) == "1" and NETWORK_MODULE in sys.modules:
            limit_low_memory(sys.modules[NETWORK_MODULE])
            # That setting makes earlier engines use sparse attention too.
            self.attn_pins.clear()
            if sampler := getattr(getattr(locate_net(engine), "inference_sampler", None), "graph_sampler", None):
                sampler.entry = None
        overrides = getattr(engine, "transform_overrides", None)
        live = overrides.get(BATCH_KEY) if isinstance(overrides, dict) else None
        if live is not None:
            self.batch = str(live)
        self.detail["batch_source"] = "engine" if live is not None else ("line" if self.batch is not None else None)
        ck = getattr(engine, "ckpt_path", None)
        self.ckpt_path = os.fspath(ck) if ck else None
        mod = sys.modules.get(ATTENTION_MODULE)
        if mod is not None:
            # Outside mode `off`, install the gather optimization if it is enabled.
            if route_enforced(self.route) and _gather().wanted():
                _gather().install(mod)
                self.detail["gather"] = _gather().describe()
            self._wrap_attention(mod)
        self._peak_reset()
        word, detail = census_compile(engine)
        self.words["compile"] = word
        self.detail["compile"] = detail
        self._read_rmsnorm(engine)
        dm = locate_diffusion_module(engine)
        static = census_atom_attn_static(device_type=module_device_type(dm) if dm is not None else None)
        if static is not None:
            self.words["atom_attn"] = static
            self.detail["atom_attn"] = {"static": True}
        if dm is not None:
            self._install_preflight(dm)
        else:
            self.detail["preflight"] = "not-installed(diffusion module not located)"
        self._guard(final=False)

    def _install_preflight(self, dm) -> None:
        """Wrap the diffusion module's forward to check attention on each new shape."""
        fwd = getattr(dm, "forward", None)
        if fwd is None:
            self.detail["preflight"] = "not-installed(diffusion module has no forward)"
            return
        if getattr(fwd, "_kernels_observed", False):
            return
        import functools

        def observed(dm, own, /, *args, **kwargs):
            self._preflight_step(dm, args, kwargs)
            return own(*args, **kwargs) if own else type(dm).forward(dm, *args, **kwargs)

        # Bind with a partial so that a copied module calls its own forward.
        forward = functools.wraps(fwd)(functools.partial(observed, dm, vars(dm).get("forward")))
        forward._kernels_observed = True
        try:
            dm.forward = forward
        except (AttributeError, TypeError) as e:
            self.detail["preflight"] = f"not-installed({e!r})"
            return
        self.detail["preflight"] = "installed"

    def _preflight_step(self, dm, args, kwargs) -> None:
        """Check whether atom attention would be dense or sparse, once per input shape."""
        x = kwargs.get(DM_X_PARAM, args[0] if args else None)
        shape = getattr(x, "shape", None)
        if shape is None or len(shape) < 2:
            self.detail.setdefault("preflight_unread", f"no {DM_X_PARAM} of shape (D, L, 3) on the step call")
            return
        D, L = int(shape[0]), int(shape[-2])  # X_noisy_L is [D, n_atoms, 3].
        if (D, L) in self._preflight_seen or _with_gradients():
            return
        torch = sys.modules.get("torch")
        cuda = getattr(torch, "cuda", None)
        if (
            cuda is not None
            and callable(getattr(cuda, "is_current_stream_capturing", None))
            and cuda.is_current_stream_capturing()
        ):
            return  # Skip during graph capture. A later eager step checks this shape.
        self._preflight_seen.add((D, L))
        pre = self._preflight_decision(dm, x, D, L)
        if pre is None:
            return
        # Compute the token count with upstream's own expression.
        pre["L"] = token_count(kwargs.get(DM_F_PARAM, args[2] if len(args) > 2 else None))
        self.preflight.append(pre)
        line = preflight_line(self.route, pre)
        self.preflight_lines.append(line)
        self._emit_status(line)
        # In mode `off`, a sparse path forced by upstream's settings is logged, not an error.
        by_switch = bool((self.detail.get("atom_attn") or {}).get("static")) and not route_enforced(self.route)
        if pre["atom_sparse"] and preflight_gated(self.route) and self.refused is None and not by_switch:
            if D * L >= SPARSE_ATOMS and D * L * L >= 2**31:
                self._refuse(
                    "attn_preflight",
                    f"sparse(B={D},n_atoms={L},free_gib={pre['free_gib']:.3f},est_dense_gib="
                    f"{pre['est_dense_gib']:.3f})",
                    "dense",
                )
            if D * L >= SPARSE_ATOMS:
                sparse_in_pieces(sys.modules[ATTENTION_MODULE])
            if not census_atom_attn_static():
                self.report_only.pop("atom_attn", None)
            self._warn("atom_attn", "fallback:sparse", "engaged", "preflight")
        elif self.route == "exact" and os.environ.get("FOUNDRY_DET_SCATTER") == "1" and pre["free_gib"] > 0:
            pairs = max(atoms for _, atoms in self._preflight_seen) ** 2
            free = pre["free_gib"] * GIB + cuda.memory_reserved() - UPSTREAM_BYTES_PER_PAIR * pairs
            if dense_bias_bytes(D, pre["H"], L) >= 0.35 * free:
                self._emit(
                    f"{PREFIX} WARNING: the original code needs more GPU memory, and may switch to sparse attention "
                    "for an input this large. Its designs would then differ from these."
                )

    def _preflight_decision(self, dm, x, D: int, L: int) -> Optional[dict]:
        """Evaluate the dense/sparse rule for a batch of D samples with L atoms each."""
        mod = sys.modules.get(ATTENTION_MODULE)
        fn = getattr(mod, DECISION_RULE_KIT, None) if mod is not None else None
        if fn is None and mod is not None:
            fn = getattr(mod, DECISION_FUNCTION, None)
            fn = getattr(fn, "__wrapped__", fn)  # Unwrap the counting shim so that pre-flight calls are not counted.
        heads = atom_attention_heads(dm)
        k = getattr(dm, DM_KEYS_ATTR, None)
        torch = sys.modules.get("torch")
        why = None
        if fn is None:
            why = f"{ATTENTION_MODULE}.{DECISION_FUNCTION} absent"
        elif not heads:
            why = f"no {ATOM_ATTENTION_CLASS} with n_head under {'/'.join(ATOM_ATTENTION_PARENTS)}"
        elif not isinstance(k, int):
            why = f"diffusion module has no integer {DM_KEYS_ATTR}"
        elif torch is None or not callable(getattr(torch, "empty", None)):
            why = "torch is not imported"
        if why:
            self.detail["preflight_unread"] = why
            return None
        distinct = sorted(set(heads), reverse=True)
        H = distinct[0]
        device = getattr(x, "device", None)
        # Empty tensors suffice. The rule reads Q's shape, is_cuda and device.
        q = torch.empty((D, L, 0), device=device)
        idx = torch.empty((0, 0, k), device=device)
        free = None
        cuda = getattr(torch, "cuda", None)
        if getattr(q, "is_cuda", False) and cuda is not None and callable(getattr(cuda, "mem_get_info", None)):
            free = cuda.mem_get_info(device)[0]
        held = getattr(mod, "_DENSE_PATH_REPORTED", None)
        decisions: Dict[int, bool] = {}
        try:
            if held is not None:
                # Defer upstream's one-time log message until the model's first attention call.
                mod._DENSE_PATH_REPORTED = True
            for h in distinct:
                decisions[h] = bool(fn(Q=q, indices=idx, full=False, H=h))
        finally:
            if held is not None:
                mod._DENSE_PATH_REPORTED = held
        pinned = self.pin and all(decisions.values())  # Pin only dense decisions, since a memory shortage may not last.
        if pinned:
            for h, dense in decisions.items():
                self.attn_pins[(D, L, int(k), h)] = dense  # Later calls with this shape reuse the decision.
        dense_all = all(decisions.values())
        est = dense_bias_bytes(D, H, L)
        if route_enforced(self.route) and _gather().active():
            self.detail["gather_preflight"] = {"B": D, "n_atoms": L, "served_branch": bool(all(decisions.values()))}
        return {
            "route": self.route,
            "B": D,
            "n_atoms": L,
            "L": None,
            "k": int(k),
            "H": H,
            "heads": sorted(set(heads)),
            "atom_sparse": 0 if dense_all else 1,
            "dense": dense_all,
            "decisions": {str(h): d for h, d in sorted(decisions.items())},
            "pinned": 1 if pinned else 0,
            "free_gib": (free / GIB) if free is not None else -1.0,
            "est_dense_gib": est / GIB,
            "device": str(device),
            "after_items": len(self.items),
        }

    def on_record(self, name: str, message: str) -> None:
        if name == ATTENTION_LOGGER:
            got = word_of_path_record(message)
            if got is None or _with_gradients():
                return
            self.records.append(message)
            word, detail = got
            current = kind_of(self.words.get("atom_attn") or UNREAD)
            if current != "fallback":
                self.words["atom_attn"] = word
                self.detail["atom_attn"] = detail
            self._guard(final=False)
        elif name == ENGINE_LOGGER:
            m = BATCH_CLOCK_RE.search(message or "")
            if m:
                k = len(self.batch_seconds)
                self.batch_seconds.append(float(m.group(1)))
                item = {"item": f"batch:{k}", "clock_s": m.group(1), "B": self.batch}
                self.items.append(item)
                self._peak_line(k)
                return
            if COMPILE_SKIPPED_TEXT in (message or ""):
                self.records.append(message)
                self.words["compile"] = "fallback:compile-skipped(engine.py:247-251)"
                self._guard(final=False)
            elif COMPILE_ENABLED_TEXT in (message or ""):
                self.records.append(message)
                if not route_enforced(self.route):
                    self.words["compile"] = "engaged:torch.compile(record:engine.py:265-269)"
                    self._guard(final=False)
        elif name == LAYER_UTILS_LOGGER:
            text = message or ""
            if RMSNORM_APEX_TEXT in text or RMSNORM_TORCH_TEXT in text:
                self.records.append(message)
                self.rmsnorm = (
                    "engaged:apex.FusedRMSNorm(record:layer_utils.py:16)"
                    if RMSNORM_APEX_TEXT in text
                    else "fallback:torch.nn.RMSNorm(record:layer_utils.py:19-21)"
                )
                self.words["rmsnorm"] = self.rmsnorm
                self.detail["rmsnorm"] = {"source": "record", "record": text.strip()[:120]}
                self._guard(final=False)

    @staticmethod
    def _cuda():
        cuda = getattr(sys.modules.get("torch"), "cuda", None)
        if cuda is None or not callable(getattr(cuda, "is_available", None)) or not cuda.is_available():
            return None
        return cuda

    def _peak_reset(self) -> None:
        cuda = self._cuda()
        if cuda is not None:
            cuda.reset_peak_memory_stats()

    def _peak_line(self, k: int) -> None:
        cuda = self._cuda()
        if cuda is None:
            return
        dev = cuda.current_device()
        peak = {
            "item": f"batch:{k}",
            "alloc_gib": cuda.max_memory_allocated(dev) / GIB,
            "reserved_gib": cuda.max_memory_reserved(dev) / GIB,
            "device": str(dev),
        }
        self.peaks.append(peak)
        self._emit_status(
            f"{PREFIX} PEAK item={peak['item']} alloc_gib={peak['alloc_gib']:.2f} "
            f"reserved_gib={peak['reserved_gib']:.2f}"
        )
        cuda.reset_peak_memory_stats(dev)

    def finish(self, rc: Optional[int] = None) -> int:
        """Emit the KERNELS line, run the final checks and return the exit code."""
        counters = dynamo_counters()
        self.detail["dynamo"] = counters
        cw = self.words.get("compile")
        if cw is None:
            if not route_enforced(self.route):
                self.words["compile"] = (
                    f"{UNREAD}:no-compile-record(engine.py:265-269)"
                    if expected_kinds(self.route).get("compile") == "engaged"
                    else "off-by-route:compile_model=false"
                )
            else:
                self.words["compile"] = "absent:engine-never-initialized" if not self.engine_seen else UNREAD
        elif kind_of(cw) == "engaged" and (rc in (0, None)) and not compile_idle():
            if cw.startswith("engaged:kit:") and self._engine is not None:
                self.words["compile"], self.detail["compile"] = census_compile(self._engine)
                if ";armed;" in self.words["compile"]:
                    self.words["compile"] = "fallback:kit-compile-never-applied"
            if kind_of(self.words["compile"]) == "engaged" and counters["unique_graphs"] == 0:
                self.words["compile"] = "fallback:no-graph-compiled(dynamo-counters)"
        # Upstream logs the attention path only on rank 0 with logging enabled.
        if self.words.get("atom_attn") is None and self.attn_counts["atom_dense"]:
            self.words["atom_attn"] = f"engaged:dense-sdpa(counted)@torch{torch_version()}"
        if self.words.get("atom_attn") is None:
            mod = sys.modules.get(ATTENTION_MODULE)
            reported = getattr(mod, "_DENSE_PATH_REPORTED", None) if mod is not None else None
            lowmem = (not route_enforced(self.route)) and (
                str(self.kv.get("low_memory_mode", "")).lower() in ("true", "1") or os.environ.get(LOWMEM_ENV) == "1"
            )
            self.words["atom_attn"] = (
                "fallback:path-record-unread(logging)"
                if reported
                else (
                    "fallback:sparse(low-memory-mode;line)"
                    if lowmem
                    else ("absent:attention-never-ran" if rc in (0, None) else UNREAD)
                )
            )
        if route_enforced(self.route) and _gather().wanted():
            self.detail["gather"] = _gather().describe()
            bad = _gather().unavailable_word()
            if bad is not None:
                self.words["atom_attn"] = bad
            elif kind_of(self.words.get("atom_attn") or UNREAD) == "engaged":
                self.words["atom_attn"] = _gather().final_word(
                    gather_word(), calls_seen=bool(self.items or sum(attn_path_counts(self.attn_counts).values()) > 0)
                )
        extras = self._extras()
        if self.printed is None:
            self.printed = kernels_line(self.route, self.mode, self.batch, self.words, extras)
            self._emit_status(self.printed)
        self._attn_path_report()
        if rc not in (0, None):
            return rc
        bad = mismatches(self.route, self.words, final=True)
        if bad and not route_enforced(self.route):
            for accel, word, kind in bad:
                if accel not in self.report_only:
                    self.report_only[accel] = {"word": word, "expected": kind, "when": "finish"}
                    self._emit(report_only_line(self.route, accel, word, kind))
            bad = []
        if not bad and preflight_gated(self.route) and not self.preflight and self.items:
            why = (
                self.detail.get("preflight_unread")
                or (
                    "installed(no step observed)"
                    if self.detail.get("preflight") == "installed"
                    else self.detail.get("preflight")
                )
                or "no engine initialized"
            )
            bad = [("attn_preflight", f"unread({_token(str(why))})", "dense")]
        for accel, word, kind in bad:
            self._warn(accel, word, kind, "finish")
        self._compile_drift_note()
        return EXIT_KERNELS if self.refused else (0 if rc is None else rc)

    def _compile_drift_note(self) -> None:
        kit = (self.detail.get("compile") or {}).get("kit_compile") or {}
        n, allowed = kit.get("frames_skipped"), kit.get("frames_skipped_allowed")
        if (
            isinstance(n, int)
            and isinstance(allowed, int)
            and n > allowed
            and not self.detail.get("compile_drift_note")
        ):
            self.detail["compile_drift_note"] = {"frames_skipped": n, "frames_skipped_allowed": allowed}
            self._emit(
                f"{PREFIX} NOTE: torch.compile skipped {n} code sections with PyTorch {torch_version()} (expected at "
                f"most {allowed}). They ran uncompiled, which may be slower."
            )

    def _attn_scope(self) -> Tuple[bool, bool]:
        compiled = kind_of(self.words.get("compile") or UNREAD) == "engaged"
        return compiled, compiled or graph_replays() > 0

    def _attn_record(self) -> dict:
        compiled, uncounted = self._attn_scope()
        return attn_path_record(self.attn_counts, compiled, uncounted, self.preflight)

    def _attn_path_report(self) -> None:
        if self.attn_printed is not None or not route_enforced(self.route):
            return
        compiled, uncounted = self._attn_scope()
        self.attn_printed = attn_path_line(self.attn_counts, compiled, uncounted)
        self._emit_status(self.attn_printed)

    def _read_rmsnorm(self, engine) -> None:
        try:
            self.rmsnorm, self.detail["rmsnorm"] = census_rmsnorm(engine)
        except Exception as e:  # noqa: BLE001  # A failed RMSNorm read is recorded as unread instead of raising.
            self.rmsnorm, self.detail["rmsnorm"] = f"{UNREAD}:{_token(type(e).__name__)}", {"error": repr(e)}
        if self.rmsnorm != UNREAD:
            self.words["rmsnorm"] = self.rmsnorm

    def _extras(self) -> Dict[str, object]:
        if self.rmsnorm == UNREAD:
            self._read_rmsnorm(None)
        out: Dict[str, object] = {}
        c = self.detail.get("dynamo") or {}
        if (
            kind_of(self.words.get("compile") or UNREAD) in ("engaged", "fallback")
            and c.get("unique_graphs") is not None
        ):
            frames = f"{c['frames_ok']}/{c['frames_total']}" if c.get("frames_total") is not None else None
            out.update(
                {
                    "compile_s": c.get("compile_s"),
                    "inductor_cache": self.detail.get("inductor_cache"),
                    "graphs": c.get("unique_graphs"),
                    "frames": frames,
                    "graph_breaks": c.get("graph_breaks"),
                }
            )
        facts = stack_facts()
        facts["ckpt"] = ckpt_word(self.ckpt_path)
        if self.ckpt_path and "stack" not in self.detail:
            from .registry import pins

            if not facts["ckpt"].endswith((pins()["checkpoint"]["sha256"][:12], "@absent")):
                self._emit(f"{PREFIX} NOTE: {self.ckpt_path} couldn't be verified as RFdiffusion3's released weights.")
        self.detail["stack"] = dict(facts)
        out.update(facts)
        return out

    def _guard(self, final: bool) -> None:
        bad = mismatches(self.route, self.words, final=final)
        if not bad or self.refused is not None:
            return
        if not route_enforced(self.route):
            for accel, word, kind in bad:
                if accel not in self.report_only:
                    self.report_only[accel] = {
                        "word": word,
                        "expected": kind,
                        "when": "before-timing" if not self.batch_seconds else ("final" if final else "mid-run"),
                    }
                    self._emit(report_only_line(self.route, accel, word, kind))
            return
        for accel, word, kind in bad:
            # Stop the run: the kit's kernels can't run under upstream's torch.compile, and forced
            # sparse attention is unsupported, except by low_memory_mode.
            if (
                accel == "compile"
                and not word.startswith(("fallback:dynamo-disabled", "fallback:kit-compile-gate"))
                or accel == "atom_attn"
                and self.detail.get("atom_attn", {}).get("static")
                and not word.startswith("fallback:sparse(low-memory")
            ):
                self._refuse(accel, word, kind)
            self._warn(accel, word, kind, "mid-run" if self.batch_seconds else "before-timing")

    def _warn(self, accel: str, word: str, kind: str, when: str) -> None:
        from .report import partial_line

        if self.refused is None and accel not in self.report_only:
            self.report_only[accel] = {"word": word, "expected": kind, "when": when}
            self._emit(
                partial_line(next((why for start, why in CAUSES.items() if word.startswith(start)), f"{accel}={word}"))
            )

    def _refuse(self, accel: str, word: str, kind: str) -> None:
        """Record the failed check, emit the KERNELS line and raise KernelsRefused."""
        self.refused = {
            "accel": accel,
            "word": word,
            "expected": kind,
            "when": "before-timing" if not self.batch_seconds else "mid-run",
        }
        if self.printed is None:
            self.printed = kernels_line(self.route, self.mode, self.batch, self.words, self._extras())
            self._emit_status(self.printed)
        line = refusal_line(self.route, accel, word, kind)
        self._emit(line)
        raise KernelsRefused(line)

    def record(self) -> dict:
        return {
            "route": self.route,
            "mode": self.mode,
            "batch": self.batch,
            "words": dict(self.words),
            "line": self.printed,
            "refused": self.refused,
            "not_served": None,
            "report_only": dict(self.report_only),
            "detail": self.detail,
            "batch_seconds": list(self.batch_seconds),
            "items": list(self.items),
            "peaks": list(self.peaks),
            "attn_path": self._attn_record(),
            "attn_path_line": self.attn_printed,
            "attn_preflight_lines": list(self.preflight_lines),
            "ckpt_path": self.ckpt_path,
            "rmsnorm": self.rmsnorm,
            "records": list(self.records),
            "expected": expected_kinds(self.route),
        }


class _RecordHandler(logging.Handler):
    def __init__(self, observer: Observer):
        super().__init__(level=logging.DEBUG)
        self.observer = observer

    def emit(self, record):  # noqa: D401
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001  # A logging handler must not raise on an unformattable record.
            return
        # Let KernelsRefused propagate out of the logging call to stop the run.
        self.observer.on_record(record.name, message)


class _ModuleFinder:
    """Meta-path finder that wraps named upstream modules after they execute."""

    def __init__(self, pending: Dict[str, object]):
        self.pending = dict(pending)

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.pending:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            try:
                spec = finder.find_spec(fullname, path, target)
            except Exception:  # noqa: BLE001
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return None
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig, _name=fullname):
            _orig(module)
            wrap = self.pending.pop(_name, None)
            if not self.pending:
                try:
                    sys.meta_path.remove(self)
                except ValueError:
                    pass
            if wrap is not None:
                wrap(module)

        spec.loader.exec_module = exec_module
        return spec


_default_emit = _emit


_STATE: Dict[str, Optional[Observer]] = {"observer": None}


def observe(route: str, mode: str, tokens: Optional[List[str]] = None, emit=None) -> Observer:
    """Install the process-wide Observer, or return the existing one."""
    if _STATE["observer"] is not None:
        return _STATE["observer"]
    expected_kinds(route)  # Validate `route` before installing any hooks.
    obs = Observer(route, mode, tokens, emit=emit).install()
    _STATE["observer"] = obs
    return obs


def sparse_in_pieces(module) -> None:
    """Make upstream's sparse atom attention take a very large batch a few designs at a time."""
    sparse, torch = module.sparse_pairbias_attention, sys.modules["torch"]
    if hasattr(sparse, "_in_pieces"):
        return

    @functools.wraps(sparse)
    def in_pieces(*args, **kwargs):
        D, L = (args[0] if args else kwargs["Q"]).shape[:2]
        if kwargs.get("full") or D * L < SPARSE_ATOMS:
            return sparse(*args, **kwargs)
        if args or D * L * L >= 2**31:
            raise RuntimeError(
                "This batch is too large for sparse attention to be reliable. Use a smaller diffusion_batch_size."
            )
        n, shared = (SPARSE_ATOMS - 1) // L, ["B"] * (kwargs["B"].ndim == 3)
        each = {k: v for k, v in kwargs.items() if torch.is_tensor(v) and len(v) == D and k not in shared}
        return torch.cat([sparse(**kwargs | {k: v[i : i + n] for k, v in each.items()}) for i in range(0, D, n)])

    in_pieces._in_pieces = True
    module.sparse_pairbias_attention = in_pieces


@functools.cache
def limit_low_memory(module) -> None:
    """Stop low_memory_mode where its designs could be wrong."""
    forward = module.RFD3.forward

    @functools.wraps(forward)
    def checked(net, input, coord_atom_lvl_to_be_noised=None, *args, **kwargs):
        if os.environ.get(LOWMEM_ENV) == "1" and coord_atom_lvl_to_be_noised is not None:
            if net.use_classifier_free_guidance:
                raise ValueError(
                    "low_memory_mode could give wrong designs with classifier-free guidance. Turn one of them off."
                )
            dm, (D, L, _), I = net.diffusion_module, coord_atom_lvl_to_be_noised.shape, len(input["f"]["restype"])
            fits = (2**31 - 1) // max(I * I * 4 * dm.c_z, L * L, dm.n_attn_keys * max(L * dm.c_atom, I * dm.c_token))
            if D > fits:
                advice = f"Lower diffusion_batch_size to {fits}." if fits else "Use a smaller input."
                raise ValueError(
                    f"low_memory_mode could give wrong designs at this size ({I:,} tokens, {L:,} atoms). {advice}"
                )
        return forward(net, input, coord_atom_lvl_to_be_noised, *args, **kwargs)

    module.RFD3.forward = checked


def protect_results() -> None:
    """Install the kit's checks and fixes for unoptimized fallback runs."""
    from . import unfinished

    def engine(module):
        unfinished.install(getattr(module, ENGINE_CLASS, None))

    def layers(module):
        module.FZT = True  # After import, only by_rows() reads this flag.
        module.RMSNorm_.forward = module._norm_by_rows

    pending = {
        ENGINE_MODULE: engine,
        LAYER_UTILS_MODULE: layers,
        ATTENTION_MODULE: sparse_in_pieces,
        NETWORK_MODULE: limit_low_memory,
    }
    if ENGINE_MODULE in sys.modules:
        pending.pop(ENGINE_MODULE)(sys.modules[ENGINE_MODULE])
    sys.meta_path.insert(0, _ModuleFinder(pending))


def observer() -> Optional[Observer]:
    return _STATE["observer"]


def finish(rc: Optional[int] = None) -> int:
    obs = _STATE["observer"]
    if obs is None:
        return 0 if rc is None else rc
    return obs.finish(rc)


def finish_at_exit() -> None:
    """Finalize the Observer at exit."""
    obs = _STATE["observer"]
    if obs is not None and obs.printed is None and obs.engine_seen:
        # If the process raised or ran no denoising step, skip the checks and keep its exit code.
        obs.finish(1 if hasattr(sys, "last_value") or not obs._preflight_seen else None)
        if obs.refused is not None:
            sys.stderr.flush()
            sys.stdout.flush()
            os._exit(EXIT_KERNELS)


def record() -> Optional[dict]:
    obs = _STATE["observer"]
    return obs.record() if obs is not None else None


def reset() -> None:
    obs = _STATE["observer"]
    if obs is not None:
        obs.uninstall()
    _STATE["observer"] = None
