# Parts are from Boltz's trunkv2.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): the template modules keep their
# distogram boundaries on the device.
"""CUDA-graph capture and replay of the Boltz-2 trunk modules for inference.

Units `pf`, `pfnoseq` and `msa` capture the PairformerModule, PairformerNoSeqModule and MSAModule
forwards, with one graph per module instance and argument signature and one memory pool per token
count. Outputs are cloned so that later replays don't overwrite tensors the caller holds. Capture
disables the autocast cache so that no weight cast made outside the graph is reused.

Unit `templ` patches TemplateModule / TemplateV2Module.forward to cache the distogram boundaries on
the device, avoiding a host sync. The replacement body is the pinned upstream body verbatim, except
for `boundaries`.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

UNITS = ("pf", "pfnoseq", "msa", "templ", "sovl")
SWITCH = "BOLTZ_GRAPH_TRUNK"
_DEBUG = os.environ.get("BOLTZ_GRAPH_DEBUG", "0") == "1"  # Print capture events to stderr.
_LOCK = threading.Lock()
# `prime` can capture a signature on its first call, after running one layer eagerly. `warm` waits for the second call.
POLICY = "prime"

_STATE: Dict[str, Any] = {
    "applied": False, "units": (), "orig": {}, "min_tokens": 0, "max_tokens": 1 << 30, "keep": 2, "policy": "prime",
    "t_apply": None, "templ_patched": [], "refused": {}, "sovl": False, "body": {},
}
STATS: Dict[str, Any] = {
    "census": {},
    "captures": [],
    "errors": {},
    "generations_evicted": 0,
    "pool_gib_max": 0.0,
    "static_gib": 0.0,
    "prime_rng_checks": 0,
}
# Truncated SHA-256 of upstream sources, taken at the boltz 2.2.1 pin
# (stock/boltz-2.2.1-py3-none-any.whl): the statements this module restates (the template forwards
# verbatim-but-for-one-statement; the Pairformer modules' eval chunk-size statement inside the prime
# step) are valid for these sources.
SRC_SHA = {
    "TemplateV2Module.forward": "3cd6d2487ecfcda8",
    "TemplateModule.forward": "a674f8f9e001ca71",
    "PairformerModule.forward": "9e97470f82992467",
    "PairformerNoSeqModule.forward": "be9f522b649b5c5d",
    "MSAModule.forward": "b73fba24ca797c2e",
    "PairformerLayer.forward": "d3e9b735f96058e1",
}
# Pairformer forwards that units `pf` and `pfnoseq` can capture, keyed by source hash or qualified
# name. A unit with an unlisted forward is not installed.
BODIES = {
    "PairformerModule.forward": {
        "9e97470f82992467": {"name": "stock", "prime": "layer0"},
        "bz_pairfuse.pfm_forward": {
            "name": "pairfuse.pfm_forward",
            "prime": "body",
            "trivial_mask_as_none": True,
            "sovl": False,
        },
    },
    "PairformerNoSeqModule.forward": {
        "be9f522b649b5c5d": {"name": "stock", "prime": "layer0"},
        "bz_pairfuse.pfnm_forward": {
            "name": "pairfuse.pfnm_forward",
            "prime": "body",
            "trivial_mask_as_none": True,
            "sovl": False,
        },
    },
}
# PairformerLayer forwards, by source hash or qualified name, whose operation order unit `sovl`
# relies on. `_pf_layer_forward` restates upstream's code.
SOVL_LAYER_FORWARDS = {
    "d3e9b735f96058e1": "stock",
    "boltz_trunk_levers._pf_layer_forward": "boltz_trunk_levers._pf_layer_forward",
}
# AttentionPairBias forwards that read z only inside `proj_z`. `boltz_trunk_levers._apb_forward`
# restates upstream's code.
# `name>attr` marks a forward that delegates to `attr`, which must also be listed.
SOVL_APB_FORWARDS = {
    "d78391e056ba3b3d": "stock",
    "boltz_trunk_levers._apb_forward": "boltz_trunk_levers._apb_forward",
    "boltz_dit_hoist._apb_forward": "boltz_dit_hoist._apb_forward>_stock_forward",
}


def _log(*a):
    if _DEBUG:
        print("[boltz_graph_trunk]", *a, file=sys.stderr, flush=True)


def _cnt(unit: str, word: str, n: int = 1):
    c = STATS["census"].setdefault(unit, {})
    c[word] = c.get(word, 0) + n


def parse_units(spec: Optional[str]) -> Tuple[str, ...]:
    spec = (spec or "").strip().lower()
    if spec in ("", "0", "off", "none"):
        return ()
    if spec in ("1", "all", "on"):
        return UNITS
    out: List[str] = []
    for tok in spec.replace(";", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok not in UNITS and not (tok.isidentifier() and tok.islower()):
            raise ValueError(f"{SWITCH}: unknown optimization '{tok}'. Built-in options: {UNITS}")
        if tok not in out:
            out.append(tok)
    return tuple(out)


def _int_env(name: str, default: int) -> int:
    v = os.environ.get(name, "").strip()
    try:
        return int(v) if v else default
    except ValueError:
        raise ValueError(f"{name}: not an integer: {v!r}")


def _src_sha(fn) -> str:
    try:
        return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()[:16]
    except Exception:  # noqa: BLE001
        return "unreadable"


def _known(table: dict, fn):
    """Look up `fn` by source hash, or by qualified name for the kit's own functions."""
    return table.get(_src_sha(fn)) or table.get(f"{getattr(fn, '__module__', '')}.{getattr(fn, '__name__', '')}")


_WS = {"replaced": None, "installed": False}


def _true_clear_ws():
    """Return the original torch._C._cuda_clearCublasWorkspaces, even if replaced."""
    gp = sys.modules.get("boltz_graph_patch")
    f = None
    if gp is not None:
        f = (getattr(gp, "_APPLIED", {}) or {}).get("clear_ws_orig")
    if f is None:
        f = _WS["replaced"]
    if f is None:
        f = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    return f


def _clear_cublas_workspaces_now():
    f = _true_clear_ws()
    if f is not None:
        f()


def _guard_cublas_workspaces(enable: bool):
    """Make torch's cuBLAS workspace clearing a no-op while graphs are alive.

    Captured GEMMs read their workspaces, which a clear would free.
    """
    C = torch._C
    if enable and not _WS["installed"] and hasattr(C, "_cuda_clearCublasWorkspaces"):
        _WS["replaced"] = C._cuda_clearCublasWorkspaces
        C._cuda_clearCublasWorkspaces = lambda: None
        _WS["installed"] = True
    elif not enable and _WS["installed"]:
        C._cuda_clearCublasWorkspaces = _WS["replaced"]
        _WS["replaced"] = None
        _WS["installed"] = False


RESIDENT_RELEASE_BYTES = 1 << 29  # Calls outside the token range free cached graphs if their pools exceed 0.5 GiB.

_SOVL_STREAMS: Dict[int, torch.cuda.Stream] = {}
_SOVL_OBJS: List["_Sovl"] = []


def _sovl_stream(dev: torch.device) -> torch.cuda.Stream:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    st = _SOVL_STREAMS.get(i)
    if st is None:
        st = torch.cuda.Stream(device=i)
        _SOVL_STREAMS[i] = st
    return st


class _Sovl:
    """Run Pairformer sequence updates on a side stream during the next layer's pair updates."""

    def __init__(self, module):
        import functools

        self.active = False
        self.M = None
        self.S = None
        self.dev = None
        self.done: Dict[int, Any] = {}
        self.bias_done: Dict[int, Any] = {}
        self.handles = []
        self.n = len(module.layers)
        self.ok = None
        self.why = None
        for i, layer in enumerate(module.layers):
            if not all(hasattr(layer, a) for a in ("pre_norm_s", "attention", "tri_mul_out")) or not hasattr(
                layer.attention, "proj_z"
            ):
                self.ok = False
                self.why = "layer_structure"
                break
        if self.ok is not False:
            for i, layer in enumerate(module.layers):
                self.handles.append(layer.register_forward_pre_hook(functools.partial(self._layer_pre, i)))
                self.handles.append(layer.register_forward_hook(functools.partial(self._layer_post, i)))
                self.handles.append(layer.pre_norm_s.register_forward_pre_hook(functools.partial(self._seq_pre, i)))
                self.handles.append(
                    layer.attention.register_forward_pre_hook(functools.partial(self._attn_pre, i), with_kwargs=True)
                )
                self.handles.append(layer.attention.proj_z.register_forward_hook(functools.partial(self._bias_post, i)))
                self.handles.append(layer.tri_mul_out.register_forward_hook(functools.partial(self._tmo_post, i)))
            self.ok = True
        _SOVL_OBJS.append(self)

    def check_forward(self, module) -> bool:
        """Disable stream overlap unless the layer and attention forwards are listed as supported."""
        fn = type(module.layers[0]).forward
        sha = _src_sha(fn)
        if not _known(SOVL_LAYER_FORWARDS, fn):
            self.ok = False
            self.why = f"unknown_layer_forward:{getattr(fn, '__name__', '?')}:{sha}"
            return False
        acls = type(module.layers[0].attention)
        afn = acls.forward
        for _ in range(3):
            asha = _src_sha(afn)
            known = _known(SOVL_APB_FORWARDS, afn)
            if known is None:
                self.ok = False
                self.why = f"unknown_attention_forward:{getattr(afn, '__name__', '?')}:{asha}"
                return False
            if ">" not in known:
                return True
            afn = getattr(acls, known.split(">", 1)[1], None)
            if afn is None:
                self.ok = False
                self.why = f"attention_delegate_missing:{known}"
                return False
        self.ok = False
        self.why = "attention_delegate_chain_too_long"
        return False

    def begin(self, dev: torch.device):
        self.dev = dev
        self.M = torch.cuda.current_stream(dev)
        self.S = _sovl_stream(dev)
        self.done.clear()
        self.bias_done.clear()
        self.active = True

    def end(self):
        if not self.active:
            return
        try:
            torch.cuda.set_stream(self.M)
            self.M.wait_stream(self.S)
        finally:
            self.active = False

    def _layer_pre(self, i, mod, args):
        if self.active:
            if torch.cuda.current_stream(self.dev) != self.M:
                torch.cuda.set_stream(self.M)
            ev = self.done.get(i - 2)
            if ev is not None:
                self.M.wait_event(ev)

    def _tmo_post(self, i, mod, args, out):
        if self.active:
            ev = self.bias_done.get(i - 1)
            if ev is not None:
                torch.cuda.current_stream(self.dev).wait_event(ev)

    def _seq_pre(self, i, mod, args):
        if self.active:
            ev = self.M.record_event()
            torch.cuda.set_stream(self.S)
            self.S.wait_event(ev)
            self._lend(args)  # The input may be a temporary that is freed before the side stream reads it.

    def _attn_pre(self, i, mod, args, kwargs):
        if self.active:
            self._lend(args)
            self._lend(kwargs.values())

    def _lend(self, tensors):
        """Keep main-stream tensors from being reused until the side stream has read them.

        The caching allocator otherwise tracks only the stream that allocated them.
        """
        for t in tensors:
            if torch.is_tensor(t) and t.is_cuda:
                t.record_stream(self.S)

    def _bias_post(self, i, mod, args, out):
        if self.active and torch.cuda.current_stream(self.dev) == self.S:
            self.bias_done[i] = self.S.record_event()

    def _layer_post(self, i, mod, args, out):
        if self.active:
            self.done[i] = self.S.record_event()
            torch.cuda.set_stream(self.M)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def _sovl_for(module) -> Optional["_Sovl"]:
    """Return the module's `_Sovl`, or None if unit `sovl` is off or unsupported."""
    if not _STATE.get("sovl"):
        return None
    sv = module.__dict__.get("_graph_trunk_sovl")
    if sv is None:
        sv = _Sovl(module)
        if sv.ok:
            sv.check_forward(module)
        module.__dict__["_graph_trunk_sovl"] = sv
        if not sv.ok:
            _cnt("sovl", "skipped:" + str(sv.why))
    return sv if sv.ok else None


def _run(unit: str, orig, module, dev: Optional[torch.device], a: tuple, k: dict):
    sv = (
        _sovl_for(module)
        if (unit == "pf" and dev is not None and _STATE["body"].get("pf", {}).get("sovl", True))
        else None
    )
    if sv is None:
        return orig(module, *a, **k)
    sv.begin(dev)
    try:
        out = orig(module, *a, **k)
    finally:
        sv.end()
    _cnt("sovl", "calls")
    if isinstance(out, tuple) and len(out) == 2 and torch.is_tensor(out[0]):
        return (out[0].clone(), out[1])  # `s` was made on the side stream, so return a copy made on the main stream.
    return out


class _Entry:
    __slots__ = (
        "key", "unit", "state", "graph", "static_in", "static_feats", "src_memo", "static_out", "is_tuple",
        "n_replay", "capture_s", "err",
    )

    def __init__(self, key, unit):
        self.key = key
        self.unit = unit
        self.state = "warm"
        self.graph = None
        self.static_in: Dict[str, torch.Tensor] = {}
        self.static_feats: Dict[str, Dict[str, torch.Tensor]] = {}
        self.src_memo: Dict[Any, tuple] = {}
        self.static_out = None
        self.is_tuple = False
        self.n_replay = 0
        self.capture_s = None
        self.err = None

    def drop(self):
        self.graph = None
        self.static_in = {}
        self.static_feats = {}
        self.src_memo = {}
        self.static_out = None


class _Gen:
    """Graphs for one token count, sharing a MemPool that is freed on eviction."""

    def __init__(self, tokens: int, device: torch.device):
        self.tokens = tokens
        self.device = device
        self.pool = torch.cuda.MemPool()
        self.entries: Dict[tuple, _Entry] = {}
        self.t = time.time()
        self.bytes = 0

    def release(self) -> int:
        n = sum(1 for e in self.entries.values() if e.graph is not None)
        try:
            torch.cuda.synchronize(self.device)
        except Exception:  # noqa: BLE001
            pass
        for e in list(self.entries.values()):
            e.drop()
        self.entries.clear()
        _clear_cublas_workspaces_now()  # Clear cuBLAS workspaces that may live in the freed pool.
        self.pool = None
        return n


class _Recorder(dict):
    """Dict that records which keys the forward reads."""

    def __init__(self, d, seen: set):
        super().__init__(d)
        self._seen = seen

    def __getitem__(self, k):
        self._seen.add(k)
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        self._seen.add(k)
        return dict.get(self, k, default)


_GENS: List[_Gen] = []
_KNOWN_FEATS: Dict[tuple, set] = {}  # (unit, id(module), arg name) -> dict keys that the forward reads.
_WARMED: set = set()  # (unit, id(module)) pairs that ran eagerly at least once, as priming requires.
_SIDE: Dict[int, torch.cuda.Stream] = {}


def _sig(t: torch.Tensor):
    return (tuple(t.shape), str(t.dtype), t.device.index)


def _side_stream(dev: torch.device) -> torch.cuda.Stream:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    st = _SIDE.get(i)
    if st is None:
        st = torch.cuda.Stream(device=i)
        _SIDE[i] = st
    return st


def release_all() -> int:
    """Free all cached graphs and their pools, and return how many graphs were freed."""
    n = 0
    while _GENS:
        g = _GENS.pop(0)
        n += g.release()
        del g
        STATS["generations_evicted"] += 1
    return n


def _generation(tokens: int, dev: torch.device) -> _Gen:
    for g in _GENS:
        if g.tokens == tokens:
            return g
    while len(_GENS) >= max(1, _STATE["keep"]):
        old = _GENS.pop(0)
        n = old.release()
        del old
        STATS["generations_evicted"] += 1
        _log(f"evicted a generation ({n} graphs)")
    g = _Gen(tokens, dev)
    _GENS.append(g)
    return g


def _driver_api(name: str):
    """Return an optional function from the bz_pairfuse module, or None."""
    m = sys.modules.get("bz_pairfuse")
    return getattr(m, name, None) if m is not None else None


def _mask_flag():
    """Return whether the current call's mask is all ones, or None if unknown."""
    m = sys.modules.get("boltz_trunk_levers")
    if m is None:
        return None
    return getattr(getattr(m, "_CTX", None), "mask_trivial", None)


def _bind(params: Tuple[str, ...], defaults: Dict[str, Any], self, a: tuple, k: dict) -> Optional[Dict[str, Any]]:
    """Bind a call to upstream's parameter names, or return None if it doesn't fit.

    The names are passed in because the wrapped forward may be a (*a, **k) wrapper.
    """
    if len(a) > len(params):
        return None
    args: Dict[str, Any] = {"self": self}
    args.update(zip(params, a))
    for name, val in k.items():
        if name not in params or name in args:
            return None
        args[name] = val
    for name in params:
        if name not in args:
            if name not in defaults:
                return None
            args[name] = defaults[name]
    return {n: args[n] for n in ("self",) + params}


def _key(unit, module, args, tensor_args, dict_args, ac, extra=None):
    parts = [unit, id(module), ac, _mask_flag(), extra]
    for name, val in args.items():
        if name == "self":
            continue
        if name in tensor_args:
            parts.append((name, _sig(val) if torch.is_tensor(val) else repr(val)))
        elif name in dict_args:
            known = _KNOWN_FEATS.get((unit, id(module), name), set())
            parts.append(
                (
                    name,
                    tuple(
                        (kk, _sig(val[kk]) if torch.is_tensor(val[kk]) else repr(val[kk]))
                        for kk in sorted(known)
                        if kk in val
                    ),
                )
            )
        else:
            parts.append((name, repr(val)))
    return tuple(parts)


def _copy_in(entry: _Entry, slot, dst: torch.Tensor, src: torch.Tensor):
    """Copy src into the static buffer dst unless both share a data pointer.

    Copies even unchanged inputs, since inference-mode tensors have no version counter.
    """
    if dst.data_ptr() != src.data_ptr():
        dst.copy_(src)


def _stage_inputs(entry: _Entry, args, tensor_args, dict_args, allocate: bool) -> Dict[str, Any]:
    """Copy tensor arguments into static buffers and return the call's kwargs."""
    call: Dict[str, Any] = {}
    nbytes = 0
    for name, val in args.items():
        if name == "self":
            continue
        if name in tensor_args and torch.is_tensor(val):
            if allocate:
                entry.static_in[name] = val.detach().clone(memory_format=torch.contiguous_format)
                nbytes += val.numel() * val.element_size()
            else:
                _copy_in(entry, name, entry.static_in[name], val)
            call[name] = entry.static_in[name]
        elif name in dict_args and isinstance(val, dict):
            known = _KNOWN_FEATS.get((entry.unit, id(args["self"]), name), set())
            st = entry.static_feats.setdefault(name, {})
            d = {}
            for kk, vv in val.items():
                if kk in known and torch.is_tensor(vv) and vv.is_cuda:
                    if allocate:
                        st[kk] = vv.detach().clone(memory_format=torch.contiguous_format)
                        nbytes += vv.numel() * vv.element_size()
                    else:
                        _copy_in(entry, (name, kk), st[kk], vv)
                    d[kk] = st[kk]
                elif kk in known:
                    d[kk] = vv
                # Keys that the forward didn't read during warmup are dropped, so reading one fails the capture.
            call[name] = d
        else:
            call[name] = val
    if allocate:
        STATS["static_gib"] = round(STATS["static_gib"] + nbytes / 2**30, 4)
    return call


class _OneLayerView:
    """Expose only the first layer of a Pairformer stack to its forward."""

    __slots__ = ("layers", "training", "_module")

    def __init__(self, module):
        self.layers = module.layers[:1]
        self.training = False
        self._module = module

    def __getattr__(self, name):
        return getattr(self._module, name)


def _prime_pairformer(module, call: Dict[str, Any], dev: torch.device, unit: str = "pf", orig=None) -> None:
    """Run the stack's first layer eagerly so per-shape kernel setup happens outside capture."""
    if _STATE["body"].get(unit, {}).get("prime") == "body" and orig is not None:
        orig(_OneLayerView(module), **call)
        ready = _driver_api("primed")
        if ready is not None:
            r = ready(module, call.get("z"), call.get("pair_mask"))
            if isinstance(r, dict) and not r.get("ok", True):
                STATS["primed_missing"] = STATS.get("primed_missing", 0) + 1
                _log(
                    f"pairfuse is not ready for {unit} (missing={r.get('missing')}), attempting "
                    "CUDA graph capture anyway"
                )
        return
    from boltz.data import const

    z = call["z"]
    # Chunk size matches PairformerModule / PairformerNoSeqModule.forward's eval statement
    # (pairformer.py, digest-checked at apply).
    chunk_size_tri_attn = 128 if z.shape[1] > const.chunk_size_threshold else 512
    layer = module.layers[0]
    if "s" in call:
        layer(call["s"], call["z"], call["mask"], call["pair_mask"], chunk_size_tri_attn, call["use_kernels"])
    else:
        layer(call["z"], call["pair_mask"], chunk_size_tri_attn, call["use_kernels"])


def _prime(unit: str, module, call: Dict[str, Any], dev: torch.device, orig=None):
    """Run the unit's primer without changing the CPU or CUDA RNG state."""
    gen = torch.cuda.default_generators[dev.index if dev.index is not None else torch.cuda.current_device()]
    off0 = gen.get_offset()
    with torch.random.fork_rng(devices=[dev]):
        if _PRIMERS[unit] is _prime_pairformer:
            _prime_pairformer(module, call, dev, unit=unit, orig=orig)
        else:
            _PRIMERS[unit](module, call, dev)
    if gen.get_offset() != off0:
        raise RuntimeError(f"prime: CUDA generator offset not restored (was {off0}, now {gen.get_offset()})")
    STATS["prime_rng_checks"] += 1
    _cnt(unit, "primed")


_PRIMERS: Dict[str, Any] = {"pf": _prime_pairformer, "pfnoseq": _prime_pairformer}
_REGISTERED: Dict[str, Dict[str, Any]] = {}


def register_unit(
    name: str,
    cls,
    method: str = "forward",
    *,
    tensor_args: Tuple[str, ...],
    dict_args: Tuple[str, ...] = (),
    tokens_of,
    prime=None,
    src_sha256: Optional[str] = None,
) -> str:
    """Register `cls.method` as a CUDA-graph unit named `name`.

    The method must be capturable, read tensors only from tensor_args, dict_args and the module's
    parameters and buffers, and return a Tensor or a tuple of Tensors.
    """
    import inspect

    fn = getattr(cls, method, None)
    if fn is None or not callable(fn):
        return "refused:no_such_method"
    if src_sha256 is not None and _src_sha(fn) != src_sha256:
        _STATE["refused"][name] = "source_mismatch"
        return "refused:source_mismatch"
    sig = inspect.signature(fn)
    params = tuple(sig.parameters)
    defaults = {k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}
    spec = {
        "cls": cls,
        "method": method,
        "params": params,
        "defaults": defaults,
        "tensor_args": tuple(tensor_args),
        "dict_args": tuple(dict_args),
        "tokens_of": tokens_of,
        "key": f"{cls.__name__}.{method}",
    }
    if prime is not None:
        _PRIMERS[name] = prime
    _REGISTERED[name] = spec
    with _LOCK:
        if _STATE["applied"]:
            return _install_registered(name)
    return "pending"


def _install_registered(name: str) -> str:
    spec = _REGISTERED.get(name)
    wanted = _STATE.get("wanted", ())
    if spec is None or name not in wanted:
        return "pending"
    if name in _STATE["units"]:
        return "installed"
    cls, method = spec["cls"], spec["method"]
    orig = getattr(cls, method)
    _STATE["orig"][spec["key"]] = orig
    _EXTRA_CLASSES[spec["key"]] = cls
    setattr(
        cls,
        method,
        _graphed(
            name, orig, spec["params"], spec["defaults"], spec["tensor_args"], spec["dict_args"], spec["tokens_of"]
        ),
    )
    _STATE["units"] = tuple(_STATE["units"]) + (name,)
    _log(f"installed optimization {name} on {spec['key']}")
    return "installed"


_EXTRA_CLASSES: Dict[str, Any] = {}


def _graphed(
    unit: str,
    orig,
    params: Tuple[str, ...],
    defaults: Dict[str, Any],
    tensor_args: Tuple[str, ...],
    dict_args: Tuple[str, ...],
    tokens_of,
):
    """Wrap `orig` in a forward that captures and replays CUDA graphs."""

    def forward(self, *a, **k):
        args = _bind(params, defaults, self, a, k)
        if args is None:
            _cnt(unit, "eager:signature")
            return orig(self, *a, **k)
        probe = next((args[n] for n in tensor_args if torch.is_tensor(args.get(n))), None)
        if probe is None or not probe.is_cuda:
            _cnt(unit, "eager:no_cuda")
            return orig(self, *a, **k)
        dev = probe.device
        if self.training:
            _cnt(unit, "eager:training")
            return orig(self, *a, **k)
        if torch.cuda.is_current_stream_capturing():  # Inside another unit's capture, record into that graph.
            _cnt(unit, "eager:inside_capture")
            return orig(self, *a, **k)
        if torch.is_grad_enabled() and not torch.is_inference_mode_enabled():
            _cnt(unit, "eager:grad")
            return _run(unit, orig, self, dev, a, k)
        N = int(tokens_of(args))
        if N < _STATE["min_tokens"] or N > _STATE["max_tokens"]:
            # Free the graph pools, if large, before running an out-of-range input eagerly.
            if sum(g.bytes for g in _GENS) > RESIDENT_RELEASE_BYTES:
                n = release_all()
                _log(f"call outside the token range (N={N}): released {n} resident graphs")
            _cnt(unit, "eager:below_min_tokens" if N < _STATE["min_tokens"] else "eager:above_max_tokens")
            return _run(unit, orig, self, dev, a, k)
        pred_ctx = contextlib.nullcontext()
        extra = None
        if _STATE["body"].get(unit, {}).get("trivial_mask_as_none") and torch.is_tensor(args.get("pair_mask")):
            flag = _mask_flag()
            # Check for an all-ones mask here, since a host sync can't be captured.
            trivial = bool(flag) if flag is not None else bool((args["pair_mask"] == 1).all())
            mp = _driver_api("mask_predicate")
            if mp is not None:
                pred_ctx = mp(trivial)
                extra = ("mask_predicate", trivial)
                STATS["mask_predicate"] = STATS.get("mask_predicate", 0) + 1
            elif trivial:
                args = dict(args)
                args["pair_mask"] = None
                a, k = (), {n: v for n, v in args.items() if n != "self"}
                STATS["mask_as_none"] = STATS.get("mask_as_none", 0) + 1
            else:
                _cnt(unit, "eager:mask")
                return _run(unit, orig, self, dev, a, k)
        with pred_ctx:
            return _serve(unit, orig, self, dev, args, tensor_args, dict_args, tokens_of, N, a, k, extra)

    forward.__wrapped_by_graph_trunk__ = True
    forward._graph_trunk_orig = orig
    forward.__wrapped__ = orig  # Other patches follow __wrapped__ chains to find their own forward.
    return forward


def _serve(unit, orig, self, dev, args, tensor_args, dict_args, tokens_of, N, a, k, extra):
    if True:
        ac = (torch.is_autocast_enabled("cuda"), str(torch.get_autocast_dtype("cuda")))
        key = _key(unit, self, args, tensor_args, dict_args, ac, extra)
        gen = _generation(N, dev)
        entry = gen.entries.get(key)
        inst = (unit, id(self))
        if entry is None:
            if unit in _PRIMERS and _STATE["policy"] == "prime" and inst in _WARMED and not dict_args:
                entry = _Entry(key, unit)
                gen.entries[key] = entry
                return _capture_and_replay(
                    unit, orig, self, args, entry, gen, dev, tensor_args, dict_args, a, k, prime=True
                )
            # First call of this signature: run eagerly, recording the feats keys read.
            seen = {n: set() for n in dict_args}
            call = dict(args)
            call.pop("self")
            for n in dict_args:
                if isinstance(call.get(n), dict):
                    call[n] = _Recorder(call[n], seen[n])
            out = _run(unit, orig, self, dev, (), call)
            for n in dict_args:
                _KNOWN_FEATS.setdefault((unit, id(self), n), set()).update(seen[n])
            # Recompute the key to include the `feats` entries just recorded.
            key = _key(unit, self, args, tensor_args, dict_args, ac, extra)
            gen.entries[key] = _Entry(key, unit)
            _WARMED.add(inst)
            _cnt(unit, "eager:warm")
            return out
        if entry.state == "dead":
            _cnt(unit, "eager:dead:" + str(entry.err))
            return _run(unit, orig, self, dev, a, k)
        if entry.state == "warm":
            return _capture_and_replay(
                unit, orig, self, args, entry, gen, dev, tensor_args, dict_args, a, k, prime=False
            )
        return _replay(unit, entry, args, tensor_args, dict_args)


def _capture_and_replay(
    unit, orig, module, args, entry: _Entry, gen: _Gen, dev, tensor_args, dict_args, a, k, prime: bool
):
    t0 = time.perf_counter()
    try:
        _guard_cublas_workspaces(True)
        call = _stage_inputs(entry, args, tensor_args, dict_args, allocate=True)
        if prime:
            _prime(unit, module, call, dev, orig=orig)
        cur = torch.cuda.current_stream(dev)
        side = _side_stream(dev)
        side.wait_stream(cur)  # Order the capture after queued work without a host sync.
        _clear_cublas_workspaces_now()  # Make the captured GEMMs allocate their cuBLAS workspace in the graph pool.
        free0 = torch.cuda.mem_get_info(dev)[0]
        g = torch.cuda.CUDAGraph()
        ac_enabled, ac_dtype = torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda")
        err = None
        out = None
        from opt_core.gates import before_capture

        before_capture()
        with torch.cuda.stream(side):
            g.capture_begin(gen.pool.id, capture_error_mode="thread_local")
            try:
                with torch.autocast("cuda", dtype=ac_dtype, enabled=ac_enabled, cache_enabled=False):
                    out = _run(unit, orig, module, dev, (), call)
            except Exception as e:  # noqa: BLE001  # End the capture before re-raising.
                err = e
            try:
                g.capture_end()
            except Exception as e2:  # noqa: BLE001
                err = err or e2
        if err is not None:
            raise err
        cur.wait_stream(side)
        entry.is_tuple = isinstance(out, tuple)
        entry.static_out = out if entry.is_tuple else (out,)
        entry.graph = g
        entry.capture_s = round(time.perf_counter() - t0, 4)
        growth = round(max(0, free0 - torch.cuda.mem_get_info(dev)[0]) / 2**30, 3)
        STATS["captures"].append(
            {
                "unit": unit,
                "tokens": gen.tokens,
                "capture_s": entry.capture_s,
                "primed": bool(prime),
                "pool_growth_gib": growth,
            }
        )
        gen.bytes = _pool_bytes(gen.pool)
        STATS["pool_gib_max"] = max(STATS["pool_gib_max"], _gib(gen.bytes))
        entry.state = "ready"
        _cnt(unit, "captured")
        _log(
            f"captured {unit} tokens={gen.tokens} prime={prime} in {entry.capture_s}s (+{growth} GiB from the driver; "
            f"pool {_gib(gen.bytes)} GiB)"
        )
    except Exception as e:  # noqa: BLE001
        try:
            torch.cuda.synchronize(dev)
        except Exception:  # noqa: BLE001
            pass
        entry.drop()
        entry.state = "dead"
        entry.err = type(e).__name__
        gen.bytes = _pool_bytes(gen.pool) or gen.bytes
        ek = unit + ":" + type(e).__name__
        STATS["errors"][ek] = STATS["errors"].get(ek, 0) + 1
        print(
            f"[boltz_graph_trunk] capture of optimization {unit} failed ({type(e).__name__}: "
            f"{(str(e).splitlines() or [''])[0][:240]}). Inputs of this shape will run eagerly from now on, and the "
            "optimization check will fail.",
            file=sys.stderr,
            flush=True,
        )
        try:
            from opt_core.oom import is_oom

            if is_oom(e):
                raise
        except ImportError:
            pass
        _cnt(unit, "eager:dead:" + entry.err)
        return _run(unit, orig, module, dev, a, k)
    entry.graph.replay()  # Replay to produce this call's result.
    entry.n_replay += 1
    outs = tuple(o.clone() if torch.is_tensor(o) else o for o in entry.static_out)
    return outs if entry.is_tuple else outs[0]


def _replay(unit, entry: _Entry, args, tensor_args, dict_args):
    _stage_inputs(entry, args, tensor_args, dict_args, allocate=False)
    entry.graph.replay()
    entry.n_replay += 1
    _cnt(unit, "replayed")
    outs = tuple(o.clone() if torch.is_tensor(o) else o for o in entry.static_out)
    return outs if entry.is_tuple else outs[0]


def _pool_bytes(pool) -> int:
    """Return the pool's size in bytes, or 0 on failure."""
    try:
        own = tuple(pool.id)
        return sum(
            int(seg["total_size"]) for seg in torch.cuda.memory_snapshot() if tuple(seg["segment_pool_id"]) == own
        )
    except Exception:  # noqa: BLE001
        return 0


def _gib(n: int) -> float:
    return round(n / 2**30, 3)


def _templ_boundaries(self, device):
    """Return the distogram boundaries, cached per module and device.

    Computed once on the CPU by upstream's own torch.linspace(self.min_dist, self.max_dist,
    self.num_bins - 1), then copied to the device.
    """
    cache = self.__dict__.setdefault("_graph_trunk_boundaries", {})
    t = cache.get(str(device))
    if t is None:
        # This runs on the CPU and is exactly upstream's call.
        b = torch.linspace(self.min_dist, self.max_dist, self.num_bins - 1)
        t = b.to(device)
        cache[str(device)] = t
        _cnt("templ", "boundaries_built")
    _cnt("templ", "boundaries_served")
    return t


def _templ_v2_forward(self, z, feats, pair_mask, use_kernels: bool = False):
    _cnt("templ", "served")
    # Follows boltz 2.2.1 boltz/model/modules/trunkv2.py TemplateV2Module.forward, verbatim except
    # `boundaries` (see _templ_boundaries).
    from torch.nn.functional import one_hot

    res_type = feats["template_restype"]
    frame_rot = feats["template_frame_rot"]
    frame_t = feats["template_frame_t"]
    frame_mask = feats["template_mask_frame"]
    cb_coords = feats["template_cb"]
    ca_coords = feats["template_ca"]
    cb_mask = feats["template_mask_cb"]
    visibility_ids = feats["visibility_ids"]
    template_mask = feats["template_mask"].any(dim=2).float()
    num_templates = template_mask.sum(dim=1)
    num_templates = num_templates.clamp(min=1)
    b_cb_mask = cb_mask[:, :, :, None] * cb_mask[:, :, None, :]
    b_frame_mask = frame_mask[:, :, :, None] * frame_mask[:, :, None, :]
    b_cb_mask = b_cb_mask[..., None]
    b_frame_mask = b_frame_mask[..., None]
    B, T = res_type.shape[:2]  # noqa: N806
    tmlp_pair_mask = (visibility_ids[:, :, :, None] == visibility_ids[:, :, None, :]).float()
    with torch.autocast(device_type="cuda", enabled=False):
        cb_dists = torch.cdist(cb_coords, cb_coords)
        boundaries = _templ_boundaries(self, cb_dists.device)
        distogram = (cb_dists[..., None] > boundaries).sum(dim=-1).long()
        distogram = one_hot(distogram, num_classes=self.num_bins)
        frame_rot = frame_rot.unsqueeze(2).transpose(-1, -2)
        frame_t = frame_t.unsqueeze(2).unsqueeze(-1)
        ca_coords = ca_coords.unsqueeze(3).unsqueeze(-1)
        vector = torch.matmul(frame_rot, (ca_coords - frame_t))
        norm = torch.norm(vector, dim=-1, keepdim=True)
        unit_vector = torch.where(norm > 0, vector / norm, torch.zeros_like(vector))
        unit_vector = unit_vector.squeeze(-1)
        a_tij = [distogram, b_cb_mask, unit_vector, b_frame_mask]
        a_tij = torch.cat(a_tij, dim=-1)
        a_tij = a_tij * tmlp_pair_mask.unsqueeze(-1)
        res_type_i = res_type[:, :, :, None]
        res_type_j = res_type[:, :, None, :]
        res_type_i = res_type_i.expand(-1, -1, -1, res_type.size(2), -1)
        res_type_j = res_type_j.expand(-1, -1, res_type.size(2), -1, -1)
        a_tij = torch.cat([a_tij, res_type_i, res_type_j], dim=-1)
        a_tij = self.a_proj(a_tij)
    pair_mask = pair_mask[:, None].expand(-1, T, -1, -1)
    pair_mask = pair_mask.reshape(B * T, *pair_mask.shape[2:])
    v = self.z_proj(self.z_norm(z[:, None])) + a_tij
    v = v.view(B * T, *v.shape[2:])
    v = v + self.pairformer(v, pair_mask, use_kernels=use_kernels)
    v = self.v_norm(v)
    v = v.view(B, T, *v.shape[1:])
    template_mask = template_mask[:, :, None, None, None]
    num_templates = num_templates[:, None, None, None]
    u = (v * template_mask).sum(dim=1) / num_templates.to(v)
    u = self.u_proj(self.relu(u))
    return u


def _templ_v1_forward(self, z, feats, pair_mask, use_kernels: bool = False):
    _cnt("templ", "served")
    # Follows boltz 2.2.1 boltz/model/modules/trunkv2.py TemplateModule.forward, verbatim except
    # `boundaries` (see _templ_boundaries).
    from torch.nn.functional import one_hot

    asym_id = feats["asym_id"]
    res_type = feats["template_restype"]
    frame_rot = feats["template_frame_rot"]
    frame_t = feats["template_frame_t"]
    frame_mask = feats["template_mask_frame"]
    cb_coords = feats["template_cb"]
    ca_coords = feats["template_ca"]
    cb_mask = feats["template_mask_cb"]
    template_mask = feats["template_mask"].any(dim=2).float()
    num_templates = template_mask.sum(dim=1)
    num_templates = num_templates.clamp(min=1)
    b_cb_mask = cb_mask[:, :, :, None] * cb_mask[:, :, None, :]
    b_frame_mask = frame_mask[:, :, :, None] * frame_mask[:, :, None, :]
    b_cb_mask = b_cb_mask[..., None]
    b_frame_mask = b_frame_mask[..., None]
    B, T = res_type.shape[:2]  # noqa: N806
    asym_mask = (asym_id[:, :, None] == asym_id[:, None, :]).float()
    asym_mask = asym_mask[:, None].expand(-1, T, -1, -1)
    with torch.autocast(device_type="cuda", enabled=False):
        cb_dists = torch.cdist(cb_coords, cb_coords)
        boundaries = _templ_boundaries(self, cb_dists.device)
        distogram = (cb_dists[..., None] > boundaries).sum(dim=-1).long()
        distogram = one_hot(distogram, num_classes=self.num_bins)
        frame_rot = frame_rot.unsqueeze(2).transpose(-1, -2)
        frame_t = frame_t.unsqueeze(2).unsqueeze(-1)
        ca_coords = ca_coords.unsqueeze(3).unsqueeze(-1)
        vector = torch.matmul(frame_rot, (ca_coords - frame_t))
        norm = torch.norm(vector, dim=-1, keepdim=True)
        unit_vector = torch.where(norm > 0, vector / norm, torch.zeros_like(vector))
        unit_vector = unit_vector.squeeze(-1)
        a_tij = [distogram, b_cb_mask, unit_vector, b_frame_mask]
        a_tij = torch.cat(a_tij, dim=-1)
        a_tij = a_tij * asym_mask.unsqueeze(-1)
        res_type_i = res_type[:, :, :, None]
        res_type_j = res_type[:, :, None, :]
        res_type_i = res_type_i.expand(-1, -1, -1, res_type.size(2), -1)
        res_type_j = res_type_j.expand(-1, -1, res_type.size(2), -1, -1)
        a_tij = torch.cat([a_tij, res_type_i, res_type_j], dim=-1)
        a_tij = self.a_proj(a_tij)
    pair_mask = pair_mask[:, None].expand(-1, T, -1, -1)
    pair_mask = pair_mask.reshape(B * T, *pair_mask.shape[2:])
    v = self.z_proj(self.z_norm(z[:, None])) + a_tij
    v = v.view(B * T, *v.shape[2:])
    v = v + self.pairformer(v, pair_mask, use_kernels=use_kernels)
    v = self.v_norm(v)
    v = v.view(B, T, *v.shape[1:])
    template_mask = template_mask[:, :, None, None, None]
    num_templates = num_templates[:, None, None, None]
    u = (v * template_mask).sum(dim=1) / num_templates.to(v)
    u = self.u_proj(self.relu(u))
    return u


def apply(spec: Optional[str] = None) -> Tuple[str, ...]:
    with _LOCK:
        if _STATE["applied"]:
            return _STATE["units"]
        units = parse_units(os.environ.get(SWITCH) if spec is None else spec)
        _STATE["units"] = units
        if not units:
            return units
        _STATE["min_tokens"] = _int_env(SWITCH + "_MIN_TOKENS", 0)
        _STATE["max_tokens"] = _int_env(SWITCH + "_MAX_TOKENS", 1 << 30)
        _STATE["keep"] = max(1, _int_env(SWITCH + "_KEEP", 2))
        _STATE["policy"] = POLICY
        from boltz.model.layers import pairformer as PF
        from boltz.model.modules import trunkv2 as TR

        O = _STATE["orig"]
        installed: List[str] = []

        def _pinned(key, fn) -> bool:
            sha = _src_sha(fn)
            if SRC_SHA[key] == sha:
                return True
            _STATE["refused"][key] = f"source_mismatch:{sha}"
            return False

        def _body(unit, key, fn) -> bool:
            sha = _src_sha(fn)
            traits = _known(BODIES[key], fn)
            if traits is None:
                _STATE["refused"][key] = f"source_mismatch:{sha}"
                return False
            _STATE["body"][unit] = dict(traits, sha=sha)
            return True

        if "pf" in units and _body("pf", "PairformerModule.forward", PF.PairformerModule.forward):
            O["PairformerModule.forward"] = PF.PairformerModule.forward
            PF.PairformerModule.forward = _graphed(
                "pf",
                O["PairformerModule.forward"],
                ("s", "z", "mask", "pair_mask", "use_kernels"),
                {"use_kernels": False},
                ("s", "z", "mask", "pair_mask"),
                (),
                lambda b: b["z"].shape[1],
            )
            installed.append("pf")
        if "pfnoseq" in units and _body("pfnoseq", "PairformerNoSeqModule.forward", PF.PairformerNoSeqModule.forward):
            O["PairformerNoSeqModule.forward"] = PF.PairformerNoSeqModule.forward
            PF.PairformerNoSeqModule.forward = _graphed(
                "pfnoseq",
                O["PairformerNoSeqModule.forward"],
                ("z", "pair_mask", "use_kernels"),
                {"use_kernels": False},
                ("z", "pair_mask"),
                (),
                lambda b: b["z"].shape[1],
            )
            installed.append("pfnoseq")
        if "msa" in units and _pinned("MSAModule.forward", TR.MSAModule.forward):
            O["MSAModule.forward"] = TR.MSAModule.forward
            TR.MSAModule.forward = _graphed(
                "msa",
                O["MSAModule.forward"],
                ("z", "emb", "feats", "use_kernels"),
                {"use_kernels": False},
                ("z", "emb"),
                ("feats",),
                lambda b: b["z"].shape[1],
            )
            installed.append("msa")
        if "sovl" in units:
            if "pf" not in installed:
                _STATE["refused"]["sovl"] = "requires_unit_pf"
            elif _pinned("PairformerLayer.forward", PF.PairformerLayer.forward):
                _STATE["sovl"] = True
                installed.append("sovl")
        if "templ" in units:
            for cls, fn, key in (
                (TR.TemplateV2Module, _templ_v2_forward, "TemplateV2Module.forward"),
                (TR.TemplateModule, _templ_v1_forward, "TemplateModule.forward"),
            ):
                if not _pinned(key, cls.forward):
                    continue
                O[key] = cls.forward
                cls.forward = fn
                _STATE["templ_patched"].append(key)
            if _STATE["templ_patched"]:
                installed.append("templ")
        _STATE["units"] = tuple(installed)
        _STATE["applied"] = True
        _STATE["wanted"] = tuple(units)
        for name in list(_REGISTERED):
            _install_registered(name)
        _STATE["t_apply"] = time.time()
    print(
        f"[boltz_graph_trunk] APPLIED units={','.join(_STATE['units']) or 'none'} policy={_STATE['policy']} "
        f"min_tokens={_STATE['min_tokens']} max_tokens={_STATE['max_tokens']} keep={_STATE['keep']}"
        + (f" refused={_STATE['refused']}" if _STATE["refused"] else ""),
        file=sys.stderr,
        flush=True,
    )
    return _STATE["units"]


def remove() -> None:
    with _LOCK:
        if not _STATE["applied"]:
            return
        from boltz.model.layers import pairformer as PF
        from boltz.model.modules import trunkv2 as TR

        O = _STATE["orig"]
        for key, fn in O.items():
            cls_name, meth = key.split(".")
            cls = _EXTRA_CLASSES.get(key) or getattr(PF, cls_name, None) or getattr(TR, cls_name, None)
            setattr(cls, meth, fn)
        _EXTRA_CLASSES.clear()
        O.clear()
        release_all()
        for sv in _SOVL_OBJS:
            sv.remove()
        _SOVL_OBJS.clear()
        _guard_cublas_workspaces(False)
        _STATE["applied"] = False
        _STATE["units"] = ()
        _STATE["templ_patched"] = []
        _STATE["sovl"] = False


def census() -> Dict[str, Dict[str, int]]:
    return {u: dict(sorted(c.items())) for u, c in STATS["census"].items()}


def verdict() -> Dict[str, Any]:
    if not _STATE["applied"] or not _STATE["units"]:
        return {"ok": False, "idle": False, "reason": "not applied"}
    if _STATE["refused"]:
        return {
            "ok": False,
            "idle": False,
            "reason": "refused_at_apply:" + ",".join(f"{k}={v}" for k, v in sorted(_STATE["refused"].items())),
        }
    if STATS["errors"]:
        return {"ok": False, "idle": False, "reason": "capture_error:" + ",".join(sorted(STATS["errors"]))}
    missing = [u for u in _STATE.get("wanted", ()) if u not in UNITS and u not in _STATE["units"]]
    if missing:
        return {"ok": False, "idle": False, "reason": "listed_not_registered:" + ",".join(missing)}
    graph_units = [u for u in _STATE["units"] if u not in ("templ", "sovl")]
    c = STATS["census"]
    sk = {w: n for w, n in c.get("sovl", {}).items() if w.startswith("skipped:")}
    if _STATE.get("sovl") and sk:
        return {
            "ok": False,
            "idle": False,
            "reason": "sovl_skipped:" + ",".join(f"{w[8:]}={n}" for w, n in sorted(sk.items())),
        }
    served = sum(c.get(u, {}).get("replayed", 0) + c.get(u, {}).get("captured", 0) for u in graph_units)
    in_range = sum(
        n
        for u in graph_units
        for w, n in c.get(u, {}).items()
        if w in ("eager:warm", "captured", "replayed") or w.startswith("eager:dead")
    )
    if graph_units and in_range > 0 and served == 0:
        if in_range > len(graph_units) * 2:
            return {"ok": False, "idle": False, "reason": "engaged_never_replayed"}
    if graph_units and in_range == 0:
        return {
            "ok": True,
            "idle": True,
            "reason": (
                "idle: installed but never used, since every call ran eagerly (for example, outside the "
                "token range or not on CUDA)"
            ),
        }
    return {"ok": True, "idle": False, "reason": None}


def report() -> Dict[str, Any]:
    resident = [
        {
            "tokens": g.tokens,
            "graphs": len([e for e in g.entries.values() if e.state == "ready"]),
            "pool_gib": _gib(g.bytes),
        }
        for g in _GENS
    ]
    return {
        "applied": list(_STATE["units"]) if _STATE["applied"] else [],
        "switch": SWITCH,
        "spec": os.environ.get(SWITCH),
        "policy": _STATE["policy"],
        "min_tokens": _STATE["min_tokens"],
        "max_tokens": _STATE["max_tokens"],
        "keep": _STATE["keep"],
        "census": census(),
        "captures": list(STATS["captures"]),
        "capture_s_total": round(sum(c["capture_s"] for c in STATS["captures"]), 3),
        "errors": dict(STATS["errors"]),
        "generations_evicted": STATS["generations_evicted"],
        "resident": resident,
        "pool_gib_max": STATS["pool_gib_max"],
        "static_gib": STATS["static_gib"],
        "prime_rng_checks": STATS["prime_rng_checks"],
        "templ_patched": list(_STATE["templ_patched"]),
        "refused": dict(_STATE["refused"]),
        "src_sha": dict(SRC_SHA),
        "bodies": {u: b.get("name") for u, b in _STATE["body"].items()},
        "mask_as_none": STATS.get("mask_as_none", 0),
        "mask_predicate": STATS.get("mask_predicate", 0),
        "primed_missing": STATS.get("primed_missing", 0),
        "registered": sorted(_REGISTERED),
        "gate": verdict(),
        "torch": torch.__version__,
    }
