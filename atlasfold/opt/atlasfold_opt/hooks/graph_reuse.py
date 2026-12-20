"""Reuse the denoiser's captured CUDA graphs across inputs of the same shape.

The graphs are kept with the tensors they read, and a later input with the same structure is copied
into those tensors before replay.

sample() clones inputs that may be kept, so callers' tensors are not overwritten.
"""

from __future__ import annotations

import functools
import os
import time
import types
import weakref
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch

from opt_core.counters import Ledger
from opt_core.precision.policy import numerics_signature

from . import Installed, LeverAborted, kernel_error, lost_workspace, rebind, size_gated
from . import denoiser_graph as DG
from .relpos import LazyFeat
from ..registry import LEVERS

NAME = "LOCAL.atlasfold.graph_reuse"
IMPL = "keeper"
ENV_SWITCH = "AFO_GRAPH_REUSE"
EXPECTED = tuple(LEVERS["graph_reuse"]["expected"])
MODEL_SITES = (("atlasfold.model.model", "AtlasFold"), ("atlasfold.model.model_multimer", "AtlasFold_Multimer"))
FIRST, KEY, DISABLED, TABLE, PROBE, WARMUP = "first", "key", "disabled", "table", "probe", "warmup"
MAX_DEPTH = 12
_SCALARS = (bool, int, float, str, bytes, torch.dtype, torch.device, type(None))
_OPAQUE = (
    torch.nn.Module,
    Ledger,
    torch.cuda.Stream if hasattr(torch.cuda, "Stream") else type(None),
    weakref.ReferenceType,
)


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV_SWITCH, "1")).strip().lower() not in ("0", "off", "false", "no")


class RefTable:
    """Tensors collected by `walk_refs`, with their storages and structural signature."""

    __slots__ = ("tensors", "storages", "sig", "nbytes", "unordered")

    def __init__(self):
        self.tensors: List[torch.Tensor] = []
        self.storages: List[torch.Tensor] = []
        self.sig: List[tuple] = []
        self.nbytes = 0
        self.unordered = False  # True if tensors were found in a set, whose unstable order prevents graph reuse.

    def key(self) -> tuple:
        return tuple(self.sig)

    def copy_from(self, other: "RefTable") -> int:
        """Copy `other`'s storages into the matching ones here and return how many were copied."""
        n = 0
        for dst, src in zip(self.storages, other.storages):
            ds, ss = dst.untyped_storage(), src.untyped_storage()
            if ds.data_ptr() == ss.data_ptr():
                continue
            ds.copy_(ss)
            n += 1
        return n


def _key_sig(k) -> tuple:
    if isinstance(k, str):
        return ("s", k)
    if isinstance(k, bool):
        return ("b", k)
    if isinstance(k, int):
        return ("i",)
    if isinstance(k, tuple):
        return ("u",) + tuple(_key_sig(x) for x in k)
    return ("o", type(k).__name__)


def _cells(fn) -> list:
    held = []
    for c in tuple(getattr(fn, "__closure__", None) or ()):
        try:
            held.append(c.cell_contents)
        except ValueError:
            continue
    held += list(getattr(fn, "args", None) or ()) + list((getattr(fn, "keywords", None) or {}).values())
    return held


def _walk(obj, t: RefTable, seen: Dict[int, int], groups: Dict[int, int], depth: int, valued: bool) -> None:
    sig = t.sig
    if isinstance(obj, torch.Tensor):
        oid = id(obj)
        if oid in seen:
            sig.append(("R", seen[oid]))
            return
        seen[oid] = len(seen)
        st = obj.untyped_storage()
        sp = st.data_ptr()
        g = groups.get(sp)
        if g is None:
            g = groups[sp] = len(groups)
            t.storages.append(obj)
            t.nbytes += int(st.nbytes())
            sig.append(("N", g, int(st.nbytes())))
        sig.append(
            ("T", tuple(obj.size()), tuple(obj.stride()), obj.dtype, str(obj.device), g, int(obj.storage_offset()))
        )
        t.tensors.append(obj)
        return
    if isinstance(obj, _SCALARS):
        sig.append(("V", repr(obj)) if valued else ("V", type(obj).__name__))
        return
    if depth > MAX_DEPTH or isinstance(obj, _OPAQUE) or isinstance(obj, type):
        sig.append(("X", type(obj).__name__))
        return
    oid = id(obj)
    if oid in seen:
        sig.append(("R", seen[oid]))
        return
    seen[oid] = len(seen)
    if isinstance(obj, dict):
        sig.append(("D", len(obj)))
        for k, v in list(obj.items()):
            sig.append(("K",) + _key_sig(k))
            _walk(v, t, seen, groups, depth + 1, valued)
        return
    if isinstance(obj, (list, tuple)):
        sig.append(("L" if isinstance(obj, list) else "U", len(obj)))
        for v in list(obj):
            _walk(v, t, seen, groups, depth + 1, valued)
        return
    if isinstance(obj, (set, frozenset)):
        if any(isinstance(v, torch.Tensor) for v in obj):
            t.unordered = True
        sig.append(("S", len(obj)))
        return
    if isinstance(obj, LazyFeat):
        sig.append(("F", repr(getattr(obj, "ac", None))))
        for v in _cells(obj.fn):
            _walk(v, t, seen, groups, depth + 1, valued)
        return
    if isinstance(obj, (types.FunctionType, functools.partial)):
        sig.append(("C",))
        for v in _cells(obj):
            _walk(v, t, seen, groups, depth + 1, valued)
        return
    if isinstance(obj, (types.MethodType, types.BuiltinFunctionType)) or (
        callable(obj) and not hasattr(obj, "__dict__") and not hasattr(type(obj), "__slots__")
    ):
        sig.append(("X", type(obj).__name__))
        return
    names = []
    for kls in type(obj).__mro__:
        names += [n for n in getattr(kls, "__slots__", ()) if isinstance(n, str)]
    if hasattr(obj, "__dict__"):
        names += list(vars(obj).keys())
    names = sorted(set(n for n in names if n not in ("__dict__", "__weakref__")))
    sig.append(("O", type(obj).__name__, tuple(names)))
    for n in names:
        try:
            v = getattr(obj, n)
        except AttributeError:
            sig.append(("-", n))
            continue
        _walk(v, t, seen, groups, depth + 1, False)


def walk_refs(roots: List[Tuple[Any, bool]]) -> RefTable:
    t = RefTable()
    seen: Dict[int, int] = {}
    groups: Dict[int, int] = {}
    for obj, valued in roots:
        t.sig.append(("ROOT",))
        _walk(obj, t, seen, groups, 0, valued)
    return t


def keeper_roots() -> List[Tuple[Any, bool]]:
    """Return sampler_hoist's current cache, which the captured graphs also read."""
    roots: List[Tuple[Any, bool]] = []
    try:
        from . import sampler_hoist as SH

        ro = SH._cur()
    except Exception:  # noqa: BLE001
        ro = None
    if ro is not None:
        roots.append((ro, False))
    return roots


def _flat_sig(obj: Any, _depth: int = 0) -> tuple:
    """Return a hashable signature of `obj`'s structure, without addresses or ids."""
    if isinstance(obj, torch.Tensor):
        return DG._tensor_sig(obj, False)
    if _depth > 8:
        return ("O", type(obj).__name__)
    if isinstance(obj, dict):
        keys = sorted(obj.keys(), key=repr)
        return ("D", tuple((repr(k), _flat_sig(obj[k], _depth + 1)) for k in keys))
    if isinstance(obj, (list, tuple)):
        return ("L" if isinstance(obj, list) else "U", tuple(_flat_sig(v, _depth + 1) for v in obj))
    if isinstance(obj, LazyFeat):
        inner = tuple(
            _flat_sig(v, _depth + 1)
            for v in _cells(obj.fn)
            if isinstance(v, (torch.Tensor, dict, list, tuple, LazyFeat))
        )
        return ("F", repr(getattr(obj, "ac", None)), inner)
    if isinstance(obj, _SCALARS):
        return ("V", repr(obj))
    return ("O", type(obj).__name__)


def args_sig(batch, r_noisy, single_cond, pair_bias) -> tuple:
    """Return an address-free signature of the call's arguments, used to look up kept graphs."""
    ac = DG.autocast_state(r_noisy.device.type if r_noisy.device.type in ("cuda", "cpu") else "cuda")
    return (
        _flat_sig(batch),
        DG._tensor_sig(r_noisy, False),
        DG._tensor_sig(single_cond, False),
        _flat_sig(pair_bias),
        ("A",) + tuple(repr(x) for x in ac),
        ("G", torch.is_grad_enabled(), torch.is_inference_mode_enabled()),
        ("M", dict(numerics_signature(torch))["matmul"], torch.backends.cuda.preferred_blas_library()),
        ("S", *(getattr(torch.backends.cuda, f"{x}_sdp_enabled")() for x in ("flash", "mem_efficient", "cudnn"))),
    )


def full_table(batch, pair_bias) -> RefTable:
    """Return the RefTable of a call's inputs and sampler state, taken after warm-up."""
    return walk_refs([(batch, True), (pair_bias, True)] + keeper_roots())


def _addresses(module) -> list:
    return [t.data_ptr() for t in (*module.parameters(), *module.buffers())]


class KeptSet:
    """Graphs captured for one input and kept for reuse, keyed by `args_sig`."""

    def __init__(self, module, prekey, building):
        self.entries: Dict[tuple, Any] = {}
        self.prekey = prekey
        self.building = building
        self.hits = 0
        self.addresses = _addresses(module)
        try:
            self.module = weakref.ref(module)
        except TypeError:
            self.module = lambda m=module: m

    def of(self, module) -> bool:
        return self.module() is module and self.addresses == _addresses(module)

    def nbytes(self) -> int:
        ptrs: Dict[int, int] = {}
        for e in self.entries.values():
            if e.table is not None:
                for s in e.table.storages:
                    st = s.untyped_storage()
                    ptrs[st.data_ptr()] = int(st.nbytes())
        return sum(ptrs.values())

    def release(self) -> None:
        for e in list(self.entries.values()):
            e.release()
        self.entries.clear()
        self.building = None


class Keeper:
    """Process-wide holder of at most one `KeptSet`."""

    def __init__(self, ledger: Ledger, on: bool, limit: int):
        self.ledger, self.on, self.limit = ledger, bool(on), int(limit)
        self.cur: Optional[KeptSet] = None
        self.max_live = 0
        self.kept_gib_max = 0.0
        self.adopt_s = 0.0
        self.drops_by: Dict[str, int] = {}

    def _sync_facts(self) -> None:
        live = 1 if self.cur is not None else 0
        self.max_live = max(self.max_live, live)
        gib = (self.cur.nbytes() if self.cur is not None else 0) / float(2**30)
        self.kept_gib_max = max(self.kept_gib_max, gib)
        led = self.ledger
        led.set("live", live)
        led.set("max_live", self.max_live)
        led.set("kept_gib", f"{gib:.3f}")
        led.set("kept_gib_max", f"{self.kept_gib_max:.3f}")
        led.set("adopt_s", f"{self.adopt_s:.3f}")
        led.set("drops_by", ",".join(f"{k}:{v}" for k, v in self.drops_by.items()) or "none")
        ent = next(
            (e for e in (self.cur.entries.values() if self.cur is not None else ()) if e.table is not None), None
        )
        led.set("tensors", len(ent.table.tensors) if ent is not None else 0)
        led.set("storages", len(ent.table.storages) if ent is not None else 0)

    @property
    def sets(self) -> Dict[int, KeptSet]:
        return {0: self.cur} if self.cur is not None else {}

    def live(self, module) -> Optional[KeptSet]:
        ks = self.cur
        return ks if ks is not None and ks.of(module) else None

    def new_set(self, module, prekey, building) -> KeptSet:
        if self.cur is not None:
            self.drop("module" if not self.cur.of(module) else "key")
        ks = KeptSet(module, prekey, building)
        self.cur = ks
        try:  # Drop the graphs as soon as their module is garbage collected.
            weakref.finalize(module, self._gone, ks)
        except TypeError:
            pass
        self._sync_facts()
        return ks

    def _gone(self, ks: KeptSet) -> None:
        if self.cur is ks:
            self.drop("module")

    def drop(self, cause: Optional[str]) -> Optional[KeptSet]:
        ks, self.cur = self.cur, None
        if ks is None:
            return None
        ks.release()
        if cause:
            self.drops_by[cause] = self.drops_by.get(cause, 0) + 1
            self.ledger.count("drops")
            if cause == "prekey":
                self.ledger.count("prekey_drops")
        self._sync_facts()
        return ks

    def drop_all(self, cause: str) -> None:
        self.drop(cause)


KEEPER: Optional[Keeper] = None  # Set by install().


class KeepingRollOut(DG.RollOut):
    """`DG.RollOut` that keeps and reuses graphs across sample() calls."""

    def __init__(self, ledger: Ledger, limit: int, graphs=None, keeper: Optional[Keeper] = None):
        super().__init__(ledger, limit, graphs=graphs)
        self.keeper = keeper if keeper is not None else KEEPER
        self.module = self.wanted = None

    def owns(self, ent) -> bool:
        return getattr(ent, "owner", None) is None

    def adopt(self, key, refs, shape, stock_forward, module, batch, r_noisy, single_cond, pair_bias):
        kp = self.keeper
        self.module = module
        if kp is None:
            return None
        led = kp.ledger
        if not kp.on:
            led.fallback(DISABLED)
            return None
        ks = kp.live(module)
        if ks is None:
            led.fallback(FIRST)
            return None
        if ks.building is self:
            led.fallback(FIRST)
            return None
        skey = args_sig(batch, r_noisy, single_cond, pair_bias)
        cand = ks.entries.get(skey) if ks.building is None else None
        if (
            cand is None
            or cand.graph is None
            or cand.table is None
            or (r_noisy.is_cuda and lost_workspace(self.backend.side_stream(r_noisy.device)))
        ):
            self._drop_set(kp, "key")
            led.fallback(KEY)
            return None
        t0 = time.perf_counter()
        try:
            out_w = self.backend.warmup(
                lambda: stock_forward(module, batch, r_noisy, single_cond, pair_bias), r_noisy.device
            )
        except Exception as e:  # noqa: BLE001
            self._drop_set(kp, "warmup")
            led.fallback(f"{WARMUP}:{kernel_error('graph_reuse', e)}")
            return None
        table = full_table(batch, pair_bias)
        if table.unordered or table.key() != cand.table.key():
            self._drop_set(kp, "table")
            led.fallback(TABLE)
            return None
        with torch.no_grad():
            cand.table.copy_from(table)
            cand.r.copy_(r_noisy)
            cand.sc.copy_(single_cond)
            cand.graph.replay()
            same = (
                out_w is not None
                and cand.out.shape == out_w.shape
                and bool(torch.equal(cand.out.nan_to_num(), out_w.nan_to_num()))
            )
        if not same:
            self.wanted = out_w  # Recheck the new capture against this eager output and raise on mismatch.
            self._drop_set(kp, "probe")
            led.fallback(PROBE)
            if led.fallbacks[PROBE] == 1:
                from ..stack import warn_of_doubts

                warn_of_doubts([("graph_reuse", f"fallback_by={PROBE}:1")])
            return None
        kp.adopt_s += time.perf_counter() - t0
        ks.hits += 1
        cand.refs = refs
        led.serve("L%dxN%d" % (int(r_noisy.shape[2]), int(r_noisy.shape[1])))
        led.count("kept")
        kp._sync_facts()
        return cand

    def before_capture(self, module, shape) -> None:
        kp = self.keeper
        self.module = module
        self._table = None
        if kp is None:
            return
        ks = kp.cur
        # Drop graphs kept from earlier sample() calls before the new capture allocates memory.
        if ks is not None and ks.building is not self:
            self._drop_set(kp, ("key" if ks.of(module) else "module") if kp.on else None)

    def after_capture(self, module, key, ent, batch, pair_bias) -> None:
        kp, wanted, self.wanted = self.keeper, self.wanted, None
        if wanted is not None:
            ent.graph.replay()
            if not torch.equal(ent.out.nan_to_num(), wanted.nan_to_num()):
                hint = (
                    "the recorded denoiser step failed its self-check. Discard this run's outputs, and add "
                    "denoiser_graph to MODEL_OPT_LEVERS_OFF"
                )
                raise LeverAborted("graph_reuse", PROBE, hint, hint)
        if kp is None or not kp.on:
            return
        table = full_table(batch, pair_bias)
        if table.unordered:
            return
        ks = kp.live(module)
        if ks is None or ks.building is not self:
            B, L = int(ent.shape[0][0]), int(ent.shape[0][2])
            ks = kp.new_set(module, (B, L), self)
        ent.table = table
        ent.owner = ks
        ks.entries[args_sig(batch, ent.r, ent.sc, pair_bias)] = ent
        kp._sync_facts()

    def _drop_set(self, kp: Keeper, cause) -> None:
        ks = kp.drop(cause)
        if ks is not None:  # Graphs reused from the dropped set are no longer valid.
            self.graphs = {k: e for k, e in self.graphs.items() if e.graph is not None}

    def trip(self, reason, stock):
        kp = self.keeper
        if (
            kp is not None
            and kp.cur is not None
            and (kp.cur.building is self or any(e.owner is kp.cur for e in self.graphs.values()))
        ):
            self._drop_set(kp, "trip")
        return super().trip(reason, stock)

    def close(self) -> None:
        kp = self.keeper
        if kp is not None:
            ks = kp.cur
            if ks is not None and ks.building is self:
                if self.dead is not None or not ks.entries:
                    self._drop_set(kp, "trip")
                else:
                    # The set is complete, so later sample() calls with the same shapes may reuse it.
                    ks.building = None
            for ent in self.graphs.values():
                if getattr(ent, "owner", None) is not None:
                    ent.refs = None
        super().close()


def make_factory(keeper: Keeper):
    def factory(ledger, limit, graphs=None):
        return KeepingRollOut(ledger, limit, graphs=graphs, keeper=keeper)

    factory.__qualname__ = "RollOut[atlasfold_opt:graph_reuse]"
    return factory


def prekey_of(batch) -> Tuple[Optional[int], Optional[int]]:
    for k in ("aatype_int", "seq_mask", "res_idx"):
        v = batch.get(k) if isinstance(batch, dict) else None
        if isinstance(v, torch.Tensor) and v.dim() >= 2:
            return int(v.shape[0]), int(v.shape[1])
    return None, None


def make_inference(inner, keeper: Keeper):
    """Wrap `inference` to drop unusable kept graphs before the trunk allocates memory."""

    @functools.wraps(inner)
    def inference(self, batch, *a, **k):
        ks = keeper.cur
        if keeper.on and ks is not None and ks.building is None:
            B, L = prekey_of(batch)
            sm = getattr(getattr(self, "diffusion_head", None), "score_model", None)
            if sm is not None and not ks.of(sm):
                keeper.drop("module")
            elif L is None or ks.prekey != (B, L) or L > keeper.limit:
                keeper.drop("prekey")
        return inner(self, batch, *a, **k)

    inference.__qualname__ = f"{getattr(inner, '__qualname__', 'inference').split('[')[0]}[atlasfold_opt:graph_reuse]"
    return inference


def _line(ledger: Ledger, tag: str):
    def line():
        return ledger.line(tag)

    return line


def install(mode: str, tag: str, ctx: dict) -> Installed:
    global KEEPER
    import importlib

    st = (ctx or {}).get("denoiser_graph") or DG.INSTALLED
    if not st or st.get("ledger") is None:
        return Installed("graph_reuse", False, reason="denoiser_graph_absent")
    on = enabled()
    ledger = Ledger(NAME, impl=IMPL, origin="kit", expected=(*EXPECTED, f"{WARMUP}:OutOfMemoryError"))
    for k in ("kept", "drops", "prekey_drops"):
        ledger.set(k, 0)
    ledger.set("switch", "on" if on else "off")
    keeper = Keeper(ledger, on, int(st.get("limit", DG.max_tokens())))
    keeper._sync_facts()
    KEEPER = keeper
    DG.ROLLOUT_FACTORY = make_factory(keeper)
    head = importlib.import_module(DG.TARGET).DiffusionHead
    beneath = head.sample

    def sample(self, batch, s, *a, **k):
        if s.shape[-2] <= keeper.limit:
            batch, s = (
                {name: v.clone() for name, v in batch.items() if isinstance(v, (torch.Tensor, LazyFeat))},
                s.clone(),
            )
        return beneath(self, batch, s, *a, **k)

    rebind(head, "sample", sample, beneath)
    sites = []
    for mod_name, cls_name in MODEL_SITES:
        try:
            cls = getattr(importlib.import_module(mod_name), cls_name)
        except Exception:  # noqa: BLE001
            continue
        inner = cls.__dict__.get("inference") or getattr(cls, "inference", None)
        if inner is None:
            continue
        rebind(cls, "inference", make_inference(inner, keeper), inner)
        sites.append(f"{mod_name}.{cls_name}.inference")
    ledger.set("sites", len(sites))
    return Installed(
        "graph_reuse",
        True,
        lines=[_line(ledger, tag)],
        gates=[size_gated(ledger)],
        facts={"impl": IMPL, "switch": on, "keeper": keeper, "ledger": ledger, "sites": sites},
    )
