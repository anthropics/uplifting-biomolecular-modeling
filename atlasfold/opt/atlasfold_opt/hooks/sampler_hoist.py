"""Hoist step-invariant work out of the diffusion sampling loop.

Each hoisted tensor is computed once per sample() call and reused at every step. Outputs should be
bit-identical to upstream under `--det 1`. The sampling loop itself, as in diffusion_head.py
DiffusionHead.sample L283-373, is not modified. The cache is per thread and cleared when
sample() returns.

Hoists, chosen by AFO_SAMPLER_HOISTS:
    dit_bias: the sum of the mask and pair bias in each DiT block, as in attention.py L94-98. The
        pair bias is replaced by a proxy that supports `.unsqueeze(2)` as in diffusion_head.py L170,
        `[i]` as in diffusion_transformer.py L241, and `attn_bias + pair_bias.to(q.dtype)` as in
        attention.py L97.
    atom_c: the atom embeddings and mask from atom_attention.py L152-158 (AtomEncoder.forward).
    atom_pair: the local attention index, atom mask and pair bias from atom_attention.py L62-89
        (AtomAttentionStack.forward, encoder AND decoder stack).
    atom_win: the setup from diffusion_transformer.py L399-424 (AtomTransformerStack.forward before
        its block loop). The block loop still runs every step, as in L426-439.
    atom_cond: the cond branch of AdaLN.forward (normalization.py L74-76) and the gate linears in
        CrossAttention.forward L293 and ConditionedTransitionBlock.forward L57.
    atom_bias: the sum of the mask and pair bias in each atom block.
    scond: the projection from diffusion_transformer.py L105 (SingleConditioning.forward).

A hoist falls back to upstream when the model structure or an upstream source hash differs.
"""

from __future__ import annotations

import os
import threading
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from opt_core.counters import Ledger

from . import Installed, rebind, size_gated

NAME = "LOCAL.atlasfold.sampler_hoist"
IMPL = "hoist"
ENV_SWITCH = "AFO_SAMPLER_HOIST"  # Set to 0 to disable hoisting.
ENV_HOISTS = "AFO_SAMPLER_HOISTS"  # `all`, a comma-separated list of hoists, or `-name` to exclude one.
HOISTS: Tuple[str, ...] = ("dit_bias", "atom_c", "atom_pair", "atom_win", "atom_cond", "atom_bias", "scond")
NEEDS = {"atom_win": ("atom_c", "atom_pair"), "atom_cond": ("atom_win",), "atom_bias": ("atom_win",)}
STEP_ASIDE = ("atom_bias:atom_sdpa",)  # Expected fallback: atom_bias is off when atom_sdpa wraps Attention.
EXPECTED = ("disabled",) + STEP_ASIDE
T_HEAD = "atlasfold.model.network.diffusion_head"
T_ATOM = "atlasfold.model.network.atom_attention"
T_DT = "atlasfold.model.network.diffusion_transformer"
T_ATT = "atlasfold.model.network.attention"
T_NORM = "atlasfold.model.network.primitives.normalization"
# SHA-256 of each upstream source that the code here mirrors (atlasfold v1.0.0, in stock/src). A
# hoist whose upstream source differs is disabled at install.
SOURCE_SHA256 = {
    "AtomEncoder.forward": ("276c9fb81beddb273287dddb6d0d5024776c9678745a14bd678bb6e9094676e9",),
    "AtomAttentionStack.forward": ("4d57144e2c5b6d066e73908f0e10b6024afc91103b0b4c1b39114367a768e595",),
    "AtomTransformerStack.forward": ("5e04b18ba55902bc26c94104ec4106bb7d2242a1e9367676d4f1c44ed97b2900",),
    "SingleConditioning.forward": ("b002f1ccd8abf3f492de8a51a10fb79ae0f0f25bd505edc7debce594823107b2",),
    "Attention.forward": ("ce542cab4d11c7d851d4743597a8c0ae27a11ea1b2b27ad7ee88c59b3e1880bd",),
    "DiffusionTransformerStack.forward": ("646a69ab4b97e866ce9cae33d6fc54bbb862d34ced3d3d2744b189e68287b9aa",),
    "DiffusionModule.forward": ("811ca9604d03fd70c2defbb5eb2e8b0605fae200e9224804303226973f59c199",),
    "AdaLN.forward": ("2365a0ab8c97565094c686043c4e7d46c14b3b9effc10c554c695efbd4b8f680",),
}
MIRRORS = {  # Upstream functions that each hoist mirrors or relies on.
    "dit_bias": ("Attention.forward", "DiffusionTransformerStack.forward", "DiffusionModule.forward"),
    "atom_c": ("AtomEncoder.forward",),
    "atom_pair": ("AtomAttentionStack.forward",),
    "atom_win": ("AtomTransformerStack.forward",),
    "atom_cond": ("AdaLN.forward",),
    "atom_bias": ("Attention.forward",),
    "scond": ("SingleConditioning.forward",),
}
# Attention.forward wrappers that keep upstream's DiT bias sum.
DIT_BIAS_WRAPPERS = ("Attention.forward[atlasfold_opt:atom_sdpa]", "Attention.forward[atlasfold_opt:dit_apb]")
# Attention.forward wrappers that keep upstream's atom-block bias sum.
ATOM_BIAS_WRAPPERS = ("Attention.forward[atlasfold_opt:dit_apb]",)
KNOWN_ATTENTION_WRAPPERS = DIT_BIAS_WRAPPERS
_CUR = threading.local()
_MEMO_FLAG = "_atlasfold_opt_sampler_hoist_memo"


class HoistError(RuntimeError):
    """Raised when a pair bias proxy is used in an unsupported way."""


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV_SWITCH, "1")).strip() not in ("0", "off", "false", "no")


def parse_hoists(text: Optional[str]) -> Tuple[str, ...]:
    """Parse AFO_SAMPLER_HOISTS, dropping hoists whose prerequisites are missing."""
    text = (text or "").strip()
    if not text or text == "all":
        chosen = list(HOISTS)
    else:
        items = [t.strip() for t in text.split(",") if t.strip()]
        neg = [t[1:] for t in items if t.startswith("-")]
        pos = [t for t in items if not t.startswith("-")]
        for t in neg + pos:
            if t not in HOISTS and t != "all":
                raise ValueError(f"{ENV_HOISTS}: unknown hoist {t!r}, expected one of: {', '.join(HOISTS)}")
        chosen = (
            [h for h in HOISTS if h not in neg]
            if (neg and (not pos or pos == ["all"]))
            else [h for h in HOISTS if h in pos and h not in neg]
        )
    return close_deps(chosen)


def close_deps(chosen: Sequence[str]) -> Tuple[str, ...]:
    s = [h for h in HOISTS if h in chosen]
    changed = True
    while changed:
        changed = False
        for h in list(s):
            if any(d not in s for d in NEEDS.get(h, ())):
                s.remove(h)
                changed = True
    return tuple(s)


def _cur():
    return getattr(_CUR, "ro", None)


def _is_add(func) -> bool:
    return getattr(func, "__name__", "") in ("add", "__add__", "__radd__")


class BlockBias:
    """Proxy for one block's pair bias in `attn_bias + pair_bias.to(q.dtype)`.

    This sum, from attention.py L96-97, is computed once and reused. Other torch functions
    raise HoistError.
    """

    __slots__ = (
        "index", "operand", "inplace", "req_dtype", "full", "key", "name", "hits", "folds_inplace", "folds_oop",
    )

    def __init__(self, index: int, operand: torch.Tensor, inplace: bool, name: str):
        self.index, self.operand, self.inplace, self.name = index, operand, inplace, name
        self.req_dtype = None
        self.full = None
        self.key = None
        self.hits = self.folds_inplace = self.folds_oop = 0

    def to(self, *args, **kwargs):
        dtype = kwargs.get("dtype")
        for a in args:
            if isinstance(a, torch.dtype):
                dtype = a
            elif isinstance(a, torch.Tensor):
                dtype = a.dtype
        dev = self.operand.device if self.operand is not None else (self.full.device if self.full is not None else None)
        for a in list(args) + list(kwargs.values()):
            if (
                isinstance(a, (torch.device, str))
                and not isinstance(a, torch.dtype)
                and dev is not None
                and torch.device(a) != dev
            ):
                raise HoistError(f"sampler_hoist.{self.name}: cannot move the pair bias to {a}, it was built on {dev}")
        if dtype is not None:
            self.req_dtype = dtype
        return self

    def fold(self, other: torch.Tensor) -> torch.Tensor:
        if not isinstance(other, torch.Tensor):
            raise HoistError(f"sampler_hoist.{self.name}: `+` with a {type(other).__name__} is not supported")
        key = (tuple(other.shape), other.dtype, other.device)
        if self.full is not None:
            if key != self.key:
                raise HoistError(
                    f"sampler_hoist.{self.name}: mask bias {key} does not match the first call's {self.key}"
                )
            self.hits += 1
            return self.full
        op = self.operand
        if op is None:
            raise HoistError(f"sampler_hoist.{self.name}: the sampling call that built this bias has already returned")
        if (
            other.dim() != op.dim()
            or other.shape[-3] != 1
            or torch.broadcast_shapes(tuple(other.shape), tuple(op.shape)) != tuple(op.shape)
        ):
            raise HoistError(
                f"sampler_hoist.{self.name}: `+` operand {tuple(other.shape)} is not a mask bias for a "
                f"pair bias {tuple(op.shape)}"
            )
        want = self.req_dtype if self.req_dtype is not None else op.dtype
        if self.inplace and op.dtype == want == other.dtype and op.device == other.device:
            full = op.add_(other)  # Bitwise identical to the out-of-place add.
            self.folds_inplace += 1
        else:
            full = other + op.to(want)  # This is upstream's code verbatim, run once.
            self.folds_oop += 1
        self.operand = None
        self.full, self.key = full, key
        return full

    def release(self) -> None:
        """Drop held tensors at the end of the sample call."""
        self.operand = None
        self.full = None

    def __radd__(self, other):
        return self.fold(other)

    __add__ = __radd__

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        alpha = kwargs.pop("alpha", 1)
        if _is_add(func) and len(args) == 2 and not kwargs and alpha == 1:
            a, b = args
            if isinstance(b, BlockBias) and isinstance(a, torch.Tensor):
                return b.fold(a)
            if isinstance(a, BlockBias) and isinstance(b, torch.Tensor):
                return a.fold(b)
        who = next((x for x in list(args) + list(kwargs.values()) if isinstance(x, BlockBias)), None)
        raise HoistError(
            f"sampler_hoist.{getattr(who, 'name', 'bias')}: {getattr(func, '__name__', func)} is not supported on the "
            "hoisted pair bias. Supported: .to(dtype) and addition to a mask bias"
        )

    def __repr__(self):
        return f"BlockBias({self.name}[{self.index}], built={self.full is not None})"


class HoistedPairBias:
    """Stand in for the DiT pair bias [Nblock, B, H, L, L] during one sample call.

    Supports `.unsqueeze(2)` as in diffusion_head.py L170 and `[i]` as in diffusion_transformer.py
    L241. The raw tensor is reachable only through this object, so the in-place add is safe.
    """

    __slots__ = ("raw6", "blocks", "n", "name")

    def __init__(self, raw: torch.Tensor, name: str = "dit_bias"):
        self.raw6 = raw.unsqueeze(2)  # [n, B, 1, H, L, L], the view upstream takes at diffusion_head.py L170.
        self.n = int(raw.shape[0])
        self.blocks: Dict[int, BlockBias] = {}
        self.name = name

    def unsqueeze(self, dim):
        if dim not in (2, -4):
            raise HoistError(f"sampler_hoist.{self.name}: unsqueeze({dim}) is not supported, expected unsqueeze(2)")
        return self

    def __getitem__(self, i):
        if not isinstance(i, int):
            raise HoistError(
                f"sampler_hoist.{self.name}: index {i!r} is not supported, expected an integer block index"
            )
        if i < 0:
            i += self.n
        if not 0 <= i < self.n:
            raise IndexError(i)
        b = self.blocks.get(i)
        if b is None:
            if self.raw6 is None:
                raise HoistError(
                    f"sampler_hoist.{self.name}: the sampling call that built this pair bias has already returned"
                )
            b = self.blocks[i] = BlockBias(i, self.raw6[i], inplace=True, name=self.name)
        return b

    def __len__(self):
        return self.n

    @property
    def hits(self):
        return sum(b.hits for b in self.blocks.values())

    @property
    def folds_inplace(self):
        return sum(b.folds_inplace for b in self.blocks.values())

    @property
    def folds_oop(self):
        return sum(b.folds_oop for b in self.blocks.values())

    @property
    def shape(self):
        return self.raw6.shape

    @property
    def dtype(self):
        return self.raw6.dtype

    @property
    def device(self):
        return self.raw6.device

    def release(self) -> None:
        for b in self.blocks.values():
            b.release()
        self.blocks.clear()
        self.raw6 = None

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        raise HoistError(
            f"sampler_hoist.dit_bias: {getattr(func, '__name__', func)} is not supported on the hoisted pair-bias "
            "stack, only .unsqueeze(2) and [i]"
        )

    def __repr__(self):
        return f"HoistedPairBias(n={self.n}, built={len([b for b in self.blocks.values() if b.full is not None])})"


class AtomBiasSet:
    """Hold one BlockBias per atom block, leaving `pb` unchanged."""

    __slots__ = ("blocks", "name")

    def __init__(self, pb: torch.Tensor, name: str = "atom_bias"):
        self.name = name
        self.blocks = [BlockBias(i, pb[i], inplace=False, name=name) for i in range(int(pb.shape[0]))]

    @property
    def hits(self):
        return sum(b.hits for b in self.blocks)

    @property
    def folds(self):
        return sum(b.folds_oop + b.folds_inplace for b in self.blocks)

    def release(self) -> None:
        for b in self.blocks:
            b.release()
        self.blocks = []


class Roll:
    """Hold the enabled hoists and cached tensors for one DiffusionHead.sample call."""

    def __init__(self, head, hoists: Sequence[str], ledger: Ledger):
        self.head, self.ledger = head, ledger
        self.hoists = set(hoists)
        self.off: Dict[str, str] = {}  # Why each disabled hoist is off for this call.
        self.mods = set()
        self.held: List[object] = []
        self.held_ids = set()
        self.inv_ids = set()
        self.enc: Dict[int, tuple] = {}
        self.astack: Dict[int, SimpleNamespace] = {}
        self.tstack: Dict[int, SimpleNamespace] = {}
        self.memo: Dict[tuple, torch.Tensor] = {}
        self.memo_hits = self.memo_miss = 0
        self.scond = None
        self.scond_hits = 0
        self.pair: Optional[HoistedPairBias] = None
        self.atom_sets: List[AtomBiasSet] = []
        self.relpos_mats = 0
        self.pc_id = self.sc_id = None
        self.closed = False
        self._configure()

    # Disable hoists whose modules do not have the expected structure.
    def _configure(self) -> None:
        import importlib

        A = importlib.import_module(T_ATOM)
        DT = importlib.import_module(T_DT)
        ATT = importlib.import_module(T_ATT)
        H = importlib.import_module(T_HEAD)
        head = self.head
        sm = getattr(head, "score_model", None)
        if not isinstance(sm, H.DiffusionModule):
            for h in list(self.hoists):
                self._off(h, "score_model")
            return
        self.mods = {id(m) for m in sm.modules()}
        pc, sc = getattr(head, "pair_conditioning", None), getattr(head, "single_conditioning", None)
        if isinstance(pc, DT.PairConditioning):
            self.pc_id = id(pc)
            self.mods.add(id(pc))
        else:
            self._off("dit_bias", "pair_conditioning")
        if isinstance(sc, DT.SingleConditioning) and isinstance(getattr(sc, "proj_single_cond", None), torch.nn.Module):
            self.sc_id = id(sc)
            self.mods.add(id(sc))
        else:
            self._off("scond", "single_conditioning")
        att_ok = _attention_forward_known(ATT.Attention, DIT_BIAS_WRAPPERS)
        atom_att_ok = _attention_forward_known(ATT.Attention, ATOM_BIAS_WRAPPERS)
        dts = getattr(sm, "diffusion_transformer", None)
        ok = isinstance(dts, DT.DiffusionTransformerStack) and len(getattr(dts, "blocks", ())) > 0
        if ok:
            for blk in dts.blocks:
                at = getattr(blk, "attention", None)
                ok = (
                    ok
                    and isinstance(at, ATT.SelfAttention)
                    and bool(getattr(at, "use_pair_bias", False))
                    and isinstance(getattr(at, "attn", None), ATT.Attention)
                    and not bool(getattr(at.attn, "use_high_precision", True))
                )
        if not ok:
            self._off("dit_bias", "dit_blocks")
        elif att_ok is not None:
            self._off("dit_bias", att_ok)
        enc, dec = getattr(sm, "atom_encoder", None), getattr(sm, "atom_decoder", None)
        stacks = []
        a_ok = (
            isinstance(enc, A.AtomEncoder)
            and isinstance(getattr(enc, "stack", None), A.AtomAttentionStack)
            and isinstance(dec, A.AtomDecoder)
            and isinstance(getattr(dec, "stack", None), A.AtomAttentionStack)
        )
        if a_ok:
            for st in (enc.stack, dec.stack):
                ts = getattr(st, "stack", None)
                a_ok = (
                    a_ok and isinstance(ts, DT.AtomTransformerStack) and len(getattr(ts, "blocks", ())) == st.num_blocks
                )
                stacks.append(ts)
        if not a_ok:
            for h in ("atom_c", "atom_pair", "atom_win", "atom_cond", "atom_bias"):
                self._off(h, "atom_modules")
        else:
            blocks = [b for ts in stacks for b in ts.blocks]
            NORM = importlib.import_module(T_NORM)
            c_ok = all(
                isinstance(getattr(b, "attention", None), ATT.CrossAttention)
                and b.attention.use_conditioning
                and b.use_conditioning
                and isinstance(getattr(b, "transition", None), DT.ConditionedTransitionBlock)
                and all(
                    isinstance(getattr(o, k, None), NORM.AdaLN)
                    for o, k in ((b.attention, "adaln_a_q"), (b.attention, "adaln_a_k"), (b.transition, "adaln"))
                )
                for b in blocks
            )
            if not c_ok:
                self._off("atom_cond", "atom_blocks")
                self._off("atom_bias", "atom_blocks")
            b_ok = all(
                isinstance(getattr(b, "attention", None), ATT.CrossAttention)
                and b.attention.use_pair_bias
                and not bool(getattr(b.attention.attn, "use_high_precision", True))
                for b in blocks
            )
            if not b_ok:
                self._off("atom_bias", "atom_attention")
            elif atom_att_ok is not None:
                self._off("atom_bias", atom_att_ok)
            if "atom_cond" in self.hoists and not getattr(head, _MEMO_FLAG, False):
                _install_memos(blocks)
                try:
                    object.__setattr__(head, _MEMO_FLAG, True)
                except Exception:  # noqa: BLE001
                    pass
        self.hoists = set(close_deps(list(self.hoists)))

    def _off(self, hoist: str, why: str) -> None:
        """Disable a hoist for this call and count the reason as a fallback."""
        if hoist in self.hoists:
            self.hoists.discard(hoist)
            self.off[hoist] = why
            self.ledger.fallback(f"{hoist}:{why}")

    def hold(self, *objs) -> None:
        for o in objs:
            if o is not None and id(o) not in self.held_ids:
                self.held.append(o)
                self.held_ids.add(id(o))

    def holds(self, *objs) -> bool:
        return all(o is None or id(o) in self.held_ids for o in objs)

    def invariant(self, *objs) -> None:
        self.hold(*objs)
        for o in objs:
            if o is not None:
                self.inv_ids.add(id(o))

    def engaged(self) -> bool:
        return bool(
            self.pair is not None or self.enc or self.astack or self.tstack or self.scond is not None or self.memo
        )

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        led = self.ledger
        led.count("rollouts")
        if self.engaged():
            led.serve(self._shape())
        elif self.hoists:
            led.fallback("no_calls_in_rollout")
        if self.pair is not None:
            led.count("dit_folds", self.pair.folds_inplace)
            led.count("dit_folds_cast", self.pair.folds_oop)
            led.count("dit_hits", self.pair.hits)
        for s in self.atom_sets:
            led.count("atom_bias_folds", s.folds)
            led.count("atom_bias_hits", s.hits)
        led.count("atom_builds", len(self.astack) + len(self.tstack) + len(self.enc))
        led.count("relpos_mats", self.relpos_mats)
        led.count("memo_miss", self.memo_miss)
        led.count("memo_hits", self.memo_hits)
        led.count("scond_hits", self.scond_hits)
        for h, why in self.off.items():
            led.set(f"off_{h}", why)
        # Drop references to the cached tensors.
        if self.pair is not None:
            self.pair.release()
        for s in self.atom_sets:
            s.release()
        self.held.clear()
        self.held_ids.clear()
        self.inv_ids.clear()
        self.enc.clear()
        self.astack.clear()
        self.tstack.clear()
        self.memo.clear()
        self.scond = None
        self.pair = None
        self.atom_sets.clear()
        self.head = None

    def _shape(self) -> str:
        try:
            for st in self.astack.values():
                m = st.atom_mask
                return f"L{int(m.shape[-2])}xB{int(m.shape[0])}"
            if self.pair is not None:
                return f"L{int(self.pair.raw6.shape[-1])}xB{int(self.pair.raw6.shape[1])}"
        except Exception:  # noqa: BLE001
            pass
        return "rollout"


def _attention_forward_known(attention_cls, known=None) -> Optional[str]:
    """Return None if Attention.forward is upstream's with only `known` wrappers, else a reason."""
    known = DIT_BIAS_WRAPPERS if known is None else known
    f = attention_cls.forward
    depth = 0
    while hasattr(f, "__wrapped_stock__") and depth < 8:
        q = getattr(f, "__qualname__", "")
        if q not in known:
            return (
                q[q.find("atlasfold_opt:") + len("atlasfold_opt:") : -1]
                if "atlasfold_opt:" in q
                else "attention_wrapper"
            )
        f = f.__wrapped_stock__
        depth += 1
    try:
        from opt_core.diffusion_loop.source_guard import source_sha256

        if source_sha256(f) not in SOURCE_SHA256["Attention.forward"]:
            return "attention_source"
    except Exception:  # noqa: BLE001
        return "attention_source"
    return None


_MEMO_TAG = "atlasfold_opt:sampler_hoist.atom_cond"


def _memo_forward(mod):
    """Return a forward function that caches the module's output for step-invariant inputs."""

    def forward(x, *args, **kwargs):
        cls_forward = type(mod).forward  # Look up the class forward at call time so later patches compose.
        ro = _cur()
        if (
            ro is None
            or args
            or kwargs
            or "atom_cond" not in ro.hoists
            or not isinstance(x, torch.Tensor)
            or id(x) not in ro.inv_ids
        ):
            return cls_forward(mod, x, *args, **kwargs)
        key = (id(mod), id(x))
        out = ro.memo.get(key)
        if out is None:
            out = cls_forward(mod, x)
            ro.memo[key] = out
            ro.hold(out)
            ro.memo_miss += 1
        else:
            ro.memo_hits += 1
        return out

    forward.__qualname__ = f"{type(mod).__name__}.forward[{_MEMO_TAG}]"
    return forward


def _ada_forward(mod):
    """Run AdaLN.forward (normalization.py L74-76) with its cond branch cached per sample call."""

    def forward(a, cond, *args, **kwargs):
        ro = _cur()
        if (
            ro is None
            or args
            or kwargs
            or "atom_cond" not in ro.hoists
            or not isinstance(cond, torch.Tensor)
            or id(cond) not in ro.inv_ids
        ):
            return type(mod).forward(mod, a, cond, *args, **kwargs)
        key = (id(mod), id(cond))
        sb = ro.memo.get(key)
        # Line 1
        a = mod.layernorm(a)
        if sb is None:
            # Line 2
            c = mod.layernorm_cond(cond)
            # Cache the factors of Line 3 that depend only on cond.
            sb = (mod.sigmoid(mod.linear_g(c)), mod.linear_bias(c))
            ro.memo[key] = sb
            ro.hold(*sb)
            ro.memo_miss += 1
        else:
            ro.memo_hits += 1
        sig, bias = sb
        # Line 3
        a = sig * a + bias
        return a

    forward.__qualname__ = f"AdaLN.forward[{_MEMO_TAG}]"
    return forward


def _install_memos(blocks) -> int:
    """Install caching forwards on each atom block's AdaLNs and gate linears."""
    n = 0
    for b in blocks:
        for ada in (
            getattr(b.attention, "adaln_a_q", None),
            getattr(b.attention, "adaln_a_k", None),
            getattr(b.transition, "adaln", None),
        ):
            if (
                isinstance(ada, torch.nn.Module)
                and "forward" not in ada.__dict__
                and all(hasattr(ada, k) for k in ("layernorm", "layernorm_cond", "linear_g", "sigmoid", "linear_bias"))
            ):
                ada.forward = _ada_forward(ada)
                n += 1
        for m in (getattr(b.attention, "linear_ada_out", None), getattr(b.transition, "linear_g", None)):
            if isinstance(m, torch.nn.Module) and "forward" not in m.__dict__:
                m.forward = _memo_forward(m)
                n += 1
    return n


def remove_memos(module) -> int:
    """Undo _install_memos under `module`."""
    n = 0
    for m in module.modules():
        f = m.__dict__.get("forward")
        if f is not None and _MEMO_TAG in getattr(f, "__qualname__", ""):
            del m.__dict__["forward"]
            n += 1
    for m in module.modules():
        if getattr(m, _MEMO_FLAG, False):
            try:
                object.__delattr__(m, _MEMO_FLAG)
            except Exception:  # noqa: BLE001
                pass
    return n


def make_sample(inner, hoists: Sequence[str], ledger: Ledger):
    def sample(self, *args, **kwargs):
        if not enabled():
            ledger.fallback("disabled")
            ledger.count("rollouts")
            return inner(self, *args, **kwargs)
        if getattr(self, "training", False) or torch.is_grad_enabled():
            ledger.fallback("train")
            ledger.count("rollouts")
            return inner(self, *args, **kwargs)
        ro = Roll(self, hoists, ledger)
        prev = _cur()
        _CUR.ro = ro
        try:
            return inner(self, *args, **kwargs)
        except BaseException:
            ro.hoists.clear()  # Don't report an interrupted call as a fallback to slower code.
            raise
        finally:
            _CUR.ro = prev
            ro.close()

    sample.__qualname__ = "DiffusionHead.sample[atlasfold_opt:sampler_hoist]"
    return sample


def make_pc_forward(prev):
    def forward(self, batch, z):
        out = prev(self, batch, z)
        ro = _cur()
        if ro is None or "dit_bias" not in ro.hoists or id(self) != ro.pc_id or ro.pair is not None:
            return out
        n = len(ro.head.score_model.diffusion_transformer.blocks)
        if not isinstance(out, torch.Tensor) or out.dim() != 5 or int(out.shape[0]) != n:
            ro._off("dit_bias", "pair_bias_shape")
            return out
        ro.pair = HoistedPairBias(out)
        return ro.pair

    forward.__qualname__ = "PairConditioning.forward[atlasfold_opt:sampler_hoist.dit_bias]"
    return forward


def make_sc_forward(prev):
    def forward(self, batch, s, c_noise):
        ro = _cur()
        if ro is None or "scond" not in ro.hoists or id(self) != ro.sc_id:
            return prev(self, batch, s, c_noise)
        aatype = batch["aatype"]
        key = (id(s), id(aatype))
        st = ro.scond
        if st is not None and st[0] == key:
            sp = st[1]
            ro.scond_hits += 1
        else:  # Same as diffusion_transformer.py L105, run once per (s, aatype).
            sp = self.proj_single_cond(torch.cat([s, aatype], dim=-1))
            ro.scond = (key, sp, s, aatype)  # Hold s and aatype so their ids are not reused.
        # Run upstream's diffusion_transformer.py L107-114 per step, verbatim.
        fourier_embed = self.fourier_embed(c_noise)  # [B, N, d_fourier]
        fourier_embed = self.linear_fourier(self.layernorm_fourier(fourier_embed))
        s = sp[:, None, :, :] + fourier_embed[:, :, None, :]  # [B, N, L, c_s]
        for transition in self.transitions:
            s = s + transition(s)
        return s

    forward.__qualname__ = "SingleConditioning.forward[atlasfold_opt:sampler_hoist.scond]"
    return forward


def make_enc_forward(prev):
    def forward(self, batch, r_noisy):
        ro = _cur()
        if ro is None or "atom_c" not in ro.hoists or id(self) not in ro.mods:
            return prev(self, batch, r_noisy)
        st = ro.enc.get(id(self))
        if st is None:  # Lines of atom_attention.py L152-158 that depend only on the batch, run once.
            aatype = batch["aatype"]  # (B, L, 21)
            c = self.embedding_atoms(aatype).unflatten(-1, (14, -1))  # (B, L, 14, C_a)
            c = c.unsqueeze(-4)  # (B, 1, L, 14, C_a)
            mask = batch["atom14_mask"].unsqueeze(1).to(c.dtype)  # (B, 1, L, 14)
            cm = c * mask[..., None]  # (B, 1, L, 14, C_a)
            st = ro.enc[id(self)] = (c, mask, cm)
            ro.invariant(c, mask, cm)
        c, mask, cm = st
        q = c
        q = q + self.linear_in(r_noisy)  # (B, N, L, 14, C_a)
        q = q * mask[..., None]  # (B, N, L, 14, C_a)
        q = self.stack(batch, q, cm)  # (B, N, L, 14, C_a)
        q = q * mask[..., None]
        return q, cm

    forward.__qualname__ = "AtomEncoder.forward[atlasfold_opt:sampler_hoist.atom_c]"
    return forward


def make_astack_forward(prev):
    def forward(self, batch, q, c):
        ro = _cur()
        if ro is None or "atom_pair" not in ro.hoists or id(self) not in ro.mods:
            return prev(self, batch, q, c)
        st = ro.astack.get(id(self))
        if st is None:  # The setup before `self.stack` in atom_attention.py L62-89, computed once per sample call.
            from atlasfold.model.network.misc import LocalAttentionIndex
            import einops

            res_idx = batch["res_idx"].unsqueeze(1)  # (B, 1, L)
            asym_id = batch["asym_id"].unsqueeze(1)  # (B, 1, L)
            seq_mask = batch["seq_mask"].unsqueeze(1)  # (B, 1, L)
            rel_pos = batch["atom_rel_pos"].unsqueeze(1)  # Shape (B, 1, W, Lq, 14, Lk, 14, bins).
            if not isinstance(batch["atom_rel_pos"], torch.Tensor):
                ro.relpos_mats += 1
            atom_mask = batch["atom14_mask"].unsqueeze(1)  # (B, 1, L, 14)
            local_attn_idx = LocalAttentionIndex(res_idx, asym_id, seq_mask, window_size=4, max_r=4)
            W, Lq, Lk = local_attn_idx.W, local_attn_idx.Lq, local_attn_idx.Lk
            assert rel_pos.shape[2:7] == (W, Lq, 14, Lk, 14), (
                f"Expected rel_pos shape (B, 1, {W}, {Lq}, 14, {Lk}, 14), "
                f"but got {rel_pos.shape}."
            )
            p = self.linear_pair_bais(rel_pos)
            del rel_pos
            p = einops.rearrange(
                p, "... q a1 k a2 (n h) -> n ... h q a1 k a2", a1=14, a2=14, n=self.num_blocks, h=self.num_heads
            ).contiguous()
            st = ro.astack[id(self)] = SimpleNamespace(lai=local_attn_idx, p=p, atom_mask=atom_mask)
            ro.invariant(local_attn_idx, p, atom_mask)
        q = self.stack(
            q,  # [B, N, L, 14, C_a]
            mask=st.atom_mask,  # [B, 1, L, 14]
            local_attn_index=st.lai,
            single_cond=c,
            pair_bias=st.p,  # [Nblocks, B, 1, W, Nheads, Lq, 14, Lk, 14]
        )
        return q

    forward.__qualname__ = "AtomAttentionStack.forward[atlasfold_opt:sampler_hoist.atom_pair]"
    return forward


def make_tstack_forward(prev):
    def forward(self, a, mask, local_attn_index, single_cond, pair_bias):
        ro = _cur()
        if (
            ro is None
            or "atom_win" not in ro.hoists
            or id(self) not in ro.mods
            or not ro.holds(mask, local_attn_index, single_cond, pair_bias)
            or local_attn_index is None
        ):
            return prev(self, a, mask, local_attn_index, single_cond, pair_bias)
        import einops

        key = (id(self), id(mask), id(local_attn_index), id(single_cond), id(pair_bias))
        st = ro.tstack.get(id(self))
        if st is not None and st.key != key:
            return prev(self, a, mask, local_attn_index, single_cond, pair_bias)
        if st is None:  # The setup in diffusion_transformer.py L399-424, computed once per sample call.
            attn_mask = local_attn_index.attn_mask  # [*, W, Lq, Lk]
            attn_mask = einops.repeat(attn_mask, "... q k -> ... (q 14) (k 14)")
            mask_k = local_attn_index.to_k(mask, dim=-2)  # [*, W, Lk, 14]
            attn_mask &= einops.rearrange(mask_k, "... w k a -> ... w 1 (k a)", a=14)
            if single_cond is not None:
                single_cond_q, single_cond_k = local_attn_index(single_cond, dim=-3)
                single_cond_q, single_cond_k = map(
                    lambda x: einops.rearrange(x, "... w l a c -> ... w (l a) c", a=14),
                    (single_cond_q, single_cond_k),
                )
            else:
                single_cond_q, single_cond_k = None, None
            pb = (
                einops.rearrange(pair_bias, "n ... h q a1 k a2 -> n ... h (q a1) (k a2)")
                if pair_bias is not None
                else None
            )
            biases = None
            if pb is not None and "atom_bias" in ro.hoists and int(pb.shape[0]) >= len(self.blocks):
                aset = AtomBiasSet(pb)
                ro.atom_sets.append(aset)
                biases = aset.blocks
            st = ro.tstack[id(self)] = SimpleNamespace(
                key=key, attn_mask=attn_mask, cq=single_cond_q, ck=single_cond_k, pb=pb, biases=biases
            )
            ro.invariant(attn_mask, single_cond_q, single_cond_k, pb)
        W, Lq = local_attn_index.W, local_attn_index.Lq
        # Run upstream's diffusion_transformer.py L426-439 per step, verbatim, on cached tensors.
        for i, block in enumerate(self.blocks):
            a_q, a_k = local_attn_index(a, dim=-3)
            a_q, a_k = map(
                lambda x: einops.rearrange(x, "... w l a c -> ... w (l a) c", a=14),
                (a_q, a_k),
            )
            if st.pb is None:
                pair_bias_i = None
            elif st.biases is not None:
                pair_bias_i = st.biases[i]
            else:
                pair_bias_i = st.pb[i]
            a_q = block(a_q, a_k, st.attn_mask, st.cq, st.ck, pair_bias_i)
            a = einops.rearrange(a_q, "... w (q a) c -> ... (w q) a c", q=Lq, w=W, a=14)
        return a

    forward.__qualname__ = "AtomTransformerStack.forward[atlasfold_opt:sampler_hoist.atom_win]"
    return forward


def source_check(hoists: Sequence[str]) -> Tuple[Tuple[str, ...], Dict[str, str], Dict[str, str]]:
    """Check upstream source hashes and return usable hoists, {hoist: reason} and {fn: hash}."""
    import importlib
    from opt_core.diffusion_loop.source_guard import source_sha256

    where = {
        "AtomEncoder.forward": (T_ATOM, "AtomEncoder"),
        "AtomAttentionStack.forward": (T_ATOM, "AtomAttentionStack"),
        "AtomTransformerStack.forward": (T_DT, "AtomTransformerStack"),
        "SingleConditioning.forward": (T_DT, "SingleConditioning"),
        "Attention.forward": (T_ATT, "Attention"),
        "DiffusionTransformerStack.forward": (T_DT, "DiffusionTransformerStack"),
        "DiffusionModule.forward": (T_HEAD, "DiffusionModule"),
        "AdaLN.forward": (T_NORM, "AdaLN"),
    }
    seen: Dict[str, str] = {}
    bad = set()
    for fn, (modname, clsname) in where.items():
        f = getattr(importlib.import_module(modname), clsname).forward
        while hasattr(f, "__wrapped_stock__"):  # Unwrap other optimizations to hash upstream's source.
            f = f.__wrapped_stock__
        try:
            d = source_sha256(f)
        except Exception as e:  # noqa: BLE001
            d = f"unreadable:{type(e).__name__}"
        seen[fn] = d
        if d not in SOURCE_SHA256[fn]:
            bad.add(fn)
    off = {
        h: "source:" + "+".join(sorted(fn for fn in MIRRORS[h] if fn in bad))
        for h in hoists
        if any(fn in bad for fn in MIRRORS[h])
    }
    ok = close_deps([h for h in hoists if h not in off])
    for h in hoists:
        if h not in ok and h not in off:
            off[h] = "needs:" + "+".join(NEEDS.get(h, ()))
    return ok, off, seen


def _line(ledger: Ledger, tag: str, hoists: Sequence[str], off: Dict[str, str]):
    """Return a callable that builds the status line, listing disabled hoists and reasons."""

    def line():
        ev = {}
        offs = dict(off)
        offs.update({k[4:]: v for k, v in ledger.facts().items() if k.startswith("off_")})
        if offs:
            ev["off"] = ",".join(f"{h}:{w}" for h, w in sorted(offs.items()))
        if not enabled():
            ev["switch"] = f"{ENV_SWITCH}=0"
        return ledger.line(tag, **ev)

    return line


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib

    try:
        H = importlib.import_module(T_HEAD)
        A = importlib.import_module(T_ATOM)
        DT = importlib.import_module(T_DT)
    except Exception as e:  # noqa: BLE001
        return Installed("sampler_hoist", False, reason=f"import:{type(e).__name__}")
    try:
        wanted = parse_hoists(os.environ.get(ENV_HOISTS))
    except ValueError as e:
        return Installed("sampler_hoist", False, reason=f"env:{e}")
    hoists, off, seen = source_check(wanted)
    if not hoists:
        return Installed(
            "sampler_hoist",
            False,
            reason="no_hoist:" + ",".join(f"{h}={w}" for h, w in sorted(off.items())),
            facts={"digests": seen},
        )
    ledger = Ledger(NAME, impl=IMPL, origin="kit", expected=EXPECTED)
    for k in (
        "rollouts", "dit_folds", "dit_hits", "atom_builds", "relpos_mats", "memo_hits", "memo_miss", "scond_hits",
    ):
        ledger.set(k, 0)
    ledger.set("hoists", "+".join(hoists))
    head_cls, pc_cls, sc_cls = H.DiffusionHead, DT.PairConditioning, DT.SingleConditioning
    enc_cls, ast_cls, tst_cls = A.AtomEncoder, A.AtomAttentionStack, DT.AtomTransformerStack
    stock = {
        "sample": head_cls.sample,
        "pc": pc_cls.forward,
        "sc": sc_cls.forward,
        "enc": enc_cls.forward,
        "ast": ast_cls.forward,
        "tst": tst_cls.forward,
    }
    rebind(head_cls, "sample", make_sample(stock["sample"], hoists, ledger), stock["sample"])
    if "dit_bias" in hoists:
        rebind(pc_cls, "forward", make_pc_forward(stock["pc"]), stock["pc"])
    if "scond" in hoists:
        rebind(sc_cls, "forward", make_sc_forward(stock["sc"]), stock["sc"])
    if "atom_c" in hoists:
        rebind(enc_cls, "forward", make_enc_forward(stock["enc"]), stock["enc"])
    if "atom_pair" in hoists:
        rebind(ast_cls, "forward", make_astack_forward(stock["ast"]), stock["ast"])
    if "atom_win" in hoists:
        rebind(tst_cls, "forward", make_tstack_forward(stock["tst"]), stock["tst"])

    def restore() -> None:
        for cls_, attr, key in (
            (head_cls, "sample", "sample"),
            (pc_cls, "forward", "pc"),
            (sc_cls, "forward", "sc"),
            (enc_cls, "forward", "enc"),
            (ast_cls, "forward", "ast"),
            (tst_cls, "forward", "tst"),
        ):
            cur = getattr(cls_, attr)
            if getattr(cur, "__wrapped_stock__", None) is stock[key]:
                setattr(cls_, attr, stock[key])

    return Installed(
        "sampler_hoist",
        True,
        lines=[_line(ledger, tag, hoists, off)],
        gates=[size_gated(ledger)],
        facts={"impl": IMPL, "hoists": hoists, "off": off, "digests": seen, "ledger": ledger, "restore": restore},
    )
