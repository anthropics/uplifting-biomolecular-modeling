"""Compute step-invariant atom attention tensors once per diffusion rollout, not per step.

Each atom block's pair bias, and in `full` mode its AdaLN terms, are stored in `_of3opt_atom_inv`
for fused kernels. Entries are valid only while `epoch` equals the sampler's
`_of3opt_rollout_epoch`. `inv_reference` repeats upstream's expression for one entry.
`q_l = c_l + linear_r(r_l)` is evaluated per step as upstream writes it.
"""

from __future__ import annotations

import atexit
import functools
import os
import sys
from typing import Any, Dict, Optional

from .. import of3_users_code
from . import rollout_memo as RM

PREFIX = "[opt_core/of3_sampler.atom_hoist]"
ENV: Optional[str] = None
ENV_MAX_GB: Optional[str] = None
ENV_INV: Optional[str] = None
VALUES = ("1",)
INV_VALUES = ("full", "bias")
MAX_GB_DEFAULT = 1.5
INV_ATTR = "_of3opt_atom_inv"
M_SLAA: Optional[str] = None
M_BLOCK_UTILS: Optional[str] = None  # Module with get_block_indices and get_pair_atom_block_mask.
CONFIGURABLE = ("PREFIX", "ENV", "ENV_MAX_GB", "ENV_INV", "M_SLAA", "M_BLOCK_UTILS")


def configure(**kw) -> None:
    """Set the log prefix, environment variable names and model module paths before install."""
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        globals()[k] = v


STATE: Dict[str, Any] = {
    "installed": False,
    "state": "off",
    "reason": "",
    "outside_calls": 0,
    "errors": {},
    "patched": {},
    "inv_mode": "full",
    "atom_blocks": None,
    "atom_transformers_seen": "",
    "inv": None,
    "first": None,
}
_INV_DICTS = []


def _log(msg: str, once_key=None) -> None:
    if once_key is not None:
        if ("atom_hoist", once_key) in RM._ONCE:
            return
        RM._ONCE.add(("atom_hoist", once_key))
    sys.stderr.write(f"{PREFIX} {msg}\n")


def _count(d: dict, k, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    if not ENV:  # Not configured by a kit adapter.
        return False
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    inv = (environ.get(ENV_INV) or "full").strip().lower()
    if inv not in INV_VALUES:
        raise ValueError(f"{ENV_INV}={inv!r} is not one of {'|'.join(INV_VALUES)}")
    mg = (environ.get(ENV_MAX_GB) or "").strip()
    if mg:
        try:
            if float(mg) < 0:
                raise ValueError
        except ValueError:
            raise ValueError(f"{ENV_MAX_GB}={mg!r} is not a non-negative number of GB") from None
    return True


def serving() -> bool:
    return STATE["state"] == "on"


def _refuse(reason: str) -> None:
    if STATE["state"] == "on":
        STATE["state"] = "refused"
        STATE["reason"] = reason
        _log(f"atom_hoist disabled ({reason}), falling back to the original atom computation")


def _active() -> bool:
    return serving() and RM.active()


def _inv(apb) -> dict:
    d = apb.__dict__.get(INV_ATTR)
    if d is None:
        d = {"epoch": -1}
        apb.__dict__[INV_ATTR] = d
        _INV_DICTS.append(d)
    return d


def _clear_inv() -> None:
    for d in _INV_DICTS:
        d.clear()
        d["epoch"] = -1


def _memo_pair_bias(apb) -> bool:
    """Memoize `apb.linear_z` per rollout."""
    m = apb.linear_z
    if "forward" in m.__dict__:
        return False

    def compute(m, x):
        out = type(m).forward(m, x)  # [.., NB, Q, K, H], where NB is the number of atom windows.
        nd = out.dim()
        # Permute to [.., NB, H, Q, K].
        return (out.permute(*(list(range(nd - 4)) + [nd - 4, nd - 1, nd - 3, nd - 2])).contiguous(),)

    def forward(apb, x, *a, **k):
        m = apb.linear_z
        if a or k or not _active():
            return type(m).forward(m, x, *a, **k)
        st = RM.memo_call("pair_bias", ("pair_bias", id(m), RM.sig(x)), lambda: compute(m, x))[0]
        # Drop the leading dims, assumed to have size 1.
        _inv(apb)["bias"] = st.reshape(-1, *st.shape[-4:])[0] if st.dim() > 4 else st
        nd = st.dim()
        # Upstream's [.., NB, Q, K, H] layout.
        return st.permute(*(list(range(nd - 4)) + [nd - 4, nd - 2, nd - 1, nd - 3]))

    # Bound per instance so that a deep copy of the model uses its own weights.
    m.__dict__["forward"] = functools.partial(forward, apb)
    return True


def _fill_inv(enc, cl, plm) -> None:
    """Store each atom block's pair bias and, in `full` mode, its AdaLN terms for this rollout."""
    targets = enc.__dict__.get("_of3opt_atom_inv_targets") or []
    if not targets:
        return
    A = int(cl.shape[-2])
    ep = RM.epoch()
    for T, blk, apb in targets:
        d = _inv(apb)
        if d["epoch"] == ep and d.get("n_atom") == A:
            continue
        # Called for its side effect: the memoized `linear_z` stores this block's `bias` entry.
        apb.linear_z(T.layer_norm_z(plm))
        if STATE["inv_mode"] == "full":
            mods = {}
            if hasattr(apb, "layer_norm_a_q") and hasattr(apb.layer_norm_a_q, "linear_g"):
                mods["q"] = (apb.layer_norm_a_q, "adaln")
            if hasattr(apb, "layer_norm_a_k") and hasattr(apb.layer_norm_a_k, "linear_g"):
                mods["k"] = (apb.layer_norm_a_k, "adaln")
            if hasattr(apb, "linear_ada_out"):
                mods["ada"] = ((apb.linear_ada_out, apb.sigmoid), "gate")
            tr = getattr(blk, "conditioned_transition", None)
            if tr is not None and hasattr(tr, "layer_norm") and hasattr(tr.layer_norm, "linear_g"):
                mods["trans"] = (tr.layer_norm, "adaln")
                mods["trans_out"] = ((tr.linear_g, tr.sigmoid), "gate")
            outs = {}
            for name, (m, kind) in mods.items():

                def compute(m=m, kind=kind):
                    if kind == "adaln":
                        sn = m.layer_norm_s(cl)
                        return (m.sigmoid(m.linear_g(sn)).reshape(A, -1), m.linear_s(sn).reshape(A, -1))
                    lin, sg = m
                    return (sg(lin(cl)).reshape(A, -1),)

                outs[name] = RM.memo_call("inv:" + name, ("inv:" + name, id(blk), RM.sig(cl)), compute)
            if "q" in outs:
                d["q_gate"], d["q_shift"] = outs["q"]
            if "k" in outs:
                d["k_gate"], d["k_shift"] = outs["k"]
            if "ada" in outs:
                d["ada_gate"] = outs["ada"][0]
            if "trans" in outs:
                d["trans_gate"], d["trans_shift"] = outs["trans"]
            if "trans_out" in outs:
                d["trans_out_gate"] = outs["trans_out"][0]
        d["epoch"] = ep
        d["n_atom"] = A
    if STATE["inv"] is None:
        d0 = _inv(targets[0][2])
        STATE["inv"] = {
            "blocks": len(targets),
            "keys": sorted(k for k in d0 if k not in ("epoch", "n_atom")),
            "shapes": {k: list(v.shape) for k, v in d0.items() if hasattr(v, "shape")},
            "n_atom": A,
        }
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log("%s published on %d atom-attention blocks: %s" % (INV_ATTR, len(targets), STATE["inv"]["shapes"]))


def inv_reference(T, blk, apb, cl, plm, member):
    """Return upstream's value for one `_of3opt_atom_inv` entry, bypassing the caches."""
    A = int(cl.shape[-2])
    if member == "bias":
        z = type(T.layer_norm_z).forward(T.layer_norm_z, plm)
        out = type(apb.linear_z).forward(apb.linear_z, z)  # [.., NB, Q, K, H]
        nd = out.dim()
        out = out.permute(*(list(range(nd - 4)) + [nd - 4, nd - 1, nd - 3, nd - 2])).contiguous()
        return out.reshape(-1, *out.shape[-4:])[0] if out.dim() > 4 else out
    if member in ("q_gate", "q_shift", "k_gate", "k_shift", "trans_gate", "trans_shift"):
        m = {"q": apb.layer_norm_a_q, "k": apb.layer_norm_a_k, "trans": blk.conditioned_transition.layer_norm}[
            member.split("_")[0]
        ]
        sn = m.layer_norm_s(cl)
        return (m.sigmoid(m.linear_g(sn)) if member.endswith("gate") else m.linear_s(sn)).reshape(A, -1)
    if member == "ada_gate":
        return apb.sigmoid(apb.linear_ada_out(cl)).reshape(A, -1)
    if member == "trans_out_gate":
        tr = blk.conditioned_transition
        return tr.sigmoid(tr.linear_g(cl)).reshape(A, -1)
    raise KeyError(member)


def _patch_get_atom_reps(Enc) -> bool:
    if getattr(Enc.get_atom_reps, "_of3opt_atom_hoist", False):
        return False
    orig = Enc.get_atom_reps

    def get_atom_reps(self, batch, rl=None, si_trunk=None, zij_trunk=None):
        if rl is None or not _active() or not hasattr(self, "noisy_position_embedder"):
            if serving() and rl is not None and not RM.inside():
                STATE["outside_calls"] += 1
                of3_users_code.warn()
            return orig(self, batch, rl, si_trunk, zij_trunk)
        key = ("atom_reps", id(self), RM.sig(batch["atom_mask"]), RM.sig(zij_trunk), RM.sig(si_trunk))
        holder = {}

        def compute():
            ql, cl, plm = orig(self, batch, rl, si_trunk, zij_trunk)
            holder["ql"] = ql
            return (cl, plm)

        cl, plm = RM.memo_call("atom_reps", key, compute)
        try:
            _fill_inv(self, cl, plm)
        except Exception as e:  # noqa: BLE001
            from ..oom import is_oom

            if is_oom(e):
                raise
            if RM.graphs_active():
                raise RuntimeError(
                    f"{PREFIX} failed to refresh {INV_ATTR} while CUDA graphs are enabled ({type(e).__name__}: "
                    f"{e}). Run with {ENV} unset."
                ) from e
            _count(STATE["errors"], "inv:%s" % type(e).__name__)
            _log(
                "failed to fill %s: %r. Each block will compute these values itself" % (INV_ATTR, e), once_key="invfail"
            )
        if "ql" in holder:
            return holder["ql"], cl, plm
        if STATE["first"] is None:
            STATE["first"] = "c_l=%s:%s p_lm=%s" % (
                tuple(cl.shape),
                str(cl.dtype).replace("torch.", ""),
                tuple(plm.shape),
            )
        ql = cl + self.noisy_position_embedder.linear_r(rl)  # Upstream's q_l expression on the memoized c_l.
        return ql, cl, plm

    get_atom_reps._of3opt_atom_hoist = True
    get_atom_reps.__wrapped__ = orig
    Enc.get_atom_reps = get_atom_reps
    return True


def _patch_block_utils(mod) -> int:
    """Memoize the block index helpers per rollout."""
    import torch

    n = 0
    for fname in ("get_block_indices", "get_pair_atom_block_mask"):
        fn = getattr(mod, fname, None)
        if fn is None or getattr(fn, "_of3opt_atom_hoist", False):
            continue

        def mk(fn, fname):
            single = fname == "get_pair_atom_block_mask"

            def wrapped(*args, **kwargs):
                if not _active():
                    return fn(*args, **kwargs)
                try:
                    parts = [fname]
                    for v in list(args) + [kwargs[k] for k in sorted(kwargs)]:
                        parts.append(RM.sig(v) if isinstance(v, torch.Tensor) else (type(v).__name__, str(v)))
                    key = tuple(parts) + (tuple(sorted(kwargs)),)
                except Exception as e:  # noqa: BLE001
                    from ..oom import is_oom

                    if is_oom(e):
                        raise
                    _count(STATE["errors"], "key:%s:%s" % (fname, type(e).__name__))
                    return fn(*args, **kwargs)
                return RM.unwrap(RM.memo_call(fname, key, lambda: fn(*args, **kwargs)), single)

            wrapped._of3opt_atom_hoist = True
            wrapped.__wrapped__ = fn
            wrapped.__name__ = fname
            return wrapped

        setattr(mod, fname, mk(fn, fname))
        n += 1
    return n


def _arm_transformers(sampler) -> None:
    """Memoize `layer_norm_z` and each block's `linear_z` in the sampler's two atom transformers."""
    dm = getattr(sampler, "diffusion_module", None)
    if dm is None or getattr(dm, "_of3opt_atom_hoist", False):
        return
    n = 0
    targets = []
    seen = []
    for name in ("atom_attn_enc", "atom_attn_dec"):
        sub = getattr(dm, name, None)
        T = getattr(sub, "atom_transformer", None) if sub is not None else None
        blocks = list(getattr(T, "blocks", []) or []) if T is not None else []
        # Atom transformers are windowed: each block has `n_query` and its own `linear_z`.
        cross = [
            b
            for b in blocks
            if getattr(getattr(b, "attention_pair_bias", None), "n_query", None) is not None
            and hasattr(b.attention_pair_bias, "linear_z")
        ]
        seen.append("%s:%d/%d" % (name, len(cross), len(blocks)))
        if T is None or not cross or len(cross) != len(blocks):
            continue
        if hasattr(T, "layer_norm_z"):
            n += RM.memo_instance_forward(T.layer_norm_z, "lnz_plm", serving)
        for blk in cross:
            apb = blk.attention_pair_bias
            n += _memo_pair_bias(apb)
            targets.append((T, blk, apb))
    STATE["atom_blocks"] = len(targets)
    STATE["atom_transformers_seen"] = ",".join(seen)
    if not targets:
        _count(STATE["errors"], "no_atom_blocks:%s" % ",".join(seen))
    enc = getattr(dm, "atom_attn_enc", None)
    if enc is not None:
        enc.__dict__["_of3opt_atom_inv_targets"] = targets
    dm._of3opt_atom_hoist = True
    STATE["patched"]["atom_transformer_memos"] = n
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log("%d atom-transformer submodules cached (LN_z(p_lm), per-block linear_z) on %d blocks" % (n, len(targets)))


def census_line() -> str:
    return (
        f"{PREFIX} LEVER name=atom_hoist state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" {RM.fields()} outside_calls={STATE['outside_calls']} "
        f"errors={','.join('%s:%d' % kv for kv in sorted(STATE['errors'].items())) or 'none'} "
        f"sites=get_atom_reps:{int(bool(STATE['patched'].get('get_atom_reps')))},block_utils:"
        f"{STATE['patched'].get('block_utils', 0)},atom_memos:{STATE['patched'].get('atom_transformer_memos', 0)} "
        f"atom_blocks={'pending' if STATE['atom_blocks'] is None else STATE['atom_blocks']} "
        f"inv={STATE['inv_mode']}" + (f" first={STATE['first']}" if STATE["first"] else "")
    )


def install(environ=None) -> dict:
    """Install the per-rollout memoization patches if requested. Idempotent."""
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    if not (M_SLAA and M_BLOCK_UTILS):
        raise RuntimeError(
            f"{PREFIX} not configured: the kit adapter must call configure(M_SLAA=, M_BLOCK_UTILS=) before install"
        )
    import importlib

    slaa = importlib.import_module(M_SLAA)
    bu = importlib.import_module(M_BLOCK_UTILS)
    STATE["inv_mode"] = (environ.get(ENV_INV) or "full").strip().lower()
    mg = (environ.get(ENV_MAX_GB) or "").strip()
    RM.set_cap_gb(float(mg) if mg else MAX_GB_DEFAULT)
    STATE["patched"]["get_atom_reps"] = _patch_get_atom_reps(slaa.AtomAttentionEncoder)
    STATE["patched"]["block_utils"] = _patch_block_utils(bu)
    STATE["state"] = "on"
    RM.register_user("atom_hoist", serving, _refuse, on_boundary=_arm_transformers, on_drop=_clear_inv)
    RM.arm_boundary()
    STATE["installed"] = True
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            f"installed: AtomAttentionEncoder.get_atom_reps, {M_BLOCK_UTILS}.get_block_indices / "
            ".get_pair_atom_block_mask and the atom-transformer pair projections are cached per sampling run (cap "
            f"{RM.STATE['cap_gb']:.2f} GB, boundaries {','.join(RM.STATE['boundaries']) or 'pending'}). {INV_ATTR} "
            f"mode {STATE['inv_mode']}"
        )
    atexit.register(
        lambda: (STATE["errors"] or RM.STATE["errors"] or os.environ.get("MODEL_OPT_VERBOSE") == "1")
        and sys.stderr.write(census_line() + "\n")
    )
    return STATE
