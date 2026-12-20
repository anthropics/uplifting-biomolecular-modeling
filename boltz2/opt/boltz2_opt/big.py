"""Memory-saving optimizations for Boltz-2 in `big` mode.

Pair transitions and the diffusion conditioner run in row blocks, dead conditioning outputs are
freed before the confidence module, and the relative position encoding is freed after use and
recomputed later. The conditioner patch follows diffusion_conditioning.py:83-116, and its row blocks
follow encodersv2.PairwiseConditioning.forward.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Optional

PREFIX = "BOLTZ2"
TAG = "boltz2-opt big"
MEMTRACE_VAR = "BOLTZ2_MEMTRACE"
FLASH = "flash"  # BOLTZ_TRIATTN value that selects flash triangle attention.

# Applied in order. relpos_lazy must come after xl_cond or xl_free.
BIG_LEVERS = ("expandable_segments", "xl_trans", "xl_cond", "xl_free", "relpos_lazy")
# Names this module needs from opt_core.mem.
CORE_API = ("register", "apply", "undo", "compose_big", "Ctx", "Applied", "Refused", "RefusalError", "refuse")
# opt_core.mem modules that `big` mode needs.
REQUIRED_PRODUCERS = (
    "opt_core.mem.registry",
    "opt_core.mem.record",
    "opt_core.mem.compose",
    "opt_core.mem.chunk",
    "opt_core.mem.allocator",
)


def missing_producers() -> list:
    """Return the required opt_core.mem modules or names that are missing."""
    import importlib.util

    out = []
    for m in REQUIRED_PRODUCERS:
        try:
            found = importlib.util.find_spec(m) is not None
        except (ModuleNotFoundError, ValueError):
            found = False
        if not found:
            out.append(m)
    if not out:
        from opt_core import mem

        out = [f"opt_core.mem:{n}" for n in CORE_API if not hasattr(mem, n)]
    return out


def core_missing() -> Optional[str]:
    """Return why the installed opt_core can't support this mode, or None."""
    import importlib.util

    try:
        core = importlib.util.find_spec("opt_core")
    except (ModuleNotFoundError, ValueError):
        core = None
    if core is None:
        return "core_missing:opt_core: opt_core cannot be imported. boltz2_opt.big requires opt_core >= 0.4.0"
    missing = missing_producers()
    if missing:
        import opt_core

        return (
            f"producer_missing:{','.join(missing)}: boltz2_opt.big requires opt_core >= 0.4.0 (expected 0.4.1), got "
            f"{getattr(opt_core, '__version__', '?')}"
        )
    return None


LEVERS = BIG_LEVERS
DROP = ("graph_sampler", "dit_hoist")  # Optimizations that this module logs as dropped.


def drops_for(env) -> tuple:
    """Return `DROP`, without `dit_hoist` if BOLTZ_DIT_HOIST enables it."""
    env = env or {}
    return tuple(
        d
        for d in DROP
        if not (
            d == "dit_hoist" and str(env.get("BOLTZ_DIT_HOIST", "")).strip().lower() not in ("", "0", "off", "false")
        )
    )


LINES = {"fast": ("big", BIG_LEVERS)}  # Maps a base mode to (memory mode, optimizations).
# Maps BOLTZ_XL_LEVERS entries to optimization names.
XL_NAMES = {"trans": "xl_trans", "cond": "xl_cond", "free": "xl_free", "relpos": "relpos_lazy"}
DEFAULTS = {"xl_trans": {"rows": 256}, "xl_cond": {"rows": 256, "fp32": 1}}
STATS = {  # Maps report stat names to counter keys.
    "trans_rowchunked_calls": "xl_trans",
    "trans_stock_calls": "xl_trans_stock",
    "cond_rowchunked_calls": "xl_cond",
    "cond_stock_calls": "xl_cond_stock",
    "free_events": "xl_free",
    "free_tensors": "xl_free_tensors",
    "free_bytes": "xl_free_bytes",
    "free_empty": "xl_free_empty",
    "free_registered": "xl_free_registered",
    "free_skipped_aliased": "xl_free_skipped_aliased",
    "relpos_lazy_released": "relpos_lazy",
    "relpos_lazy_bytes": "relpos_lazy_bytes",
    "relpos_lazy_recomputed": "relpos_lazy_recompute",
}

_LOCK = threading.Lock()
_S = {
    "registered": False,
    "record": None,
    "ctx": None,
    "orig": {},
    "settings": {},
    "counts": {},
    "totals": {},
    "pending_free": [],
    "free_log": [],
    "lazy_relpos": None,
    "lazy_bytes": 0,
    "relpos_recompute": False,
    "trunk_rel_pos": None,
    "n_items": 0,
    "unit": None,
    "min_tokens": 0,
    "memtrace": [],
    "memtrace_on": False,
    "mode": None,
    "base": None,
    "row_levers": (),
    "chunk_entries": [],
}


def _mem():
    """Import opt_core.mem lazily."""
    from opt_core import mem

    return mem


def _cnt(key: str, n: int = 1) -> None:
    c = _S["counts"]
    c[key] = c.get(key, 0) + n


def _pair_ok(x) -> bool:
    """Return True for a pair tensor [B, N, N, C] with N >= min_tokens and no grad."""
    import torch

    if (
        not torch.is_tensor(x)
        or x.dim() != 4
        or x.shape[1] != x.shape[2]
        or int(x.shape[1]) < int(_S.get("min_tokens", 0) or 0)
    ):
        return False
    if torch.is_grad_enabled() and x.requires_grad:
        return False
    return True


def _storage_ptr(t) -> Optional[int]:
    try:
        return int(t.untyped_storage().data_ptr())
    except Exception:  # noqa: BLE001
        return None


def _nbytes(t) -> int:
    try:
        return int(t.untyped_storage().nbytes())
    except Exception:  # noqa: BLE001
        return -1


def _chunk_record(lever: str, site: str, exact: str, reason: str, **details) -> None:
    """Record one chunked call for the current predict_step."""
    _S["chunk_entries"].append({"lever": lever, "site": site, "exact": exact, "reason": reason, **details})


# Row-chunked pair Transition (xl_trans).
def _trans_forward(self, x, chunk_size=None):
    if chunk_size is not None or self.training or not _pair_ok(x):
        _cnt("xl_trans_stock")
        return _S["orig"]["Transition.forward"](self, x, chunk_size)
    chunk = _mem().chunk
    orig = _S["orig"]["Transition.forward"]
    out = chunk.pair_transition_chunked(
        x,
        lambda blk: orig(self, blk, None),
        chunk=int(_S["settings"]["xl_trans"]["rows"]),
        record=_chunk_record,
        fp32="refuse",
        row_dim=1,
        lever="xl_trans",
    )
    _cnt("xl_trans")
    return out


def _xl_trans_applies(ctx):
    ctx.require("xl_trans", "transition_cls")
    return None


def _xl_trans_apply(ctx):
    mem = _mem()
    cls = ctx.hook("xl_trans", "transition_cls")
    rows = ctx.setting("xl_trans", "rows", DEFAULTS["xl_trans"]["rows"], cast=int)
    if rows < 1:
        raise mem.RefusalError(mem.refuse("xl_trans", "settings.rows", f"rows must be >= 1, got {rows}"))
    _S["settings"]["xl_trans"] = {"rows": rows}
    _S["orig"]["Transition.forward"] = cls.forward
    cls.forward = _trans_forward

    def undo():
        cls.forward = _S["orig"]["Transition.forward"]

    return mem.Applied(
        "xl_trans", settings={"rows": rows}, sites=("boltz.model.layers.transition.Transition.forward",), undo=undo
    )


# Row-chunked diffusion conditioner (xl_cond).
def _relpos_for_cond(relative_position_encoding, feats):
    """Return the rel-pos encoding, recomputing it if relpos_lazy released it."""
    if _nbytes(relative_position_encoding) != 0:
        return relative_position_encoding
    rp = _S.get("trunk_rel_pos")
    if rp is None:
        raise RuntimeError("relpos_lazy: the trunk's rel_pos module is not available (predict_step was not called)")
    _S["relpos_recompute"] = True
    try:
        out = rp(feats)
    finally:
        _S["relpos_recompute"] = False
    _cnt("relpos_lazy_recompute")
    return out


def _cond_rows(self, s_trunk, z_trunk, relative_position_encoding, feats, rows: int, fp32: bool):
    import torch

    chunk = _mem().chunk
    pc = self.pairwise_conditioner
    rel = _relpos_for_cond(relative_position_encoding, feats)

    def conditioner_rows(blk, i0, i1):  # Run encodersv2.PairwiseConditioning.forward, lines 211-217, on one row block.
        zr = pc.dim_pairwise_init_proj(torch.cat((blk, rel[:, i0:i1]), dim=-1))
        for transition in pc.transitions:
            zr = transition(zr) + zr
        return zr

    z = chunk.chunk_rows(
        conditioner_rows,
        z_trunk,
        1,
        rows,
        exact="bitwise",
        reason="row-local: cat + LayerNorm + Linear + transitions per position",
        record=_chunk_record,
        with_offsets=True,
        lever="xl_cond",
        site="pairwise_conditioner",
    )
    del rel
    # Same as upstream (diffusion_conditioning.py:95-109).
    q, c, p, to_keys = self.atom_encoder(feats=feats, s_trunk=s_trunk, z=z)
    atom_enc_bias = torch.cat([layer(p) for layer in self.atom_enc_proj_z], dim=-1)
    atom_dec_bias = torch.cat([layer(p) for layer in self.atom_dec_proj_z], dim=-1)
    L = len(self.token_trans_proj_z)
    tb = None
    dt = src_dt = None
    Hh = 0
    # Write the per-layer token pair biases into one preallocated tensor.
    for li, layer in enumerate(self.token_trans_proj_z):
        if tb is None:
            probe = layer(z[:, :1])
            Hh = int(probe.shape[-1])
            src_dt = probe.dtype
            dt = torch.float32 if (fp32 and src_dt in (torch.bfloat16, torch.float16)) else src_dt
            tb = torch.empty(tuple(z.shape[:3]) + (L * Hh,), dtype=dt, device=probe.device)
            _S["counts"]["xl_cond_bias_dtype"] = (
                f"{str(dt).replace('torch.', '')} from {str(src_dt).replace('torch.', '')}"
            )
            del probe
        # The denoiser upcasts these values to fp32 anyway.
        fn = layer if dt == src_dt else (lambda blk, layer=layer: layer(blk).to(dt))
        chunk.chunk_rows(
            fn,
            z,
            1,
            rows,
            exact="bitwise",
            reason="row-local: LayerNorm + Linear per position (+ the exact widening cast to the storage dtype)",
            record=_chunk_record,
            out=tb[..., li * Hh : (li + 1) * Hh],
            lever="xl_cond",
            site="token_trans_bias",
        )
    _cnt("xl_cond")
    return q, c, to_keys, atom_enc_bias, atom_dec_bias, tb


def _register_free(outs, protect, extra) -> None:
    import torch

    prot = set()

    def walk(o):
        if torch.is_tensor(o):
            p = _storage_ptr(o)
            if p is not None:
                prot.add(p)
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)

    walk(list(protect))
    cands = []
    for t in list(outs) + list(extra):
        if torch.is_tensor(t) and t.is_cuda:
            p = _storage_ptr(t)
            if p is None or p in prot:
                _cnt("xl_free_skipped_aliased")
                continue
            cands.append(t)
    with _LOCK:
        _S["pending_free"] = cands
    _cnt("xl_free_registered", len(cands))


def _cond_forward(self, s_trunk, z_trunk, relative_position_encoding, feats):
    import torch

    st = _S["settings"].get("xl_cond")
    if st is not None and _pair_ok(z_trunk) and not self.training:
        outs = _cond_rows(self, s_trunk, z_trunk, relative_position_encoding, feats, int(st["rows"]), bool(st["fp32"]))
    else:
        _cnt("xl_cond_stock")
        outs = _S["orig"]["DiffusionConditioning.forward"](
            self, s_trunk, z_trunk, _relpos_for_cond(relative_position_encoding, feats), feats
        )
    if (
        "xl_free" in _S["settings"]
        and torch.is_tensor(z_trunk)
        and z_trunk.is_cuda
        and not self.training
        and not torch.is_grad_enabled()
    ):
        _register_free(outs, protect=(s_trunk, z_trunk, feats), extra=(relative_position_encoding,))
    return outs


def _xl_cond_applies(ctx):
    ctx.require("xl_cond", "cond_cls")
    return None


def _xl_cond_apply(ctx):
    mem = _mem()
    cls = ctx.hook("xl_cond", "cond_cls")
    rows = ctx.setting("xl_cond", "rows", DEFAULTS["xl_cond"]["rows"], cast=int)
    fp32 = ctx.setting("xl_cond", "fp32", DEFAULTS["xl_cond"]["fp32"], cast=int)
    if rows < 1 or fp32 not in (0, 1):
        raise mem.RefusalError(
            mem.refuse("xl_cond", "settings", f"rows must be >= 1 and fp32 0|1, got rows={rows} fp32={fp32}")
        )
    _S["settings"]["xl_cond"] = {"rows": rows, "fp32": fp32}
    _S["orig"]["DiffusionConditioning.forward"] = cls.forward
    cls.forward = _cond_forward

    def undo():
        cls.forward = _S["orig"]["DiffusionConditioning.forward"]

    return mem.Applied(
        "xl_cond",
        settings={"rows": rows, "fp32": fp32},
        sites=("boltz.model.modules.diffusion_conditioning.DiffusionConditioning.forward",),
        undo=undo,
    )


# Free dead conditioning outputs before the confidence module (xl_free).
def _do_free(where: str) -> None:
    with _LOCK:
        pend = list(_S["pending_free"])
        _S["pending_free"] = []
    if not pend:
        _cnt("xl_free_empty")
        return
    nbytes = n = 0
    for t in pend:
        st = t.untyped_storage()
        nb = int(st.nbytes())
        if nb > 0:
            st.resize_(0)
            nbytes += nb
            n += 1
    _cnt("xl_free")
    _cnt("xl_free_tensors", n)
    _cnt("xl_free_bytes", nbytes)
    _S["free_log"].append({"where": where, "tensors": n, "GiB": round(nbytes / 2**30, 3), "unit": _S["unit"]})


def _conf_forward(self, *a, **k):
    _do_free("ConfidenceModule.forward")
    return _S["orig"]["ConfidenceModule.forward"](self, *a, **k)


def _xl_free_applies(ctx):
    ctx.require("xl_free", "confidence_cls", "cond_cls")
    return None


def _xl_free_apply(ctx):
    mem = _mem()
    cls = ctx.hook("xl_free", "confidence_cls")
    _S["settings"]["xl_free"] = {}
    _S["orig"]["ConfidenceModule.forward"] = cls.forward
    cls.forward = _conf_forward
    notes = []
    # The conditioner hook collects the tensors to free, so install it even if xl_cond is off.
    if "xl_cond" not in _S["settings"]:
        cond = ctx.hook("xl_free", "cond_cls")
        _S["orig"].setdefault("DiffusionConditioning.forward", cond.forward)
        cond.forward = _cond_forward
        notes.append("registration hook installed on DiffusionConditioning.forward (xl_cond is not enabled)")

    def undo():
        cls.forward = _S["orig"]["ConfidenceModule.forward"]
        if notes:
            ctx.hook("xl_free", "cond_cls").forward = _S["orig"]["DiffusionConditioning.forward"]

    return mem.Applied(
        "xl_free",
        sites=(
            "boltz.model.modules.confidencev2.ConfidenceModule.forward",
            "boltz.model.modules.diffusion_conditioning.DiffusionConditioning.forward (registration)",
        ),
        notes=notes,
        undo=undo,
    )


# Free the rel-pos encoding after use and recompute it later (relpos_lazy).
def _relpos_forward(self, feats):
    out = _S["orig"]["RelativePositionEncoder.forward"](self, feats)
    if not _S["relpos_recompute"] and _S["unit"] is not None:
        _S["lazy_relpos"] = out  # Freed by the forward hook on the next token_bonds call.
    return out


def _after_token_bonds(module, inputs, output):
    t = _S.get("lazy_relpos")
    if t is None:
        return
    _S["lazy_relpos"] = None
    nb = _nbytes(t)
    if nb > 0:
        t.untyped_storage().resize_(0)
        _S["lazy_bytes"] += nb
        _cnt("relpos_lazy")
        _cnt("relpos_lazy_bytes", nb)


def _install_instance_hooks(model) -> None:
    """Hook token_bonds in the trunk and confidence module to free the rel-pos encoding."""
    for mod in (
        getattr(model, "token_bonds", None),
        getattr(getattr(model, "confidence_module", None), "token_bonds", None),
    ):
        if mod is not None and not getattr(mod, "_big_relpos_hook", False):
            mod.register_forward_hook(_after_token_bonds)
            mod._big_relpos_hook = True


def _relpos_lazy_applies(ctx):
    ctx.require("relpos_lazy", "relpos_cls", "model_cls", "cond_cls")
    if "xl_cond" not in _S["settings"] and "xl_free" not in _S["settings"]:
        return _mem().refuse("relpos_lazy", "lever.xl_cond", "xl_cond or xl_free must be applied before relpos_lazy")
    return None


def _relpos_lazy_apply(ctx):
    mem = _mem()
    cls = ctx.hook("relpos_lazy", "relpos_cls")
    _S["settings"]["relpos_lazy"] = {}
    _S["orig"]["RelativePositionEncoder.forward"] = cls.forward
    cls.forward = _relpos_forward

    def undo():
        cls.forward = _S["orig"]["RelativePositionEncoder.forward"]

    return mem.Applied(
        "relpos_lazy",
        sites=(
            "boltz.model.modules.encodersv2.RelativePositionEncoder.forward",
            "Boltz2.token_bonds (forward hook)",
            "ConfidenceModule.token_bonds (forward hook)",
            "DiffusionConditioning.forward (recompute)",
        ),
        undo=undo,
    )


def _trace(phase: str) -> None:
    if not _S["memtrace_on"]:
        return
    import torch

    if not torch.cuda.is_available():
        return
    _S["memtrace"].append(
        {
            "unit": _S["unit"],
            "phase": phase,
            "allocated_gib": round(torch.cuda.memory_allocated() / 2**30, 3),
            "max_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "reserved_gib": round(torch.cuda.memory_reserved() / 2**30, 3),
            "max_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        }
    )
    torch.cuda.reset_peak_memory_stats()


def _install_memtrace(model) -> None:
    if getattr(model, "_big_memtrace", False):
        return
    model._big_memtrace = True

    def pre(name):
        return lambda m, i: _trace(f"{name}:in")

    def post(name):
        return lambda m, i, o: _trace(f"{name}:out")

    for name in (
        "input_embedder", "rel_pos", "template_module", "msa_module", "pairformer_module", "distogram_module",
        "diffusion_conditioning", "confidence_module",
    ):
        m = getattr(model, name, None)
        if m is not None:
            m.register_forward_pre_hook(pre(name))
            m.register_forward_hook(post(name))
    pf = getattr(model, "pairformer_module", None)
    layers = getattr(pf, "layers", None)
    if layers is not None and len(layers):
        for i in (0, 1, len(layers) - 1):
            layers[i].register_forward_pre_hook(pre(f"pairformer.layer{i}"))
            layers[i].register_forward_hook(post(f"pairformer.layer{i}"))
    sm = getattr(model, "structure_module", None)
    if sm is not None and hasattr(sm, "sample") and not getattr(sm, "_big_memtrace", False):
        orig = sm.sample

        def sample(*a, **k):
            _trace("structure_module.sample:in")
            try:
                return orig(*a, **k)
            finally:
                _trace("structure_module.sample:out")

        sm.sample = sample
        sm._big_memtrace = True


def _close_unit(uid: str) -> None:
    rec = _S["record"]
    counts = _S["counts"]
    for lv in rec.expected:
        if rec.scopes.get(lv) == "process":
            continue  # opt_core.mem records process-wide optimizations itself.
        n = counts.get(lv, 0)
        if n > 0:
            rec.mark(lv, unit=uid, detail=f"calls={n}")
        elif (
            lv == "xl_free"
            and counts.get("xl_free_registered", 0) == 0
            and counts.get("xl_cond", 0) == 0
            and counts.get("xl_cond_stock", 0) == 0
        ):
            rec.skip(lv, "the conditioner did not run for this input (nothing to release)", unit=uid)
        elif lv == "xl_trans" and _S.get("pairfuse"):
            rec.skip(lv, "superseded_by:pairfuse@c128 (pairfuse ran every C=128 pair stack for this input)", unit=uid)
        # Otherwise the optimization didn't run, and the exit check in report() fails.
    summary = _mem().chunk.summary(_S["chunk_entries"]) if _S["chunk_entries"] else None
    rec.units[uid].events.append(
        {"counts": dict(counts), "relpos_lazy_bytes_released": _S["lazy_bytes"], "chunk_summary": summary}
    )
    rec.unit_end(uid)
    tot = _S["totals"]
    for k, v in counts.items():
        if isinstance(v, int):
            tot[k] = tot.get(k, 0) + v
    _S["chunk_entries"] = []
    _S["counts"] = {}
    _S["lazy_bytes"] = 0
    _S["unit"] = None


def _predict_step(self, batch, batch_idx, dataloader_idx=0):
    rec = _S["record"]
    uid = f"predict_step{_S['n_items']}"
    _S["n_items"] += 1
    with _LOCK:
        _S["pending_free"] = []
    _S["lazy_relpos"] = None
    _S["trunk_rel_pos"] = getattr(self, "rel_pos", None)
    if "relpos_lazy" in _S["settings"]:
        _install_instance_hooks(self)
    if _S["memtrace_on"]:
        _install_memtrace(self)
    _S["unit"] = uid
    rec.unit_begin(uid)
    _trace("predict_step:in")
    try:
        return _S["orig"]["Boltz2.predict_step"](self, batch, batch_idx, dataloader_idx)
    finally:
        _trace("predict_step:out")
        _close_unit(uid)


def register_levers() -> None:
    """Register this model's memory optimizations with opt_core.mem (idempotent)."""
    if _S["registered"]:
        return
    reg = _mem().register
    reg(
        "xl_trans",
        family="chunk",
        exact="bitwise",
        applies=_xl_trans_applies,
        preconditions=("hooks.transition_cls",),
        settings=("rows",),
        strategy="F7.chunked_eval",
        exact_reason="the original Transition applied per row block, fp32 inputs not supported",
        description="row-chunked pair Transition (the original forward applied per row block)",
    )(_xl_trans_apply)
    reg(
        "xl_cond",
        family="chunk",
        exact="bitwise",
        applies=_xl_cond_applies,
        preconditions=("hooks.cond_cls",),
        settings=("rows", "fp32"),
        strategy="F7.chunked_eval",
        exact_reason="each row block computed independently, with the 24 pair biases in one tensor (fp32 if FP32=1)",
        description="row-chunked diffusion conditioner; one token pair-bias tensor",
    )(_xl_cond_apply)
    reg(
        "xl_free",
        family="setting",
        exact="bitwise",
        applies=_xl_free_applies,
        preconditions=("hooks.confidence_cls", "hooks.cond_cls"),
        strategy="F7.chunked_eval",
        exact_reason="lifetime only: dead tensors released before the confidence module; no value changes",
        description="release conditioning outputs no longer needed after sampling, before the confidence module",
    )(_xl_free_apply)
    reg(
        "relpos_lazy",
        family="chunk",
        exact="bitwise",
        applies=_relpos_lazy_applies,
        preconditions=("hooks.relpos_cls", "hooks.model_cls", "hooks.cond_cls", "lever.xl_cond"),
        strategy="F7.chunked_eval",
        exact_reason="the encoding is released and later recomputed from feats with identical values",
        description="release the rel-pos encoding after its consumer; recompute it at the conditioner",
    )(_relpos_lazy_apply)
    _S["registered"] = True


def compose(base: str, levers=None, drop=None):
    """Build the `big` configuration on top of a base mode."""
    mem = _mem()
    from opt_core import modes as core_modes
    from . import modes as kit_modes

    if base not in LINES:
        raise ValueError(f"unknown big base {base!r}, expected one of {sorted(LINES)}")
    mode, line_levers = LINES[base]
    levers = tuple(line_levers) if levers is None else tuple(levers)
    stray = [lv for lv in levers if lv not in line_levers]
    if stray:
        raise ValueError(f"optimizations {stray} are not part of mode {mode} ({line_levers})")
    table = core_modes.ModeTable(
        tuple(m for m in kit_modes.MODE_NAMES if m not in {v[0] for v in LINES.values()}), kit_modes.DEFAULT_MODE
    )
    _, line = mem.compose_big(table, base, levers, name=mode, drop=(DROP if drop is None else tuple(drop)))
    return mode, base, line


def row_settings(env) -> Optional[dict]:
    """Read the `big` settings from env, or return None if BOLTZ_XL is not 1."""
    if env.get("BOLTZ_XL", "") != "1":
        return None
    tokens = [n for n in env.get("BOLTZ_XL_LEVERS", "").split(",") if n]
    unknown = [n for n in tokens if n not in XL_NAMES]
    if unknown:
        raise RuntimeError(
            f"big: BOLTZ_XL_LEVERS contains unsupported values {unknown}, expected one of {sorted(XL_NAMES)}"
        )
    attn_base = attention_base(env)
    base = "fast"
    wanted = {XL_NAMES[t] for t in tokens}
    levers = tuple(lv for lv in LINES[base][1] if lv == "expandable_segments" or lv in wanted)
    settings = {k: dict(v) for k, v in DEFAULTS.items()}
    settings["xl_trans"]["rows"] = int(env.get("BOLTZ_XL_TRANS_ROWS", settings["xl_trans"]["rows"]))
    settings["xl_cond"]["rows"] = int(env.get("BOLTZ_XL_COND_ROWS", settings["xl_cond"]["rows"]))
    settings["xl_cond"]["fp32"] = int(env.get("BOLTZ_XL_COND_FP32", settings["xl_cond"]["fp32"]))
    return {
        "base": base,
        "attn_base": attn_base,
        "pairfuse": env.get("BOLTZ_PAIRFUSE", "") not in ("", "off"),
        "tokens": tokens,
        "levers": levers,
        "settings": settings,
        "min_tokens": int(env.get("BOLTZ_XL_MIN_TOKENS", "0") or 0),
    }


ATTN_BASES = ("flash", "pairtrack", "rowpair")  # Pair stack implementations that `big` mode supports.
ROWPAIR_ENV_P = "BOLTZ_TP"  # Environment variable holding the GPU count for the row-sharded trunk.


def attention_base(env) -> str:
    """Return the pair-stack base selected by env: flash, pairtrack or rowpair.

    Raises RuntimeError if env selects both flash and pairtrack, or neither on one GPU.
    """
    flash = env.get("BOLTZ_TRIATTN", "") == FLASH
    # BOLTZ_PAIRFUSE is not required, since it is turned off after an overflow.
    track = all(env.get(k, "") not in ("", "off") for k in ("BOLTZ_PAIRBLOCK", "BOLTZ_TRANSITION"))
    try:
        P = int(str(env.get(ROWPAIR_ENV_P, "1")).strip() or "1")
    except ValueError:
        P = 1
    if P > 1 and not flash and not track:
        return "rowpair"
    if flash and track:
        raise RuntimeError(
            "big: BOLTZ_TRIATTN=flash cannot be combined with the fused pair kernels "
            "(BOLTZ_PAIRBLOCK/BOLTZ_TRANSITION/BOLTZ_PAIRFUSE)"
        )
    if flash:
        return "flash"
    if track:
        return "pairtrack"
    raise RuntimeError(
        "big: big mode requires either flash triangle attention (BOLTZ_TRIATTN=flash) or the fused pair kernels "
        "(BOLTZ_PAIRBLOCK, BOLTZ_TRANSITION and BOLTZ_PAIRFUSE)"
    )


def hooks_from_boltz() -> dict:
    """Return the hook points on the upstream Boltz-2 classes."""
    from boltz.model.layers.transition import Transition
    from boltz.model.models.boltz2 import Boltz2
    from boltz.model.modules.confidencev2 import ConfidenceModule
    from boltz.model.modules.diffusion_conditioning import DiffusionConditioning
    from boltz.model.modules.encodersv2 import RelativePositionEncoder

    return {
        "xl_trans": {"transition_cls": Transition},
        "xl_cond": {"cond_cls": DiffusionConditioning},
        "xl_free": {"confidence_cls": ConfidenceModule, "cond_cls": DiffusionConditioning, "model_cls": Boltz2},
        "relpos_lazy": {"relpos_cls": RelativePositionEncoder, "model_cls": Boltz2, "cond_cls": DiffusionConditioning},
    }


def attach(row: dict, hooks: Optional[dict] = None, environ=None):
    """Apply the optimizations in `row` and patch predict_step to record which ones run.

    Raises opt_core.mem.Refused if an optimization is rejected.
    """
    mem = _mem()
    register_levers()
    env = os.environ if environ is None else environ
    mode, base, line = compose(row["base"], row["levers"], drop=drops_for(os.environ if environ is None else environ))
    hooks = hooks_from_boltz() if hooks is None else hooks
    ctx = mem.Ctx(
        prefix=PREFIX,
        tag=TAG,
        framework="torch",
        hooks=hooks,
        settings=row["settings"],
        environ=env,
        graphs=False,
        extra={
            "mode": mode,
            "base": base,
            "attn_base": row.get("attn_base", "flash"),
            "line": line.describe(),
            "row_tokens": list(row["tokens"]),
            "min_tokens": row["min_tokens"],
        },
    )
    _S.update(
        {
            "mode": mode,
            "base": base,
            "attn_base": row.get("attn_base", "flash"),
            "pairfuse": bool(row.get("pairfuse")),
            "row_levers": tuple(row["levers"]),
            "memtrace_on": str(env.get(MEMTRACE_VAR, "")).strip() in ("1", "true", "on"),
            "settings": {},
            "counts": {},
            "totals": {},
            "min_tokens": row["min_tokens"],
        }
    )
    try:
        rec = mem.apply(line, ctx, strict=True, switches=None, allow_partial=False)
    except mem.Refused as e:
        e.record.mode = mode
        sys.stderr.write(e.record.not_active_line(TAG) + "\n")
        mem.undo(e.record)
        raise
    rec.mode = mode
    _S["record"] = rec
    _S["ctx"] = ctx
    model_cls = hooks["xl_free"]["model_cls"]
    _S["orig"]["Boltz2.predict_step"] = model_cls.predict_step
    model_cls.predict_step = _predict_step
    sys.stderr.write(rec.active_line(TAG, min_tokens=row["min_tokens"]) + "\n")
    for ln in rec.lever_lines(TAG):
        sys.stderr.write(ln + "\n")
    return rec


def apply() -> list:
    """Apply `big` from the environment and return the applied optimization names."""
    if os.environ.get("BOLTZ_XL", "") != "1":
        return []
    missing = core_missing()
    if missing is not None:
        raise ModuleNotFoundError(missing)
    row = row_settings(os.environ)
    rec = attach(row)
    return [a.lever for a in rec.applied]


def report(rc: int = 0) -> dict:
    """Return the exit-time report of applied optimizations, counters and the exit check."""
    rec = _S["record"]
    if rec is None:
        return {
            "applied": [],
            "error": "big mode is not enabled in this process",
            "env": {"PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")},
        }
    environ = _S["ctx"].environ if _S["ctx"] is not None else os.environ
    # Fail the exit check if any predict_step missed an expected optimization.
    verdict = rec.exit_gate(rc, allow_partial=False)
    tot = _S["totals"]
    stats = {k: tot.get(src, 0) for k, src in STATS.items()}
    es = next((a for a in rec.applied if a.lever == "expandable_segments"), None)
    effective = (
        None if es is None else ("pending" if es.verified is None else ("true" if es.verified.get("ok") else "false"))
    )
    return {
        "applied": [a.lever for a in rec.applied],
        "mode": _S["mode"],
        "base": _S["base"],
        "attn_base": _S.get("attn_base", "flash"),
        "row_levers": list(_S["row_levers"]),
        "patched": [s for a in rec.applied for s in a.sites],
        "stats": stats,
        "settings": dict(_S["settings"]),
        "env": {
            "PYTORCH_CUDA_ALLOC_CONF": environ.get("PYTORCH_CUDA_ALLOC_CONF"),
            "alloc_effective": effective,
            MEMTRACE_VAR: environ.get(MEMTRACE_VAR),
        },
        "record": rec.manifest_block(),
        "census": verdict.get("census"),
        "exit": {k: v for k, v in verdict.items() if k != "census"},
        "free_log": list(_S["free_log"]),
        "memtrace": list(_S["memtrace"]) if _S["memtrace_on"] else None,
        "n_units": _S["n_items"],
    }


def reset_for_tests() -> None:
    """Restore patched attributes and clear module state."""
    rec = _S["record"]
    if rec is not None:
        _mem().undo(rec)
    orig = _S["orig"]
    if "Boltz2.predict_step" in orig and _S["ctx"] is not None:
        _S["ctx"].hooks["xl_free"]["model_cls"].predict_step = orig["Boltz2.predict_step"]
    _S.update(
        {
            "record": None,
            "ctx": None,
            "orig": {},
            "settings": {},
            "counts": {},
            "totals": {},
            "pending_free": [],
            "free_log": [],
            "lazy_relpos": None,
            "lazy_bytes": 0,
            "relpos_recompute": False,
            "trunk_rel_pos": None,
            "n_items": 0,
            "unit": None,
            "min_tokens": 0,
            "memtrace": [],
            "memtrace_on": False,
            "mode": None,
            "base": None,
            "row_levers": (),
            "chunk_entries": [],
        }
    )
