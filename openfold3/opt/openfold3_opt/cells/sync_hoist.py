"""Remove host syncs from the OpenFold3 trunk's recycle loop.

This optimization keeps OpenFold3's code and its operands but skips read-backs of values that are
constant across recycles: the MSA depth draw when min equals max, the valid MSA row indices, and the
template comparison when all templates are identical. Cached values last for one `run_trunk` call.
Outputs and RNG state match the unpatched code bitwise. Follows OpenFold3 0.4.x
`projects.of3_all_atom.model.OpenFold3.run_trunk` → `MSAModuleEmbedder.forward` /
`_subsample_all_msa`.
"""

from __future__ import annotations

import atexit
import inspect
import os
import sys
import types
from typing import Any, Dict, Optional, Tuple

from opt_core.of3_scripts import CALL

PREFIX = "[openfold3-opt/sync_hoist]"
ENV = "OPENFOLD3_OPT_SYNC_HOIST"
ENV_PARTS = "OPENFOLD3_OPT_SYNC_HOIST_PARTS"
VALUES = ("1",)
PARTS_ALL: Tuple[str, ...] = ("msa_depth", "msa_rows", "templ")
M_MODEL = "openfold3.projects.of3_all_atom.model"
MODEL_CLASS = "OpenFold3"
M_IE = "openfold3.core.model.feature_embedders.input_embedders"
M_TM = "openfold3.core.model.latent.template_module"
ADDON_MODULE = "of3t_levers"  # Optimization module whose counters show whether all templates are identical.
ADDON_KEYS = ("templ_distinct_hits", "templ_distinct_miss")

# Upstream source lines reimplemented here. The patch is not installed if any are missing.
SOURCE_FORWARD = (
    'batch_dims = batch["msa"].shape[:-3]',
    'batch["has_deletion"].unsqueeze(-1)',
    'batch["deletion_value"].unsqueeze(-1)',
    'msa_mask = batch["msa_mask"]',
    "if self.subsample_main_msa:",
    "elif self.subsample_all_msa:",
    "no_subsampled_all_msa = torch.randint(",
    "low=self.min_subsampled_all_msa,",
    "high=int(self.max_subsampled_all_msa + 1),",
    "size=(1,),",
    "device=msa_feat.device,",
    ").item()",
    "if math.prod(batch_dims) > 1:",
    "no_subsampled_all_msa=no_subsampled_all_msa,",
    "m = self.linear_m(msa_feat)",
    "m = m + self.linear_s_input(s_input).unsqueeze(-3)",
    "return m, msa_mask",
)
SOURCE_SUBSAMPLE = (
    "feat_seq_dim = -3",
    "mask_seq_dim = -2",
    "valid_msa = (msa_mask.sum(dim=mask_seq_dim + 1) > 0).squeeze()",
    "valid_idx = valid_msa.nonzero().squeeze()",
    "invalid_idx = (~valid_msa).nonzero().squeeze()",
    "if valid_idx.numel() >= no_subsampled_all_msa:",
    "permuted_idx = valid_idx[torch.randperm(valid_idx.numel(), device=device)]",
    "selected = permuted_idx[:no_subsampled_all_msa]",
    "take_invalid = no_subsampled_all_msa - valid_idx.numel()",
    "if invalid_idx.numel() > 0:",
    "torch.randperm(invalid_idx.numel(), device=device)",
    "selected = torch.cat([valid_idx, permuted_idx[:take_invalid]], dim=0)",
    "selected = valid_idx",
    "feat_sub = msa_feat.index_select(feat_seq_dim, selected)",
    "mask_sub = msa_mask.index_select(mask_seq_dim, selected)",
)

STATE: Dict[str, Any] = {
    "installed": False,
    "state": "off",
    "reason": "",
    "parts": (),
    "trunk_calls": 0,
    "msa_depth_served": 0,
    "msa_rows_fill": 0,
    "msa_rows_hit": 0,
    "templ_fill": 0,
    "templ_hit": 0,
    "templ_identical": 0,
    "templ_distinct": 0,
    "fallback": {},
    "patched": [],
}
_SCOPE: Dict[str, Any] = {"gen": None, "depth": 0, "rows": None, "templ": {}, "shadowed": set()}


def _log(msg: str) -> None:
    sys.stderr.write(f"{PREFIX} {msg}\n")


def _count(d: dict, k, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    parts(environ)
    return True


def parts(environ=None) -> Tuple[str, ...]:
    """Return the parts enabled by OPENFOLD3_OPT_SYNC_HOIST_PARTS."""
    environ = os.environ if environ is None else environ
    raw = (environ.get(ENV_PARTS) or "").strip().lower()
    if raw in ("", "all"):
        return PARTS_ALL
    if raw == "none":
        return ()
    out = tuple(p.strip() for p in raw.split(",") if p.strip())
    bad = [p for p in out if p not in PARTS_ALL]
    if bad or not out:
        raise ValueError(
            f"{ENV_PARTS}={raw!r}: unknown optimization(s) {bad}, expected all, none or a comma-separated list "
            f"of: {', '.join(PARTS_ALL)}"
        )
    return tuple(p for p in PARTS_ALL if p in out)


def serving() -> bool:
    return STATE["state"] == "on"


def release() -> None:
    """Clear the cached values."""
    _SCOPE["rows"] = None
    _SCOPE["templ"] = {}


def _tkey(t) -> tuple:
    return (t.data_ptr(), tuple(t.shape), t.dtype, str(t.device))


def _addon_stats() -> Optional[dict]:
    m = sys.modules.get(ADDON_MODULE)
    st = getattr(m, "STATS", None) if m is not None else None
    if isinstance(st, dict) and all(k in st for k in ADDON_KEYS):
        return st
    return None


def subsample_rows(msa_feat, msa_mask, no_subsampled_all_msa: int, memo: Optional[dict]):
    """Subsample MSA rows, caching the valid and invalid row indices in `memo`.

    Returns (feat_sub, mask_sub, event), where event is `fill`, `hit` or `nomemo`.

    Reproduces the code of OpenFold3's `_subsample_all_msa`.
    """
    import torch

    feat_seq_dim = -3
    mask_seq_dim = -2
    key = _tkey(msa_mask)
    if memo is not None and memo.get("key") == key and memo.get("mask") is msa_mask:
        valid_idx, invalid_idx, n_valid, n_invalid = (
            memo["valid_idx"],
            memo["invalid_idx"],
            memo["n_valid"],
            memo["n_invalid"],
        )
        event = "hit"
    else:
        valid_msa = (msa_mask.sum(dim=mask_seq_dim + 1) > 0).squeeze()  # [N_msa]
        if valid_msa.ndim == 0:
            valid_msa = valid_msa.unsqueeze(0)
        valid_idx = valid_msa.nonzero().squeeze()
        invalid_idx = (~valid_msa).nonzero().squeeze()
        if valid_idx.ndim == 0:
            valid_idx = valid_idx.unsqueeze(0)
        if invalid_idx.ndim == 0:
            invalid_idx = invalid_idx.unsqueeze(0)
        n_valid, n_invalid = valid_idx.numel(), invalid_idx.numel()
        if memo is not None:
            memo.update(
                key=key,
                mask=msa_mask,
                valid_idx=valid_idx,
                invalid_idx=invalid_idx,
                n_valid=n_valid,
                n_invalid=n_invalid,
            )
            event = "fill"
        else:
            event = "nomemo"
    device = msa_feat.device
    if n_valid >= no_subsampled_all_msa:
        permuted_idx = valid_idx[torch.randperm(n_valid, device=device)]
        selected = permuted_idx[:no_subsampled_all_msa]
    else:
        take_invalid = no_subsampled_all_msa - n_valid
        if n_invalid > 0:
            permuted_idx = invalid_idx[torch.randperm(n_invalid, device=device)]
            selected = torch.cat([valid_idx, permuted_idx[:take_invalid]], dim=0)
        else:
            selected = valid_idx
    feat_sub = msa_feat.index_select(feat_seq_dim, selected)
    mask_sub = msa_mask.index_select(mask_seq_dim, selected)
    return feat_sub, mask_sub, event


def _make_embedder_forward(orig):
    import math

    import torch

    def _fb(why, self, batch, s_input):
        _count(STATE["fallback"], why)
        return orig(self, batch, s_input)

    def forward(self, batch, s_input):
        if not serving():
            return orig(self, batch, s_input)
        if _SCOPE["gen"] is None:
            return _fb("no_scope", self, batch, s_input)
        served = STATE["parts"]
        if "msa_depth" not in served and "msa_rows" not in served:
            return _fb("parts_off:msa", self, batch, s_input)
        if self.subsample_main_msa:
            return _fb("main_msa", self, batch, s_input)
        if not self.subsample_all_msa:
            return _fb("no_subsample", self, batch, s_input)
        batch_dims = batch["msa"].shape[:-3]
        if math.prod(batch_dims) > 1:
            return _fb("batch_gt1", self, batch, s_input)
        # MSA features [*, N_msa, N_token, 34], built with a copy of OpenFold3's code.
        msa_feat = torch.cat(
            [batch["msa"], batch["has_deletion"].unsqueeze(-1), batch["deletion_value"].unsqueeze(-1)], dim=-1
        )
        msa_mask = batch["msa_mask"]
        lo, hi = self.min_subsampled_all_msa, int(self.max_subsampled_all_msa + 1)
        # Always draw so the RNG state advances as in upstream.
        draw = torch.randint(low=lo, high=hi, size=(1,), device=msa_feat.device)
        if "msa_depth" in served and hi - int(lo) == 1:
            no_subsampled_all_msa = int(lo)  # randint(lo, lo + 1) can only return `lo`, so skip the read-back.
            STATE["msa_depth_served"] += 1
        else:
            if "msa_depth" in served:
                _count(STATE["fallback"], "msa_depth_range")
            no_subsampled_all_msa = draw.item()
        memo = _SCOPE["rows"] if "msa_rows" in served else None
        msa_feat, msa_mask, event = subsample_rows(msa_feat, msa_mask, no_subsampled_all_msa, memo)
        if event == "fill":
            STATE["msa_rows_fill"] += 1
        elif event == "hit":
            STATE["msa_rows_hit"] += 1
        # [*, N_seq, N_token, C_m]
        m = self.linear_m(msa_feat)
        m = m + self.linear_s_input(s_input).unsqueeze(-3)
        return m, msa_mask

    forward.__wrapped__ = orig
    forward._of3opt_sync_hoist = True
    return forward


def _make_tps_forward(inst):
    """Build a forward for one TemplatePairStack instance.

    If the first recycle in a `run_trunk` call finds all templates identical, later recycles run
    only template 0 and expand its output.
    """

    def forward(inst, t, mask=None, *a, **k):
        inner = types.MethodType(type(inst).forward, inst)
        if not serving() or _SCOPE["gen"] is None or "templ" not in STATE["parts"] or t.dim() < 5 or t.shape[-4] <= 1:
            return inner(t, mask, *a, **k)
        n_templ = t.shape[-4]
        key = (
            id(inst),
            tuple(t.shape),
            t.dtype,
            str(t.device),
            None if mask is None else (tuple(mask.shape), mask.dtype),
        )
        verdict = _SCOPE["templ"].get(key)
        # On the first call, learn from ADDON_MODULE's counters whether all templates are identical.
        if verdict is None:
            st = _addon_stats()
            if st is None:
                _count(STATE["fallback"], "addon_stats_absent")
                return inner(t, mask, *a, **k)
            h0, m0 = int(st[ADDON_KEYS[0]]), int(st[ADDON_KEYS[1]])
            out = inner(t, mask, *a, **k)
            h1, m1 = int(st[ADDON_KEYS[0]]), int(st[ADDON_KEYS[1]])
            if h1 == h0 + 1 and m1 == m0:
                _SCOPE["templ"][key] = True
                STATE["templ_fill"] += 1
                STATE["templ_identical"] += 1
            elif m1 == m0 + 1 and h1 == h0:
                _SCOPE["templ"][key] = False
                STATE["templ_fill"] += 1
                STATE["templ_distinct"] += 1
            else:
                _count(STATE["fallback"], "addon_verdict_unread")
            return out
        if verdict:
            t0 = t.narrow(-4, 0, 1)
            m = mask if (mask is None or mask.shape[-3] == 1) else mask.narrow(-3, 0, 1)
            out = inner(t0, m, *a, **k)
            STATE["templ_hit"] += 1
            return out.expand(*out.shape[:-4], n_templ, *out.shape[-3:])
        _count(STATE["fallback"], "templ_distinct")
        return inner(t, mask, *a, **k)

    forward._of3opt_sync_hoist = True
    return types.MethodType(forward, inst)


def _shadow_template_stacks(model) -> None:
    """Override `forward` on each TemplatePairStack instance in `model`."""
    import importlib

    try:
        TM = importlib.import_module(M_TM)
    except Exception as e:  # noqa: BLE001
        _count(STATE["fallback"], f"templ_module:{type(e).__name__}")
        return
    n = 0
    for mod in model.modules():
        if isinstance(mod, TM.TemplatePairStack) and not getattr(
            mod.__dict__.get("forward"), "_of3opt_sync_hoist", False
        ):
            mod.forward = _make_tps_forward(mod)
            n += 1
    if n:
        STATE["patched"].append(f"TemplatePairStack.forward@instance x{n}")


def _make_run_trunk(orig):
    def run_trunk(self, *a, **k):
        if not (serving() and CALL.fused):
            return orig(self, *a, **k)
        if "templ" in STATE["parts"] and id(self) not in _SCOPE["shadowed"]:
            _SCOPE["shadowed"].add(id(self))
            _shadow_template_stacks(self)
        outer = _SCOPE["depth"] == 0
        if outer:
            STATE["trunk_calls"] += 1
            _SCOPE["gen"] = STATE["trunk_calls"]
            _SCOPE["rows"] = {}
            _SCOPE["templ"] = {}
        _SCOPE["depth"] += 1
        try:
            return orig(self, *a, **k)
        finally:
            _SCOPE["depth"] -= 1
            if outer:
                _SCOPE["gen"] = None
                release()

    run_trunk.__wrapped__ = orig
    run_trunk._of3opt_sync_hoist = True
    return run_trunk


def census_line() -> str:
    fb = ",".join("%s:%d" % kv for kv in sorted(STATE["fallback"].items())) or "none"
    return (
        f"{PREFIX} LEVER name=sync_hoist state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" parts={','.join(STATE['parts']) or 'none'} trunk_calls={STATE['trunk_calls']} "
        f"msa_depth=served:{STATE['msa_depth_served']} "
        f"msa_rows=fill:{STATE['msa_rows_fill']},hit:{STATE['msa_rows_hit']} "
        f"templ=fill:{STATE['templ_fill']},hit:{STATE['templ_hit']},identical:"
        f"{STATE['templ_identical']},distinct:{STATE['templ_distinct']} fallback={fb}"
    )


def _source_missing(fn, statements) -> list:
    try:
        src = inspect.getsource(fn)
    except Exception as e:  # noqa: BLE001
        return [f"source unreadable: {type(e).__name__}"]
    return [s for s in statements if s not in src]


def install(environ=None) -> dict:
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    STATE["parts"] = parts(environ)
    import importlib

    MD = importlib.import_module(M_MODEL)
    IE = importlib.import_module(M_IE)
    Model = getattr(MD, MODEL_CLASS)
    Emb = IE.MSAModuleEmbedder
    missing = {
        "MSAModuleEmbedder.forward": _source_missing(Emb.forward, SOURCE_FORWARD),
        "MSAModuleEmbedder._subsample_all_msa": _source_missing(Emb._subsample_all_msa, SOURCE_SUBSAMPLE),
    }
    bad = {k: v for k, v in missing.items() if v}
    if bad:
        which = next(iter(bad))
        STATE.update(installed=True, state="refused", reason=f"source_differs:{which}")
        _log(
            f"{which} does not match the code this optimization expects (missing "
            f"{bad[which][:3]}). Falling back to the original code."
        )
    else:
        if not getattr(Emb.forward, "_of3opt_sync_hoist", False):
            Emb.forward = _make_embedder_forward(Emb.forward)
            STATE["patched"].append("MSAModuleEmbedder.forward")
        if not getattr(Model.run_trunk, "_of3opt_sync_hoist", False):
            Model.run_trunk = _make_run_trunk(Model.run_trunk)
            STATE["patched"].append(f"{MODEL_CLASS}.run_trunk")
        STATE.update(installed=True, state="on")
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(
                f"installed: {MODEL_CLASS}.run_trunk skips repeated GPU syncs for MSA subsampling and template checks "
                f"(parts={','.join(STATE['parts']) or 'none'})"
            )
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE
