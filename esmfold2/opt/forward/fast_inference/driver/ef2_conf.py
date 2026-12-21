"""Run the confidence head once per diffusion sample to save GPU memory.

Outputs are stacked in upstream's batch-major order, as in `_repeat_batch` / `_flatten_sample_axis`.
Results may differ slightly from the batched call because GEMM kernels can differ.
"""

import os
import sys
import threading
import weakref

import torch

ENV = "EF2_CONF_PER_SAMPLE"
CONF_LOGITS_DROPPED = ("pae_logits", "pde_logits")  # Per sample, these are None in fold(), or if very large.
STATS = {
    "calls": 0,
    "per_sample_calls": 0,
    "samples": 0,
    "batched_calls": 0,
    "clones": 0,
    "atom_statics_released_gib": 0.0,
    "logits_dropped": 0,
}
_STATE = {"installed": False, "head": None, "orig": None}


def _frees():
    """Return the names of inputs that `ef2_xl` frees inside `ConfidenceHead.forward`."""
    cfg = getattr(sys.modules.get("ef2_xl"), "_CFG", None)
    try:
        return set(cfg.get("free", ()) if cfg else ())
    except Exception:
        return set()


def _assemble(outs, B, S):
    res = {}
    for k, v0 in outs[0].items():
        if torch.is_tensor(v0) and v0.dim() >= 1 and int(v0.shape[0]) == B:
            res[k] = torch.stack([o[k] for o in outs], dim=1).reshape(B * S, *v0.shape[1:])
        else:
            res[k] = v0
    return res


def _forward_per_sample(
    self, s_inputs, z, x_pred, distogram_atom_idx, token_attention_mask, atom_to_token,
    atom_attention_mask, asym_id, mol_type,
    num_diffusion_samples=1,
    relative_position_encoding=None,
    token_bonds_encoding=None,
):
    cls_forward = type(self).forward
    S = int(num_diffusion_samples)
    STATS["calls"] += 1
    atom = sys.modules.get("ef2_atom")
    if atom is not None and hasattr(atom, "release_statics_if_eager"):
        STATS["atom_statics_released_gib"] = round(
            STATS.get("atom_statics_released_gib", 0.0) + float(atom.release_statics_if_eager("confidence")), 3
        )
    kw = dict(
        distogram_atom_idx=distogram_atom_idx,
        token_attention_mask=token_attention_mask,
        atom_to_token=atom_to_token,
        atom_attention_mask=atom_attention_mask,
        asym_id=asym_id,
        mol_type=mol_type,
    )
    B = int(z.shape[0])
    x4 = None  # x_pred as [B, S, atoms, 3]. Upstream also accepts [B*S, atoms, 3].
    if S > 1:
        if x_pred.dim() == 4 and int(x_pred.shape[0]) == B and int(x_pred.shape[1]) == S:
            x4 = x_pred
        elif x_pred.dim() == 3 and int(x_pred.shape[0]) == B * S:
            x4 = x_pred.reshape(B, S, *x_pred.shape[1:])
    if x4 is None:
        STATS["batched_calls"] += 1
        return cls_forward(
            self,
            s_inputs,
            z,
            x_pred,
            num_diffusion_samples=num_diffusion_samples,
            relative_position_encoding=relative_position_encoding,
            token_bonds_encoding=token_bonds_encoding,
            **kw,
        )
    frees = _frees()
    # A direct call keeps logits of any size that upstream's batched head could fit.
    direct = z.is_cuda and _STATE.get("in_fold") != threading.get_ident()
    room = torch.cuda.get_device_properties(z.device).total_memory / 32 if direct else 0
    outs = []
    for s in range(S):
        last = s == S - 1
        zz, rp, tb = z, relative_position_encoding, token_bonds_encoding
        if not last:  # Copy the inputs that `ef2_xl` frees, since later samples need them.
            if "z" in frees:
                zz = z.clone()
                STATS["clones"] += 1
            if "relpos" in frees:
                if rp is not None:
                    rp = rp.clone()
                    STATS["clones"] += 1
                if tb is not None:
                    tb = tb.clone()
                    STATS["clones"] += 1
        out_s = cls_forward(
            self,
            s_inputs,
            zz,
            x4[:, s : s + 1],
            num_diffusion_samples=1,
            relative_position_encoding=rp,
            token_bonds_encoding=tb,
            **kw,
        )
        for k in CONF_LOGITS_DROPPED:
            if isinstance(out_s, dict) and out_s.get(k) is not None and S * out_s[k].nbytes > room:
                out_s[k] = None
                STATS["logits_dropped"] += 1
        outs.append(out_s)
        del zz, rp, tb, out_s
        STATS["per_sample_calls"] += 1
    STATS["samples"] += S
    return _assemble(outs, B, S)


def enabled_by_env():
    return os.environ.get(ENV, "0") == "1"


def install(model):
    head = getattr(model, "confidence_head", None)
    if head is None:
        return "no confidence_head on the model: nothing patched"
    if _STATE["installed"] and _STATE["head"]() is head:
        return "already installed"
    import types

    _STATE.update(installed=True, head=weakref.ref(head), orig=head.__dict__.get("forward"))
    head.forward = types.MethodType(_forward_per_sample, head)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"[ef2_conf] The confidence head will run on one sample at a time ({ENV}=1). Tensors freed early: "
            f"{sorted(_frees()) or 'none'}",
            flush=True,
        )
    return "installed (instance patch on model.confidence_head)"


def uninstall():
    head = _STATE["head"] and _STATE["head"]()
    if head is not None and _STATE["installed"]:
        if _STATE["orig"] is None:
            head.__dict__.pop("forward", None)
        else:
            head.forward = _STATE["orig"]
    _STATE.update(installed=False, head=None, orig=None)


def describe():
    return {"installed": bool(_STATE["installed"]), "env": os.environ.get(ENV), **STATS}


def stats():
    return dict(STATS)
