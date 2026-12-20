# Parts are from foundry's af3_auxiliary_heads.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): the samples share the first part of
# ConfidenceHead.forward, which can also use a faster layer norm.
"""Compute the confidence head's sample-invariant prologue once per prediction.

The prologue follows `rf3.model.layers.af3_auxiliary_heads.ConfidenceHead.forward`,
af3_auxiliary_heads.py:97-127. Diffusion samples reuse it until `RF3WithConfidence.forward` returns.
The patch is installed only if upstream's source matches `FORWARD_NORM_SHA256`. Without `confln`,
logits are bit-identical to upstream's. `confln` computes the whole-tensor layer norms in a
different summation order.

The hoisted code is upstream's, verbatim.

The per-sample remainder is upstream's code at af3_auxiliary_heads.py:99-102 and 129-218, carried
here verbatim.
"""

import hashlib
import inspect
import sys
import threading
from typing import Callable, Dict, List, Optional

NAME = "confhoist"
LN_NAME = "confln"
LN_EPS = 1e-5  # Default eps of F.layer_norm, which upstream uses.
LN_REQUIRES = f"{LN_NAME} requires {NAME} to be enabled as well"
HEADS_MODULE = "rf3.model.layers.af3_auxiliary_heads"
MODEL_MODULE = "rf3.model.RF3"
# Expected sha256 of the normalized `ConfidenceHead.forward` source, as in af3_auxiliary_heads.py:86-218.
FORWARD_NORM_SHA256 = "cfe7bf1001fad48e7aa57964c15745f58aaeb0b6d97fe839673e376a91d26dc9"
CPU_PROCESS = "no CUDA device in this process (CPU helper), so the confhoist optimization is not applied"
CONFLICT_N_GPU = (
    "the single-GPU confhoist optimization is skipped with n_gpu > 1 (the confidence head runs row-sharded)"
)

STATE: Dict[str, object] = {
    "on": False,
    "armed": False,
    "installed": False,
    "model_wrapped": False,
    "reason": None,
    "refusal": None,
    "calls": 0,
    "prologues": 0,
    "reused": 0,
    "cleared": 0,
    "stale": 0,
    "passthrough": 0,
    "upstream_sha12": None,
    "conflict": None,
    "fastln": False,
    "fastln_calls": 0,
    "fastln_refusal": None,
}
_PREV: Dict[str, object] = {"forward": None, "cls": None, "model_forward": None, "model_cls": None}
_CACHE: Dict[str, object] = {"entry": None}
_LOCK = threading.Lock()


def norm_sha256(src: str) -> str:
    """Return the sha256 of source with lines stripped and blank lines dropped."""
    return hashlib.sha256("\n".join(l.strip() for l in src.splitlines() if l.strip()).encode()).hexdigest()


def upstream_digest(cls) -> Optional[str]:
    fn = getattr(cls, "forward", None)
    for _ in range(8):
        nxt = getattr(fn, "__wrapped_confhoist__", None) or getattr(fn, "__wrapped__", None)
        if nxt is None:
            break
        fn = nxt
    try:
        return norm_sha256(inspect.getsource(fn))
    except (OSError, TypeError):
        return None


def _versions(ts) -> tuple:
    return tuple(int(getattr(t, "_version", 0)) for t in ts)


def _prologue(self, S_inputs_I, S_trunk_I, Z_trunk_II):
    """Compute the part of the confidence head that does not read `X_pred_L`.

    Follows af3_auxiliary_heads.py:97-98, 101, 104-127 verbatim.
    """
    import torch.nn.functional as F
    # stopgrad on S_trunk_I, Z_trunk_II, X_pred_L but not S_inputs_I (4.3.5)
    S_trunk_I = S_trunk_I.detach().float()  # B, L, 384
    Z_trunk_II = Z_trunk_II.detach().float()  # B, L, L, 128
    S_inputs_I = S_inputs_I.detach().float()  # B, L, 384

    if self.layer_norm_along_feature_dimension:
        # do a layer norm on S_trunk_I
        S_trunk_I = F.layer_norm(S_trunk_I, normalized_shape=(S_trunk_I.shape[-1]))
        # do a layer norm on Z_trunk_II
        Z_trunk_II = F.layer_norm(
            Z_trunk_II, normalized_shape=(Z_trunk_II.shape[-1])
        )
        # do a layer norm on S_inputs_I
        S_inputs_I = F.layer_norm(
            S_inputs_I, normalized_shape=(S_inputs_I.shape[-1])
        )
    elif STATE["fastln"]:  # Faster whole-tensor layer norms, enabled by `confln`.
        S_trunk_I = _whole_layer_norm(S_trunk_I)
        Z_trunk_II = _whole_layer_norm(Z_trunk_II)
        S_inputs_I = _whole_layer_norm(S_inputs_I)
    else:
        S_trunk_I = F.layer_norm(S_trunk_I, normalized_shape=(S_trunk_I.shape))
        Z_trunk_II = F.layer_norm(Z_trunk_II, normalized_shape=(Z_trunk_II.shape))
        S_inputs_I = F.layer_norm(S_inputs_I, normalized_shape=(S_inputs_I.shape))

    # embed S_inputs_I twice
    S_inputs_I_right = self.process_s_inputs_right(S_inputs_I)
    S_inputs_I_left = self.process_s_inputs_left(S_inputs_I)
    # add outer product of two linear embeddings of S_inputs_I  to Z_II
    # TODO: check the unsqueezed dimension is the correct one
    Z_trunk_II = Z_trunk_II + (
        S_inputs_I_right.unsqueeze(-2) + S_inputs_I_left.unsqueeze(-3)
    )
    return S_trunk_I, Z_trunk_II


def _whole_layer_norm(x, eps: float = LN_EPS):
    """Apply a whole-tensor layer norm using `torch.var_mean`.

    Matches `F.layer_norm(x, normalized_shape=x.shape)` up to summation order.
    """
    import torch

    var, mean = torch.var_mean(x, correction=0)
    STATE["fastln_calls"] = int(STATE["fastln_calls"]) + 1
    return (x - mean) * torch.rsqrt(var + eps)


def _tail(self, S_trunk_I, Z_trunk_II, X_pred_L, seq, rep_atoms, frame_atom_idxs):
    """Run the per-sample remainder of the confidence head on the prologue's outputs.

    Follows af3_auxiliary_heads.py:99-100, 102, 129-218 verbatim.
    """
    import torch
    import torch.nn.functional as F

    M = sys.modules[HEADS_MODULE]
    discretize_distance_matrix, calc_Cb_distances = M.discretize_distance_matrix, M.calc_Cb_distances
    if X_pred_L is not None:
        X_pred_L = X_pred_L.detach().float()  # B, n_atoms, 3
    seq = seq.detach()

    # embed distances of representative atom from every token
    #    in the pair representation
    # if no coords are input, skip this connection
    if X_pred_L is not None:
        X_pred_rep_I = X_pred_L.index_select(1, rep_atoms)
        dist = torch.cdist(X_pred_rep_I, X_pred_rep_I)
        if not self.use_af3_style_binning_and_final_layer_norms:
            # bins are 3.375 to 20.375 in 1.75 increments according to pseudocode
            dist_one_hot = F.one_hot(
                discretize_distance_matrix(
                    dist, min_distance=3.375, max_distance=20.875, num_bins=10
                ),
                num_classes=11,
            )
        else:
            # published code is 3.25 to 50.75, with 39 bins
            dist_one_hot = F.one_hot(
                discretize_distance_matrix(
                    dist, min_distance=3.25, max_distance=50.75, num_bins=39
                ),
                num_classes=40,
            )

        Z_trunk_II = Z_trunk_II + self.process_pred_distances(dist_one_hot.float())

        if self.use_Cb_distances:
            # embed difference between observed cb and ideal cb positions
            Cb_distances = calc_Cb_distances(
                X_pred_L, seq, rep_atoms, frame_atom_idxs
            )
            Cb_distances_one_hot = F.one_hot(
                discretize_distance_matrix(
                    Cb_distances,
                    min_distance=0.0001,
                    max_distance=0.25,
                    num_bins=24,
                ),
                num_classes=25,
            )
            Cb_logits = self.process_Cb_distances(Cb_distances_one_hot.float())
            # symmetrize the logits
            if self.symmetrize_Cb_logits:
                Cb_logits = Cb_logits[:, None, :, :] + Cb_logits[:, :, None, :]
            else:
                Cb_logits = Cb_logits[:, None, :, :]

            Z_trunk_II = Z_trunk_II + Cb_logits

    if not self.use_af3_style_binning_and_final_layer_norms:
        S_trunk_residual_I = S_trunk_I.clone()
        Z_trunk_residual_II = Z_trunk_II.clone()

    # process with pairformer stack
    for n in range(len(self.pairformer)):
        S_trunk_I, Z_trunk_II = self.pairformer[n](S_trunk_I, Z_trunk_II)

    # despite doing so in their pseudocode, af3's published code does not add the residual back
    if not self.use_af3_style_binning_and_final_layer_norms:
        S_trunk_I = S_trunk_residual_I + S_trunk_I
        Z_trunk_II = Z_trunk_residual_II + Z_trunk_II

        # linearly project for each prediction task
        pde_logits = self.predict_pde(
            Z_trunk_II + Z_trunk_II.transpose(-2, -3)
        )  # BUG: needs to be symmetrized correctly

        pae_logits = self.predict_pae(Z_trunk_II)

        plddt_logits = self.predict_plddt(S_trunk_I)
        exp_resolved_logits = self.predict_exp_resolved(S_trunk_I)

    # af3's published code does not add the residual back and has some additional layernorms before the linear projections
    # they also do the pde slightly differently, adding the transpose after the linear projection
    else:
        left_distance_logits = self.predict_pde(self.layernorm_pde(Z_trunk_II))
        right_distance_logits = left_distance_logits.transpose(-2, -3)
        pde_logits = left_distance_logits + right_distance_logits

        pae_logits = self.predict_pae(self.layernorm_pae(Z_trunk_II))
        plddt_logits = self.predict_plddt(self.layernorm_plddt(S_trunk_I))
        exp_resolved_logits = self.predict_exp_resolved(
            self.layernorm_exp_resolved(S_trunk_I)
        )

    return dict(
        pde_logits=pde_logits,
        pae_logits=pae_logits,
        plddt_logits=plddt_logits,
        exp_resolved_logits=exp_resolved_logits,
    )


def forward(self, S_inputs_I, S_trunk_I, Z_trunk_II, X_pred_L, seq, rep_atoms, frame_atom_idxs=None):
    """Run `ConfidenceHead.forward`, reusing the cached prologue when inputs match.

    Each sample gets a clone of the cached `S_trunk_I`, but the cached pair tensor is shared, so
    `_tail` must not modify it in place.
    """
    prev = _PREV["forward"]
    if (
        not STATE["on"]
        or Z_trunk_II is None
        or not getattr(Z_trunk_II, "is_cuda", False)
        or (X_pred_L is None and self.use_Cb_distances)
    ):
        STATE["passthrough"] = int(STATE["passthrough"]) + 1
        return prev(self, S_inputs_I, S_trunk_I, Z_trunk_II, X_pred_L, seq, rep_atoms, frame_atom_idxs=frame_atom_idxs)
    STATE["calls"] = int(STATE["calls"]) + 1
    key = (self, S_inputs_I, S_trunk_I, Z_trunk_II)
    ver = _versions(key[1:])
    with _LOCK:
        e = _CACHE["entry"]
        hit = e is not None and len(e["key"]) == 4 and all(a is b for a, b in zip(e["key"], key))
        if hit and e["ver"] != ver:  # An input changed in place, so recompute.
            STATE["stale"] = int(STATE["stale"]) + 1
            hit = False
        if hit:
            S_pro, Z_pro = e["out"]
            STATE["reused"] = int(STATE["reused"]) + 1
        else:
            _CACHE["entry"] = None
    if not hit:
        S_pro, Z_pro = _prologue(self, S_inputs_I, S_trunk_I, Z_trunk_II)
        with _LOCK:
            _CACHE["entry"] = {"key": key, "ver": ver, "out": (S_pro, Z_pro)}
        STATE["prologues"] = int(STATE["prologues"]) + 1
    return _tail(self, S_pro.clone(), Z_pro, X_pred_L, seq, rep_atoms, frame_atom_idxs)


forward.__confhoist__ = True


def clear(reason: str = "item") -> bool:
    with _LOCK:
        held = _CACHE["entry"] is not None
        _CACHE["entry"] = None
    if held:
        STATE["cleared"] = int(STATE["cleared"]) + 1
    return held


def _model_forward(self, *a, **k):
    try:
        return _PREV["model_forward"](self, *a, **k)
    finally:
        clear("item")


def _cuda_ok():
    try:
        import torch
    except ImportError:
        return None, "torch is not importable"
    if not torch.cuda.is_available():
        return None, CPU_PROCESS
    return torch, None


def enable(heads_module=None) -> dict:
    if STATE["installed"]:
        STATE["on"] = True
        return describe()
    M = heads_module or sys.modules.get(HEADS_MODULE)
    if M is None:
        try:
            import importlib

            M = importlib.import_module(HEADS_MODULE)
        except Exception as e:  # noqa: BLE001
            STATE.update(
                on=False, reason=f"{HEADS_MODULE} is not importable: {type(e).__name__}: {e}", refusal="upstream_absent"
            )
            return describe()
    cls = getattr(M, "ConfidenceHead", None)
    if cls is None:
        STATE.update(on=False, reason=f"{HEADS_MODULE} has no ConfidenceHead", refusal="upstream_absent")
        return describe()
    torch, why = _cuda_ok()
    if torch is None:
        STATE.update(on=False, reason=why, refusal=None if why == CPU_PROCESS else "no_torch")
        return describe()
    dg = upstream_digest(cls)
    STATE["upstream_sha12"] = (dg or "unreadable")[:12]
    if dg != FORWARD_NORM_SHA256:  # Leave upstream's forward in place if its source differs from the pinned one.
        STATE.update(
            on=False,
            reason=(
                "ConfidenceHead.forward source does not match the supported version (checksum "
                f"{STATE['upstream_sha12']}, expected {FORWARD_NORM_SHA256[:12]}), so the confhoist "
                "optimization is not applied"
            ),
            refusal=f"upstream_bytes:{STATE['upstream_sha12']}",
        )
        return describe()
    _PREV["forward"], _PREV["cls"] = cls.forward, cls
    forward.__wrapped_confhoist__ = cls.forward
    cls.forward = forward
    STATE.update(installed=True, on=True, reason=None, refusal=None)
    wrap_model()
    return describe()


def wrap_model(model_module=None) -> bool:
    """Wrap `RF3WithConfidence.forward` so the prologue cache is dropped after each call."""
    if STATE["model_wrapped"]:
        return True
    M = model_module or sys.modules.get(MODEL_MODULE)
    cls = getattr(M, "RF3WithConfidence", None) if M is not None else None
    if cls is None or not hasattr(cls, "forward"):
        return False
    _PREV["model_forward"], _PREV["model_cls"] = cls.forward, cls
    cls.forward = _model_forward
    STATE["model_wrapped"] = True
    return True


def disable() -> None:
    clear("disable")
    if STATE["installed"] and _PREV["cls"] is not None:
        _PREV["cls"].forward = _PREV["forward"]
    if STATE["model_wrapped"] and _PREV["model_cls"] is not None and _PREV["model_cls"].forward is _model_forward:
        _PREV["model_cls"].forward = _PREV["model_forward"]
    STATE.update(installed=False, on=False, model_wrapped=False)


def decline(kind: str, why: str) -> dict:
    STATE.update(on=False, conflict=kind, reason=why)
    return describe()


def arm(rep: dict, install_watch: Callable) -> dict:
    levers = rep.get("levers") or []
    if LN_NAME in levers and NAME not in levers:
        STATE.update(fastln=False, fastln_refusal=LN_REQUIRES)
        rep[LN_NAME] = describe_ln()
    if NAME not in levers or STATE["armed"]:
        return rep
    STATE["armed"] = True
    STATE["fastln"] = LN_NAME in levers
    if int(rep.get("n_gpu") or 1) > 1:  # With multiple GPUs, a sharded implementation handles `ConfidenceHead.forward`.
        rep[NAME] = decline("n_gpu", CONFLICT_N_GPU)
        if STATE["fastln"]:
            rep[LN_NAME] = describe_ln()
        return rep

    def on_heads(module):
        rep[NAME] = enable(module)

    def on_model(module):
        wrap_model(module)
        rep[NAME] = describe()

    if HEADS_MODULE in sys.modules:
        on_heads(sys.modules[HEADS_MODULE])
    else:
        install_watch(HEADS_MODULE, on_heads, rep)
    if MODEL_MODULE in sys.modules and getattr(sys.modules[MODEL_MODULE], "RF3WithConfidence", None) is not None:
        on_model(sys.modules[MODEL_MODULE])
    else:
        install_watch(MODEL_MODULE, on_model, rep)
    rep[NAME] = describe()
    if STATE["fastln"]:
        rep[LN_NAME] = describe_ln()
    return rep


def describe_ln() -> dict:
    d = describe()
    on = bool(STATE["fastln"]) and d["installed"]
    out = {
        "name": LN_NAME,
        "on": on,
        "calls": int(STATE["fastln_calls"]),
        "refusal": STATE["fastln_refusal"],
        "conflict": d.get("conflict"),
        "impl": __file__,
        "construction": "torch.var_mean(correction=0); (x-mean)*rsqrt(var+eps)",
        "eps": LN_EPS,
    }
    if STATE["fastln_refusal"]:
        out.update(ok=False, reason=f"{LN_NAME}:refused:{STATE['fastln_refusal']}")
    elif d.get("conflict"):
        out.update(ok=True, reason=d.get("reason"))
    else:
        out.update(
            ok=bool(on and d["ok"]), reason=None if (on and d["ok"]) else (d.get("reason") or f"{NAME} was not enabled")
        )
    return out


def describe() -> dict:
    census = {k: int(STATE[k]) for k in ("calls", "prologues", "reused", "cleared", "stale", "passthrough")}
    d = {
        "name": NAME,
        "on": bool(STATE["on"]),
        "installed": bool(STATE["installed"]),
        "model_wrapped": bool(STATE["model_wrapped"]),
        "armed": bool(STATE["armed"]),
        "reason": STATE["reason"],
        "refusal": STATE["refusal"],
        "conflict": STATE["conflict"],
        "upstream_sha12": STATE["upstream_sha12"],
        "pin_sha12": FORWARD_NORM_SHA256[:12],
        "impl": __file__,
        "census": census,
    }
    bad = problems(d)
    d["ok"] = not bad and (d["installed"] or d["conflict"] is not None)
    if bad:
        d["reason"] = "; ".join(bad)
    elif not d["ok"] and not d["reason"]:
        d["reason"] = (
            f"{HEADS_MODULE} was never imported in this process, so the confhoist optimization was not applied"
        )
    return d


def problems(desc: Optional[dict] = None) -> List[str]:
    """Return this optimization's installation and cache errors."""
    d = desc or describe()
    out = []
    if d.get("refusal"):
        out.append(f"{NAME}:refused:{d['refusal']}")
    if d.get("installed") and d["census"]["calls"] and not d.get("model_wrapped"):
        out.append(f"{NAME}:cache_unbounded:model_forward_not_wrapped")
    if d.get("installed") and d["census"]["stale"]:
        out.append(f"{NAME}:stale_operands:{d['census']['stale']}")
    return out


def lever_tokens(desc: Optional[dict] = None) -> List[tuple]:
    d = desc or describe()
    c = d["census"]
    return [
        ("calls", c["calls"]),
        ("prologues", c["prologues"]),
        ("reused", c["reused"]),
        ("cleared", c["cleared"]),
        ("upstream", d.get("upstream_sha12")),
    ]
