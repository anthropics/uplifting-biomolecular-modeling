"""Skip the template module when `template_mask` is all zero.

With an all-zero mask, the module returns `u_proj(relu(0))`, so only that projection runs. The
Pairformer's dropout random numbers are still generated so the RNG state matches upstream.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

TAG = "boltz2-opt"
NAME = "templ_skip"
SWITCH = "BOLTZ_TEMPL_SKIP"
VARIANTS = ("1",)
LEVERS = ("templ_skip",)
CLASSES = ("TemplateV2Module", "TemplateModule")
_STATE: Dict[str, Any] = {
    "applied": [],
    "patched": [],
    "variant": None,
    "orig": {},
    "census": {"calls": 0, "skipped": 0, "live": 0, "capturing": 0, "no_mask": 0, "errors": 0},
    "shapes": {},
}


def variant(environ=None) -> Optional[str]:
    env = os.environ if environ is None else environ
    v = env.get(SWITCH, "").strip().lower()
    return v if v in VARIANTS else None


def requested(environ=None) -> bool:
    return variant(environ) is not None


def dummy_pass(feats) -> Optional[bool]:
    """Return True if `template_mask` is all zero, or None if it is missing."""
    tm = feats.get("template_mask") if isinstance(feats, dict) else None
    if tm is None:
        return None
    return not bool(tm.any())


# Dropout masks drawn by each layer, even in eval mode, in the order of boltz PairformerNoSeqLayer.forward.
DRAWS_PER_LAYER = ((0, "row"), (1, "row"), (2, "row"), (3, "col"))


def _replay_dropout_draws(module, bt: int, n: int, device) -> int:
    import torch

    layers = getattr(getattr(module, "pairformer", None), "layers", None)
    n_layers = len(layers) if layers is not None else 0
    k = 0
    for _ in range(n_layers):
        for _i, kind in DRAWS_PER_LAYER:
            torch.rand((bt, n, 1, 1) if kind == "row" else (bt, 1, n, 1), dtype=torch.float32, device=device)
            k += 1
    return k


def _elided_update(module, z, template_mask):
    """Return the template update for an all-zero mask without running the Pairformer.

    The computation follows boltz 2.2.1 trunkv2.py TemplateV2Module / TemplateModule.forward.
    """
    import torch

    B, N = int(z.shape[0]), int(z.shape[1])
    T = int(template_mask.shape[1]) if (torch.is_tensor(template_mask) and template_mask.dim() >= 2) else 1
    # Match the output dtype of upstream's `v_norm`, which is float32 under autocast.
    dt_v = torch.float32 if (z.is_cuda and torch.is_autocast_enabled()) else module.u_proj.weight.dtype
    dt_u = torch.promote_types(dt_v, template_mask.dtype) if torch.is_tensor(template_mask) else dt_v
    u = torch.zeros((B, N, int(z.shape[2]), int(module.u_proj.in_features)), dtype=dt_u, device=z.device)
    update = module.u_proj(module.relu(u))
    _replay_dropout_draws(module, B * T, N, z.device)  # Draw last, since a fallback to upstream would draw again.
    return update


def _make_forward(orig):
    import torch

    C = _STATE["census"]

    def forward(self, z, feats, pair_mask, use_kernels: bool = False, *a, **kw):
        C["calls"] += 1
        try:
            # Run upstream during CUDA graph capture, since reading the mask on the host would sync.
            if z.is_cuda and torch.cuda.is_current_stream_capturing():
                C["capturing"] += 1
                return orig(self, z, feats, pair_mask, use_kernels, *a, **kw)
            d = dummy_pass(feats)
        except Exception as e:  # noqa: BLE001
            C["errors"] += 1
            if C["errors"] <= 2:
                sys.stderr.write(
                    f"[{TAG}] {NAME}: failed to check the template mask, {type(e).__name__}: {e}. Running "
                    "the full template module.\n"
                )
            return orig(self, z, feats, pair_mask, use_kernels, *a, **kw)
        if d is None:
            C["no_mask"] += 1
            return orig(self, z, feats, pair_mask, use_kernels, *a, **kw)
        if not d:
            C["live"] += 1
            return orig(self, z, feats, pair_mask, use_kernels, *a, **kw)
        C["skipped"] += 1
        key = "x".join(str(int(n)) for n in z.shape[1:])
        _STATE["shapes"][key] = _STATE["shapes"].get(key, 0) + 1
        try:
            return _elided_update(self, z, feats["template_mask"])
        except torch.OutOfMemoryError:  # The full template module needs more memory still.
            raise
        except Exception as e:  # noqa: BLE001
            C["errors"] += 1
            C["skipped"] -= 1
            if C["errors"] <= 2:
                sys.stderr.write(
                    f"[{TAG}] {NAME}: failed to compute the skipped template update, {type(e).__name__}: {e}. Running "
                    "the full template module.\n"
                )
            return orig(self, z, feats, pair_mask, use_kernels, *a, **kw)

    return forward


def apply(spec: Optional[str] = None) -> List[str]:
    if _STATE["applied"]:
        return list(_STATE["applied"])
    v = variant() if spec is None else (str(spec).strip().lower() if str(spec).strip().lower() in VARIANTS else None)
    if v is None:
        return []
    import boltz.model.modules.trunkv2 as T2

    patched = []
    for cname in CLASSES:
        cls = getattr(T2, cname, None)
        if cls is None or not hasattr(cls, "forward"):
            continue
        orig = cls.forward
        _STATE["orig"][cname] = orig
        cls.forward = _make_forward(orig)
        patched.append(f"{cname}.forward")
    if not patched:
        sys.stderr.write(
            f"[{TAG}] {NAME}: no template module class among {CLASSES} found in boltz.model.modules.trunkv2. "
            "Optimization not installed.\n"
        )
        return []
    _STATE.update(applied=list(LEVERS), patched=patched, variant=v)
    sys.stderr.write(f"[{TAG}] {NAME} APPLIED variant={v} patched={','.join(patched)}\n")
    import atexit

    atexit.register(lambda: sys.stderr.write((line() or "") + "\n"))
    return list(LEVERS)


def census() -> Dict[str, Any]:
    C = dict(_STATE["census"])
    return {**C, "served": C["skipped"], "templated_passes": C["live"], "shapes": dict(_STATE["shapes"])}


def verdict() -> Dict[str, Any]:
    if not _STATE["applied"]:
        return {"ok": False, "idle": False, "reason": "not applied"}
    C = _STATE["census"]
    if C["errors"]:
        return {"ok": False, "idle": False, "reason": f"errors={C['errors']}"}
    if C["calls"] > 0 and C["skipped"] == 0:
        return {
            "ok": True,
            "idle": True,
            "reason": "every call had a template, ran during CUDA graph capture or had no template mask",
        }
    return {"ok": True, "idle": False, "reason": None}


def line() -> Optional[str]:
    if not _STATE["applied"]:
        return None
    C = _STATE["census"]
    g = verdict()
    return (
        f"[{TAG}] LEVER name={NAME} state=on variant={_STATE['variant']} calls={C['calls']} served={C['skipped']} "
        f"templated_passes={C['live']} skipped={C['skipped']} capturing={C['capturing']} no_mask={C['no_mask']} "
        f"errors={C['errors']} idle={g['idle']} gate={'ok' if g['ok'] else 'refused:' + str(g['reason'])}"
    )


def report() -> Dict[str, Any]:
    return {
        "applied": list(_STATE["applied"]),
        "disabled": {},
        "variant": _STATE["variant"],
        "line": line(),
        "census": census(),
        "gate": verdict() if _STATE["applied"] else None,
        "patched": list(_STATE["patched"]),
    }
