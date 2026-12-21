"""Optimized forward for the Boltz-2 diffusion token transformer.

The forward reads per-layer pair biases and the mask term from the `boltz_dit_hoist` cache, which
needs `BOLTZ_DIT_HOIST` >= 2. Without that cache, the original forward runs. `BOLTZ_DIT_EXACT`
selects the optimizations:
par: run independent ops on parallel CUDA streams.
mask: skip adding the mask term when the token mask is all ones.
sba: fuse score scaling, bias and mask, with ATen's roundings (x * fp32(1/s), then + bias, then +
mask; FMA contraction off).
smx: also fuse the softmax as a line-by-line replica of ATen's softmax_warp_forward, for 128 < N <=
2048 tokens.
glue: fuse elementwise ops with ATen's per-element op order and roundings.

The smx and glue kernels replicate ATen math sequences and serve only on the capabilities they were
proven on (see `dx_token.PROVEN_CC`).
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

TAG = "boltz2-opt"
SWITCH = "BOLTZ_DIT_EXACT"
WORDS = ("par", "mask", "sba", "smx", "glue")
LEVER_OF = {"par": "dit_par", "mask": "dit_mask", "sba": "dit_sba", "smx": "dit_smx", "glue": "dit_glue"}
LEVERS = tuple(LEVER_OF[w] for w in WORDS)
TUNE = {"n_spath": 1, "prefetch": 1}
EXPECTED = ("no_hoist_cache",)
SMX_DECLARED = ("n_range",)
KIT_SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "forward", "ditexact", "src"))
_STATE: Dict[str, Any] = {
    "applied": [],
    "words": (),
    "installed": 0,
    "install_refused": {},
    "errors": {},
    "tune": {},
    "module": None,
    "hoist": None,
}


def words(environ=None) -> tuple:
    """Return the options in `BOLTZ_DIT_EXACT`, raising ValueError on unknown ones."""
    env = os.environ if environ is None else environ
    raw = [w.strip().lower() for w in (env.get(SWITCH) or "").split(",") if w.strip()]
    bad = [w for w in raw if w not in WORDS]
    if bad:
        raise ValueError(f"{SWITCH}: invalid value(s) {bad}, expected one of {list(WORDS)}")
    return tuple(w for w in WORDS if w in raw)


def requested(environ=None) -> bool:
    try:
        return bool(words(environ))
    except ValueError:
        return True


def _tune(environ=None) -> Dict[str, int]:
    return dict(TUNE)


def _dx():
    """Import dx_token from the kit's source directory."""
    if _STATE["module"] is None:
        if KIT_SRC not in sys.path:
            sys.path.insert(0, KIT_SRC)
        import dx_token  # noqa: E402

        if os.path.dirname(os.path.realpath(dx_token.__file__)) != os.path.realpath(KIT_SRC):
            raise RuntimeError(f"dx_token was imported from {dx_token.__file__}, expected the kit directory {KIT_SRC}")
        _STATE["module"] = dx_token
    return _STATE["module"]


def _hoist():
    return sys.modules.get("boltz_dit_hoist")


def terms(dt, bias, mask, multiplicity):
    """Return the cached per-layer biases, mask term and all-ones flag, or None.

    The all-ones check syncs with the host, so it runs only outside CUDA graph capture.
    """
    H = _hoist()
    if H is None:
        return None
    C = H._active()
    if C is None or int(H.STATS.get("level") or 0) < 2:
        return None
    if bias is not C.t.get(("dt_bias_src", id(dt))):
        return None
    bl = []
    for layer in dt.layers:
        ent = C.t.get(("apb_bias", id(layer.pair_bias_attn)))
        if ent is None:
            return None
        bl.append(ent)
    for _ in bl:
        H._hit("apb_bias")
    maskf = C.t.get(("tok_maskf",))
    if mask is maskf and maskf is not None:
        mterm = C.t.get(("tok_maskterm",))
        H._hit("tok_maskterm")
        key = ("dx_mask_all_ones",)  # Store the cache generation with the flag, since the mask is refreshed in place.
        ent = C.t.get(key)
        flag = ent[1] if (ent is not None and ent[0] == C.gen) else None
        if flag is None and not _capturing():
            flag = bool((maskf == 1).all().item())
            C.t[key] = (C.gen, flag)
    else:
        mterm, flag = None, None
    return bl, mterm, flag


def _capturing() -> bool:
    import torch

    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def apply(spec: Optional[str] = None) -> List[str]:
    """Wrap `DiffusionModule.__init__` to install the optimized forward on supported token transformers."""
    if _STATE["applied"]:
        return list(_STATE["applied"])
    ws = words() if spec is None else tuple(w for w in WORDS if w in [x.strip().lower() for x in str(spec).split(",")])
    if not ws:
        return []
    DX = _dx()
    tune = _tune()
    import boltz.model.modules.diffusionv2 as DM

    orig_init = DM.DiffusionModule.__init__

    def __init__(self, *a, **k):
        orig_init(self, *a, **k)
        why = DX.qualifies(self.token_transformer)
        if why is not None:
            _STATE["install_refused"][why] = _STATE["install_refused"].get(why, 0) + 1
            sys.stderr.write(
                f"[{TAG}] ditexact: token transformer not supported ({why}). Falling back to the original forward.\n"
            )
            return
        DX.install(self.token_transformer, terms, words=ws, n_spath=tune["n_spath"], prefetch=tune["prefetch"])
        _STATE["installed"] += 1

    DM.DiffusionModule.__init__ = __init__
    _STATE.update(applied=[LEVER_OF[w] for w in ws], words=ws, tune=tune)
    sys.stderr.write((line() or "") + "\n")
    return list(_STATE["applied"])


def refused_levers() -> Dict[str, str]:
    DX = _STATE["module"]
    cc = dict((DX.STATS.get("cc_refused") or {}) if DX is not None else {})
    return {LEVER_OF[w]: why for w, why in cc.items() if w in LEVER_OF}


def census() -> Dict[str, Any]:
    DX = _STATE["module"]
    st = dict(DX.STATS) if DX is not None else {}
    st.pop("last", None)
    return {"installed": _STATE["installed"], "install_refused": dict(_STATE["install_refused"]), **st}


IDLE = "idle: no denoiser call reached the optimized token transformer (no prediction was run in this process)"


def verdict() -> Dict[str, Any]:
    """Report whether the requested optimizations ran without unexpected fallbacks."""
    c = census()
    if not _STATE["applied"]:
        return {"ok": False, "idle": False, "reason": "not_applied"}
    if c.get("install_refused"):
        return {"ok": False, "idle": False, "reason": "install_refused:" + ",".join(sorted(c["install_refused"]))}
    if not c.get("installed"):
        return {"ok": False, "idle": False, "reason": "no_token_transformer_built"}
    unexpected = sorted(k for k in (c.get("prev_by") or {}) if k not in EXPECTED)
    if unexpected:
        return {"ok": False, "idle": False, "reason": "class_forward_by:" + ",".join(unexpected)}
    glue_unexpected = {k: v for k, v in (c.get("glue_declined_by") or {}).items()}
    if "glue" in [w for w in _STATE["words"] if w not in (c.get("cc_refused") or {})] and (
        glue_unexpected or any(v != "served" for v in (c.get("glue_bitcmp") or {}).values())
    ):
        return {
            "ok": False,
            "idle": False,
            "reason": "glue:"
            + ",".join(
                sorted(
                    set(
                        list(glue_unexpected.keys())
                        + [k + "=" + v for k, v in (c.get("glue_bitcmp") or {}).items() if v != "served"]
                    )
                )
            ),
        }
    smx_unexpected = {k: v for k, v in (c.get("smx_declined_by") or {}).items() if k not in SMX_DECLARED}
    served_words = [w for w in _STATE["words"] if w not in (c.get("cc_refused") or {})]
    if "smx" in served_words and (smx_unexpected or any(v != "served" for v in (c.get("smx_bitcmp") or {}).values())):
        return {
            "ok": False,
            "idle": False,
            "reason": "smx:"
            + ",".join(
                sorted(
                    set(
                        list(smx_unexpected.keys())
                        + [k + "=" + v for k, v in (c.get("smx_bitcmp") or {}).items() if v != "served"]
                    )
                )
            ),
        }
    if "sba" in _STATE["words"] and (c.get("sba_torch_by") or {}):
        return {"ok": False, "idle": False, "reason": "sba_torch_by:" + ",".join(sorted(c["sba_torch_by"]))}
    calls = int(c.get("calls") or 0)
    if calls == 0:
        return {"ok": True, "idle": True, "reason": IDLE}
    served = calls - int(c.get("calls_prev") or 0)
    if served == 0:
        return {"ok": False, "idle": False, "reason": f"served_none_of:{calls}"}
    if "par" in _STATE["words"] and int(c.get("calls_par") or 0) == 0:
        return {"ok": False, "idle": False, "reason": "par_never_ran"}
    return {"ok": True, "idle": False, "reason": None}


def line() -> Optional[str]:
    if not _STATE["applied"]:
        return None
    c = census()
    return (
        f"[{TAG}] DITEXACT applied={','.join(_STATE['applied'])} words={','.join(_STATE['words'])} "
        f"n_spath={_STATE['tune'].get('n_spath')} prefetch={_STATE['tune'].get('prefetch')} "
        f"installed={c.get('installed')} calls={c.get('calls', 0)} calls_par={c.get('calls_par', 0)} "
        f"mask_skipped={c.get('mask_skipped', 0)} mask_applied={c.get('mask_applied', 0)} "
        f"sba_fused={c.get('sba_fused', 0)} sba_torch_by={c.get('sba_torch_by') or '-'} "
        f"smx_fused={c.get('smx_fused', 0)} smx_bitcmp={c.get('smx_bitcmp') or '-'} "
        f"smx_declined_by={c.get('smx_declined_by') or '-'} "
        f"recip={ {k: v.get('served') for k, v in (c.get('recip') or {}).items()} or '-' } "
        f"glue_fused={c.get('glue_fused', 0)} glue_bitcmp={c.get('glue_bitcmp') or '-'} "
        f"glue_declined_by={c.get('glue_declined_by') or '-'} cc_refused={c.get('cc_refused') or '-'} "
        f"nvrtc_compile_s={c.get('nvrtc_compile_s') or '-'} calls_prev={c.get('calls_prev', 0)} "
        f"prev_by={c.get('prev_by') or '-'} capturing_calls={c.get('capturing_calls', 0)}"
    )


def report() -> Dict[str, Any]:
    refused = refused_levers()
    return {
        "applied": [l for l in _STATE["applied"] if l not in refused],
        "refused": refused,
        "words": list(_STATE["words"]),
        "variant": ",".join(_STATE["words"]),
        "tune": dict(_STATE["tune"]),
        "census": census(),
        "gate": verdict(),
        "line": line(),
        "expected": list(EXPECTED),
    }
