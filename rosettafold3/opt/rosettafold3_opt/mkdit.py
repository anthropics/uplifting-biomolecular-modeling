"""Replace RF3's token diffusion transformer with a persistent Triton megakernel.

Each launch runs all 24 blocks for one sample. The pair bias for all blocks, [24, H, I, I] bf16, is
computed once per roll-out. Results are close to upstream's, not bit-identical.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from typing import Optional

from . import _core
from .scripts import as_stock

MIN_I = 400  # Inputs with fewer tokens use upstream's forward.
ADDON = "forward/rf3_mk_dit_addon"
KERNEL_DIR = "mkdit"
KERNEL_FILES = ("mkdit/mk2.py", "mkdit/mkrf3.py")
KERNEL = "mk2"
# Tile configurations by compute capability. Changing one changes the kernel's numerical results, not just its speed.
CONFIGS = {
    (9, 0): {"BMR": 64, "BN": 128, "BK": 64, "BNK": 64, "num_warps": 8, "num_stages": 3, "bms": 16},
    (8, 0): {"BMR": 64, "BN": 128, "BK": 64, "BNK": 64, "num_warps": 8, "num_stages": 3, "bms": 16},
}
MIN_CAPABILITY = min(CONFIGS)
CONFIG = CONFIGS[(9, 0)]
ADAPTER = "fpf_rf3_adapter"

STATE = {
    "on": False, "impl": None, "home": None, "files_sha256": None, "error": None, "gpu": None, "reason": None,
    "config": None, "samples": 0, "hoists": 0, "atom_calls": 0, "objs": 0, "shapes": {},
}
GATE = None
_ORIG = {}
_OBJS = {}


class MkditRefused(RuntimeError):
    """Raised when the megakernel cannot start or handle a call."""


def make_gate(min_tokens: int = MIN_I):
    sg = _core.load("attn.size_gate")
    return sg.SizeGate(name="mkdit", min_tokens=min_tokens)


def addon_home(opt_root: str) -> str:
    return os.path.join(opt_root, ADDON)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_files(opt_root: str) -> dict:
    """Return the sha256 of each bundled kernel file, raising if one is missing."""
    home = addon_home(opt_root)
    out = {}
    for rel in KERNEL_FILES:
        p = os.path.join(home, rel)
        if not os.path.isfile(p):
            raise MkditRefused(f"mkdit: kernel file not found: {p}")
        out[rel] = _sha256(p)
    return out


def _graph_flags():
    try:
        import rf3.graph_flags as GF  # noqa: N812
    except ImportError as e:
        raise MkditRefused(
            f"mkdit: rf3.graph_flags does not import ({type(e).__name__}: {e}). The installed rf3 is "
            "not the patched checkout."
        ) from e
    return GF


def _kernel_module(home: str):
    """Import the bundled megakernel module and check it loaded from the kit's copy."""
    d = os.path.join(home, KERNEL_DIR)
    if d not in sys.path:
        sys.path.insert(0, d)
    try:
        import triton  # noqa: F401
    except ImportError as e:
        raise MkditRefused(f"mkdit: triton does not import ({e}). The megakernel requires Triton.") from e
    try:
        import importlib

        mod = importlib.import_module(KERNEL)
    except Exception as e:
        raise MkditRefused(f"mkdit: {KERNEL} does not import from {d} ({type(e).__name__}: {e})") from e
    impl = os.path.realpath(getattr(mod, "__file__", "") or "")
    if not impl.startswith(os.path.realpath(d) + os.sep):
        raise MkditRefused(f"mkdit: {KERNEL} was loaded from {impl}, expected the bundled copy in {d}")
    if not callable(getattr(mod, "MK2TokenTransformer", None)):
        raise MkditRefused(f"mkdit: {impl} is missing MK2TokenTransformer")
    return mod


def config_for(cc) -> Optional[dict]:
    keys = [k for k in CONFIGS if cc is not None and tuple(cc) >= k]
    return dict(CONFIGS[max(keys)]) if keys else None


def _new_mk(tok):
    mod = sys.modules.get(KERNEL) or _kernel_module(STATE["home"])
    return mod.MK2TokenTransformer(tok, **(STATE.get("config") or CONFIG))


def _cc_tuple(cc):
    if isinstance(cc, (tuple, list)) and len(cc) >= 2:
        return (int(cc[0]), int(cc[1]))
    m = re.match(r"^\s*(\d+)\.(\d+)\s*$", str(cc)) if cc is not None else None
    return (int(m.group(1)), int(m.group(2))) if m else None


def _check_device(t) -> None:
    import torch

    if not t.is_cuda:
        raise MkditRefused(
            f"mkdit: the megakernel requires a CUDA device, got {t.device}. Use --mode exact or --mode off."
        )
    cap = torch.cuda.get_device_capability(t.device)
    if tuple(cap) < MIN_CAPABILITY:
        raise MkditRefused(
            f"mkdit: compute capability {cap[0]}.{cap[1]} is not supported (requires "
            f"{MIN_CAPABILITY[0]}.{MIN_CAPABILITY[1]} or newer). Use --mode exact on this GPU."
        )


def forward(self, A_I, S_I, Z_II, Beta_II):
    """Run the megakernel on supported token calls of at least `MIN_I` tokens.

    `A_I` is [I, C] or [D, I, C], and `Z_II` is shared across the batch.
    """
    if Beta_II is not None:  # Atom transformers (windowed attention) use the original forward.
        STATE["atom_calls"] += 1
        return _ORIG["forward"](self, A_I, S_I, Z_II, Beta_II)
    if A_I.dim() == 2:
        A3 = A_I.unsqueeze(0)
    elif A_I.dim() == 3:
        A3 = A_I
    else:
        STATE["error"] = f"A_I rank {A_I.dim()} shape {tuple(A_I.shape)}: expected [I, C] or [D, I, C]"
        raise MkditRefused("mkdit: " + STATE["error"])
    D, I, _ = (int(s) for s in A3.shape)
    if I >= MIN_I and not all(
        block.no_residual_connection_between_attention_and_transition for block in getattr(self, "blocks", ())
    ):
        as_stock(
            "the diffusion kernel does not support this checkpoint's layer order, so the original code runs that part",
            "This is slower.",
        )
        return _ORIG["forward"](self, A_I, S_I, Z_II, Beta_II)
    if not GATE.decide(I).served:
        return _ORIG["forward"](self, A_I, S_I, Z_II, Beta_II)
    try:  # Record any error before re-raising.
        _check_device(A_I)
        if S_I.dim() == 2:
            S3 = S_I.unsqueeze(0).expand(D, -1, -1)
        elif S_I.dim() == 3 and int(S_I.shape[0]) in (1, D):
            S3 = S_I if int(S_I.shape[0]) == D else S_I.expand(D, -1, -1)
        else:
            raise MkditRefused(
                f"mkdit: S_I shape {tuple(S_I.shape)} does not match A_I {tuple(A_I.shape)}: expected [I, Cs], "
                "[1, I, Cs] or [D, I, Cs]"
            )
        import torch

        GF = sys.modules.get("rf3.graph_flags") or _graph_flags()
        mk = _OBJS.get(id(self))
        if mk is None:
            mk = _new_mk(self)
            _OBJS[id(self)] = mk
            STATE["objs"] += 1

        def _hoist():  # Pair bias of every block: [24, H, I, I] bf16.
            STATE["hoists"] += 1
            mk._buf2.clear()  # Drop buffers cached for earlier sequence lengths.
            return mk.hoist(Z_II)

        Bt = GF.hoist_get((id(self), "mkdit_pair_bias"), _hoist)
        mk.Bt = Bt
        mk.I = int(Bt.shape[-1])
        if mk.I != I:
            raise MkditRefused(f"mkdit: the cached pair bias is for I={mk.I}, but this call has I={I}")
        outs = [mk.forward(A3[d], S3[d]) for d in range(D)]  # One launch per sample.
        mk.Bt = None  # Don't keep the bias alive after the roll-out.
        out = torch.stack(outs, 0) if A_I.dim() == 3 else outs[0]
    except BaseException as exc:
        STATE["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        raise
    STATE["samples"] += D
    key = f"D{D}_I{I}"
    STATE["shapes"][key] = STATE["shapes"].get(key, 0) + 1
    return out


def enable(opt_root: Optional[str] = None, gpu: Optional[dict] = None) -> dict:
    """Install the megakernel forward, raising MkditRefused if it cannot run.

    Does not initialize CUDA. The GPU is probed with nvidia-smi.
    """
    global GATE
    if STATE["on"]:
        return describe()
    from . import dtk as _dtk
    from . import stack as _stack

    root = opt_root or _stack.opt_root()
    g = gpu if gpu is not None else _stack.gpu_info()
    if not g or not g.get("name"):
        raise MkditRefused(
            "mkdit: no CUDA GPU found (nvidia-smi). Use --mode off to run the original RoseTTAFold3 CLI."
        )
    cc = _cc_tuple(g.get("cc"))
    STATE["gpu"] = {"name": g.get("name"), "cc": g.get("cc")}
    cfg = config_for(cc)
    if cfg is None:
        raise MkditRefused(
            f"mkdit: requires compute capability {', '.join(f'{a}.{b}' for a, b in sorted(CONFIGS))} or newer, but "
            f"GPU {g.get('name')!r} has {g.get('cc')!r}. Use --mode exact on this GPU."
        )
    STATE["config"] = cfg
    GF = _graph_flags()
    if not getattr(GF, "HOIST", False):
        raise MkditRefused("mkdit: requires RF3_HOIST=1, but RF3_HOIST is disabled in this process")
    if _dtk.STATE.get("on"):
        raise MkditRefused("mkdit: cannot be used together with dtk, which is enabled in this process")
    adp = sys.modules.get(ADAPTER)
    if adp is not None and (getattr(adp, "DATTN", None) or {}).get("on"):
        raise MkditRefused(
            "mkdit: cannot be used together with the FPF dattn optimization, which is enabled in this process"
        )
    GATE = make_gate()
    STATE["home"] = addon_home(root)
    STATE["files_sha256"] = check_files(root)
    mod = _kernel_module(STATE["home"])
    STATE["impl"] = os.path.realpath(mod.__file__)
    try:
        import rf3.model.layers.af3_diffusion_transformer as DT  # noqa: N812
    except ImportError as e:
        raise MkditRefused(
            f"mkdit: rf3.model.layers.af3_diffusion_transformer does not import ({type(e).__name__}: {e})"
        ) from e
    cls = DT.DiffusionTransformer
    _ORIG.setdefault("forward", cls.forward)
    cls.forward = forward
    STATE["on"] = True
    return describe()


def census() -> Optional[dict]:
    if GATE is None:
        return None
    c = dict(GATE.census())
    c.update(
        {
            "samples": STATE["samples"],
            "hoists": STATE["hoists"],
            "atom_calls": STATE["atom_calls"],
            "objs": STATE["objs"],
            "shapes": dict(STATE["shapes"]),
        }
    )
    return c


def problems() -> list:
    """Return problems found with the megakernel, or an empty list."""
    if not STATE["on"] or GATE is None:
        return []
    out = list(GATE.problems(allow_fallback=False))
    if STATE["error"]:
        out.append(f"mkdit error: {STATE['error']}")
    if GATE.census()["calls"] == 0:
        out.append("no DiffusionTransformer token call reached mkdit (it was installed but never ran)")
    return out


def describe() -> dict:
    bad = problems()
    return {
        "on": STATE["on"],
        "impl": STATE["impl"],
        "origin": "kit",
        "files_sha256": dict(STATE["files_sha256"] or {}),
        "config": dict(STATE.get("config") or CONFIG),
        "gpu": STATE.get("gpu"),
        "min_tokens": (GATE.min_tokens if GATE is not None else None),
        "census": census(),
        "ok": STATE["on"] and not bad,
        "reason": ("; ".join(bad) if bad else (None if STATE["on"] else (STATE.get("reason") or "not installed"))),
    }


def lever_evidence() -> list:
    shas = ",".join(f"{k.rsplit('/', 1)[-1]}:{v[:12]}" for k, v in sorted((STATE["files_sha256"] or {}).items()))
    pairs = [
        ("impl", STATE["impl"]),
        ("origin", "kit"),
        ("files", shas or None),
        ("samples", STATE["samples"]),
        ("hoists", STATE["hoists"]),
    ]
    if GATE is not None:
        pairs += GATE.lever_evidence()
    return pairs
