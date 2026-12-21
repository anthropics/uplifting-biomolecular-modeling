"""Tensor-parallel inference for Protenix with the pair representation sharded by rows."""

from __future__ import annotations

import importlib
import os
import sys

__version__ = "0.1.13"
SEAMS = ("pairformer", "msa", "diffusion", "confidence", "summary", "trimul", "triatt", "rowlocal", "trunk")
_IMPL_CACHE: dict = {}
_LEDGER_PRINTED = False


def log(msg: str) -> None:
    rank = os.environ.get("RANK", "0")
    print(f"[ptx_tp r{rank}] {msg}", file=sys.stderr, flush=True)


def det_recipe() -> bool:
    return os.environ.get("PTX_DET", "0") == "1"


def tp_size_from_env() -> int:
    try:
        return int(os.environ.get("PTX_TP", "0") or 0)
    except ValueError:
        return 0


def impl(seam: str):
    """Import the row-sharded module for a component, raising ImportError on failure."""
    seam = seam.lower()
    if seam not in _IMPL_CACHE:
        try:
            _IMPL_CACHE[seam] = importlib.import_module(f"ptx_tp.{seam}")
        except Exception as e:
            raise ImportError(f"failed to import ptx_tp.{seam}: {e!r}")
    return _IMPL_CACHE[seam]


def ledger() -> str:
    for s in SEAMS:
        impl(s)
    return " ".join(f"{s}=tp" for s in SEAMS)


def apply_from_env(force: bool = False) -> bool:
    """Install the TP runner hooks if PTX_TP > 1 or `force` is set.

    PTX_TP must then equal WORLD_SIZE. Return whether the hooks were installed.
    """
    global _LEDGER_PRINTED
    P = tp_size_from_env()
    ws = int(os.environ.get("WORLD_SIZE", "1"))
    if P <= 1 and not force:
        if not _LEDGER_PRINTED:
            log(f"NOT applied (PTX_TP={os.environ.get('PTX_TP')!r}); stock behaviour")
            _LEDGER_PRINTED = True
        return False
    if ws != P:
        raise RuntimeError(
            f"PTX_TP={P} but torchrun WORLD_SIZE={ws}; launch with: python -m ptx_tp.launch "
            f"--nproc {P} -- <protenix args>"
        )
    # Default to lazy relative-position features instead of the dense [N, N, 139] one-hot.
    os.environ.setdefault("PTX_TP_RELP", "lazy")
    from ptx_tp import runner_hooks

    runner_hooks.install()
    extras = []
    try:
        from ptx_tp import atom_local

        if atom_local.apply_from_env():
            extras.append("atom_local")
    except Exception as e:
        log(f"atom_local not applied: {e!r}")
    try:
        from ptx_tp import diffusion as _dif

        if os.environ.get("PTX_TP_SDPA_BACKEND", "").strip():
            extras.append(f"sdpa={_dif.apply_sdpa_backend_from_env()}")
    except Exception as e:
        log(f"diffusion env hooks not applied: {e!r}")
    if not _LEDGER_PRINTED:
        if os.environ.get("PTX_TP_TRIMUL_BCACHE", "") == "host":
            try:
                import time as _time
                from ptx_tp.trimul import reserve_pinned_pool

                _t0 = _time.time()
                reserve_pinned_pool()
                log(
                    f"reserved {os.environ.get('PTX_TP_PINNED_POOL_GB', '?')} GB of pinned host memory for the TriMul "
                    f"b tensor cache in {_time.time() - _t0:.0f}s"
                )
            except Exception as _e:
                log(f"reserve_pinned_pool failed: {_e!r}")
        log(
            f"APPLIED P={P} feat={os.environ.get('PTX_TP_FEAT', 'bcast')} relp={os.environ.get('PTX_TP_RELP')} "
            f"zinit_recompute={os.environ.get('PTX_TP_ZINIT_RECOMPUTE', '0')} extras={extras} seams: {ledger()}"
        )
        _LEDGER_PRINTED = True
    return True


def runmeta_path():
    d = os.environ.get("PTX_TP_PHASE_LOG", "out")
    if d.endswith(".jsonl"):
        d = os.path.dirname(d) or "."
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"runmeta_{os.environ.get('PTX_TP_JOB_LABEL', 'job')}.json")


def runmeta_update(**kv):
    """Merge keys into the run metadata JSON on rank 0."""
    if os.environ.get("RANK", "0") != "0":
        return
    import json

    p = runmeta_path()
    try:
        cur = json.load(open(p)) if os.path.exists(p) else {}
    except Exception:
        cur = {}
    preds = kv.pop("prediction", None)
    cur.update(kv)
    if preds is not None:
        cur.setdefault("predictions", []).append(preds)
    with open(p + ".tmp", "w") as f:
        json.dump(cur, f, indent=1, default=str)
    os.replace(p + ".tmp", p)
