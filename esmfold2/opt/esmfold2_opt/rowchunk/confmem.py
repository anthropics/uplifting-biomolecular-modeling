"""Free the structure sampler's per-block pair-bias buffers when `sample()` returns."""

import sys
import torch

__version__ = "1.0"
STATS = {"sample_calls": 0, "bias_frees": 0, "bias_freed_GiB": 0.0}
_ORIG = {}


def _install_biasfree(model):
    sh = getattr(model, "structure_head", None)
    if sh is None:
        raise RuntimeError("confmem: model has no structure_head")
    if "sample" in _ORIG:
        return False
    orig = sh.sample
    _ORIG["sample"] = orig

    dm = getattr(sh, "diffusion_module", None)

    def _count():
        """Return (GiB, count) of cached pair-bias tensors."""
        gib = 0.0
        n = 0
        try:
            import ef2_opt as EO

            for blk in list(EO._PB_BLOCKS):
                for ent in list(getattr(blk, "_ef2opt_pb", {}).values()):
                    for t in ent if isinstance(ent, (tuple, list)) else [ent]:
                        if torch.is_tensor(t):
                            gib += t.untyped_storage().nbytes() / 2**30
                            n += 1
        except Exception:
            pass
        st = getattr(dm, "_mk_state", None)
        for t in list(getattr(st, "pb", {}).values()) if st is not None else []:
            for x in t if isinstance(t, (tuple, list)) else [t]:
                if torch.is_tensor(x):
                    gib += x.untyped_storage().nbytes() / 2**30
                    n += 1
        st2 = getattr(dm, "_dit", None)
        if st2 is not None:
            _ents = list(st2.hoist.values())
            if st2.cur is not None and all(st2.cur is not e for e in _ents):
                _ents.append(st2.cur)
            for _e in _ents:
                for _t in list(_e.get("pb", []) or []) + [_e.get("s0")]:
                    if torch.is_tensor(_t):
                        gib += _t.untyped_storage().nbytes() / 2**30
                        n += 1
        return gib, n

    def sample(*a, **k):
        out = orig(*a, **k)
        STATS["sample_calls"] += 1
        try:
            import ef2_opt as EO

            gib, n = _count()
            STATS["bias_tensors_seen"] = STATS.get("bias_tensors_seen", 0) + n
            # Free graphs and the buffers they reference together, never separately.
            EO.clear_graphs(reason="rc_biasfree")
            after, _ = _count()
            STATS["bias_frees"] += 1
            STATS["bias_freed_GiB"] = round(STATS["bias_freed_GiB"] + max(0.0, gib - after), 3)
            STATS["bias_held_GiB"] = round(gib, 3)
        except Exception as e:
            STATS["bias_free_errors"] = int(STATS.get("bias_free_errors", 0)) + 1
            STATS["bias_free_last_error"] = repr(e)
        return out

    sh.sample = sample
    return True


def unapply(model=None):
    """Restore the original `structure_head.sample` on `model`, if given."""
    orig = _ORIG.pop("sample", None)
    sh = getattr(model, "structure_head", None) if model is not None else None
    if orig is not None and sh is not None:
        sh.sample = orig


def apply(model=None):
    led = {"version": __version__}
    if model is not None:
        led["biasfree"] = _install_biasfree(model)
    return led


def stats():
    return dict(STATS)
