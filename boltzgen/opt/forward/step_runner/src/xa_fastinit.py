# Skip truncated-normal weight init when a strict BoltzGen checkpoint load overwrites every parameter.
#
# Tasks with an in-process DataLoader are not supported, since skipping inits shifts numpy's global
# RNG stream.
import os, sys, time
from boltzgen_opt import print_if_shown as print

STATS = {
    "enabled": os.environ.get("XA_FAST_INIT", "1") == "1",
    "active": False,
    "skipped": 0,
    "numel": 0,
    "loads": [],
    "fallback_replayed": 0,
    "fallback_reason": None,
}


def _log(msg):
    print("[xa_fastinit] " + msg, file=sys.stderr, flush=True)


RNG_SHIFT = "fast-init would give the featurizer different random numbers than the original BoltzGen"


def unserved_reason(task):
    """Return why init skipping is unsupported for `task`, or None if it is supported.

    Callers must run an unsupported task without init skipping.
    """
    if not STATS.get("enabled"):
        return None
    try:
        if getattr(task, "debug", False):
            return "in-process DataLoader (debug=true sets num_workers to 0): " + RNG_SHIFT
        data = getattr(task, "data", None)
        nw = getattr(data, "num_workers", None)
        if nw is None and hasattr(data, "cfg"):
            nw = getattr(data.cfg, "num_workers", None)
        if nw is None or int(nw) == 0:
            return "in-process DataLoader (num_workers=%s): %s" % (nw, RNG_SHIFT)
        return None
    except Exception as e:
        return "DataLoader worker count unreadable (%r): %s" % (e, RNG_SHIFT)


def _replayed(n, reason):
    """Record how many skipped inits were replayed, and why."""
    STATS["fallback_replayed"] = int(STATS.get("fallback_replayed") or 0) + int(n)
    STATS["fallback_reason"] = reason


if STATS["enabled"]:
    try:
        import boltzgen.model.layers.initialize as _I
        import boltzgen.model.layers.triangular_attention.primitives as _P
        import pytorch_lightning as pl
        from boltzgen.model.models.boltz import Boltz

        import torch

        _DEFERRED = []

        def _mk(orig):
            def trunc_normal_init_(weights, *a, **kw):
                if STATS["active"]:
                    STATS["skipped"] += 1
                    STATS["numel"] += int(weights.numel())
                    _DEFERRED.append((orig, weights, a, kw))
                    return None
                return orig(weights, *a, **kw)

            trunc_normal_init_._xa_orig = orig
            return trunc_normal_init_

        _I.trunc_normal_init_ = _mk(_I.trunc_normal_init_)
        _P.trunc_normal_init_ = _mk(_P.trunc_normal_init_)

        _desc = None
        for klass in Boltz.__mro__:
            if "load_from_checkpoint" in klass.__dict__:
                _desc = klass.__dict__["load_from_checkpoint"]
                break

        # Skipping the inits is exact only if the checkpoint overwrites every parameter. Otherwise
        # replay them in their original order.
        _orig_olc = Boltz.on_load_checkpoint

        def on_load_checkpoint(self, checkpoint):
            r = _orig_olc(self, checkpoint)
            if STATS["active"]:
                try:
                    sd = checkpoint["state_dict"]
                    missing = []
                    mismatched = []
                    for name, t in list(self.named_parameters()) + list(self.named_buffers()):
                        if name not in sd:
                            missing.append(name)
                        elif tuple(sd[name].shape) != tuple(t.shape):
                            mismatched.append(name)
                    param_names = {n for n, _ in self.named_parameters()}
                    missing_params = [m for m in missing if m in param_names]
                    STATS["coverage"] = {
                        "n_params": len(param_names),
                        "n_state_dict": len(sd),
                        "missing_params": missing_params[:20],
                        "n_missing_params": len(missing_params),
                        "n_missing_buffers": len(missing) - len(missing_params),
                        "mismatched": mismatched[:20],
                        "n_deferred": len(_DEFERRED),
                    }
                    if missing_params or mismatched:
                        n = 0
                        for orig, w, a, kw in _DEFERRED:
                            orig(w, *a, **kw)
                            n += 1
                        _replayed(
                            n,
                            "COVERAGE INCOMPLETE (%d parameters missing from the checkpoint, %d shape mismatches): "
                            "ran the %d original initializers, so this load is not optimized"
                            % (len(missing_params), len(mismatched), n),
                        )
                        _log(
                            "COVERAGE INCOMPLETE (%d parameters missing from the checkpoint, %d shape mismatches): "
                            "ran the %d original initializers, so this load is not optimized"
                            % (len(missing_params), len(mismatched), n)
                        )
                    else:
                        _log(
                            "coverage OK: all %d parameters and %d persistent buffers found in the checkpoint with "
                            "matching shapes, %d trunc_normal inits skipped"
                            % (
                                len(param_names),
                                len(list(self.named_buffers())) - (len(missing) - len(missing_params)),
                                len(_DEFERRED),
                            )
                        )
                except Exception as e:
                    n = 0
                    for orig, w, a, kw in _DEFERRED:
                        orig(w, *a, **kw)
                        n += 1
                    _replayed(n, "coverage check failed (%r), ran the %d original initializers" % (e, n))
                    _log("coverage check failed (%r), ran the %d original initializers" % (e, n))
                finally:
                    _DEFERRED.clear()
            return r

        Boltz.on_load_checkpoint = on_load_checkpoint

        def _load_from_checkpoint(cls, *a, **kw):
            strict = kw.get("strict", None)
            use = STATS["enabled"] and strict is True
            STATS["active"] = use
            _DEFERRED.clear()
            n0, t0 = STATS["skipped"], time.time()
            try:
                model = _desc.__get__(None, cls)(*a, **kw)
            finally:
                STATS["active"] = False
                _DEFERRED.clear()  # Drop leftover inits, since running them now would overwrite the loaded weights.
            rec = {
                "strict": strict,
                "fast": use,
                "skipped_inits": STATS["skipped"] - n0,
                "load_s": round(time.time() - t0, 3),
                "coverage": STATS.get("coverage"),
            }
            STATS["loads"].append(rec)
            _log(
                "load_from_checkpoint strict=%s fast=%s skipped_trunc_normal_inits=%d load_s=%.2f"
                % (strict, use, rec["skipped_inits"], rec["load_s"])
            )
            return model

        Boltz.load_from_checkpoint = classmethod(_load_from_checkpoint)
    except Exception as e:
        _log("not installed: %r" % e)
        STATS["enabled"] = False
