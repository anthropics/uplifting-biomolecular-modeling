# BoltzGen hooks, loaded via sitecustomize when the mode is not `off`.
#
# Seeds the featurizer's `np.random.default_rng(None)` from the global numpy RNG state instead of OS
# entropy, optionally applies the `BG_GRAPH` sampler patch, and appends timing stats to
# `BG_TIMING_FILE` at exit.
import os, sys, time, json, atexit, functools, inspect, threading, traceback

_f = os.environ.get("BG_TIMING_FILE")
_lock = threading.Lock()
_acc = {}
_records = []
_cueq = {"triangle_multiplicative_update": 0, "triangle_attention": 0}


def _step():
    return os.environ.get("BOLTZGEN_PIPELINE_STEP", "")


def _rec(k, dt):
    with _lock:
        a = _acc.setdefault(k, [0.0, 0])
        a[0] += dt
        a[1] += 1


def _flush():
    if not _f:
        return
    extra = {}
    try:
        import bg_graph_patch as g

        extra = {k: v for k, v in g.STATS.items() if k != "last"}
        extra["last"] = g.STATS.get("last")
    except Exception:
        pass
    with open(_f, "a") as fh:
        fh.write(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "step": _step(),
                    "seed": None,
                    "t_end": time.time(),
                    "acc": _acc,
                    "records": _records,
                    "cueq_calls": _cueq,
                    "graph_stats": extra,
                }
            )
            + "\n"
        )


try:
    import numpy as np, random as _random, torch

    _orig_default_rng = np.random.default_rng
    _seed_calls = {}

    def _seeded_default_rng(seed=None, *a, **kw):
        if seed is None:
            # Derive the seed from the global RNG state without drawing from it, which would shift
            # later draws. Keep in sync with `stock_design.seed_default_rng`.
            import hashlib

            _st = np.random.get_state()
            _key = np.asarray(_st[1], dtype=np.uint32).tobytes()
            _k = (os.getpid(), hashlib.sha256(_key).digest()[:8])
            _seed_calls[_k] = _seed_calls.get(_k, 0) + 1
            seed = int.from_bytes(
                hashlib.sha256(
                    _key + int(_st[2]).to_bytes(4, "little") + _seed_calls[_k].to_bytes(8, "little")
                ).digest()[:4],
                "little",
            ) & (2**31 - 1)
            if "BOLTZGEN_OPT" in os.environ and not _beneath_upstream():
                # Non-BoltzGen callers keep OS entropy. Otherwise forked children with the same
                # numpy state would get identical seeds.
                seed = None
        return _orig_default_rng(seed, *a, **kw)

    def _beneath_upstream():
        # Return True if boltzgen code is on the stack, ignoring parent frames in forked processes
        # except DataLoader workers.
        for frame, _ in traceback.walk_stack(sys._getframe()):
            name = str(frame.f_globals.get("__name__"))
            if name.startswith("boltzgen."):
                return True
            if name == "multiprocessing.process" and not torch.utils.data.get_worker_info():
                return False

    np.random.default_rng = _seeded_default_rng
    _rec("seed_fix_active", 1.0)
    if os.environ.get("BG_GRAPH", "off") != "off":
        import bg_graph_patch

        bg_graph_patch.apply(os.environ["BG_GRAPH"])
    try:
        import cuequivariance_torch.primitives.triangle as _tri

        for _nm in list(_cueq.keys()):
            if hasattr(_tri, _nm):

                def _mk(orig, nm):
                    def w(*a, **kw):
                        _cueq[nm] += 1
                        return orig(*a, **kw)

                    return w

                setattr(_tri, _nm, _mk(getattr(_tri, _nm), _nm))
        _rec("cueq_import_ok", 1.0)
    except Exception as e:
        _rec("cueq_import_failed:" + repr(e)[:120], 0.0)

    def _sync():
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception as e:
            from opt_core.lost import raise_if_from_a_signal

            raise_if_from_a_signal(e)

    def _lay(obj, name, timer, laid):
        laid.append((vars(obj), name, timer, vars(obj).get(name)))
        setattr(obj, name, timer)

    def _wrap(obj, name, key, laid):
        fn = getattr(obj, name)

        def w(*a, **kw):
            _sync()
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                _sync()
                _rec(key, time.perf_counter() - t0)

        _lay(obj, name, w, laid)

    _last_sample = {"t": None}
    import pytorch_lightning as pl
    from boltzgen.model.models import boltz as _bz

    _orig_tload = torch.load

    def _tload(*a, **kw):
        t0 = time.perf_counter()
        try:
            return _orig_tload(*a, **kw)
        finally:
            _rec(_step() + ".torch.load", time.perf_counter() - t0)

    torch.load = _tload
    # Boltz.__init__ is not wrapped because Lightning filters checkpoint hyperparameters by its argspec.
    _orig_lsd = _bz.Boltz.load_state_dict

    def _lsd(self, *a, **kw):
        t0 = time.perf_counter()
        try:
            return _orig_lsd(self, *a, **kw)
        finally:
            _rec(_step() + ".load_state_dict", time.perf_counter() - t0)

    _bz.Boltz.load_state_dict = _lsd
    _orig_load = inspect.getattr_static(_bz.Boltz, "load_from_checkpoint")

    def _load(cls, *a, **kw):
        t0 = time.perf_counter()
        try:
            return _orig_load.__get__(None, cls)(*a, **kw)
        finally:
            _rec(_step() + ".load_from_checkpoint", time.perf_counter() - t0)
            _rec(_step() + ".t_model_loaded_epoch", time.time())

    _bz.Boltz.load_from_checkpoint = classmethod(_load)
    _orig_predict = pl.Trainer.predict

    def _predict(self, model=None, *a, **kw):
        _sync()
        st = _step()
        m = model
        laid = []
        if m is not None:
            for attr, key in [
                ("pairformer_module", "trunk.pairformer"),
                ("diffusion_conditioning", "diffusion.conditioning"),
                ("confidence_module", "confidence"),
            ]:
                sub = getattr(m, attr, None)
                if sub is not None and hasattr(sub, "forward"):
                    _wrap(sub, "forward", st + "." + key, laid)
            sm = getattr(m, "structure_module", None)
            if sm is not None and hasattr(sm, "sample"):
                fn = sm.sample

                def w(*aa, **kk):
                    _sync()
                    t0 = time.perf_counter()
                    try:
                        return fn(*aa, **kk)
                    finally:
                        _sync()
                        dt = time.perf_counter() - t0
                        _rec(st + ".diffusion.sample", dt)
                        _last_sample["t"] = dt

                _lay(sm, "sample", w, laid)
            if hasattr(m, "load_checkpoint_weights"):
                _wrap(m, "load_checkpoint_weights", st + ".checkpoint_switch", laid)
            _wrap(m, "forward", st + ".model.forward_total", laid)
        _rec(st + ".t_predict_start_epoch", time.time())
        t0 = time.perf_counter()
        try:
            return _orig_predict(self, model, *a, **kw)
        finally:
            # Remove the timing wrappers, or a copy of this model would call into the original.
            for own, name, timer, had in laid:
                if own.get(name) is timer:
                    own.pop(name) if had is None else own.update({name: had})
            _sync()
            _rec(st + ".trainer.predict_total", time.perf_counter() - t0)
            _rec(st + ".t_predict_end_epoch", time.time())
            try:
                _rec(st + ".gpu.max_memory_allocated_GB", torch.cuda.max_memory_allocated() / 1e9)
                _rec(st + ".gpu.max_memory_reserved_GB", torch.cuda.max_memory_reserved() / 1e9)
            except Exception:
                pass

    pl.Trainer.predict = _predict
    _orig_ps = _bz.Boltz.predict_step
    _n = {"i": 0}

    @functools.wraps(_orig_ps)
    def _ps(self, batch, *a, **kw):
        i = _n["i"]
        _n["i"] += 1
        _last_sample["t"] = None
        st = _step()
        _sync()
        t0 = time.perf_counter()
        out = _orig_ps(self, batch, *a, **kw)
        _sync()
        dt = time.perf_counter() - t0
        try:
            gl = None
            try:
                import bg_graph_patch as g

                gl = g.STATS.get("last")
            except Exception:
                pass
            _records.append(
                {
                    "step": st,
                    "i": i,
                    "id": str(batch["id"][0]) if "id" in batch else None,
                    "dsi": int(batch["data_sample_idx"][0]) if "data_sample_idx" in batch else None,
                    "n_tokens": int(batch["token_pad_mask"].sum()) if "token_pad_mask" in batch else None,
                    "n_design": int(batch["design_mask"].sum()) if "design_mask" in batch else None,
                    "n_atoms": int(batch["atom_pad_mask"].sum()) if "atom_pad_mask" in batch else None,
                    "t_step": dt,
                    "t_sample": _last_sample["t"],
                    "step_scale": getattr(self, "current_step_scale", None),
                    "noise_scale": getattr(self, "current_noise_scale", None),
                    "ckpt_idx": getattr(self, "current_checkpoint_index", None),
                    "max_mem_GB": torch.cuda.max_memory_allocated() / 1e9,
                    "t_end_epoch": time.time(),
                    "graph_last": gl,
                }
            )
        except Exception as e:
            _records.append({"step": st, "i": i, "err": repr(e)[:200], "t_step": dt})
        return out

    _bz.Boltz.predict_step = _ps
    _rec("t_hook_import_epoch", time.time())
except Exception as e:
    _rec("hook_error:" + repr(e)[:200], 0.0)
atexit.register(_flush)
