"""CUDA-graph replay of the OpenFold3 diffusion denoising step.

After an eager warm-up, one graph of the diffusion module is captured per input shape and replayed
for later steps, seeds and samples. Random numbers are drawn outside the graph, in upstream's order.
The sampler loop follows SampleDiffusion.forward (suppl. Alg. 18).

Enable with OF3_CUDA_GRAPHS=1.
"""

import os, sys, time
import torch
from opt_core import of3_users_code
from opt_core.oom import is_oom
from opt_core.precision.policy import _fp32_state

_STOCK_FORWARD = None
_STATE = {
    "enabled": False,
    "gens": [],
    "released": False,
    "stats": {
        "captures": 0,
        "replays": 0,
        "eager_steps": 0,
        "fallbacks": 0,
        "gen_drops": 0,
        "kept": 0,
        "keep_drops": 0,
        "regather_inplace": 0,
        "regather_tables": 0,
        "stale_gather_recaptures": 0,
        "warmup_steps": 0,
        "host_schedule_rollouts": 0,
        "ds4sci_off_rollouts": 0,
        "releases": 0,
    },
}
KEEP_ENV = "OPENFOLD3_OPT_GRAPHS_KEEP"  # Set to 0 to recapture whenever any feature shape or dtype differs.
_KEEP_WORDS = {
    "": True,
    "1": True,
    "on": True,
    "true": True,
    "yes": True,
    "0": False,
    "off": False,
    "false": False,
    "no": False,
}
_SEEN_ONCE = set()
_STREAMS = {}  # Reuse the capture stream, since torch keeps a cuBLAS workspace per stream.


def keep_enabled(environ=None):
    """Return OPENFOLD3_OPT_GRAPHS_KEEP as a bool, treating unknown values as True."""
    raw = ((os.environ if environ is None else environ).get(KEEP_ENV) or "").strip().lower()
    if raw in _KEEP_WORDS:
        return _KEEP_WORDS[raw]
    if ("keepword", raw) not in _SEEN_ONCE:
        _SEEN_ONCE.add(("keepword", raw))
        _log(
            f"invalid value {KEEP_ENV}={raw!r}, expected 1 or 0 (on or off). Using the default (keep "
            "CUDA graphs across inputs)"
        )
    return True


def key_names_differing(key_a, key_b):
    """Return the names of the components that differ between two capture keys."""
    ia, ib = dict(key_a[0]), dict(key_b[0])
    names = [n for n in sorted(set(ia) | set(ib)) if ia.get(n, _MISSING) != ib.get(n, _MISSING)]
    if key_a[1] != key_b[1]:
        names.append("extra")
    if key_a[2:] != key_b[2:]:
        names.append("mode")
    return names


def keep_decision(gen_key, read_names, new_key, keep=True):
    """Decide whether the graph for `gen_key` can be replayed for `new_key`.

    Returns (decision, differing names), where decision is "hit" (same key), "keep" (only unused
    features differ) or "drop" (recapture).
    """
    if gen_key == new_key:
        return "hit", []
    diff = key_names_differing(gen_key, new_key)
    if not keep:
        return "drop", diff
    read = [n for n in diff if n in _ARG_NAMES or n in ("extra", "mode") or read_names is None or n in read_names]
    if read:
        return "drop", read + [n for n in diff if n not in read]
    return "keep", diff


_MISSING = object()
_ARG_NAMES = ("xl", "t", "si", "s", "z")  # Tensor arguments that the step always reads.


class _ReadView(dict):
    """Feature dict that records which entries the step reads.

    Any whole-dict access marks every entry as read.
    """

    def __init__(self, d):
        super().__init__(d)
        self.read = set()
        self.read_all = False

    def __getitem__(self, k):
        self.read.add(k)
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        self.read.add(k)
        return dict.get(self, k, default)

    def _all(self):
        self.read_all = True

    def __iter__(self):
        self._all()
        return dict.__iter__(self)

    def keys(self):
        self._all()
        return dict.keys(self)

    def items(self):
        self._all()
        return dict.items(self)

    def values(self):
        self._all()
        return dict.values(self)

    def copy(self):
        self._all()
        return dict.copy(self)

    def __reduce_ex__(self, proto):
        self._all()
        return dict.__reduce_ex__(self, proto)

    def read_names(self):
        return None if self.read_all else frozenset(self.read)


# Graph-safe broadcast_token_feat_to_atoms. Upstream syncs with the host twice per call. This
# version memoizes a gather index per (token_mask, num_atoms_per_token), checks it bit-exact against
# upstream, then uses index_select.
_BC_CACHE = []
_BC_MODE = {"phase": "eager"}  # Phase "eager" calls upstream, "record" fills the cache, and "replay" only reads it.
_BC_STOCK = None


def _bc_lookup(token_mask, natpt, max_apt, token_dim, feat_shape):
    for e in _BC_CACHE:
        if (
            e["max_apt"] == max_apt
            and e["token_dim"] == token_dim
            and e["feat_shape"] == tuple(feat_shape)
            and e["token_mask"].shape == token_mask.shape
            and e["natpt"].shape == natpt.shape
        ):
            if _BC_MODE["phase"] == "replay":
                return e
            if torch.equal(e["token_mask"], token_mask) and torch.equal(e["natpt"], natpt):
                return e
    return None


def _broadcast_graphsafe(token_mask, num_atoms_per_token, token_feat, token_dim=-1, max_num_atoms_per_token=None):
    if _BC_MODE["phase"] == "eager":
        return _BC_STOCK(
            token_mask=token_mask,
            num_atoms_per_token=num_atoms_per_token,
            token_feat=token_feat,
            token_dim=token_dim,
            max_num_atoms_per_token=max_num_atoms_per_token,
        )
    e = _bc_lookup(token_mask, num_atoms_per_token, max_num_atoms_per_token, token_dim, token_feat.shape)
    if e is None:
        if _BC_MODE["phase"] == "replay":
            raise RuntimeError("broadcast_token_feat_to_atoms: unseen signature during capture")
        # Derive the gather index by passing row ids through upstream's function.
        n_token = token_mask.shape[-1]
        batch_dims = token_mask.shape[:-1]
        feat_batch_dims = token_feat.shape[:token_dim]
        feat_dims = token_feat.shape[token_dim:][1:]
        nrows = int(torch.tensor(feat_batch_dims).prod().item()) * n_token if len(feat_batch_dims) else n_token
        rowid = torch.arange(nrows, device=token_feat.device, dtype=torch.float64).reshape(*feat_batch_dims, n_token)
        # Shift row ids by 1 so that zero padding maps to -1.
        out = _BC_STOCK(
            token_mask=token_mask,
            num_atoms_per_token=num_atoms_per_token,
            token_feat=rowid + 1.0,
            token_dim=-1,
            max_num_atoms_per_token=max_num_atoms_per_token,
        )
        flat = out.reshape(-1).round().long() - 1
        max_num_atoms = out.shape[len(feat_batch_dims)]
        e = dict(
            token_mask=token_mask.detach().clone(),
            natpt=num_atoms_per_token.detach().clone(),
            max_apt=max_num_atoms_per_token,
            token_dim=token_dim,
            feat_shape=tuple(token_feat.shape),
            idx=flat,
            max_num_atoms=int(max_num_atoms),
            feat_batch_dims=tuple(feat_batch_dims),
            feat_dims=tuple(feat_dims),
            n_token=n_token,
        )
        # Check against upstream on the real feature before trusting the index.
        ref = _BC_STOCK(
            token_mask=token_mask,
            num_atoms_per_token=num_atoms_per_token,
            token_feat=token_feat,
            token_dim=token_dim,
            max_num_atoms_per_token=max_num_atoms_per_token,
        )
        got = _bc_apply(e, token_feat)
        if ref.shape != got.shape or not torch.equal(ref.nan_to_num(), got.nan_to_num()):
            raise RuntimeError(
                "graph-safe broadcast does not match the original broadcast_token_feat_to_atoms (shape "
                f"{tuple(ref.shape)} vs {tuple(got.shape)})"
            )
        _BC_CACHE.append(e)
        return got
    return _bc_apply(e, token_feat)


def _bc_apply(e, token_feat):
    fb, fd, n_token = e["feat_batch_dims"], e["feat_dims"], e["n_token"]
    flat_feat = token_feat.reshape(-1, *fd) if len(fd) else token_feat.reshape(-1)
    zero = (
        torch.zeros((1, *fd), dtype=token_feat.dtype, device=token_feat.device)
        if len(fd)
        else torch.zeros((1,), dtype=token_feat.dtype, device=token_feat.device)
    )
    src = torch.cat([flat_feat, zero], dim=0)
    idx = torch.where(e["idx"] < 0, torch.full_like(e["idx"], src.shape[0] - 1), e["idx"])
    out = src.index_select(0, idx)
    return out.reshape(*fb, e["max_num_atoms"], *fd)


def _bc_refresh(e, tm, na):
    """Refresh gather entry `e` in place for a new token_mask and num_atoms_per_token.

    Returns True if refreshed and checked against upstream, else a reason string.
    """
    if _BC_STOCK is None:
        return "no_stock_fn"
    try:
        tm_e = (
            tm
            if tm.shape == e["token_mask"].shape
            else torch.broadcast_to(
                tm.reshape((1,) * (e["token_mask"].dim() - tm.dim()) + tuple(tm.shape)), e["token_mask"].shape
            )
        )
        na_e = (
            na
            if na.shape == e["natpt"].shape
            else torch.broadcast_to(
                na.reshape((1,) * (e["natpt"].dim() - na.dim()) + tuple(na.shape)), e["natpt"].shape
            )
        )
    except RuntimeError:
        return "shape_not_broadcastable"
    if tm_e.dtype != e["token_mask"].dtype or na_e.dtype != e["natpt"].dtype:
        return "dtype"
    fb, fd, n_token = tuple(e["feat_batch_dims"]), tuple(e["feat_dims"]), e["n_token"]
    nrows = n_token
    for d in fb:
        nrows *= int(d)
    rowid = torch.arange(nrows, device=e["idx"].device, dtype=torch.float64).reshape(*fb, n_token)
    out = _BC_STOCK(
        token_mask=tm_e,
        num_atoms_per_token=na_e,
        token_feat=rowid + 1.0,
        token_dim=-1,
        max_num_atoms_per_token=e["max_apt"],
    )
    if int(out.shape[len(fb)]) != e["max_num_atoms"]:
        return "max_num_atoms_%d_vs_%d" % (int(out.shape[len(fb)]), e["max_num_atoms"])
    flat = out.reshape(-1).round().long() - 1
    if flat.shape != e["idx"].shape:
        return "idx_shape"
    e["idx"].copy_(flat)
    e["token_mask"].copy_(tm_e)
    e["natpt"].copy_(na_e)
    feat = (rowid + 1.0).reshape(*fb, n_token, *((1,) * len(fd))).expand(*fb, n_token, *fd) if fd else rowid + 1.0
    got = _bc_apply(e, feat)
    ref = _BC_STOCK(
        token_mask=tm_e,
        num_atoms_per_token=na_e,
        token_feat=feat,
        token_dim=e["token_dim"],
        max_num_atoms_per_token=e["max_apt"],
    )
    if got.shape != ref.shape or not torch.equal(got, ref):
        return "FATAL_mismatch_after_refresh"
    return True


def _allocator_flush():
    """Empty the allocator cache even if torch.cuda.empty_cache is patched."""
    f = getattr(getattr(torch.cuda, "memory", None), "empty_cache", None)
    (f if callable(f) else torch.cuda.empty_cache)()


def release():
    """Drop all captured graphs, their memory pools and the gather tables."""
    n = len(_STATE["gens"])
    while _STATE["gens"]:
        g = _STATE["gens"].pop(0)
        del g.graph, g.static_out, g.static_args, g.static_batch, g.pool
        del g
    _BC_CACHE.clear()
    _STATE["released"] = True
    _STATE["stats"]["releases"] += 1
    if n:
        _STATE["stats"]["gen_drops"] += n
    return {"gens": n}


MAX_GEN = 1  # Maximum number of captured graphs to keep.
WARMUP_STEPS = 2  # Warm-up steps before the first capture, while lazy compilation settles.
WARMUP_STEPS_LATER = 1


def _log(msg):
    sys.stderr.write(f"[of3_graphs] {msg}\n")
    sys.stderr.flush()


class _Gen:
    """One captured graph with its pool and static tensors."""

    def __init__(self, key):
        self.key = key
        self.graph = None
        self.pool = None
        self.static_batch = None
        self.static_args = None
        self.static_out = None


def _tensor_sig(t):
    return (tuple(t.shape), t.dtype, t.device.index if t.device.type == "cuda" else -1)


def _numerics_mode():
    """Return the numerics settings, which are part of every capture key."""
    try:
        ac_on = torch.is_autocast_enabled("cuda")
        ac_dt = str(torch.get_autocast_dtype("cuda")) if ac_on else None
    except TypeError:  # older torch signature
        ac_on = torch.is_autocast_enabled()
        ac_dt = str(torch.get_autocast_gpu_dtype()) if ac_on else None
    return (
        ("det", torch.are_deterministic_algorithms_enabled()),
        ("fp32", _fp32_state(torch)),
        ("cudnn_det", torch.backends.cudnn.deterministic),
        ("cudnn_bench", torch.backends.cudnn.benchmark),
        ("autocast", ac_on, ac_dt),
        (
            "sdp",
            torch.backends.cuda.flash_sdp_enabled(),
            torch.backends.cuda.mem_efficient_sdp_enabled(),
            torch.backends.cuda.math_sdp_enabled(),
        ),
        ("cublas_ws", os.environ.get("CUBLAS_WORKSPACE_CONFIG")),
    )


def _make_key(batch, xl_noisy, t, si_input, si_trunk, zij_trunk, extra):
    items = [
        ("xl", _tensor_sig(xl_noisy)),
        ("t", _tensor_sig(t)),
        ("si", _tensor_sig(si_input)),
        ("s", _tensor_sig(si_trunk)),
        ("z", _tensor_sig(zij_trunk)),
    ]
    for k in sorted(batch.keys()):
        v = batch[k]
        if isinstance(v, torch.Tensor):
            items.append((k, _tensor_sig(v)))
    return ((tuple(items), extra)) + (("mode", _numerics_mode()),)


def _copy_batch_into(static_batch, batch):
    """Copy the batch's tensors into the matching static tensors in place."""
    for k, v in batch.items():
        if isinstance(v, torch.Tensor) and k in static_batch:
            d = static_batch[k]
            if d.data_ptr() != v.data_ptr():
                if d.shape != v.shape or d.dtype != v.dtype:
                    raise RuntimeError(
                        f"static feature {k!r} has shape/dtype {tuple(d.shape)}/{d.dtype}, but the input has "
                        f"{tuple(v.shape)}/{v.dtype}"
                    )
                d.copy_(v, non_blocking=True)


def _storage_signature(module):
    """Return the address, device and version of each parameter and buffer."""
    return tuple(
        (t.data_ptr(), str(t.device), t.is_inference() or t._version)
        for t in list(module.parameters()) + list(module.buffers())
    )


def _static_ptrs(gen):
    """Return the data pointers of a captured graph's static buffers."""
    out = {("feat", k): v.data_ptr() for k, v in gen.static_batch.items() if isinstance(v, torch.Tensor)}
    out.update({("arg", k): v.data_ptr() for k, v in gen.static_args.items()})
    outs = gen.static_out if isinstance(gen.static_out, (tuple, list)) else (gen.static_out,)
    out.update({("out", i): o.data_ptr() for i, o in enumerate(outs) if isinstance(o, torch.Tensor)})
    return out


def _static_moved(gen):
    """Return the names of static buffers whose address changed since capture."""
    now = _static_ptrs(gen)
    return [
        f"{a}:{b}"
        for (a, b) in sorted(set(now) | set(gen.static_ptrs), key=str)
        if now.get((a, b)) != gen.static_ptrs.get((a, b))
    ]


def _read_values_differing(gen, batch):
    """Return the names of changed non-tensor features that the step reads.

    Python values are baked into the graph as constants.
    """
    out = []
    for k, v in gen.static_batch.items():
        if isinstance(v, torch.Tensor):
            continue
        w = batch.get(k, _MISSING) if hasattr(batch, "get") else _MISSING
        if isinstance(v, (bool, int, float, str, type(None), tuple)) and not isinstance(w, torch.Tensor):
            try:
                same = type(v) is type(w) and v == w
            except Exception:  # noqa: BLE001
                same = False
        else:
            same = v is w
        if not same:
            out.append(k)
    return out


class GraphedStep:
    """Run the diffusion module step through a captured CUDA graph."""

    def __init__(self, module):
        self.module = module
        self.rollouts = 0  # Incremented by the sampler at the start of each rollout.

    def _drop_old(self):
        while len(_STATE["gens"]) >= MAX_GEN:
            g = _STATE["gens"].pop(0)
            _STATE["stats"]["gen_drops"] += 1
            _BC_CACHE.clear()
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log(f"dropping the captured CUDA graph key0={g.key[0][:2]}")
            del g.graph, g.static_out, g.static_args, g.static_batch, g.pool
            del g
        torch.cuda.synchronize()

    def _capture(self, key, batch, xl_noisy, t, si_input, si_trunk, zij_trunk, kw):
        if kw.get("use_deepspeed_evo_attention"):
            raise RuntimeError(
                "OF3_CUDA_GRAPHS refuses to capture a step that uses use_deepspeed_evo_attention, because DS4Sci "
                "kernels cannot be captured. cuEquivariance, Triton and torch attention can be captured"
            )
        self._drop_old()
        # After release(), empty the allocator cache so the side-stream warm-up can reuse the freed memory.
        if _STATE["released"]:
            _STATE["released"] = False
            torch.cuda.synchronize()
            _allocator_flush()
        gen = _Gen(key)
        dev = xl_noisy.device
        gen.static_args = dict(
            xl_noisy=xl_noisy.clone(),
            t=t.clone(),
            si_input=si_input.clone(),
            si_trunk=si_trunk.clone(),
            zij_trunk=zij_trunk.clone(),
        )
        # Warm up eagerly on a side stream. The first pass records which features the step reads,
        # and only those are copied into the static batch.
        gstate = torch.cuda.get_rng_state(dev)
        t0 = time.perf_counter()
        s = _STREAMS.pop(dev, None) or torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        _BC_MODE["phase"] = "record"
        n_warm = WARMUP_STEPS if _STATE["stats"]["captures"] == 0 else WARMUP_STEPS_LATER
        _STATE["stats"]["warmup_steps"] += n_warm
        view = _ReadView({k: v for k, v in batch.items()})
        try:
            with torch.cuda.stream(s):
                for i in range(n_warm):
                    b = view if i == 0 else gen.static_batch
                    _ = self.module(
                        batch=b,
                        xl_noisy=gen.static_args["xl_noisy"],
                        token_mask=b["token_mask"],
                        atom_mask=b["atom_mask"],
                        t=gen.static_args["t"],
                        si_input=gen.static_args["si_input"],
                        si_trunk=gen.static_args["si_trunk"],
                        zij_trunk=gen.static_args["zij_trunk"],
                        **kw,
                    )
                    if i == 0:
                        gen.read_names = view.read_names()
                        gen.static_batch = {
                            k: (v.clone() if isinstance(v, torch.Tensor) else v)
                            for k, v in batch.items()
                            if gen.read_names is None or k in gen.read_names
                        }
        finally:
            _BC_MODE["phase"] = "eager"
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)
        warm_ms = (time.perf_counter() - t0) * 1e3
        rng_unchanged = bool(torch.equal(gstate, torch.cuda.get_rng_state(dev)))
        if not rng_unchanged:
            # Undo the warm-up's draws so the RNG state still matches upstream's.
            torch.cuda.set_rng_state(gstate, dev)
            raise RuntimeError("the diffusion step uses the CUDA random number generator, so it cannot be captured")
        t1 = time.perf_counter()
        gen.pool = torch.cuda.graph_pool_handle()
        gen.graph = torch.cuda.CUDAGraph()
        _BC_MODE["phase"] = "replay"
        try:
            with torch.cuda.graph(gen.graph, pool=gen.pool, stream=s, capture_error_mode="thread_local"):
                gen.static_out = self.module(
                    batch=gen.static_batch,
                    xl_noisy=gen.static_args["xl_noisy"],
                    token_mask=gen.static_batch["token_mask"],
                    atom_mask=gen.static_batch["atom_mask"],
                    t=gen.static_args["t"],
                    si_input=gen.static_args["si_input"],
                    si_trunk=gen.static_args["si_trunk"],
                    zij_trunk=gen.static_args["zij_trunk"],
                    **kw,
                )
        finally:
            _BC_MODE["phase"] = "eager"
        torch.cuda.synchronize(dev)
        cap_ms = (time.perf_counter() - t1) * 1e3
        _STATE["gens"].append(gen)
        _STATE["stats"]["captures"] += 1
        _STREAMS[dev] = s
        gen.static_ptrs = _static_ptrs(gen)  # Checked before this graph is reused for a different key.
        n_tensors = sum(1 for v in batch.values() if isinstance(v, torch.Tensor))
        n_static = sum(1 for v in gen.static_batch.values() if isinstance(v, torch.Tensor))
        static_mib = (
            sum(v.numel() * v.element_size() for v in gen.static_batch.values() if isinstance(v, torch.Tensor)) / 2**20
        )
        unread_mib = (
            sum(
                v.numel() * v.element_size()
                for k, v in batch.items()
                if isinstance(v, torch.Tensor) and k not in gen.static_batch
            )
            / 2**20
        )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(
                f"INVARIANT captured key(n_atom={xl_noisy.shape[-2]}, n_tok={si_trunk.shape[-2]}, "
                f"lead={tuple(xl_noisy.shape[:-2])}) warmup_steps={n_warm} warmup_ms={warm_ms:.0f} "
                f"capture_ms={cap_ms:.0f} rng_offset_unchanged={rng_unchanged} "
                f"mode=det:{torch.are_deterministic_algorithms_enabled()}/f32mm:"
                f"{torch.get_float32_matmul_precision()} static_features={n_static}/{n_tensors} "
                f"read_all={gen.read_names is None} static_mib={static_mib:.0f} unread_mib={unread_mib:.0f} "
                f"keep={'on' if keep_enabled() else 'off'} individual_graph_pops=0 "
                f"gen_drops={_STATE['stats'].get('gen_drops', 0)} kept={_STATE['stats']['kept']} "
                f"gens_live={len(_STATE['gens'])} captures={_STATE['stats']['captures']} "
                f"replays={_STATE['stats']['replays']}"
            )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            if ("readnames",) not in _SEEN_ONCE:
                _SEEN_ONCE.add(("readnames",))
                shp = lambda k, v: f"{k}{list(v.shape)}" if isinstance(v, torch.Tensor) else f"{k}={type(v).__name__}"  # noqa: E731
                _log(
                    "features read by the diffusion step: [%s]. Not read: [%s]"
                    % (
                        ",".join(shp(k, v) for k, v in sorted(gen.static_batch.items()))
                        if gen.read_names is not None
                        else "all (whole-dict access)",
                        ",".join(shp(k, v) for k, v in sorted(batch.items()) if k not in gen.static_batch),
                    )
                )
        gen.storage_sig = _storage_signature(self.module)
        return gen

    def _recheck_item(self, gen, batch):
        """Refresh stale gather tables in place for a new batch.

        Returns False if the graph must be recaptured instead.
        """
        tm, na = batch.get("token_mask"), batch.get("num_atoms_per_token")
        _STATE["stats"]["item_rechecks"] = _STATE["stats"].get("item_rechecks", 0) + 1
        if tm is None or na is None:
            return True
        stale, refreshed = [], 0
        for e in _BC_CACHE:
            try:
                same = (
                    e["token_mask"].shape == tm.shape
                    and torch.equal(e["token_mask"], tm)
                    and torch.equal(e["natpt"], na)
                )
            except Exception:  # noqa: BLE001
                same = False
            if same:
                continue
            r = _bc_refresh(e, tm, na)
            if r is True:
                refreshed += 1
            else:
                stale.append(r)
                if r.startswith("FATAL"):
                    break
        if stale:
            _STATE["stats"]["stale_gather_recaptures"] += 1
            _log(
                "cannot update the gather table in place for the new input (%s), capturing the CUDA graph again"
                % ",".join(stale)
            )
            return False
        if refreshed:
            _STATE["stats"]["regather_inplace"] += 1
            _STATE["stats"]["regather_tables"] += refreshed
            _log(f"updated {refreshed} gather table(s) in place for the new input, reusing the captured CUDA graph")
        return True

    def _item_boundary(self, key, batch):
        """Return the resident graph if it can be reused for the new key, else None."""
        if not _STATE["gens"]:
            return None
        g = _STATE["gens"][-1]
        keep = keep_enabled()
        verdict, names = keep_decision(g.key, getattr(g, "read_names", None), key, keep)
        if verdict == "keep":
            vals = _read_values_differing(g, batch)
            moved = _static_moved(g)
            if vals:
                verdict, names = "drop", ["value:" + n for n in vals] + names
            elif moved:
                verdict, names = "drop", ["static_moved:" + n for n in moved[:5]]
        if verdict == "keep":
            g.key = key
            g.keep_pending = list(names)
            g.last_marker = None  # Force __call__ to revalidate the graph.
            return g
        if verdict == "drop":
            if keep:
                _STATE["stats"]["keep_drops"] += 1
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log(
                    "recapturing the CUDA graph for the new input, changed entries: "
                    f"[{','.join(names[:12])}{',…' if len(names) > 12 else ''}] ("
                    f"{'read by the diffusion step' if keep else KEEP_ENV + '=0, so any change triggers a new capture'})"
                )
        return None

    def __call__(self, batch, xl_noisy, t, si_input, si_trunk, zij_trunk, **kw):
        extra = tuple(sorted((k, v) for k, v in kw.items() if isinstance(v, (bool, int, float, str, type(None)))))
        key = _make_key(batch, xl_noisy, t, si_input, si_trunk, zij_trunk, extra)
        marker = (id(batch), self.rollouts)  # Revalidate the graph when the batch or rollout changes.
        gen = next((g for g in _STATE["gens"] if g.key == key), None)
        try:
            if gen is None:
                gen = self._item_boundary(key, batch)
            if gen is not None and marker != getattr(gen, "last_marker", None):
                # The graph holds parameter addresses, which can change when Lightning moves the model to CPU and back.
                sig = _storage_signature(self.module)
                if sig != gen.storage_sig:
                    _STATE["stats"]["storage_moved_recaptures"] = _STATE["stats"].get("storage_moved_recaptures", 0) + 1
                    _log("Model parameters or buffers moved or changed since capture. Recapturing the CUDA graph.")
                    _STATE["gens"] = [g for g in _STATE["gens"] if g is not gen]
                    _BC_CACHE.clear()
                    _STATE["stats"]["gen_drops"] += 1
                    del gen
                    torch.cuda.synchronize()
                    gen = None
            if gen is not None and marker != getattr(gen, "last_marker", None):
                if not self._recheck_item(gen, batch):
                    _STATE["gens"] = [g for g in _STATE["gens"] if g is not gen]
                    _BC_CACHE.clear()
                    _STATE["stats"]["gen_drops"] += 1
                    del gen
                    torch.cuda.synchronize()
                    gen = None
            if gen is None:
                gen = self._capture(key, batch, xl_noisy, t, si_input, si_trunk, zij_trunk, kw)
            if getattr(gen, "keep_pending", None) is not None:
                _STATE["stats"]["kept"] += 1
                _log(
                    "reusing the captured CUDA graph for the new input "
                    f"(n_atom={gen.static_args['xl_noisy'].shape[-2]}, "
                    f"n_tok={gen.static_args['si_trunk'].shape[-2]}). Changed entries not read by the step: "
                    f"{','.join(gen.keep_pending) or 'none'} kept={_STATE['stats']['kept']}"
                )
                gen.keep_pending = None
            gen.last_marker = marker
            _copy_batch_into(gen.static_batch, batch)
            sa = gen.static_args
            if sa["si_input"].data_ptr() != si_input.data_ptr():
                sa["si_input"].copy_(si_input, non_blocking=True)
            if sa["si_trunk"].data_ptr() != si_trunk.data_ptr():
                sa["si_trunk"].copy_(si_trunk, non_blocking=True)
            if sa["zij_trunk"].data_ptr() != zij_trunk.data_ptr():
                sa["zij_trunk"].copy_(zij_trunk, non_blocking=True)
            sa["xl_noisy"].copy_(xl_noisy, non_blocking=True)
            sa["t"].copy_(t, non_blocking=True)
            gen.graph.replay()
            _STATE["stats"]["replays"] += 1
            return gen.static_out
        except Exception as e:
            if is_oom(e): raise
            _STATE["stats"]["fallbacks"] += 1
            _log(
                f"FALLBACK to eager ({type(e).__name__}: {str(e)[:200]})"
                + (
                    (
                        "  Every diffusion step in this process will run eagerly. Unset "
                        "OF3_CUDA_GRAPHS or the kernel flags."
                    )
                    if "refuses to capture" in str(e)
                    else ""
                )
            )
            if os.environ.get("OF3_GRAPHS_STRICT") == "1":
                raise
            return self.module(
                batch=batch,
                xl_noisy=xl_noisy,
                token_mask=batch["token_mask"],
                atom_mask=batch["atom_mask"],
                t=t,
                si_input=si_input,
                si_trunk=si_trunk,
                zij_trunk=zij_trunk,
                **kw,
            )


def _install_broadcast():
    import openfold3.core.utils.atomize_utils as AU

    global _BC_STOCK
    if _BC_STOCK is not None:
        return
    _BC_STOCK = AU.broadcast_token_feat_to_atoms
    AU.broadcast_token_feat_to_atoms = _broadcast_graphsafe
    n = 0
    for modname, mod in list(sys.modules.items()):
        if (
            modname.startswith("openfold3")
            and mod is not None
            and getattr(mod, "broadcast_token_feat_to_atoms", None) is _BC_STOCK
        ):
            setattr(mod, "broadcast_token_feat_to_atoms", _broadcast_graphsafe)
            n += 1
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(f"replaced broadcast_token_feat_to_atoms in {n} modules with a cached gather checked against the original")


def enable():
    if _STATE["enabled"]:
        return
    from openfold3.core.model.structure import diffusion_module as DM

    SD = DM.SampleDiffusion
    stock_forward = SD.forward
    global _STOCK_FORWARD
    _STOCK_FORWARD = stock_forward

    def forward(
        self,
        batch,
        si_input,
        si_trunk,
        zij_trunk,
        noise_schedule,
        no_rollout_samples,
        use_conditioning=True,
        chunk_size=None,
        use_deepspeed_evo_attention=False,
        use_cueq_triangle_kernels=False,
        use_triton_triangle_kernels=False,
        use_lma=False,
        use_high_precision_attention=False,
        _mask_trans=True,
    ):
        # The loop below is a copy of upstream's SampleDiffusion.forward (0.4.1). The main change is
        # that self.diffusion_module(...) is routed through GraphedStep.
        if other_allocator := torch.cuda.is_initialized() and torch.cuda.get_allocator_backend() == "cudaMallocAsync":
            of3_users_code.tell("cuda_graphs", "it needs PyTorch's own allocator, not cudaMallocAsync")
        if eager := other_allocator or of3_users_code.steered():
            use_deepspeed_evo_attention = False
        if self.training or torch.is_grad_enabled() or eager:
            return stock_forward(
                self,
                batch=batch,
                si_input=si_input,
                si_trunk=si_trunk,
                zij_trunk=zij_trunk,
                noise_schedule=noise_schedule,
                no_rollout_samples=no_rollout_samples,
                use_conditioning=use_conditioning,
                chunk_size=chunk_size,
                use_deepspeed_evo_attention=use_deepspeed_evo_attention,
                use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                use_triton_triangle_kernels=use_triton_triangle_kernels,
                use_lma=use_lma,
                use_high_precision_attention=use_high_precision_attention,
                _mask_trans=_mask_trans,
            )
        if not hasattr(self, "_graphed_step"):
            self._graphed_step = GraphedStep(self.diffusion_module)
        step = self._graphed_step
        step.rollouts += 1
        # DeepSpeed attention launches on the legacy default stream, which cannot be captured.
        if use_deepspeed_evo_attention:
            use_deepspeed_evo_attention = False
            _STATE["stats"]["ds4sci_off_rollouts"] += 1
            if _STATE["stats"]["ds4sci_off_rollouts"] == 1:
                _log(
                    "use_deepspeed_evo_attention=True is ignored by the CUDA-graph sampler, because DS4Sci kernels "
                    "cannot be captured. Using cuEquivariance or torch attention instead [ds4sci_off_rollouts]"
                )
        kw = dict(
            use_conditioning=use_conditioning,
            chunk_size=chunk_size,
            use_deepspeed_evo_attention=use_deepspeed_evo_attention,
            use_cueq_triangle_kernels=use_cueq_triangle_kernels,
            use_triton_triangle_kernels=use_triton_triangle_kernels,
            use_lma=use_lma,
            use_high_precision_attention=use_high_precision_attention,
            _mask_trans=_mask_trans,
        )
        atom_mask = batch["atom_mask"]
        batch_dim, num_atoms = atom_mask.shape[0], atom_mask.shape[-1]
        xl = noise_schedule[0] * torch.randn(
            (batch_dim, no_rollout_samples, num_atoms, 3), device=atom_mask.device, dtype=atom_mask.dtype
        )
        # Copy the schedule to the host once per rollout for the `c_tau > gamma_min` test.
        schedule_host = noise_schedule.detach().to("cpu") if noise_schedule.is_cuda else noise_schedule
        _STATE["stats"]["host_schedule_rollouts"] += int(noise_schedule.is_cuda)
        for tau, c_tau in enumerate(schedule_host[1:]):
            xl = DM.centre_random_augmentation(xl=xl, atom_mask=atom_mask)
            gamma = self.gamma_0 if c_tau > self.gamma_min else 0
            t = noise_schedule[tau] * (gamma + 1)
            noise = self.noise_scale * torch.sqrt(t**2 - noise_schedule[tau] ** 2) * torch.randn_like(xl)
            xl_noisy = xl + noise
            xl_denoised = step(batch, xl_noisy, t.to(xl_noisy.device), si_input, si_trunk, zij_trunk, **kw)
            delta = (xl_noisy - xl_denoised) / t
            dt = c_tau - t
            xl = xl_noisy + self.step_scale * dt * delta
        _STATE["stats"]["eager_steps"] += 0
        return xl

    SD.forward = forward
    _install_broadcast()
    _STATE["enabled"] = True
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log("SampleDiffusion.forward patched (CUDA-graph diffusion step)")


def stats():
    return dict(_STATE["stats"], gens_live=len(_STATE["gens"]))
