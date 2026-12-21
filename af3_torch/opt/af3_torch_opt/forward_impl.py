"""Forward pass for a single input."""

import gc
import os
import sys
import time
import weakref


def _load_rowpair_xfold():
    import importlib.util

    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rowpair_xfold.py")
    spec = importlib.util.spec_from_file_location("rowpair_xfold", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["rowpair_xfold"] = m
    spec.loader.exec_module(m)
    return m


def _reset_item_state(model, torch):
    """Clear per-item diffusion and kernel caches, returning 1 if a CUDA graph was dropped."""
    dh = getattr(model, "diffusion_head", None)
    st = getattr(dh, "_static", None)
    had_graph = int(isinstance(st, dict) and st.get("graph") is not None)
    if dh is not None and hasattr(dh, "clear_static"):
        dh.clear_static()
    elif dh is not None:
        dh._static = None
    K = getattr(model, "_af3t_kernels", None)
    if K is not None and hasattr(K, "clear_caches"):
        K.clear_caches()
    return had_graph


def _forward_samples(A, model, batch, seed, torch, diff_free=False, item=None, prev_free=False, rpx=None, fastnn=False):
    """Run the trunk, sampler, confidence and distogram heads, as in AF3 `Model.__call__`.

    Confidence runs on every sample, and its outputs are stacked to [S, ...].
    """
    phases = {}
    t_wall = time.time()
    t_trunk = _clock(torch)
    if rpx is None and not prev_free:
        emb = A.run_trunk(model, batch)
        if fastnn:  # Restore upstream's bfloat16 dtype, since the Triton LayerNorm rounds float32 input differently.
            emb["single"] = emb["single"].bfloat16()
    elif rpx is None:
        emb = _run_trunk_prev_free(A, model, batch)
        if item is not None:
            item["prev_free"] = 1
    else:  # Multi-GPU: the pair representation is sharded by rows across ranks.
        if item is not None:
            # RNG state must match on every rank, or ranks sample differently.
            item.setdefault("guards", {})["rng_state"] = rpx.assert_rng_replicated(torch)
        lay = rpx.layout()
        t_st = time.time()
        emb = rpx.run_trunk_sharded_xfold(A, model, batch, lay)
        if item is not None and prev_free:
            item["prev_free"] = 1
            item["prev_free_mode"] = "rowpair_carry"
        torch.cuda.synchronize()
        rpx._mark("trunk_done")
        phases["trunk"] = _stage(torch, t_st)
        rpx.stage_boundary("trunk_done")
        t_st = time.time()
        # Run the distogram head before the sampler, which may offload the pair shard.
        dg = rpx.run_distogram_sharded(model, batch, emb, lay)
        torch.cuda.synchronize()
        phases["distogram"] = _stage(torch, t_st)
    if rpx is None:
        t_wall = _census(torch, phases, "trunk", t_wall)
        if diff_free:
            K = getattr(model, "_af3t_kernels", None)
            if K is not None and hasattr(K, "release_face_workspaces"):
                mb, n_geo, n_mod = K.release_face_workspaces(model)
                if item is not None:
                    item["diff_freed_trimul_mib"] = round(mb, 1)
                    item["diff_freed_trimul"] = {"geometries": n_geo, "modules": n_mod}
    t_sampler = _clock(torch)
    if rpx is None:
        xyz = A.run_diffusion(model, batch, emb, seed=seed)
    else:
        t_st = time.time()
        xyz = rpx.run_diffusion_sharded(model, batch, emb, lay, seed)
        torch.cuda.synchronize()
        rpx._mark("diffusion_done")
        phases["diffusion"] = _stage(torch, t_st)
        # Barrier so every rank finishes diffusion before the heads start point-to-point communication.
        rpx.stage_boundary("diffusion_done")
    if rpx is None:
        t_wall = _census(torch, phases, "sampler", t_wall)
    t_sampled = _clock(torch)
    if diff_free:
        logits = [weakref.ref(v) for k, v in (model.diffusion_head._static or {}).items() if k == "pair_logits"]
        freed_graph = _reset_item_state(model, torch)
        if any(ref() is not None for ref in logits):  # torch.compile can leave the cache in a reference cycle.
            gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if item is not None:
            item["diff_free"] = 1
            item["diff_freed"] = {"step_graph": freed_graph}
    t_conf = _clock(torch)
    if rpx is None:
        confs = [A.run_confidence(model, batch, emb, xyz[s]) for s in range(int(xyz.shape[0]))]
    else:
        # `run_confidence_sharded` is collective, so every rank must call it for each sample. Only
        # rank 0 receives results.
        confs = []
        t_st = time.time()
        for s in range(int(xyz.shape[0])):
            c = rpx.run_confidence_sharded(model, batch, emb, lay, xyz[s])
            confs.append(None if c is None else {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in c.items()})
    t_heads = _clock(torch)
    if item is not None:
        item["phase_s"] = {
            "lm": None,
            "trunk": round(t_sampler - t_trunk, 3),
            "sampler": round(t_sampled - t_sampler, 3),
            "conf": round(t_heads - t_conf, 3),
        }
    if rpx is None:
        dg = A.run_distogram(model, batch, emb)
        _census(torch, phases, "heads", t_wall)
        if phases:
            print(
                "[forward] STAGES "
                + " ".join(f"{k}:peak={v['peak_gb']}GB,wall={v['wall_s']}s" for k, v in phases.items()),
                flush=True,
            )
            if item is not None:
                item["phases"] = phases
    else:
        torch.cuda.synchronize()
        rpx._mark("heads_done")
        phases["heads"] = _stage(torch, t_st)
        print(
            "[forward] STAGES rank=%d %s boundary_sync=%s boundaries=%s"
            % (
                rpx.STATE["rank"],
                " ".join(f"{k}:peak={v['peak_gb']}GB,wall={v['wall_s']}s" for k, v in phases.items()),
                rpx.STATE["stats"].get("boundary_sync"),
                "+".join(rpx.STATE["stats"].get("boundaries") or []),
            ),
            flush=True,
        )
        if item is not None:
            item["phases"] = phases
            item["rowpair_census"] = rpx.census()
        if rpx.STATE["rank"] != 0:
            return None
        dg = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in dg.items()}
    conf = {
        k: (torch.stack([c[k] for c in confs]) if torch.is_tensor(confs[0][k]) else [c[k] for c in confs])
        for k in confs[0]
    }
    return dict(embeddings=emb, atom_positions=xyz, confidence=conf, distogram=dg)


def _clock(torch):
    torch.cuda.synchronize()
    return time.perf_counter()


def _census(torch, phases, name, t_wall):
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not hasattr(cuda, "max_memory_allocated") or not hasattr(cuda, "reset_peak_memory_stats"):
        return time.time()
    cuda.synchronize()
    phases[name] = _stage(torch, t_wall)
    return time.time()


def _stage(torch, t_start):
    rec = {"peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3), "wall_s": round(time.time() - t_start, 2)}
    torch.cuda.reset_peak_memory_stats()
    return rec


def _run_trunk_prev_free(A, model, batch):
    """Run the trunk as in af3_torch_api.py run_trunk, freeing prev embeddings once used."""
    rpx = _load_rowpair_xfold() if "rowpair_xfold" not in sys.modules else sys.modules["rowpair_xfold"]
    b = A._B(model, batch)
    n_iter = model.num_recycles + 1
    tf = A.run_target_feat(model, b)
    N = tf.shape[0]
    import torch

    emb = {
        "pair": torch.zeros(N, N, model.evoformer.pair_channel, device=tf.device),
        "single": torch.zeros(N, model.evoformer.seq_channel, device=tf.device),
        "target_feat": tf,
    }
    for _ in range(n_iter):
        e = model.evoformer(batch=b, prev=rpx.ConsumeOnce(emb), target_feat=tf)
        emb = {"pair": e["pair"].float(), "single": e["single"].float(), "target_feat": tf}
        del e
    return emb
