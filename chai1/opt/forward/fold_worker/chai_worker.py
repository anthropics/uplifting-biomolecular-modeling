"""Run Chai-1 on several inputs and seeds in one persistent process.

`--levels` selects the optimizations: W1 keeps the TorchScript modules loaded and the ESM model on
the GPU, W2 reuses the feature context across seeds, and W5 caches ESM embeddings across inputs.

Usage:
    python chai_worker.py <uid>[,<uid>...] <seeds> <out_root> [--tag TAG] [--levels W1,W2,W5]
"""

import os, sys, json, time, argparse, tempfile, traceback, gc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
# Make the kit's chai_proto importable from $KIT.
if os.environ.get("KIT"): sys.path.insert(0, os.environ["KIT"])
import chai_proto as cp

ap = argparse.ArgumentParser()
ap.add_argument("uids")
ap.add_argument("seeds")
ap.add_argument("out_root")
ap.add_argument("--tag", default="worker")
ap.add_argument("--levels", default="W1,W2,W5", help="Comma-separated list of optimizations to enable: W1, W2, W5. Default: all three.")
ap.add_argument("--msa_dir", default="msa_local")
a = ap.parse_args()
levels = set(a.levels.split(","))
if levels - {"W1", "W2", "W5"}: ap.error(f"unknown optimization(s) {sorted(levels - {'W1', 'W2', 'W5'})}, expected W1, W2 or W5")
uids = a.uids.split(",")
seeds = [s if s == "none" else int(s) for s in a.seeds.split(",")]

t_proc0 = time.perf_counter()
import numpy as np, torch
import chai_lab
from chai_lab import chai1
import chai_lab.data.dataset.embeddings.esm as esm_mod

device = torch.device(cp.RUN_KW.get("device") or "cuda:0")
_opt_path = lambda v: Path(v) if v else None

_MODULE_CACHE = {}
_orig_load_exported = chai1.load_exported
LOAD_LOG = []


def load_exported_cached(comp_key, device):
    k = (comp_key, str(device))
    if k not in _MODULE_CACHE:
        t0 = time.perf_counter()
        _MODULE_CACHE[k] = _orig_load_exported(comp_key, device)
        _MODULE_CACHE[k]._label = comp_key.replace(".pt", "")
        LOAD_LOG.append((comp_key, round(time.perf_counter() - t0, 2)))
    return _MODULE_CACHE[k]


if "W1" in levels:
    chai1.load_exported = load_exported_cached
    from contextlib import contextmanager

    _orig_esm_model = esm_mod.esm_model

    @contextmanager
    def esm_model_resident(device):
        local_esm_path = esm_mod.downloads_path.joinpath("esm/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt")
        esm_mod.download_if_not_exists(esm_mod.ESM_URL, local_esm_path)
        if len(esm_mod._esm_model) == 0:
            t0 = time.perf_counter()
            if device != torch.device("cuda:0"):
                model = torch.jit.load(local_esm_path, map_location="cpu").to(device)
            else:
                model = torch.jit.load(local_esm_path).to(device)
            esm_mod._esm_model.append(model)
            LOAD_LOG.append(("esm2_3B", round(time.perf_counter() - t0, 2)))
        [model] = esm_mod._esm_model
        model.to(device)
        model.eval()
        yield model

    esm_mod.esm_model = esm_model_resident

# Cache ESM embeddings per sequence across inputs.
ESM_CACHE = {}
ESM_STATS = dict(hits=0, misses=0)
if "W5" in levels:
    _orig_get_ctx = esm_mod._get_esm_contexts_for_sequences

    def _get_ctx_cached(prot_sequences, device):
        need = {s for s in prot_sequences if s not in ESM_CACHE}
        ESM_STATS["hits"] += len(prot_sequences) - len(need)
        ESM_STATS["misses"] += len(need)
        if need:
            ESM_CACHE.update(_orig_get_ctx(prot_sequences=need, device=device))
        ESM_CACHE.update(found := {s: ESM_CACHE.pop(s) for s in prot_sequences})
        # Evict all but the 256 most recently used sequences, since embeddings take about 10 KB per residue.
        for s in list(ESM_CACHE)[:-256]:
            del ESM_CACHE[s]
        return found

    esm_mod._get_esm_contexts_for_sequences = _get_ctx_cached

DET_MODE = cp.apply_deterministic_mode()
env = cp.env_report()
env["deterministic_mode"] = DET_MODE
env["jit_profiling_mode"] = bool(DET_MODE == "off" or os.environ.get("CHAI_JIT_PROFILING_OFF", "1") == "0")
if os.environ.get("MODEL_OPT_VERBOSE") == "1":
    cp.log("ENV", json.dumps(env))
if os.environ.get("MODEL_OPT_VERBOSE") == "1":
    cp.log("LEVELS", sorted(levels), "uids", len(uids), "seeds", seeds)
out_root = Path(a.out_root)
(out_root / a.tag).mkdir(parents=True, exist_ok=True)
summary = []
for di, uid in enumerate(uids):
    # Seed here, since chai-lab draws random rotations before it sets the seed.
    if (DET_MODE != "off" or globals().get("SEED_FIRST")) and seeds[0] != "none":
        torch.manual_seed(seeds[0] % 2**64)
    t_input0 = time.perf_counter()
    spec = cp.input_spec(uid)
    key = spec["key"]
    keep = out_root / a.tag / key
    keep.mkdir(parents=True, exist_ok=True)
    # Use a private scratch directory, since another worker may fold other seeds of this input.
    scratch = tempfile.TemporaryDirectory(prefix=".work_chai_", dir=out_root, ignore_cleanup_errors=True)
    work = Path(scratch.name) / f"{a.tag}__{key}"
    work.mkdir(parents=True)
    # Show final output paths, not scratch paths.
    chai1.print = lambda *words, **how: print(*(str(word).replace(str(work), str(keep)) for word in words), **how)
    fasta = work / f"{key}.fasta"
    msa_dir = cp.ensure_msa_pqt(spec, a.msa_dir)
    rows = []
    t_feat = None
    feature_context = None
    for s in seeds:
        row = dict(
            uid=uid,
            key=key,
            tag=a.tag,
            levels=",".join(sorted(levels)),
            seed=s,
            status="error",
            error="",
            gpu=env["gpu"],
            chai_lab=env["chai_lab"],
            torch=env["torch"],
            input_index_in_process=di,
        )
        t0 = time.perf_counter()
        try:
            if not fasta.exists():
                cp.write_fasta(spec, fasta)
            od = work / f"seed_{s}"
            if feature_context is None or "W2" not in levels:
                tf0 = time.perf_counter()
                # Build the feature context using the identical call + args to run_inference's internal call.
                feature_context = chai1.make_all_atom_feature_context(
                    fasta_file=fasta,
                    output_dir=od,
                    use_esm_embeddings=cp.RUN_KW["use_esm_embeddings"],
                    use_msa_server=cp.RUN_KW["use_msa_server"],
                    msa_server_url=cp.RUN_KW["msa_server_url"],
                    msa_directory=msa_dir,
                    constraint_path=_opt_path(cp.RUN_KW["constraint_path"]),
                    use_templates_server=cp.RUN_KW["use_templates_server"],
                    templates_path=_opt_path(cp.RUN_KW["template_hits_path"]),
                    esm_device=device,
                )
                torch.cuda.synchronize()
                t_feat = time.perf_counter() - tf0
                row["features_s"] = round(t_feat, 3)
            else:
                row["features_s"] = 0.0
                row["features_reused_from_seed"] = seeds[0]
                if feature_context and cp.rotates(fasta):
                    cp.rotate_anew(feature_context, fasta)
            # This loop is identical to run_inference's body after the feature context
            # (chai1.py:526-540): its loop over trunk samples, verbatim.
            n_trunk = int(cp.RUN_KW["num_trunk_samples"])
            all_candidates = []
            for trunk_idx in range(n_trunk):
                cand = chai1.run_folding_on_context(
                    feature_context,
                    output_dir=(od / f"trunk_{trunk_idx}" if n_trunk > 1 else od),
                    num_trunk_recycles=cp.RUN_KW["num_trunk_recycles"],
                    num_diffn_timesteps=cp.RUN_KW["num_diffn_timesteps"],
                    num_diffn_samples=cp.RUN_KW["num_diffn_samples"],
                    recycle_msa_subsample=cp.RUN_KW["recycle_msa_subsample"],
                    seed=s + trunk_idx if s != "none" else None,
                    device=device,
                    low_memory=cp.RUN_KW["low_memory"],
                )
                all_candidates.append(cand)
            cand = chai1.StructureCandidates.concat(all_candidates)
            torch.cuda.synchronize()
            row["wall_s"] = time.perf_counter() - t0
            if not cp.finite(cand):
                raise FloatingPointError(
                    "the prediction contains NaN or infinite values, so it is not saved. Check the weights, and that "
                    "each restraint has a maximum distance."
                )
            if any((keep / f"seed_{s}").glob("*")):
                raise FileExistsError(
                    f"another run has written to {keep}/seed_{s}, so this prediction is not saved. Use "
                    "another --tag or --out_dir."
                )
            row.update(cp.save_seed_outputs(cand, od, keep / f"seed_{s}"))
            row["n_tokens"] = int(cand.pae[0].shape[0])
            row["n_trunk_samples"] = n_trunk
            row["status"] = "ok"
        except Exception as e:
            row["wall_s"] = time.perf_counter() - t0
            row["error"] = (repr(e) + " | " + traceback.format_exc()[-1500:])[:2000]
            cp.log("SEED FAIL", uid, s, row["error"])
            feature_context = None
        row["max_mem_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        rows.append(row)
        if row["status"] != "ok" or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            cp.log(
                "SEED", uid, s, row["status"], "iptm", row.get("iptm"), "wall", round(row["wall_s"], 1),
                "feat", row.get("features_s"),
            )
        else:
            cp.log(f"Predicted {key} (seed {s}) in {row['wall_s']:.1f} s.")
    proc = dict(
        uid=uid,
        key=key,
        tag=a.tag,
        levels=sorted(levels),
        input_wall_s=time.perf_counter() - t_input0,
        n_ok=sum(r["status"] == "ok" for r in rows),
        n=len(rows),
        trunk_samples=int(cp.RUN_KW["num_trunk_samples"]),
        load_log=LOAD_LOG[:],
        env=env,
        input_index_in_process=di,
        esm_cache=dict(ESM_STATS),
        process_wall_so_far_s=time.perf_counter() - t_proc0,
    )
    summary.append(proc)
    scratch.cleanup()
    del feature_context
    gc.collect()
    torch.cuda.empty_cache()
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        cp.log("INPUT DONE", key, proc["n_ok"], "/", len(rows), "input_wall", round(proc["input_wall_s"], 1))
if os.environ.get("MODEL_OPT_VERBOSE") == "1":
    cp.log("WORKER DONE", len(uids), "inputs", "process_wall", round(time.perf_counter() - t_proc0, 1))
sys.exit(0 if all(p["n_ok"] == p["n"] for p in summary) else 2)
