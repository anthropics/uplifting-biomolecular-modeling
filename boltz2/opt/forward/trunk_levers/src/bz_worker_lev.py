#!/usr/bin/env python3
"""Persistent Boltz-2 worker that predicts many (input, seed) pairs with one model load.

In seeded runs, each pair starts from the RNG state that `boltz predict --seed s` has after building
the model, so random numbers match an upstream run on that input alone. Upstream's RNG stream was
audited in boltz 2.2.1's main.py, pytorch_lightning 2.5.0 and torch's DataLoader.
"""

import os, sys, json, time, glob, shutil, hashlib, random, datetime, subprocess, socket, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--batch", required=True, help="Path to the batch JSON file ({tag, items:[{name, uid, yaml, seeds:[...]}], seeds, cache, checkpoint, out_dir, write_full_pae}).")
ap.add_argument("--mode", default="fast", choices=["fast", "slow"], help="fast = restore captured post-construction RNG states; slow = rebuild the module per seed")
ap.add_argument("--kernels", default="off")
ap.add_argument("--num_workers", type=int, default=1)
ap.add_argument("--pipeline", type=int, default=0, help="Set to 1 to featurize the next input while the current prediction runs.")
ap.add_argument("--keep_on_gpu", type=int, default=0, help="Set to 1 to keep the model on the GPU between predictions.")
args = ap.parse_args()
B = json.load(open(args.batch))
T0 = time.time()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


LOG = {"events": [], "per_item": [], "env": {}}


def ev(evname, **kw):
    LOG["events"].append({"t": round(time.time() - T0, 3), "utc": utc(), "event": evname, **kw})
    print(f"[worker {utc()}] {evname} {kw}", flush=True)


import torch

torch.set_grad_enabled(False)
torch.set_float32_matmul_precision("highest")  # Matches upstream main.py.
from rdkit import Chem

Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
for key in ["CUEQ_DEFAULT_CONFIG", "CUEQ_DISABLE_AOT_TUNING"]:
    os.environ[key] = os.environ.get(key, "1")
from pathlib import Path
from dataclasses import asdict
from pytorch_lightning import Trainer, seed_everything
import boltz.main as BM
from boltz.main import (
    Boltz2DiffusionParams,
    PairformerArgsV2,
    MSAModuleArgs,
    BoltzSteeringParams,
    BoltzProcessedInput,
    filter_inputs_structure,
)
from boltz.data.types import Manifest
from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
from boltz.data.write.writer import BoltzWriter
from boltz.model.models.boltz2 import Boltz2
import warnings

warnings.filterwarnings("ignore", ".*that has Tensor Cores. To properly utilize them.*")
ev("imports_done", torch=torch.__version__, device=torch.cuda.get_device_name(0))
import boltz_trunk_levers as _LEV; LOG["env"]["boltz_levers"] = list(_LEV.apply()); ev("levers", levers=LOG["env"]["boltz_levers"])
import atexit as _ax; _ax.register(lambda: (LOG.__setitem__("lever_report", _LEV.report()), json.dump(LOG, open(KD / f"{B['tag']}_worker_log.json", "w"), indent=1)) if "KD" in globals() else None)
if os.environ.get("BOLTZ_CHUNK", "stock") == "off":
    from boltz.data import const as _const

    _const.chunk_size_threshold = 10**9
    from boltz.model.layers.triangular_attention.attention import TriangleAttention as _TA

    _orig_ta_fwd = _TA.forward

    def _ta_fwd(self, x, mask=None, chunk_size=None, use_kernels=False):
        return _orig_ta_fwd(self, x, mask=mask, chunk_size=None, use_kernels=use_kernels)

    _TA.forward = _ta_fwd
    LOG["env"]["chunk_mode"] = "off (chunk_size_threshold=1e9, tri-attn chunk None)"
else:
    LOG["env"]["chunk_mode"] = "stock"
if args.keep_on_gpu:
    from pytorch_lightning.strategies.strategy import Strategy as _PLStrategy

    _orig_teardown = _PLStrategy.teardown

    def _teardown_keep(self):
        # Same as Strategy.teardown, but leaves the model on the GPU.
        from lightning_fabric.utilities.optimizer import _optimizers_to_device

        _optimizers_to_device(self.optimizers, torch.device("cpu"))
        self.precision_plugin.teardown()
        assert self.accelerator is not None
        self.accelerator.teardown()
        self.checkpoint_io.teardown()

    _PLStrategy.teardown = _teardown_keep
    ev("patch_keep_on_gpu")

CACHE = Path(B["cache"])
CKPT = B["checkpoint"]
OUT = Path(B["out_dir"])
OUT.mkdir(parents=True, exist_ok=True)
KD = Path(B["kit_dir"])
KD.mkdir(parents=True, exist_ok=True)
KERN = args.kernels == "on"
PRED = B["predict"]
OPTS = B.get("options") or {}
mol_dir = CACHE / "mols"
ccd_path = CACHE / "ccd.pkl"


def stock_model_kwargs():
    # Follows main.py.
    diffusion_params = Boltz2DiffusionParams()
    diffusion_params.step_scale = float(B["step_scale"])
    pairformer_args = PairformerArgsV2()
    # Follows main.py:1240-1244.
    msa_args = MSAModuleArgs(subsample_msa=bool(OPTS.get("subsample_msa", False)), num_subsampled_msa=int(OPTS.get("num_subsampled_msa", 1024)), use_paired_feature=True)
    # Follows main.py:1309-1311.
    steering_args = BoltzSteeringParams()
    steering_args.fk_steering = steering_args.physical_guidance_update = bool(OPTS.get("use_potentials", False))
    predict_args = {"recycling_steps": PRED["recycling_steps"], "sampling_steps": PRED["sampling_steps"], "diffusion_samples": PRED["diffusion_samples"],
                    "max_parallel_samples": PRED["max_parallel_samples"],
                    "write_confidence_summary": True, "write_full_pae": bool(B["write_full_pae"]), "write_full_pde": bool(B["write_full_pde"])}
    return dict(
        predict_args=predict_args,
        map_location="cpu",
        diffusion_process_args=asdict(diffusion_params),
        ema=False,
        use_kernels=KERN,
        pairformer_args=asdict(pairformer_args),
        msa_args=asdict(msa_args),
        steering_args=asdict(steering_args),
    )


# Parse inputs in fresh child processes, since RDKit's conformer RNG is process-global and unseeded upstream.
from boltz2_opt import prep as _prep, skipped as SK, writer as WR

PREP = _prep.zygote()
LOG["env"]["prep"] = PREP.describe()
# Same arguments as main.py predict, with the caller's overrides.
PROCESS_INPUTS_KW = dict(dict(use_msa_server=False, msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy", preprocessing_threads=1, max_msa_seqs=8192), boltz2=True,
                         **{k: OPTS[k] for k in ("use_msa_server", "msa_server_url", "msa_pairing_strategy", "preprocessing_threads", "max_msa_seqs") if k in OPTS})


def process_item(it):
    """Parse one YAML in a fresh child process, using the output layout of main.py.

    Returns (staging_dir, processed, seconds, skip), where `skip` is the reason upstream skipped the
    input, or None.
    """
    data = Path(it["yaml"])
    out_dir = OUT / f"boltz_results_{data.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    t = time.time()
    res = PREP.parse(str(data), str(out_dir), str(ccd_path), str(mol_dir), digest=it.get("digest"), **PROCESS_INPUTS_KW)
    sys.stdout.write(res.out)
    sys.stdout.flush()
    sys.stderr.write(res.err)
    sys.stderr.flush()
    if res.rc != 0:
        raise RuntimeError(f"Failed to parse {data} (exit code {res.rc}). See the traceback above.")
    manifest = Manifest.load(out_dir / "processed" / "manifest.json")
    processed_dir = out_dir / "processed"
    processed = BoltzProcessedInput(
        manifest=manifest,
        targets_dir=processed_dir / "structures",
        msa_dir=processed_dir / "msa",
        constraints_dir=(processed_dir / "constraints") if (processed_dir / "constraints").exists() else None,
        template_dir=(processed_dir / "templates") if (processed_dir / "templates").exists() else None,
        extra_mols_dir=(processed_dir / "mols") if (processed_dir / "mols").exists() else None,
    )
    skip = None
    if it["name"] not in [r.id for r in manifest.records]:
        skip = SK.reason(SK.stock_error(res.out, res.err, data.stem))
        print(SK.line(it["name"], skip), flush=True)
        LOG.setdefault("skipped", []).append(
            {"name": it["name"], "uid": it.get("uid"), "yaml": str(data), "reason": skip, "utc": utc()}
        )
        ev("item_skipped", item=it["name"][:40], reason=skip[:160])
        json.dump(LOG, open(KD / f"{B['tag']}_worker_log.json", "w"), indent=1)
    # Stage predictions outside out_dir, since out_dir/predictions/ may hold files from another run.
    unmoved = KD / "unmoved" / it["name"]
    shutil.rmtree(unmoved / "predictions", ignore_errors=True)
    return unmoved, processed, round(time.time() - t, 3), skip


# ---------------- RNG state capture
def rng_state():
    return {
        "torch": torch.get_rng_state().clone(),
        "np": np.random.get_state(),
        "py": random.getstate(),
        "cuda": torch.cuda.get_rng_state().clone(),
    }


def rng_set(st):
    torch.set_rng_state(st["torch"])
    np.random.set_state(st["np"])
    random.setstate(st["py"])
    torch.cuda.set_rng_state(st["cuda"])


def rng_digest(st):
    h = hashlib.sha256()
    h.update(st["torch"].numpy().tobytes())
    h.update(repr(st["np"][1].tolist() if hasattr(st["np"][1], "tolist") else st["np"][1]).encode())
    h.update(str(st["np"][2:]).encode())
    h.update(repr(st["py"]).encode())
    h.update(st["cuda"].numpy().tobytes())
    return h.hexdigest()[:16]


def build_model(seed):
    """Seed, then build the model on CPU as upstream does."""
    seed_everything(seed)
    t = time.time()
    m = Boltz2.load_from_checkpoint(CKPT, strict=True, **stock_model_kwargs())
    m.eval()
    return m, round(time.time() - t, 3)


MODEL = None
POST_CTOR = {}
SEEDS_ALL = sorted({s for it in B["items"] for s in it.get("seeds", B.get("seeds", [0]))})
ev("build_start")
MODEL, dt = build_model(SEEDS_ALL[0])
POST_CTOR[SEEDS_ALL[0]] = rng_state()
LOG["env"]["build_first_s"] = dt
ev("build_first_done", s=dt, seed=SEEDS_ALL[0], rng=rng_digest(POST_CTOR[SEEDS_ALL[0]]))
# Record the post-construction RNG state for each remaining seed with a throwaway build. Building on
# the meta device would skip torch RNG calls.
if args.mode == "fast":
    for s in SEEDS_ALL[1:]:
        seed_everything(s)
        t = time.time()
        tmp = Boltz2(**{**{k: v for k, v in MODEL.hparams.items() if k not in ("validators",)}})
        POST_CTOR[s] = rng_state()
        del tmp
        ev("ctor_replay", seed=s, s=round(time.time() - t, 2), rng=rng_digest(POST_CTOR[s]))


DIGS = {}
TRUNK_FOUND = []
_orig_ps = Boltz2.predict_step


def _ps(self, batch, batch_idx, dataloader_idx=0):
    d = {}
    torch.cuda.synchronize()
    t = time.time()
    # Multi-GPU runs skip this non-finite check to keep the ranks in sync.
    if SK.one_gpu() and not hasattr(self, "_trunk_check"):
        self._trunk_check = self.diffusion_conditioning.register_forward_pre_hook(
            SK.trunk_check(TRUNK_FOUND), with_kwargs=True
        )
    TRUNK_FOUND.clear()
    tokens, templates = (batch[key].shape[1] if key in batch else 0 for key in ("token_pad_mask", "template_mask"))
    # Above this size, tensors exceed 2^32 elements, where upstream layers are untested.
    d.update(tokens=tokens, large=tokens**2 * max(4, templates) > 4096**2 * 4)
    r = _orig_ps(self, batch, batch_idx, dataloader_idx); torch.cuda.synchronize()
    d["model_s"] = round(time.time() - t, 3); d["peak_mem_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    # Upstream returns {"exception": True} after a CUDA out-of-memory error.
    d["upstream_skipped"] = bool(isinstance(r, dict) and r.get("exception"))
    try:
        d["name"] = batch["record"][0].id
    except Exception:
        pass
    d["not_finite"] = TRUNK_FOUND + SK.not_finite(r)
    DIGS["last"] = d
    # Report a failure so the writer writes nothing for non-finite output.
    return {"exception": True} if d["not_finite"] else r


Boltz2.predict_step = _ps


def room_for_cusolver(*_):  # Free cached trunk memory after the first diffusion step so cuSOLVER can allocate.
    FIRST_STEP.remove()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


if SK.one_gpu():
    FIRST_STEP = MODEL.structure_module.score_model.register_forward_hook(room_for_cusolver)

TRAINER = None


def make_trainer(out_dir, processed, write_embeddings=False):
    # Follows main.py:1252 for --write_embeddings.
    pred_writer = BoltzWriter(
        data_dir=processed.targets_dir,
        output_dir=out_dir / "predictions",
        output_format=B["output_format"],
        boltz2=True,
        write_embeddings=write_embeddings or bool(OPTS.get("write_embeddings", False)),
    )
    return Trainer(
        default_root_dir=out_dir,
        strategy="auto",
        callbacks=[pred_writer],
        accelerator="gpu",
        devices=1,
        precision="bf16-mixed",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )


# ---------------- upstream's affinity leg, run in a subprocess after structure prediction
from boltz2_opt import affinity_leg as AL, torn

FIRST_RNG = {}


def warm_affinity_leg(processed):
    """Start the affinity subprocess early if the input requests affinity."""
    if any(getattr(r, "affinity", None) for r in processed.manifest.records):
        AL.warm()


def run_affinity_leg(out_dir, processed, it, s):
    """Run upstream's affinity model, if requested, and return the elapsed seconds.

    Call this before the outputs are moved, since it reads and writes files under predictions/.
    """
    rec = processed.manifest.records[0]
    if not rec.affinity:
        return None
    WR.wait_item(rec.id)  # Wait for any background write of `pre_affinity_{id}.npz`, which the affinity model reads.
    t = time.time()
    ev("affinity_leg_start", item=it["name"][:40], seed=s)
    mk = stock_model_kwargs()
    req = AL.request(
        out_dir=out_dir,
        targets_dir=processed.targets_dir,
        msa_dir=processed.msa_dir,
        constraints_dir=processed.constraints_dir,
        template_dir=processed.template_dir,
        extra_mols_dir=processed.extra_mols_dir,
        cache=CACHE,
        mol_dir=mol_dir,
        num_workers=args.num_workers,
        diffusion_process_args=mk["diffusion_process_args"],
        pairformer_args=mk["pairformer_args"],
        msa_args=mk["msa_args"],
        **(OPTS.get("affinity") or {}),
    )
    rng = rng_state()
    # In unseeded runs, reuse one CPU RNG state, since the affinity model is rebuilt for each new state.
    if "drawn" in it:
        rng = FIRST_RNG.setdefault("state", rng) | {"cuda": rng["cuda"]}
    path = AL.write_request(KD / "_affinity_leg" / f"{it['name']}_s{s}", req, rng)
    sys.stdout.flush()
    sys.stderr.flush()
    # Offload the model only if it is unoptimized (`bare`), since optimizations hold references to its weights.
    if OPTS.get("bare"):
        MODEL.cpu()
    rc = AL.execute(path)
    if OPTS.get("bare"):
        MODEL.to(DEV)
    out_json = out_dir / "predictions" / rec.id / f"affinity_{rec.id}.json"
    dt = round(time.time() - t, 3)
    if why := AL.failure(rc, out_json):
        if out_json.is_file():
            out_json.unlink()  # Leave no partial result behind after a failed affinity run.
        ev("affinity_leg_failed", item=it["name"][:40], seed=s, rc=rc, s=dt, reason=why)
        LOG.setdefault("failed", []).append({"name": it["name"], "seed": s, "reason": why})
        # Delete another run's affinity result so it is not left next to the new structure.
        if B["override"] and out_json.with_name(f"pre_affinity_{rec.id}.npz").exists():
            (OUT / "by_seed" / it["name"] / f"s{s}" / out_json.name).unlink(missing_ok=True)
        return dt
    ev("affinity_leg_done", item=it["name"][:40], seed=s, s=dt)
    return dt


ITEMS = B["items"]
LOG["env"]["affinity_leg"] = AL.leg_form()
# Run the kernel checks now, outside the first item's timing.
try:
    from boltz2_opt import kernels as _KC

    if _KC._STATE.get("installed") and not _KC._STATE.get("stepped"):
        _t_kc = time.time()
        _KC.first_step(MODEL)
        ev("kernels_first_step", s=round(time.time() - _t_kc, 3))
except ImportError:
    pass

# Pipelined path: replicate Lightning's predict loop, featurizing the next pair while predicting the current one.
from pytorch_lightning.strategies.single_device import SingleDeviceStrategy  # noqa

DEV = torch.device("cuda:0")
# Per-input seeds drawn when the caller gave no seed.
DRAWN = {it["name"]: it["drawn"] for it in B["items"] if "drawn" in it}


def make_iter(processed, s):
    """Set the RNG state, then create the DataLoader iterator."""
    dm = Boltz2InferenceDataModule(
        manifest=processed.manifest,
        target_dir=processed.targets_dir,
        msa_dir=processed.msa_dir,
        mol_dir=mol_dir,
        num_workers=args.num_workers,
        constraints_dir=processed.constraints_dir,
        template_dir=processed.template_dir,
        extra_mols_dir=processed.extra_mols_dir,
        override_method=OPTS.get("method"),
    )
    seed_everything(DRAWN[processed.manifest.records[0].id], verbose=False) if DRAWN else rng_set(POST_CTOR[s])
    dl = dm.predict_dataloader()
    if SK.one_gpu():
        SK.one_try(dl.dataset)
    it_ = iter(dl)  # iter() draws base_seed from the CPU generator, as Lightning's fetcher does.
    st = rng_state()  # Matches upstream's RNG state right after the iterator is created.
    return dm, dl, it_, st


def predict_pipelined(dm, it_, st, out_dir, processed):
    # Follows main.py:1252 for --write_embeddings.
    writer = BoltzWriter(
        data_dir=processed.targets_dir,
        output_dir=out_dir / "predictions",
        output_format=B["output_format"],
        boltz2=True,
        write_embeddings=bool(OPTS.get("write_embeddings", False)),
    )
    t_handoff = time.time()
    # Without DataLoader workers, featurization runs in this process, so restore the RNG state
    # before next() to match upstream.
    if not args.num_workers:
        rng_set(st)
    try:
        batch = next(it_)
    except StopIteration:
        raise RuntimeError(
            "the DataLoader returned no batch for an input that is listed in the Boltz-2 manifest"
        ) from None
    except RuntimeError as e:
        if not (SK.one_gpu() and isinstance(e.__cause__ or e, SK.NoFeatures)):
            raise
        sys.excepthook(*sys.exc_info())
        DIGS["last"] = {"no_features": True}
        return None
    t_handoff = time.time() - t_handoff
    if args.num_workers:
        rng_set(st)
    with torch.inference_mode():  # Trainer.predict uses inference_mode=True by default.
        t_h2d = time.time()
        batch = dm.transfer_batch_to_device(batch, DEV, 0)  # Follows strategy.batch_to_device.
        t_h2d = time.time() - t_h2d
        with torch.autocast("cuda", dtype=torch.bfloat16):  # Matches the bf16-mixed predict_step_context.
            pred = MODEL.predict_step(batch, 0, 0)
        if not pred["exception"] and (
            OPTS.get("use_potentials")
            or any(batch[k].any() for k in ("contact_pair_index", "template_force") if k in batch)
        ):
            arrays = (
                batch["ref_element"][0].argmax(-1),
                batch["ref_pos"][0],
                pred["coords"],
                pred.get("confidence_score", torch.zeros(len(pred["coords"]))),
            )
            # `s` is the current seed, a global set by the loop below.
            print(torn.warning(OUT, out_dir.name, s, *(x.float().cpu().numpy() for x in arrays)), end="", flush=True)
        t_write = time.time()
        writer.write_on_batch_end(None, MODEL, pred, None, batch, 0, 0)
        t_write = time.time() - t_write
    DIGS.setdefault("last", {}).update(
        handoff_s=round(t_handoff, 3), h2d_s=round(t_h2d, 3), write_call_s=round(t_write, 3)
    )
    try:
        next(it_)
    except StopIteration:
        pass
    return pred


if args.pipeline:
    MODEL.to(DEV)
    MODEL.eval()

    def writer_collect():
        rows = {(r["name"], r["seed"]): r for r in LOG["per_item"]}
        for c in WR.collect():
            row = rows.get((c["name"], c["seed"]))
            if row is not None:
                if c["kind"] == "write":
                    row["bg_write_s"] = c.get("write_s")
                else:
                    row["files"] = c.get("files")
                    row["bg_move_s"] = c.get("move_s")
                    row["writer"] = "done" if c["ok"] else "failed"
            if not c["ok"]:
                uid = next((i.get("uid") for i in ITEMS if i["name"] == c["name"]), None)
                LOG.setdefault("failed", []).append(
                    {
                        "name": c["name"],
                        "uid": uid,
                        "seed": c["seed"],
                        "reason": f"writer_overlap {c['kind']} failed: {c.get('error')}",
                        "utc": utc(),
                    }
                )
                ev(
                    "item_failed",
                    item=str(c["name"])[:40],
                    seed=c["seed"],
                    reason=f"writer_overlap:{c['kind']}:{c.get('error')}"[:200],
                )

    pairs = [(it, s) for it in ITEMS for s in it.get("seeds", B.get("seeds", [0]))]
    PROC = {}

    def get_proc(it):
        if it["name"] not in PROC:
            PROC[it["name"]] = process_item(it)
            if PROC[it["name"]][3] is None:
                warm_affinity_leg(PROC[it["name"]][1])
        return PROC[it["name"]]

    def ready(k):
        """Return the index of the first pair at or after `k` whose input was not skipped, or len(pairs)."""
        return SK.next_ready(k, len(pairs), lambda i: get_proc(pairs[i][0])[3] is not None)

    k = ready(0)
    if k < len(pairs):
        it0, s0 = pairs[k]
        out_dir0, processed0, _, _ = get_proc(it0)
        nxt = make_iter(processed0, s0)
    while k < len(pairs):
        it, s = pairs[k]
        t_item = time.time()
        out_dir, processed, t_proc, _ = get_proc(it)
        dm, dl, it_, st = nxt
        # Create the next iterator now so featurization overlaps this prediction.
        k2 = ready(k + 1)
        if k2 < len(pairs):
            it2, s2 = pairs[k2]
            od2, pr2, _, _ = get_proc(it2)
            nxt = make_iter(pr2, s2)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t_pred = time.time()
        DIGS["last"] = {}
        WR.begin_item(it["name"], s)
        predict_pipelined(dm, it_, st, out_dir, processed)
        torch.cuda.synchronize()
        t_pred = time.time() - t_pred
        del it_, dl, dm
        why_failed = SK.failed_reason(DIGS.get("last"))
        if why_failed:
            LOG.setdefault("failed", []).append(
                {"name": it["name"], "uid": it.get("uid"), "seed": s, "reason": why_failed, "utc": utc()}
            )
            ev("item_failed", item=it["name"][:40], seed=s, reason=why_failed)
            if not SK.one_gpu():
                SK.with_every_rank(k)
        # With several GPUs, every rank must call `run_affinity_leg`, even after a failure.
        t_aff = None if why_failed and SK.one_gpu() else run_affinity_leg(out_dir, processed, it, s)
        pred = out_dir / "predictions" / it["name"]
        dst = OUT / "by_seed" / it["name"] / f"s{s}"
        dst.mkdir(parents=True, exist_ok=True)
        files = WR.finish_item(it["name"], s, pred, dst)
        LOG["per_item"].append(
            {
                "name": it["name"],
                "uid": it.get("uid"),
                "seed": s,
                "predict_s": round(t_pred, 3),
                "item_s": round(time.time() - t_item, 3),
                **DIGS.get("last", {}),
                "process_inputs_s": t_proc,
                "affinity_s": t_aff,
                "files": [os.path.basename(f) for f in files] if files is not None else None,
                "finished_utc": utc(),
                "pipeline": 1,
                **({"writer": "pending"} if files is None else {}),
            }
        )
        ev(
            "item_done",
            item=it["name"][:40],
            seed=s,
            predict_s=round(t_pred, 2),
            model_s=DIGS.get("last", {}).get("model_s"),
        )
        writer_collect()
        json.dump(LOG, open(KD / f"{B['tag']}_worker_log.json", "w"), indent=1)
        k = k2
    WCENSUS = WR.join()
    writer_collect()
    LOG["writer_census"] = WCENSUS
    LOG["total_wall_s"] = round(time.time() - T0, 1)
    json.dump(LOG, open(KD / f"{B['tag']}_worker_log.json", "w"), indent=1)
    ev("done", total_s=LOG["total_wall_s"], writer_failed=WR.failed_count())
    sys.exit(1 if WR.failed_count() or any(r.get("no_features") for r in LOG["per_item"]) else 0)

for it in ITEMS:
    out_dir, processed, t_proc, skip = process_item(it)
    if skip:
        continue
    warm_affinity_leg(processed)
    for s in it.get("seeds", B.get("seeds", [0])):
        t_item = time.time()
        # Restore the RNG state saved after building the model with this seed.
        rng_set(POST_CTOR[s])
        data_module = Boltz2InferenceDataModule(
            manifest=processed.manifest,
            target_dir=processed.targets_dir,
            msa_dir=processed.msa_dir,
            mol_dir=mol_dir,
            num_workers=args.num_workers,
            constraints_dir=processed.constraints_dir,
            template_dir=processed.template_dir,
            extra_mols_dir=processed.extra_mols_dir,
            override_method=OPTS.get("method"),
        )
        trainer = make_trainer(out_dir, processed)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t_pred = time.time()
        DIGS["last"] = {}
        trainer.predict(MODEL, datamodule=data_module, return_predictions=False)
        torch.cuda.synchronize()
        t_pred = time.time() - t_pred
        why_failed = SK.failed_reason(DIGS.get("last"))
        if why_failed:
            LOG.setdefault("failed", []).append(
                {"name": it["name"], "uid": it.get("uid"), "seed": s, "reason": why_failed, "utc": utc()}
            )
            ev("item_failed", item=it["name"][:40], seed=s, reason=why_failed)
        t_aff = run_affinity_leg(out_dir, processed, it, s)
        pred = out_dir / "predictions" / it["name"]
        dst = OUT / "by_seed" / it["name"] / f"s{s}"
        dst.mkdir(parents=True, exist_ok=True)
        files = sorted(glob.glob(str(pred / "*")))
        for f in files:
            WR.move_file(f, dst / os.path.basename(f))
        LOG["per_item"].append(
            {
                "name": it["name"],
                "uid": it.get("uid"),
                "seed": s,
                "predict_s": round(t_pred, 3),
                "item_s": round(time.time() - t_item, 3),
                **DIGS.get("last", {}),
                "process_inputs_s": t_proc,
                "affinity_s": t_aff,
                "files": [os.path.basename(f) for f in files],
                "finished_utc": utc(),
            }
        )
        ev(
            "item_done",
            item=it["name"][:40],
            seed=s,
            predict_s=round(t_pred, 2),
            model_s=DIGS.get("last", {}).get("model_s"),
        )
        json.dump(LOG, open(KD / f"{B['tag']}_worker_log.json", "w"), indent=1)
LOG["total_wall_s"] = round(time.time() - T0, 1)
json.dump(LOG, open(KD / f"{B['tag']}_worker_log.json", "w"), indent=1)
ev("done", total_s=LOG["total_wall_s"])
