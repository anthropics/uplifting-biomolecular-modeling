"""Patch OpenFold3 to run with the pair tensor sharded by rows across ranks.

The rollout runs upstream's `model.py:318-420` statements verbatim on this rank's pair rows. All
ranks use rank 0's batch, since featurization may differ between ranks. Only rank 0
writes predictions.
"""

from __future__ import annotations

import multiprocessing
import contextlib
import os
import sys
import random
import time
from typing import Dict, List

import torch

from . import LEVER, FEATS_TAG, FEATS_IDENTICAL, core as C

from opt_core.mem.patchset import PatchSet

PATCHES = PatchSet(LEVER)
GROUP: Dict[str, object] = {}  # Process group info, set by `ensure_group`.

REPLICATED_BY_DESIGN = (
    "s",
    "s_input",
    "m(msa rep; identical RNG stream, checksummed)",
    "atom tensors",
    "triangle_bias[N,N,4] per call (all-gathered)",
    "DiT K/V + token activations",
    "plm_z",
    "rank0 PAE/PDE/contact matrices on HOST at the writer (never on device)",
)
HOST_RESIDENT = (
    "msa/has_deletion/deletion_value (rank 0)",
    "token_bonds (every rank)",
    "z_init_loc between recycles (ROWPAIR_PARK_ZINIT)",
    (
        "z_trunk shard from roll-out entry through the last confidence pass (ROWPAIR_CONF_PARK_ZTRUNK; "
        "heads.ZTrunkPlan, census conf_ztrunk)"
    ),
)


SPREAD_REFUSE_A = 1.0
"""Maximum cross-rank coordinate spread, in Angstrom, before the rollout is rejected.

Set well above the small spread that non-deterministic kernels cause.
"""


class RolloutRefused(RuntimeError):
    pass


def adopt_rank0_coordinates(x):
    """Replace every rank's coordinates with rank 0's and check their spread."""
    c = C.comm()
    if not c.active:
        return x
    x0 = C.fn("bcast", "broadcast_tensordict")(x.contiguous(), src=0)
    x0 = x0.to(x.device) if x0.device != x.device else x0
    spread = (x.float() - x0.float()).abs().amax().reshape(1) if x.numel() else torch.zeros(1, device=x.device)
    c.allreduce_(spread, "max")
    val = float(spread.item())
    from . import msa as MSA

    C.fn("evidence", "record_schedule")(
        diff_noise=("guard" if MSA.sync_policy() == "guard" else "bcast_rank0_state"),
        sampler_exit="rank0_coordinates",
        diff_rank_spread_A=f"{val:.3g}",
    )
    c.log(
        f"[model] sampler exit: using rank 0's coordinates on every rank; diff_rank_spread_A={val:.3g} "
        f"(limit {SPREAD_REFUSE_A})"
    )
    if val > SPREAD_REFUSE_A:
        raise RolloutRefused(
            f"diff_rank_spread_A={val:.3g} > {SPREAD_REFUSE_A}: the diffusion trajectories diverged across ranks"
        )
    return x0


LN_GUARD: Dict[str, object] = {"state": "not_installed", "launches": 0, "split": 0, "unsplittable": 0, "shapes": []}
LN_GUARD_CLASSES = ("openfold3.core.model.primitives.normalization.LayerNorm", "torch.nn.LayerNorm")


def _normalized_dims(ln) -> int:
    shape = getattr(ln, "normalized_shape", None)
    if shape is None:
        shape = getattr(ln, "c_in", None)
    if shape is None:
        return 1
    return len(tuple(shape)) if isinstance(shape, (tuple, list, torch.Size)) else 1


def ln_forward_guarded(orig):
    """Wrap a LayerNorm forward to run large inputs in row blocks."""
    guarded = C.fn("shard", "ln_rows_guarded")

    def forward(self, x, *a, **kw):
        if not torch.is_tensor(x) or x.dim() < 2:
            return orig(self, x, *a, **kw)
        LN_GUARD["launches"] += 1
        n_norm = _normalized_dims(self)
        x3 = x if x.dim() >= 3 else x.unsqueeze(0)
        if x3.dim() - n_norm < 1:
            LN_GUARD["unsplittable"] += 1
            return orig(self, x, *a, **kw)
        # Split along the longest dim outside the normalized dims.
        rows_dim = max(range(x3.dim() - n_norm), key=lambda d: int(x3.shape[d])) - x3.dim()
        pieces = [0]

        def ln(t):
            pieces[0] += 1
            return orig(self, t, *a, **kw)

        out = guarded(ln, x3, rows_dim=rows_dim)
        if pieces[0] > 1:
            LN_GUARD["split"] += 1
            shape = tuple(int(v) for v in x.shape)
            if shape not in LN_GUARD["shapes"] and len(LN_GUARD["shapes"]) < 8:
                LN_GUARD["shapes"].append(shape)
                C.comm().log(
                    f"[ln_guard] LayerNorm on {shape} ({x.numel():,} elements) ran as {pieces[0]} row blocks along "
                    f"dim {rows_dim} (ROWPAIR_LN_GUARD_ELEMS)"
                )
        return out if x.dim() >= 3 else out.squeeze(0)

    return forward


def install_ln_guard() -> str:
    """Patch LayerNorm forwards to run large inputs in row blocks.

    `F.layer_norm` on CUDA fp32 inputs of 2^32 or more elements returns wrong rows.
    """
    record = C.fn("evidence", "record_schedule")
    elems = int(C.fn("dist", "env_float")("ROWPAIR_LN_GUARD_ELEMS", float(C.seam("shard").LN_GUARD_ELEMS)))
    from openfold3.core.model.primitives.normalization import LayerNorm as OF3LayerNorm

    for cls in (OF3LayerNorm, torch.nn.LayerNorm):
        PATCHES.replace(cls, "forward", ln_forward_guarded(cls.forward))
    LN_GUARD["state"] = "installed:" + "+".join(LN_GUARD_CLASSES)
    record(ln_guard=LN_GUARD["state"], ln_guard_elems=elems)
    C.comm().log(
        f"[ln_guard] ln_guard installed: LayerNorm calls ({', '.join(LN_GUARD_CLASSES)}) are split into row blocks at "
        f"{elems:,} elements or more (ROWPAIR_LN_GUARD_ELEMS; 0 disables splitting)"
    )
    return LN_GUARD["state"]


# Collective timeout in seconds, long enough for rank 0 to finish confidence scoring and write outputs.
NCCL_TIMEOUT_S = 7200.0


def ensure_group() -> None:
    """Join this rank to the process group once."""
    from . import world_of

    if world_of() <= 1 or (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    timeout_s = float(os.environ.get("ROWPAIR_NCCL_TIMEOUT_S", "").strip() or NCCL_TIMEOUT_S)
    device_index = 0 if (torch.cuda.is_available() and torch.cuda.device_count() == 1) else None
    D = C.seam("dist")
    # Avoid the default exit code 70, which also signals a query too small to shard.
    D.ABORT_TIMEOUT_S, D.EXIT_TEARDOWN_STUCK = 5.0, 1
    P, r, device = C.fn("dist", "init_from_env")(backend=backend, timeout_s=timeout_s, device_index=device_index)
    got = torch.distributed.get_backend() if torch.distributed.is_initialized() else "none"
    nccl = ".".join(map(str, torch.cuda.nccl.version())) if got == "nccl" else "n/a"
    GROUP.update(
        world=int(P), rank=int(r), backend=got, group_ready=bool(torch.distributed.is_initialized()), device=str(device)
    )
    C.comm().log(
        f"process group ready: backend={got} world={P} mode=S nccl={nccl} rank={r} "
        f"device={device} timeout_s={timeout_s:g}"
    )


def run_trunk_patched(self, batch, num_cycles, inplace_safe=False):
    from . import trunk

    ensure_group()
    N = int(batch["token_mask"].shape[-1])
    t0 = time.time()
    s_input, s, z_loc, lay = trunk.run_trunk_rows(self, batch, num_cycles, inplace_safe=inplace_safe)
    self._tp_layout = lay
    C.comm().log(f"[model] trunk done N={N} P={lay.P} rows {lay.r0}:{lay.r1} in {time.time() - t0:.1f}s")
    return s_input, s, z_loc


LAST_LAYOUT = None


def sample_plan(n_samples: int, batch):
    """Return the sample loop plan, using one pass for pocket-conditioned queries.

    Pocket sampling needs all samples at once.
    """
    from .. import sample_loop as SLB
    from openfold3.core.model.structure.pocket_constraints import _pocket_sampling_enabled

    plan = SLB.plan_for(int(n_samples))
    if not bool(_pocket_sampling_enabled(batch)):
        return plan
    if plan.passes > 1:
        C.log_fallback(
            "sample_loop_pocket",
            "one_pass_forced",
            f"pocket_sampling=1: running all {n_samples} samples in one pass instead of {plan.passes} passes of "
            f"{plan.chunk}, because pocket restarts select parents across all samples",
        )
        plan = SLB.core().plan(int(n_samples), int(n_samples), default_chunk=SLB.CHUNK)
        C.fn("evidence", "record_schedule")(pocket_sampling=1, sample_loop_pocket="one_pass_forced")
    else:
        C.fn("evidence", "record_schedule")(pocket_sampling=1, sample_loop_pocket="one_pass")
    return plan


def rollout_rows(self, batch, si_input, si_trunk, zij_trunk, inplace_safe=False):
    """Run the diffusion rollout and heads on this rank's pair rows.

    Copies `OpenFold3._rollout`'s code verbatim, with `zij_trunk` as the shard `[1, 1, n_loc, N, C]`
    (the sample dim added by `forward`), the aux heads replaced by `confidence.aux_heads_rows`, and
    the samples run in chunks. Each rank prints the `[sample_loop]` log line.
    """
    from openfold3.projects.of3_all_atom import model as _M
    from opt_core.of3_saved_tensors import SavedTensors
    from . import confidence as CONF, diffusion as DIFF
    from .template import template_rows
    from .. import sample_loop as SLB

    lay = getattr(self, "_tp_layout", None) or C.layout_of(int(batch["token_mask"].shape[-1]))
    global LAST_LAYOUT
    LAST_LAYOUT = lay
    from openfold3.core.utils.device_utils import autocast_device_type

    mode_mem_settings = self._get_mode_mem_settings()
    # Follows upstream's model.py:357-360.
    offload_confidence_heads = self._do_inference_offload(
        seq_len=batch["token_mask"].shape[-1], module_name=_M.OffloadModules.CONFIDENCE_HEADS.value
    )
    no_rollout_steps = (
        self.shared.diffusion.no_mini_rollout_steps if self.training else self.shared.diffusion.no_full_rollout_steps
    )
    no_rollout_samples = (
        self.shared.diffusion.no_mini_rollout_samples
        if self.training
        else self.shared.diffusion.no_full_rollout_samples
    )
    use_trunk_embedding = random.random() < self.shared.use_confidence_emb_prob if self.training else True
    kernel_kw = dict(
        use_deepspeed_evo_attention=mode_mem_settings.use_deepspeed_evo_attention,
        use_triton_triangle_kernels=mode_mem_settings.use_triton_triangle_kernels,
        use_cueq_triangle_kernels=mode_mem_settings.use_cueq_triangle_kernels,
        use_lma=mode_mem_settings.use_lma,
    )
    plan = sample_plan(int(no_rollout_samples), batch)
    last = plan.chunks[-1]
    C.mark("diffusion_start")
    device_type = autocast_device_type(si_input)  # Follows model.py:387.
    with torch.no_grad(), torch.amp.autocast(device_type=device_type, dtype=torch.float32):
        noise_schedule = _M.create_noise_schedule(
            no_rollout_steps=no_rollout_steps,
            **self.config.architecture.noise_schedule,
            dtype=si_input.dtype,
            device=si_input.device,
        )
    from .. import conf_dtype as CD

    # Follows upstream's model.py:419 `cast_dtype`. Both head dtypes are bf16 if OPENFOLD3_OB0_OPT_CONF_DTYPE=bf16.
    cast_dtype, pairformer_dtype = CD.head_dtypes(torch.float32 if self.training else si_trunk.dtype)
    one_pass = plan.passes == 1
    comm = C.comm()
    # Compute contact probabilities first, since `park_now` may offload the pair shard to the host.
    zplan = CONF.ztrunk_plan(zij_trunk, lay, passes=plan.passes, log=comm.log if comm.verbose else None)
    with torch.no_grad(), torch.amp.autocast(device_type=device_type, dtype=cast_dtype):
        contact_loc = CONF.trunk_contact_rows(
            self.aux_heads, zplan.source(), lay, self.config, S=int(plan.chunks[0].stop - plan.chunks[0].start)
        )
        saved = SavedTensors(self.aux_heads, batch, zij_trunk, int(no_rollout_samples), lay, template_rows)
    park_word = zplan.park_now()
    comm.log(
        f"[model] sampling start: z_trunk shard {park_word} (ROWPAIR_CONF_PARK_ZTRUNK={int(zplan.park)} "
        f"ROWPAIR_FREE_ZTRUNK={int(zplan.free)}; {plan.passes} pass(es) over {no_rollout_samples} samples; confidence "
        f"heads cast_dtype={str(cast_dtype).rsplit('.', 1)[-1]} "
        f"pairformer_dtype={str(pairformer_dtype).rsplit('.', 1)[-1]} ({CD.census_line().split('] ', 1)[1]}))"
    )
    # Empty slice returned as `zij_trunk` when `zplan` has consumed the shard.
    zij_trunk_after = zij_trunk[..., :0, :, :]

    def diffuse(chunk, draws):  # Return coordinates for one chunk of samples, identical on every rank.
        t0 = time.time()
        # Follows model.py:384-411.
        with torch.no_grad(), torch.amp.autocast(device_type=device_type, dtype=torch.float32):
            x = DIFF.sample_diffusion_rows(
                self.sample_diffusion,
                batch=batch,
                si_input=si_input,
                si_trunk=si_trunk,
                z_loc=zplan.source(),
                lay=lay,
                noise_schedule=noise_schedule,
                no_rollout_samples=no_rollout_samples,
                use_conditioning=True,
                chunk_size=mode_mem_settings.chunk_size,
                use_high_precision_attention=True,
                _mask_trans=True,
                draws=None if one_pass else draws,
                chunk=None if one_pass else chunk,
            )
            self.clear_autocast_cache()
        C.mark("diffusion_peak")
        x = adopt_rank0_coordinates(x)
        comm.log(
            f"[model] diffusion done in {time.time() - t0:.1f}s (samples {chunk.start}:{chunk.stop} "
            f"of {no_rollout_samples})"
        )
        if comm.rank == 0:  # On rank 0, optionally write structures before the confidence heads run.
            try:
                from openfold3.core.runners.writer import OF3OutputWriter
                from . import env as ENV

                C.fn("structure_first", "write_early")(
                    batch,
                    x,
                    int(chunk.start),
                    OF3OutputWriter.write_structure_prediction,
                    log=comm.log,
                    enabled=ENV.structure_first_enabled(),
                    switch="OF3TP_STRUCTURE_FIRST",
                )
            except Exception as e:  # noqa: BLE001
                comm.log(
                    f"[structure_first] early structure write failed ({type(e).__name__}: {str(e)[:200]}). The "
                    "structures will still be written after the confidence heads."
                )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return x

    def heads(x, chunk):  # Run the auxiliary and confidence heads on the samples in x.
        t0 = time.time()
        i = plan.chunks.index(chunk)
        comm.log(
            f"[conf] {C.fn('structure_first', 'utc')()} confidence heads start (samples {chunk.start}:{chunk.stop})"
        )
        output = {"si_trunk": si_trunk, "zij_trunk": zij_trunk, "atom_positions_predicted": x}
        # Follows upstream's model.py:420-441.
        with torch.amp.autocast(device_type=autocast_device_type(si_trunk), dtype=cast_dtype):
            aux = CONF.aux_heads_rows(
                self.aux_heads,
                batch=batch,
                si_input=si_input,
                output=output,
                lay=lay,
                config=self.config,
                on_pair=lambda zc: saved.add_logits(zc, chunk.start),
                use_zij_trunk_embedding=use_trunk_embedding,
                chunk_size=mode_mem_settings.chunk_size,
                inplace_safe=inplace_safe,
                offload_inference=offload_confidence_heads,
                _mask_trans=True,
                ztrunk=(zplan, i, None, False),
                contact_loc=contact_loc,
                pairformer_dtype=pairformer_dtype,
                **kernel_kw,
            )
        C.mark("confidence")
        comm.log(
            f"[model] confidence done in {time.time() - t0:.1f}s (samples {chunk.start}:{chunk.stop} of "
            f"{no_rollout_samples}; z_trunk {zplan.words[i]})"
        )
        return aux

    try:
        if one_pass:
            x = diffuse(last, None)
            output = {"si_trunk": si_trunk, "zij_trunk": zij_trunk, "atom_positions_predicted": x}
            output.update(heads(x, last))
            output["_sample_loop"] = SLB.one_pass_fields(plan)
            SLB.emit(output["_sample_loop"], comm.log, comm.rank, C.fn("evidence", "record_schedule"))
        else:
            output = {"si_trunk": si_trunk}
            output.update(
                SLB.run_rollout(
                    plan,
                    diffuse,
                    heads,
                    device=si_input.device,
                    log=comm.log,
                    rank=comm.rank,
                    record_schedule=C.fn("evidence", "record_schedule"),
                )
            )
    except BaseException as e:
        comm.log(f"[model] sampling aborted ({type(e).__name__}): releasing the host copy of the z_trunk shard")
        raise
    finally:
        early = not zplan.closed and plan.passes > 0  # The last pass should already have closed the z_trunk plan.
        zplan.close()
    if early:
        raise CONF.ConfidenceRefused("the z_trunk plan was still open after the last confidence pass")
    output["zij_trunk"] = zij_trunk_after if zplan.consumed else zij_trunk
    saved.hand_over(batch, output)
    self._tp_sample_loop = output.pop("_sample_loop", None)
    C.mark("done")
    return output


def feature_digest(batch) -> Dict[str, object]:
    """Hash the batch features shared by all ranks and raise if they differ."""
    from . import msa as MSA

    comm = C.comm()
    host_keys = [k for k in MSA.host_keys() if k in batch]
    t0 = time.time()
    fd = C.fn("rankdata", "digest_features")(batch, exclude=host_keys)
    shared = fd.digest
    identical = C.fn("rankdata", "ranks_agree")(shared, comm)
    rec = {
        "feats_digest_shared": shared[:16],
        "feats_keys": len(batch),
        "feats_host_keys": ",".join(host_keys) or "none",
        "feats_tensor_leaves": fd.tensor_leaves,
        "feats_nontensor_leaves": ",".join(fd.nontensor_leaves) or "none",
        "feats_nontensor_unhashed": ",".join(fd.unhashed) or "none",
        "feats_ranks_identical": identical,
        "feats_digest_s": round(time.time() - t0, 2),
    }
    C.fn("evidence", "record_schedule")(**rec)
    comm.log(
        f"{FEATS_TAG}{comm.rank} shared {shared[:16]} keys {len(batch)} {fd.words()} (host-resident keys not in the "
        f"shared checksum: {rec['feats_host_keys']}; "
        f"{FEATS_IDENTICAL}={identical if identical is not None else 'n/a'}; {rec['feats_digest_s']}s)"
    )
    if identical is False:
        raise C.fn("rankdata", "differ_refusal")("feats", comm.rank, shared)
    return rec


def forward_synced(self, batch, *a, **kw):
    from . import world_of

    ensure_group()
    if world_of(os.environ) > 1 and data_form() == "rank0_bcast":
        C.comm().log(
            "[feats] batch sync: none (data_form=rank0_bcast: this rank already has rank 0's batch); checking that "
            "inputs match across ranks"
        )
    else:
        # Overwrite every rank's on-device batch tensors with rank 0's.
        C.fn("bcast", "sync_tensordict_from_rank0")(batch, skip_keys=(), strict=False, tag="batch")
    feature_digest(batch)
    from openfold3.projects.of3_all_atom.model import OpenFold3

    return PATCHES.original(OpenFold3, "forward")(self, batch, *a, **kw)


def compute_confidence_scores_patched(self, batch, outputs):
    if "_tp_confidence" in outputs:
        comm = C.comm()
        # Unblock a rank whose query failed after the last collective.
        comm.host_signal(f"ended/{comm.stats['comm_calls']}/{comm.rank}")
        return outputs.pop("_tp_confidence")
    from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom

    return PATCHES.original(OpenFold3AllAtom, "_compute_confidence_scores")(self, batch, outputs)


DATA_FORM_ENV = "OF3TP_DATA_FORM"
"""How each rank gets its batch when world > 1: `rank0_bcast` (default) or `per_rank`."""
DATA_FORM_DEFAULT = "rank0_bcast"
_FEATS_CALLS: Dict[int, int] = {}  # Per-rank batch counter that gives each broadcast a unique key.


def data_form(environ=None) -> str:
    """Return the `OF3TP_DATA_FORM` setting, rejecting unknown values."""
    environ = os.environ if environ is None else environ
    raw = (environ.get(DATA_FORM_ENV) or "").strip() or DATA_FORM_DEFAULT
    try:
        return C.fn("rankdata", "check_data_form")(raw)
    except Exception as e:
        raise C._refused(f"{getattr(e, 'reason', e)} ({DATA_FORM_ENV}={raw!r})") from None


def _record_word(batch) -> str:
    """Return `q=<query_id> s=<seed>` for a batch."""
    q = batch.get("query_id")
    q = q[0] if isinstance(q, (list, tuple)) and q else q
    sd = batch.get("seed")
    try:
        sd = int(sd.reshape(-1)[0]) if torch.is_tensor(sd) else (int(sd[0]) if isinstance(sd, (list, tuple)) else sd)
    except Exception:  # noqa: BLE001
        sd = "?"
    return f"q={q} s={sd}"


def transfer_rank0_bcast(self, batch, device, dataloader_idx):
    """Broadcast rank 0's featurized batch to the other ranks."""
    from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom
    from . import data as DATA, floor as FLOOR, msa as MSA, world_of

    ensure_group()
    comm = C.comm()
    RD, MH = C.seam("rankdata"), C.seam("msa_host")
    _FEATS_CALLS[comm.rank] = _FEATS_CALLS.get(comm.rank, 0) + 1
    key = f"feats/{_FEATS_CALLS[comm.rank]}"
    world, align = world_of(os.environ), C.fn("dist", "chunk_align")()
    skip_keys = MSA.HOST_KEYS_MSA if MSA.mode() == "rank0" else ()
    host_keys = MSA.HOST_KEYS_BONDS if MSA.bonds_on_host() else ()
    stub = DATA.RANK_STUB_FLAG in batch
    mine = _record_word(batch)
    transfer = PATCHES.original(OpenFold3AllAtom, "transfer_batch_to_device")
    if comm.rank == 0:
        try:  # Signal failures to the other ranks so they don't wait, then re-raise.
            if stub:
                raise C._refused(
                    "rank0_bcast: rank 0 received the placeholder record (data.install_rank_stub ran on rank 0), but "
                    "rank 0 must featurize the input"
                )
            if "token_mask" in batch:
                v = FLOOR.verdict(int(batch["token_mask"].shape[-1]), world, align)
                status = RD.status_word(extra=f"n={v['N']} {mine}") if v["ok"] else f"below_floor:{v['N']}"
            else:
                status = "skip:not_featurised"
            if not status.startswith("ok"):
                fb = RD.broadcast_features(batch, comm=comm, key=key, status=status, what="feats")
                out = transfer(self, batch, device, dataloader_idx) if status.startswith("skip") else None
            else:
                held = {k: batch.pop(k) for k in MSA.host_keys() if k in batch}
                out = transfer(self, batch, device, dataloader_idx)
                out.update(held)
                if held:
                    MSA.place_batch_features(out)
        except BaseException as e:
            try:
                RD.broadcast_features(None, comm=comm, key=key, status=RD.status_word(e), what="feats")
            except Exception:  # noqa: BLE001
                pass
            raise
        if status.startswith("ok"):
            fb = RD.broadcast_features(
                out,
                comm=comm,
                key=key,
                status=status,
                skip_keys=skip_keys,
                host_keys=host_keys,
                device=device,
                pin_host=True,
            )
    else:
        if not stub:
            raise C._refused(
                "rank0_bcast: this rank featurized the query itself because the placeholder dataset is not installed "
                "(data.install_rank_stub)"
            )
        fb = RD.broadcast_features(
            None, comm=comm, key=key, skip_keys=skip_keys, host_keys=host_keys, device=device, pin_host=True
        )
        if fb.feats is not None:
            out = fb.feats
            MH.place_skipped(out, fb.skipped, row_dims=MSA.ROW_DIMS_MSA)
            MSA.place_batch_features(out)
        else:
            out = None
    comm.log(f"[feats] {RD.data_form_word('rank0_bcast')} rank {comm.rank} {fb.words()} key={key}")
    C.fn("evidence", "record_schedule")(data_form="rank0_bcast")
    tag = fb.status.split(":", 1)[0].split()[0]
    if tag == "ok":
        sent = fb.status.split(" ", 2)[2]  # Drop the "ok n=<N>" prefix. Query names may contain spaces.
        if sent != mine:  # All ranks must be on the same query and seed.
            raise C._refused(f"feats_lockstep: rank 0 sent {sent!r}, rank {comm.rank} expected {mine!r} ({key})")
        return out
    if tag == "below_floor":  # The query is too small to shard, so exit and let the launcher rerun it unsharded.
        n = int(fb.status.split(":")[1])
        vv = FLOOR.verdict(n, world, align)
        comm.log(
            f"the featurized query is too small to shard ({FLOOR.words(vv)}). Every rank exits with code "
            f"{FLOOR.EXIT_BELOW_FLOOR}, and the launcher runs the query unsharded ({FLOOR.REASON})"
        )
        C.fn("dist", "destroy")()
        raise FLOOR.BelowFloor(vv)
    if tag == "skip":  # Featurization failed on rank 0, so every rank skips this query.
        comm.log("[feats] rank 0 did not featurize this query (see the rank 0 log for the reason). Skipping it.")
        rec = batch if comm.rank != 0 else out
        rec.pop(DATA.RANK_STUB_FLAG, None)
        rec["valid_sample"] = (
            torch.zeros_like(rec["valid_sample"]) if torch.is_tensor(rec.get("valid_sample")) else torch.tensor([False])
        )
        return rec if comm.rank == 0 else transfer(self, rec, device, dataloader_idx)
    raise C._refused(f"invalid feats status {fb.status!r}, expected one of ok|below_floor|skip ({key})")


def _is_upstream_writer(cb) -> bool:
    try:
        from openfold3.core.runners.writer import OF3OutputWriter
    except ImportError:
        return False
    return isinstance(cb, OF3OutputWriter)


def transfer_batch_to_device_patched(self, batch, device, dataloader_idx):
    """Run `OpenFold3AllAtom.transfer_batch_to_device`, keeping MSA and bond features on the host."""
    from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom
    from . import floor as FLOOR, msa as MSA, rank_of, world_of

    if world_of(os.environ) > 1 and data_form() == "rank0_bcast":
        out = transfer_rank0_bcast(self, batch, device, dataloader_idx)
        C.fn("structure_first", "capture")(self, out, _is_upstream_writer)
        return out
    # Check that the query is large enough to shard before joining the process group.
    FLOOR.check_featurised(
        batch,
        world_of(os.environ),
        C.fn("dist", "chunk_align")(),
        log=lambda s: (sys.stderr.write(f"[rowpair r{rank_of(os.environ)}] {s}\n"), sys.stderr.flush()),
    )
    ensure_group()
    keys = MSA.host_keys()
    held = {k: batch.pop(k) for k in keys if k in batch}
    out = PATCHES.original(OpenFold3AllAtom, "transfer_batch_to_device")(self, batch, device, dataloader_idx)
    out.update(held)
    if held:
        MSA.place_batch_features(out)
    C.fn("structure_first", "capture")(self, out, _is_upstream_writer)
    return out


def log_predict_exception_patched(self, e, query_id):
    """Log a failed query, continuing only if all ranks ended it after the same collective."""
    from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom
    from opt_core.mem.rowpair import restart

    from ..manifest import RECORDS_ENV

    PATCHES.original(OpenFold3AllAtom, "_log_predict_exception")(self, e, query_id)
    if records := os.environ.get(RECORDS_ENV):  # If this ends the ranks, the launcher goes on to the other queries.
        with contextlib.suppress(OSError), open(os.path.join(records, "failed"), "a", encoding="utf-8") as file:
            file.write("".join(name + "\n" for name in query_id))
    comm = C.comm()
    step = f"ended/{comm.stats['comm_calls']}"
    try:
        torch.cuda.synchronize()  # Block on pending GPU work, including any unmatched collective, before signaling.
        restart.note(e, os.environ.get(RECORDS_ENV))  # Skipped when `torch.cuda.synchronize` raises a CUDA error.
        comm.host_signal(f"{step}/{comm.rank}")
        for r in range(comm.world):
            # Allow time for rank 0, which may still be writing a structure.
            comm.host_wait(f"{step}/{r}", timeout_s=60)
    except RuntimeError:
        raise C._refused(
            f"query {', '.join(query_id)} failed on this rank, so the run stops here. {type(e).__name__}: {e}"
        ) from None


def timer_on_predict_batch_end_patched(self, *a, **kw):
    """Run PredictTimer's hook only on rank 0, since other ranks write no predictions."""
    if C.comm().rank != 0:
        return None
    from openfold3.core.utils.callbacks import PredictTimer

    return PATCHES.original(PredictTimer, "on_predict_batch_end")(self, *a, **kw)


def writer_on_predict_end_patched(self, trainer, pl_module):
    """Leave the process group first so that upstream's run summary skips its all-gather."""
    C.comm().log(
        "[writer] prediction finished: leaving the process group. The OpenFold3 run summary covers this rank only."
    )
    C.fn("dist", "destroy")()
    from openfold3.core.runners.writer import OF3OutputWriter

    return PATCHES.original(OF3OutputWriter, "on_predict_end")(self, trainer, pl_module)


ENV_WRITER_NPZ = "OF3TP_WRITER_NPZ"  # Compression for .npz outputs: `stored` (default) or `deflated`.
_WRITER_NPZ_NAMED = [False]


@contextlib.contextmanager
def writer_npz_container(writer, comm):
    """Write full-confidence .npz files uncompressed when `OF3TP_WRITER_NPZ=stored`."""
    word = os.environ.get(ENV_WRITER_NPZ, "stored").strip().lower() or "stored"
    if word not in ("stored", "deflated"):
        raise C._refused(f"invalid {ENV_WRITER_NPZ}={word!r}, expected stored or deflated")
    fmt = str(getattr(writer, "full_confidence_format", "?"))
    full_on = bool(getattr(writer, "write_full_confidence_scores", False))
    if not _WRITER_NPZ_NAMED[0]:
        _WRITER_NPZ_NAMED[0] = True
        try:
            C.fn("evidence", "record_schedule")(writer_npz=f"{word}:{fmt}:{'on' if full_on else 'off'}")
        except Exception:  # noqa: BLE001
            pass
        comm.log(
            f"[writer] full confidence {'on' if full_on else 'off'} format={fmt} npz "
            f"container={word} (OF3TP_WRITER_NPZ)"
        )
    if word != "stored" or fmt != "npz" or not full_on:
        yield
        return
    import numpy as _np

    saved = _np.savez_compressed
    _np.savez_compressed = _np.savez
    try:
        yield
    finally:
        _np.savez_compressed = saved


def writer_on_predict_batch_end_patched(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
    from openfold3.core.runners.writer import OF3OutputWriter

    comm = C.comm()
    if comm.rank != 0:
        if not getattr(self, "_tp_named", False):
            comm.log("[writer] rank > 0: OF3OutputWriter is a no-op here (rank 0 writes the prediction)")
            self._tp_named = True
        return None
    with writer_npz_container(self, comm):
        ret = PATCHES.original(OF3OutputWriter, "on_predict_batch_end")(
            self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx
        )
    try:
        C.fn("structure_first", "mark_final")(batch, outputs=outputs, log=comm.log)
    except Exception as e:  # noqa: BLE001
        comm.log(f"[structure_first] sidecar update failed ({type(e).__name__}: {str(e)[:160]})")
    return ret


def install() -> List[str]:
    """Install the patches once per process.

    Resolve the listed opt_core modules first, so a missing one fails before anything is patched.
    """
    if PATCHES.names():
        return PATCHES.names()
    for name in (
        "dist", "shard", "ring", "trunk", "template", "msa", "msa_host", "pairstack", "trimul", "triatt", "transition",
        "heads", "confidence", "frames", "diffusion", "bcast", "rankdata",
    ):
        C.seam(name)
    from openfold3.projects.of3_all_atom import model as _M
    from openfold3.core.model.feature_embedders.input_embedders import MSAModuleEmbedder
    from . import data as DATA, msa as MSA

    PATCHES.replace(_M.OpenFold3, "run_trunk", run_trunk_patched)
    PATCHES.replace(_M.OpenFold3, "_rollout", rollout_rows)
    PATCHES.replace(_M.OpenFold3, "forward", forward_synced)
    PATCHES.replace(MSAModuleEmbedder, "forward", MSA.msa_module_embedder_forward_host)
    install_ln_guard()
    try:
        from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom
        from openfold3.core.runners.writer import OF3OutputWriter

        PATCHES.replace(OpenFold3AllAtom, "_compute_confidence_scores", compute_confidence_scores_patched)
        PATCHES.replace(OpenFold3AllAtom, "transfer_batch_to_device", transfer_batch_to_device_patched)
        PATCHES.replace(OpenFold3AllAtom, "_log_predict_exception", log_predict_exception_patched)
        PATCHES.replace(OF3OutputWriter, "on_predict_batch_end", writer_on_predict_batch_end_patched)
        PATCHES.replace(OF3OutputWriter, "on_predict_end", writer_on_predict_end_patched)
        from openfold3.core.utils.callbacks import PredictTimer

        PATCHES.replace(PredictTimer, "on_predict_batch_end", timer_on_predict_batch_end_patched)
    except ImportError as e:
        C.comm().log(
            f"[model] runner/writer could not be imported ({type(e).__name__}: {e}). Only the "
            "model-level patches are installed."
        )
    DATA.install()
    from . import world_of, rank_of

    if world_of(os.environ) > 1:
        form = data_form()
        C.fn("evidence", "record_schedule")(data_form=form)
        # DataLoader workers do not join the process group.
        if form == "rank0_bcast" and multiprocessing.parent_process() is None:
            ensure_group()
            if (rank_of(os.environ) or 0) > 0:
                DATA.install_rank_stub()
                from openfold3.core.data.framework.data_module import InferenceDataModule

                # Only rank 0 prepares templates, since ranks may share directories.
                PATCHES.replace(InferenceDataModule, "prepare_data", lambda module: None)
        C.comm().log(
            f"[model] data_form={form}"
            + (
                " (rank 0 featurizes the input and broadcasts the batch to this rank)"
                if form == "rank0_bcast" and (rank_of(os.environ) or 0) > 0
                else ""
            )
        )
    C.comm().log(f"[model] installed: {', '.join(PATCHES.names())}")
    return PATCHES.names()


def uninstall() -> List[str]:
    from . import data as DATA

    names = PATCHES.names() + DATA.PATCHES.names()
    PATCHES.restore()
    DATA.uninstall()
    DATA.uninstall_rank_stub()
    return names


def census_fields(lay=None) -> Dict[str, object]:
    """Return run settings and counters, including layout, block sizes and LayerNorm-guard counts."""
    from . import pairstack as PS

    env_int = C.fn("dist", "env_int")
    out: Dict[str, object] = {
        "line": "tp",
        "sharding": "rowpair",
        "replicated_by_design": list(REPLICATED_BY_DESIGN),
        "host_resident": list(HOST_RESIDENT),
        "row_block_mb": env_int("ROWPAIR_ROWBLK_MB", 512),
        "triatt_qblock": env_int("ROWPAIR_TRIATT_QBLOCK", 0),
        "triatt_rowblock": env_int("ROWPAIR_TRIATT_ROWBLOCK", 0),
        "apb_qblock": env_int("ROWPAIR_APB_QBLOCK", 0),
        "apb_rowblock": env_int("ROWPAIR_APB_ROWBLOCK", 0),
        "trimul_sub": env_int("ROWPAIR_TRIMUL_SUB", 0),
        "opm_rows": env_int("ROWPAIR_OPM_ROWS", 0),
        "pair_stream": int(PS.pair_stream()),
        "reuse_z_storage": int(PS.reuse_z_storage()),
        "transpose_budget_gb": env_int("ROWPAIR_TRANSPOSE_BUDGET_GB", 24),
        "diff_cond_rows": env_int("ROWPAIR_DIFF_COND_ROWS", 0),
        "diff_q_rows": env_int("ROWPAIR_DIFF_Q_ROWS", 0),
        "conf_rows": env_int("ROWPAIR_CONF_ROWS", 0),
    }
    if lay is not None:
        out.update(
            {
                "N": int(lay.N),
                "P": int(lay.P),
                "rank": int(lay.rank),
                "rows": f"{lay.r0}:{lay.r1}",
                "align": int(getattr(lay, "align", 0) or 0),
                "parts": [
                    [int(v) for v in x] if isinstance(x, (tuple, list)) else int(x)
                    for x in (getattr(lay, "parts", None) or getattr(lay, "bounds", None) or [])
                ],
            }
        )
    out["sample_chunk_env"] = "default(1)"
    tc, tm = PS.triatt_census(), PS.trimul_census()
    out.update(
        {
            "triatt_kernel": tc["kernel"] or PS.triatt_kernel(),
            "triatt_calls": int(tc["calls"]),
            "triatt_served": int(tc["served"]),
            "triatt_fallback": int(tc["fallback"]),
            "triatt_fallback_by": dict(tc["fallback_by"]),
            "triatt_impl": tc.get("impl"),
            "trimul_kernels": tm["kernels"] or PS.trimul_kernels(),
            "trimul_served": int(tm["served"]),
            "trimul_fallback": int(tm["fallback"]),
            "trimul_fallback_by": dict(tm["fallback_by"]),
            "trimul_cells": tm.get("cells"),
            "trimul_k1_impl": tm.get("k1_impl"),
            "trimul_impl": tm.get("impl"),
        }
    )
    out.update(
        {
            "ln_guard": LN_GUARD["state"],
            "ln_guard_launches": int(LN_GUARD["launches"]),
            "ln_guard_split": int(LN_GUARD["split"]),
            "ln_guard_unsplittable": int(LN_GUARD.get("unsplittable", 0)),
            "ln_guard_split_shapes": [list(s) for s in LN_GUARD["shapes"]],
        }
    )
    return out
