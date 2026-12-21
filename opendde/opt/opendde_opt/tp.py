"""Row-sharded tensor parallelism for `--mode big` with `--n_gpu` above 1.

Each rank holds rows z[r0:r1], shape [R, N, c_z], of the pair representation. Rank 0 featurizes each
input and broadcasts it. Sharded reductions reorder sums, so results are close but not identical to
a single-GPU run.

The sharded trunk follows OpenDDE.get_pairformer_output.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from pathlib import Path

from opt_core.mem.rowpair import rankdata as _rankdata

from . import modes

try:  # The optional `census` module records per-stage memory when OPT_CORE_TP_CENSUS=1.
    from opt_core.mem.rowpair import census as _census
except ImportError:  # pragma: no cover
    _census = None


def _mark(stage: str) -> None:
    STATS["last_mark"] = stage
    if _census is not None:
        _census.mark(stage)
        _memstats(stage)


def host_peak_gib() -> float:
    """Return this process's peak resident host memory in GiB."""
    import resource

    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3)


def _memstats(stage: str) -> None:
    """Print this rank's CUDA allocator statistics at `stage`."""
    try:
        import torch

        if not torch.cuda.is_available():
            return
        st = torch.cuda.memory_stats()
        g = lambda k: round(st.get(k, 0) / 2**30, 2)
        print(
            f"[{TAG}] MEMSTATS rank={STATS.get('rank')} stage={stage} "
            f"allocated_peak_gib={g('allocated_bytes.all.peak')} active_peak_gib={g('active_bytes.all.peak')} "
            f"reserved_peak_gib={g('reserved_bytes.all.peak')} reserved_gib={g('reserved_bytes.all.current')} "
            f"inactive_split_gib={g('inactive_split_bytes.all.current')} "
            f"inactive_split_peak_gib={g('inactive_split_bytes.all.peak')} "
            f"alloc_retries={st.get('num_alloc_retries', 0)} ooms={st.get('num_ooms', 0)} "
            f"avoid_record_streams={os.environ.get('TORCH_NCCL_AVOID_RECORD_STREAMS', '')}"
            f"{' since=' + str(STATS.get('memstats_prev') or 'process_start') if os.environ.get('ODDE_TP_MEMSTATS_RESET', '') == '1' else ''}",
            file=sys.stderr,
            flush=True,
        )
        if os.environ.get("ODDE_TP_MEMSTATS_RESET", "") == "1":
            torch.cuda.reset_peak_memory_stats()
            STATS["memstats_prev"] = stage
    except Exception as e:  # Instrumentation must never fail the run.
        print(
            f"[{TAG}] MEMSTATS rank={STATS.get('rank')} stage={stage} unavailable: {type(e).__name__}: {str(e)[:120]}",
            file=sys.stderr,
            flush=True,
        )


LEVER = modes.TP_LEVER
LINE_NAME = modes.BIG_TP_LINE
TAG = "opendde-opt"
TARGET = "opendde.model.modules.pairformer"
BLOCK_ATTR = "PairformerBlock.forward_source"  # Block method that the pair stacks call, as in pairformer.py:602-632.
RANK_SUBDIR = ".rowpair"
STATS = {
    "installed": False,
    "armed": False,
    "n_gpu": 1,
    "rank": None,
    "calls": 0,
    "stacks": 0,
    "blocks": 0,
    "direct_blocks": 0,
    "gathers": 0,
    "unsharded": 0,
    "unsharded_reasons": {},
    "layout": None,
    "group": False,
    "stack_s": {},
    "trunk_rows": 0,
    "presharded_calls": 0,
    "template_rows": 0,
    "template_feats_rows": 0,
    "msa_blocks_rows": 0,
    "trunk_exit": None,
    "conf_rows": 0,
    "conf_samples_rows": 0,
    "conf_logits": None,
    "distogram_rows": 0,
    "zcond_rows": 0,
    "dit_local_queries": 0,
    "struct_rows": 0,
    "zres_ring_rows": 0,
    "struct_presharded_calls": 0,
    "struct_stage": None,
    "struct_stage_s": None,
    "struct_bf16_calls": 0,
    "struct_pair_dtype": None,
    "zinit_where": None,
    "zinit_park_gb": 0.0,
    "zinit_park_s": 0.0,
    "recycle_rows_calls": 0,
    "zres_park": 0,
    "zres_unpark": 0,
    "zres_where": None,
    "zres_park_gb": 0.0,
    "zres_unpark_at": None,
    "last_mark": None,
    "template_rows_released_gb": 0.0,
    "schedule": {},
    "feat_host_keys": 0,
    "feat_host_gb": 0.0,
    "template_full_gb": 0.0,
    "feat_resident_gb": None,
    "template_rows_h2d_gb": 0.0,
    "zinit_blocks": 0,
    "template_rows_born": 0,
    "inputs_born_gb": 0.0,
    "inputs_full_gb": 0.0,
    "feats_batches": 0,
    "feats_unequal": 0,
    "feats_digest": None,
    "feats_ranks_equal": None,
    "feats_bcast_calls": 0,
    "feats_error_items": 0,
    "feats_bcast_gib": 0.0,
    "feats_wait_s": 0.0,
    "feats_bcast_s": 0.0,
    "feats_rng": None,
}
REPLICATED_BY_DESIGN = (
    "s",
    "s_inputs",
    "input_feats(msa/token feats on device; template pair feats = this rank's host rows)",
    "m[S,N,c_m](only under ROWPAIR_MSA_M_LAYOUT=replicated)",
    "pwa_v[S_chunk,N,H*c]",
    "triatt_bias[N,N,H]",
    "atoms",
    "struct_singles(s_inputs_struct[N_st,c_s_inputs], s_struct[N_st,c_s], structural token features[N_st])",
    "refiner_triatt_bias[N_st,N_st,H]",
    "dit_tokens_a[N_st,768]",
    "noise/coordinates",
    "conf_summaries(broadcast from rank 0)",
)
ENV_PWA_SCHUNK = "ROWPAIR_PWA_SCHUNK"
PWA_SCHUNK_DEFAULT = 512
ENV_ATTN_ROWS = "ROWPAIR_ATTN_ROWS"
ATTN_ROWS_DEFAULT = 32
# Set to 1 to run pair-stack calls of unsupported shapes unsharded instead of raising.
ENV_ALLOW_UNSHARDED = "ROWPAIR_ALLOW_UNSHARDED"
# Default follows opendde's TriangleMultiplicativeUpdate._inference_forward column chunk (triangular.py).
TRIMUL_INPLACE_CHUNK_DEFAULT = 256
ENV_MSA_M_LAYOUT = "ROWPAIR_MSA_M_LAYOUT"
KIT_SCHEDULE_KEYS = (
    'layout_B', 'layout_B_source', 'pwa_schunk', 'pwa_schunk_source', 'hostgather_rows',
    'hostgather_rows_source', 'msa_transition', 'diff_noise', 'msa_m', 'conf_logits', 'conf_rows',
    'conf_rows_source', 'contact_probs', 'struct_stage', 'dit_queries', 'atom_band', 'trunk_init',
    'input_feats', 'inputs', 'diffz', 'struct_pair_dtype', 'zinit', 'recycle', 'template', 'zres',
    'template_rows_after_trunk', 'struct_trimul_rb', 'nccl_timeout_s', 'transpose_inplace',
)
ENV_NOISE_SYNC = "ROWPAIR_DIFF_NOISE_SYNC"
ENV_STRUCT_PAIR_DTYPE = "ODDE_TP_STRUCT_PAIR_DTYPE"
ENV_TEMPL_ROWS = "ROWPAIR_TEMPL_ROWS"
ENV_STRUCT_TRIMUL_RB = "ODDE_TP_STRUCT_TRIMUL_RB"
ENV_PARK_ZRES = "ROWPAIR_PARK_ZRES"
ENV_PARK_ZINIT = "ROWPAIR_PARK_ZINIT"
ENV_INIT_ROWS = "ROWPAIR_INIT_ROWS"
RUNNER_TARGET = "runner.inference"
GETITEM_TARGET = "opendde.data.inference.infer_dataloader"
HOST_FEATS_KEY = "_rowpair_host_feats"
INPUT_ROWS_KEY = "_rowpair_input_rows"  # Must equal `tp_feats.ROWS_KEY`.
ENV_LAYOUT_B = "ROWPAIR_LAYOUT_B"
ENV_MSA_TRANS_SHARD = "ROWPAIR_MSA_TRANS_SHARD"
ENV_RING_ROWS = "ROWPAIR_HOSTGATHER_ROWS"  # Rows per ring exchange step, equal on every rank so collectives match.
ENV_FAILED_JOBS = "MODEL_OPT_FAILED_JOBS"
_LOCK = threading.Lock()
_LAYOUTS: dict = {}
# `tried` counts a job once for each seed. `unfinished` names the latest job until its last collective.
_JOBS = {"tried": 0, "unfinished": None}


class TpRefused(RuntimeError):
    """Raised when the requested `--n_gpu` is rejected."""


def check(n_gpu, mode: str | None, visible: int | None = None) -> int:
    """Return the validated GPU count P for `mode`, or raise TpRefused.

    P > 1 requires `--mode big` and P visible GPUs.
    """
    from opt_core.mem import ngpu as _ngpu

    try:
        p = _ngpu.refuse_unless_big(n_gpu, mode or "")
        if p > 1 and not in_rank_process():  # Each rank process sees only its own GPU.
            from opt_core.mem import rowpair

            p = rowpair.refuse_unless_visible(p, visible)
    except _ngpu.NGpuRefused as e:
        raise TpRefused(getattr(e, "reason", None) or str(e)) from None
    except ValueError as e:
        raise TpRefused(str(e)) from None
    return p


def fields(n_gpu) -> str:
    from opt_core.mem import ngpu as _ngpu

    return _ngpu.active_fields(int(n_gpu or 1), "rowpair")


def rank_world() -> int:
    try:
        return int(os.environ.get("ROWPAIR_WORLD") or 1)
    except ValueError:
        return 1


def mismatch(requested: int, active: int, where: str) -> str | None:
    """Return an error message if the requested and active GPU counts differ."""
    if int(requested) != int(active):
        return f"n_gpu_mismatch requested={int(requested)} active={int(active)} ({where})"
    return None


def in_rank_process() -> bool:
    from opt_core.mem.rowpair import launch

    return launch.world_size() > 1


def rank() -> int:
    from opt_core.mem.rowpair import launch

    return launch.rank()


def register_line() -> modes.Line:
    return modes.LINES[LINE_NAME]


def enter_rank_process(n_gpu: int) -> None:
    """Make `big` use the tensor-parallel configuration in this rank process."""
    modes.MODE_LINES["big"] = LINE_NAME
    STATS["n_gpu"], STATS["rank"] = int(n_gpu), rank()
    _apply_rank_threads()


def _apply_rank_threads() -> None:
    """Cap CPU threads for this rank, once per process."""
    if STATS.get("rank_threads") is not None:
        return
    from opt_core.mem.rowpair import dist as _dist

    if hasattr(_dist, "apply_rank_threads"):
        STATS["rank_threads"] = _dist.apply_rank_threads(
            os.environ.get("ROWPAIR_RANK_THREADS"), local_world=int(STATS.get("n_gpu") or 1)
        )[0]


def rank_out_dir(out_dir: str, r: int) -> str:
    return out_dir if r == 0 else os.path.join(out_dir, RANK_SUBDIR, f"rank{r}")


def failed_jobs(env=os.environ) -> list[int]:
    """Return the positions, from 1, of the jobs whose failures made the ranks start again."""
    return [int(position) for position in env.get(ENV_FAILED_JOBS, "").split()]


def run_ranks(n_gpu: int, argv_of, out_dir: str, on_line=None, run_timeout_s: float | None = None, env=os.environ):
    """Launch one process per GPU, relay rank 0's output, and return per-rank records."""
    from opt_core.mem.rowpair import launch

    log_dir = os.path.join(out_dir, RANK_SUBDIR)
    if failed := failed_jobs(env):  # Keep the earlier jobs' logs.
        log_dir = os.path.join(log_dir, f"after_job{failed[-1]}")
    os.makedirs(log_dir, exist_ok=True)
    kw = dict(
        argv_of=argv_of,
        mode="big",
        log_dir=log_dir,
        isolate_devices=True,
        on_line=on_line,
        what="opendde-opt pred",
        env=dict(env, **{launch.ENV_TAG: TAG}),
    )
    if run_timeout_s:
        kw["run_timeout_s"] = float(run_timeout_s)
    return launch.run_rank_processes(int(n_gpu), None, **kw)


def install() -> None:
    """Patch the pair stacks, trunk, heads and feature loading to run on row shards.

    Do nothing outside a rank process. Blocks are patched at `forward_source`, which upstream's
    stacks call, as in pairformer.py:602-632.
    """
    with _LOCK:
        if STATS["installed"] or STATS["armed"]:
            return
        if not in_rank_process():
            STATS["n_gpu"] = 1
            return
        from opt_core import autoload
        from . import tp_feats as _tf

        _noise_sync()
        STATS["patches"] = [
            autoload.patch_attr_at_import(TARGET, "PairformerStack.forward", _make_stack_forward, tag=TAG, name=LEVER),
            autoload.patch_attr_at_import(TARGET, BLOCK_ATTR, _make_block_forward, tag=TAG, name=LEVER + "_block"),
            autoload.patch_attr_at_import(
                MODEL_TARGET, "OpenDDE.get_pairformer_output", _make_trunk_forward, tag=TAG, name=LEVER + "_trunk"
            ),
            autoload.patch_attr_at_import(
                MODEL_TARGET,
                "OpenDDE.compute_distogram_contact_probs",
                _make_distogram_rows,
                tag=TAG,
                name=LEVER + "_distogram",
            ),
            autoload.patch_attr_at_import(
                CONF_TARGET, "ConfidenceHead.forward", _make_conf_forward, tag=TAG, name=LEVER + "_conf"
            ),
            autoload.patch_attr_at_import(
                EMB_TARGET,
                "RelativePositionEncoding.forward",
                _make_relp_forward_rows_only,
                tag=TAG,
                name=LEVER + "_relp_whole",
            ),
        ]
        STATS["input_patches"] = [
            autoload.patch_attr_at_import(
                RUNNER_TARGET, "to_device", _make_to_device_host_feats, tag=TAG, name=LEVER + "_host_feats"
            ),
            autoload.patch_attr_at_import(
                GETITEM_TARGET,
                "InferenceDataset.__getitem__",
                _make_getitem_rank0,
                tag=TAG,
                name=LEVER + "_rank0_feats",
            ),
            autoload.patch_attr_at_import(
                GETITEM_TARGET, "InferenceJobSampler.__iter__", _make_jobs_in_step, tag=TAG, name=LEVER + "_jobs"
            ),
        ] + _tf.install_patches(autoload, TAG, LEVER)
        if failed_jobs():
            autoload.patch_attr_at_import(RUNNER_TARGET, "InferenceRunner.init_basics", lambda _: _keep_errors, tag=TAG)
        _sync()


def _keep_errors(runner) -> None:
    """Replace InferenceRunner.init_basics, which would delete the earlier jobs' error reports."""
    runner.dump_dir = runner.configs.dump_dir
    runner.error_dir = os.path.join(runner.dump_dir, "ERR")


def _sync() -> None:
    ps = STATS.get("patches") or []
    if ps:
        STATS["installed"] = all(p.state == "installed" for p in ps)
        STATS["armed"] = (not STATS["installed"]) and any(p.state in ("armed", "installed") for p in ps)


def _group():
    """Return (P, rank), initializing the process group once."""
    from opt_core.mem.rowpair import dist as _dist

    if not STATS["group"]:
        import atexit

        P, r, dev = _dist.init_from_env()
        STATS["group"], STATS["n_gpu"], STATS["rank"] = True, int(P), int(r)
        atexit.register(_dist.destroy)
    return _dist.world()


def layout_of(N: int, P: int, r: int):
    """Return the row layout of N tokens over P ranks, as seen by rank r.

    The featurizer and the trunk both use this, so their rows agree.
    """
    from opt_core.mem.rowpair import dist as _dist

    b = _layout_b()
    return (
        _dist.Layout.auto(int(N), int(P), int(r), lever=LEVER)
        if b is None
        else _dist.Layout.auto(int(N), int(P), int(r), candidates=(b,), lever=LEVER)
    )


def _layout(N: int):
    P, r = _group()
    key = (int(N), P, r)
    lay = _LAYOUTS.get(key)
    if lay is None:
        lay = layout_of(N, P, r)
        _LAYOUTS[key] = lay
    STATS["layout"] = lay.facts()
    return lay


def _lead(z, keep: int = 3):
    n = 0
    while z.dim() > keep and int(z.shape[0]) == 1:
        z = z[0]
        n += 1
    return z, n


def _relead(x, n):
    for _ in range(n):
        x = x.unsqueeze(0)
    return x


def _trimul_fns(m):
    """Return TriMulFns following TriangleMultiplication{Outgoing,Incoming} (triangular.py:478-560)."""
    from opt_core.mem.rowpair import trimul as _tm

    def proj(zb, mb, is_a):  # Cast the result to z's dtype, since ring messages are sized by the shard's dtype.
        zl = m.layer_norm_in(zb)
        g, p = (m.linear_a_g, m.linear_a_p) if is_a else (m.linear_b_g, m.linear_b_p)
        return (mb.to(dtype=zl.dtype) * m.sigmoid(g(zl)) * p(zl)).to(dtype=zb.dtype)

    def out(x):
        return m.linear_z(m.layer_norm_out(x)).to(dtype=x.dtype)

    def gate(zb):
        return m.sigmoid(m.linear_g(m.layer_norm_in(zb))).to(dtype=zb.dtype)

    stock = _tm.TriMulFns(proj=proj, out=out, gate=gate, C_h=int(m.linear_a_p.out_features))
    from . import tp_kernels as _tpk

    return _tpk.trimul_provider(m, stock) or stock


def _trimul_inplace_chunk(m) -> int:
    """Return upstream's in-place triangle-multiplication column chunk.

    Follows `TriangleMultiplicativeUpdate.forward(_inplace_chunk_size=256)`, which passes it to
    `_inference_forward` (triangular.py).
    """
    import inspect

    try:
        v = inspect.signature(m._inference_forward).parameters["_inplace_chunk_size"].default
    except (AttributeError, KeyError, ValueError, TypeError):
        v = None
    return int(v) if isinstance(v, int) and v > 0 else TRIMUL_INPLACE_CHUNK_DEFAULT


def _triatt_fns(t, triangle_attention: str, chunk_size=None, kernel: bool = True):
    """Return opt_core TriAttFns for a triangle attention module.

    This repeats upstream's TriangleAttention (triangular.py:600-700).
    """
    from opendde.model.utils import permute_final_dims
    from opt_core.mem.rowpair import triatt as _ta

    if not kernel:

        def attend(x_rows, mask_rows, tb_full, _span):
            mask_bias = (t.inf * (mask_rows.to(dtype=x_rows.dtype) - 1))[..., :, None, None, :]
            tb = permute_final_dims(tb_full, (2, 0, 1)).unsqueeze(-4)
            if chunk_size is not None and int(x_rows.shape[0]) > int(chunk_size):
                return t._chunk(
                    x_rows, [mask_bias, tb], int(chunk_size), triangle_attention=triangle_attention, inplace_safe=False
                )
            return t.mha(q_x=x_rows, kv_x=x_rows, biases=[mask_bias, tb], triangle_attention=triangle_attention)

        return _ta.TriAttFns(ln=t.layer_norm, bias=t.linear, attend=attend)
    from . import tp_kernels as _tpk

    run = _tpk.attention_dispatch(t, chunk_size)

    def attend(x_rows, mask_rows, tb_full, _span):  # noqa: F811
        mask_bias = (t.inf * (mask_rows.to(dtype=x_rows.dtype) - 1))[..., :, None, None, :]
        tb = permute_final_dims(tb_full, (2, 0, 1)).unsqueeze(-4)
        return run(x_rows, mask_bias, tb)

    return _ta.TriAttFns(ln=t.layer_norm, bias=t.linear, attend=attend)


def _dist_env_flag(name: str) -> bool:
    from opt_core.mem.rowpair import dist as _dist

    return bool(_dist.env_flag(name)) if hasattr(_dist, "env_flag") else (os.environ.get(name, "0").strip() == "1")


def _log(msg: str) -> None:
    print(f"[{TAG}] {msg}", file=sys.stderr, flush=True)


def _struct_pair_dtype() -> str:
    raw = (os.environ.get(ENV_STRUCT_PAIR_DTYPE) or "fp32").strip().lower()
    if raw not in ("bf16", "fp32"):
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(f"{LEVER}: invalid {ENV_STRUCT_PAIR_DTYPE}={raw!r}, expected bf16 or fp32")
    return raw


def _attn_rows(chunk_size, lay) -> int:
    """Return the row chunk size for attention and transitions, the same on every rank."""
    if chunk_size is not None:
        return max(1, int(chunk_size))
    v = int(os.environ.get(ENV_ATTN_ROWS) or ATTN_ROWS_DEFAULT)
    if v < 1:
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(f"{LEVER}: {ENV_ATTN_ROWS} must be >= 1, got {v}")
    return min(v, int(lay.Rmax))


def _pair_fns(
    blk,
    lay,
    *,
    triangle_attention: str,
    chunk_size=None,
    extra_attn_bias=None,
    trimul_rb=None,
    triatt_kernel: bool = True,
):
    """Wrap one `PairformerBlock` (pairformer.py:181-415) as row-sharded opt_core block functions."""
    from opt_core.mem.rowpair import pairstack as _ps, transition as _tr

    if blk.training:
        raise RuntimeError(f"{LEVER}: PairformerBlock training mode not supported, inference only")
    apb = single = None
    if getattr(blk, "c_s", 0) > 0:

        def apb(s, z_sh, layout):
            return s + _tr.apb_local_queries(
                _apb_rows_of(blk.attention_pair_bias, extra_attn_bias, layout), s, z_sh, layout, gather=True
            )

        def single(s):
            return s + blk.single_transition(s)

    return _ps.bind(
        trimul_out=_trimul_fns(blk.tri_mul_out),
        trimul_in=_trimul_fns(blk.tri_mul_in),
        triatt_start=_triatt_fns(blk.tri_att_start, triangle_attention, chunk_size, kernel=triatt_kernel),
        triatt_end=_triatt_fns(blk.tri_att_end, triangle_attention, chunk_size, kernel=triatt_kernel),
        transition=lambda x, _mask_u=None: blk.pair_transition(x),
        chunk=_attn_rows(chunk_size, lay),
        apb=apb,
        single_transition=single,
        trimul_kw=dict(
            inplace_chunk=_trimul_inplace_chunk(blk.tri_mul_out), **({"RB": int(trimul_rb)} if trimul_rb else {})
        ),
        stats=STATS.setdefault("contract_stats", {}),
    )


def _apb_rows_of(p, extra_attn_bias, lay):
    """Return a function computing AttentionPairBias (transformer.py:1277-1398, `has_s=False`) for
    this rank's query rows.
    """
    from opendde.model.utils import permute_final_dims

    def attn_fn(_q_rows, s_full, z_sh):
        a = p.layernorm_a(s_full)
        q = a[..., lay.r0 : lay.r1, :]
        bias = permute_final_dims(p.linear_nobias_z(p.layernorm_z(z_sh)), [2, 0, 1])  # [H, R, N]
        if extra_attn_bias is not None:
            from . import tp_diffusion as _td

            eb, off = _td._extra_rows(extra_attn_bias, lay)
            while len(eb.shape) < len(bias.shape) - 1:
                eb = eb.unsqueeze(dim=0)
            if len(eb.shape) == len(bias.shape) - 1:
                eb = eb.unsqueeze(dim=-3)
            eb = eb[..., lay.r0 - off : lay.r1 - off, :]
            bias = bias + eb.to(dtype=bias.dtype, device=bias.device)
        bias = p._align_bias_to_query(bias, q, n_pair_dims=2)
        return p.attention(q_x=q, kv_x=a, attn_bias=bias)

    return attn_fn


def _presharded(z):
    """Return the trunk layout if `z` is this rank's row shard, else None."""
    lay = _TRUNK.get("lay")
    if lay is None or z is None or z.dim() < 3:
        return None
    return lay if (int(z.shape[-3]) == lay.R and int(z.shape[-2]) == lay.N and lay.R != lay.N) else None


def _run_sharded(blocks, s, z, pair_mask, *, triangle_attention: str, extra_attn_bias=None, chunk_size=None):
    """Run pair blocks on this rank's rows, gathering the result unless `z` was already sharded."""
    from opt_core.mem.rowpair import pairstack as _ps, shard as _shard

    z3, nz = _lead(z)
    if z3.dim() != 3:
        raise _Unsharded(f"pair tensor {tuple(z.shape)}: batch size > 1")
    pre = _presharded(z3)
    N = pre.N if pre is not None else int(z3.shape[0])
    lay = pre if pre is not None else _layout(N)
    m2 = pair_mask
    while m2 is not None and m2.dim() > 2 and int(m2.shape[0]) == 1:
        m2 = m2[0]
    if m2 is not None and (m2.dim() != 2 or tuple(m2.shape) != (N, N)):
        raise _Unsharded(f"pair mask {tuple(pair_mask.shape)} vs N={N}")
    s2, ns = (None, 0) if s is None else _lead(s, keep=2)
    if s2 is not None and (s2.dim() != 2 or int(s2.shape[0]) != N):
        raise _Unsharded(f"single tensor {tuple(s.shape)} vs N={N}")
    import time
    import torch

    if z3.is_cuda:
        torch.cuda.synchronize(z3.device)
    t0 = time.perf_counter()
    # In deterministic mode, check that replicated z and s match across ranks.
    if torch.are_deterministic_algorithms_enabled():
        if pre is None:
            _replicated(z3, f"z@stack_entry[{len(blocks)}x{N}]")
        if s2 is not None:
            _replicated(s2, f"s@stack_entry[{len(blocks)}x{N}]")
    z_sh = (
        (z3 if z3.is_contiguous() else z3.contiguous())
        if pre is not None
        else _shard.shard_rows(z3, lay, dim=0).contiguous()
    )
    # None means all ones, avoiding an [N, N] mask.
    mask_sh = None if m2 is None else m2[lay.r0 : lay.r0 + lay.R].to(dtype=z_sh.dtype).contiguous()
    if s2 is not None and not s2.is_contiguous():
        s2 = s2.contiguous()
    STATS["calls"] += 1
    fns = [
        _pair_fns(
            blk, lay, triangle_attention=triangle_attention, chunk_size=chunk_size, extra_attn_bias=extra_attn_bias
        )
        for blk in blocks
    ]
    prof = None
    if os.environ.get("ODDE_TP_PROF_STACK"):
        from . import tp_probe as _probe

        prof = _probe.stack_profile(len(fns), N, lay.R, STATS.get("rank"))
    if prof is None:
        z_sh, s2 = _ps.pair_stack_(fns, z_sh, mask_sh, lay, s=s2, transition_mask=False)
    else:
        with prof:
            z_sh, s2 = _ps.pair_stack_(fns, z_sh, mask_sh, lay, s=s2, transition_mask=False)
    STATS["blocks"] += len(fns)
    if pre is not None:
        z_out = z_sh
        STATS["presharded_calls"] += 1
    else:
        z_out = _shard.unshard_rows(z_sh, lay, dim=0)
        STATS["gathers"] += 1
        del z_sh
    if z_out.is_cuda:
        torch.cuda.synchronize(z_out.device)
    rec = STATS["stack_s"].setdefault(f"{len(blocks)}x{N}", [0, 0.0])
    rec[0] += 1
    rec[1] = round(rec[1] + time.perf_counter() - t0, 3)
    return (None if s is None else _relead(s2, ns)), _relead(z_out, nz)


_TRUNK = {"lay": None}
MODEL_TARGET = "opendde.model.opendde"


def _template_rows(
    te, feats, z_sh, lay, *, triangle_attention: str, triangle_multiplicative: str, inplace_safe: bool, chunk_size
):
    """Run TemplateEmbedder.forward (pairformer.py) on this rank's rows, adding into `z_sh` in place."""
    import torch
    import torch.nn.functional as F
    from opt_core.mem.rowpair import template as _tmpl

    if "template_aatype" not in feats or te.n_blocks < 1:
        return z_sh
    r0, N = lay.r0, lay.N
    n_cls = len(sys.modules[TARGET].STD_RESIDUES_WITH_GAP)
    asym = feats["asym_id"]
    sliced = bool(feats.get(TEMPLATE_ROWS_KEY))
    T = int(feats["template_aatype"].shape[0])

    def frows(key, t, g0, g1):
        x = feats[key][t]
        return x[g0 - r0 : g1 - r0] if sliced else x[g0:g1]

    def unit_rows(z_rows, t, span):
        g0, g1 = span
        n = g1 - g0
        mc = (asym[g0:g1, None] == asym[None, :]).to(z_rows.dtype)
        aat = F.one_hot(feats["template_aatype"][t], num_classes=n_cls).to(z_rows.dtype)
        at = torch.cat(
            [
                frows("template_distogram", t, g0, g1) * mc[..., None],
                (frows("template_pseudo_beta_mask", t, g0, g1) * mc).unsqueeze(-1),
                aat[None, :, :].expand(n, N, n_cls),
                aat[g0:g1, None, :].expand(n, N, n_cls),
                frows("template_unit_vector", t, g0, g1) * mc[..., None],
                (frows("template_backbone_frame_mask", t, g0, g1) * mc).unsqueeze(-1),
            ],
            dim=-1,
        )
        return (te.linear_no_bias_z(te.layernorm_z(z_rows)) + te.linear_no_bias_a(at)).unsqueeze(0)

    def pair_stack(u, _mask):
        _, v = te.pairformer_stack(
            None,
            u[0],
            None,
            triangle_multiplicative=triangle_multiplicative,
            triangle_attention=triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        return te.layernorm_v(v).unsqueeze(0)

    def finish(tt):
        u = 0
        for ti in range(int(tt.shape[-4])):  # Sum templates in the same order as upstream.
            u = u + tt[..., ti, :, :, :]
        return te.linear_no_bias_u(te.relu(u / (1e-7 + T)))

    STATS["template_rows"] += T
    rows = int(os.environ.get(ENV_TEMPL_ROWS) or 0) or None
    return _tmpl.template_embed_rows(
        z_sh,
        lay,
        n_templ=T,
        c_t=int(te.linear_no_bias_z.out_features),
        unit_rows_fn=unit_rows,
        pair_stack_fn=pair_stack,
        finish_fn=finish,
        rows=rows,
        add=True,
        log=_log,
    )


def _pwa_fns(pwa):
    """Split MSAPairWeightedAveraging (pairformer.py:799-842) into row-wise callables for opt_core."""
    import torch

    H, c = int(pwa.n_heads), int(pwa.c)

    def prep_fn(z_rows, g0, g1):
        return pwa.linear_no_bias_z(pwa.layernorm_z(z_rows)).permute(2, 0, 1)

    def values_fn(m_chunk):
        mn = pwa.layernorm_m(m_chunk)
        v = pwa.linear_no_bias_mv(mn).reshape(*mn.shape[:-1], H, c)
        g = torch.sigmoid(pwa.linear_no_bias_mg(mn))
        return v, g

    def attend_fn(w, state, g0, g1):
        v, g = state
        wv = torch.einsum("hij,mjhc->mihc", w, v)
        return (g[:, g0:g1].reshape(*wv.shape) * wv).reshape(*wv.shape[:-2], H * c)

    def out_fn(o_full):
        return pwa.linear_no_bias_out(o_full)

    return prep_fn, values_fn, attend_fn, out_fn


def _msa_rows(
    mm,
    feats,
    z_sh,
    s_inputs,
    lay,
    *,
    triangle_attention: str,
    triangle_multiplicative: str,
    inplace_safe: bool,
    chunk_size,
):
    """Restate MSAModule.forward (pairformer.py:2008-2073) with `z` sharded by rows."""
    import torch
    from opt_core.mem.rowpair import diffusion as _diff, msa as _msa, pairstack as _ps, shard as _shard

    m = mm._prepare_msa_sample(input_feature_dict=feats, s_inputs=s_inputs, z_token_dim=lay.N)
    if m.dtype != torch.float32 and z_sh.dtype == torch.float32:
        m = m.float()
    # By default, use rank 0's MSA sample on all ranks. Every rank still samples, keeping RNG states aligned.
    m = _diff.sync_replicated(m, "msa_sample", mode=_noise_sync())
    tok = _m_layout() == "token_sharded"
    if tok:
        m = m[..., lay.r0 : lay.r0 + lay.R, :].contiguous()
    STATS["guards"] = STATS.get("guards", 0) + 1
    C = int(z_sh.shape[-1])
    schunk = _pwa_schunk()

    def msa_update_of(blk):
        st = blk.msa_stack
        cs = min(int(st.msa_chunk_size or 1 << 30), schunk)
        prep_fn, values_fn, attend_fn, out_fn = _pwa_fns(st.msa_pair_weighted_averaging)

        def transition(m_, _t0, _t1):
            out = torch.empty_like(m_)
            for i0 in range(0, int(m_.shape[-3]), cs):
                out[i0 : i0 + cs] = st.transition_m(m_[i0 : i0 + cs])
            return out

        def msa_update(m_, z_):
            bias = _msa.pwa_bias_rows(prep_fn, z_, lay)
            m_ += _msa.pwa_rows(
                m_,
                bias,
                lay,
                values_fn=values_fn,
                attend_fn=attend_fn,
                out_fn=out_fn,
                s_chunk=cs,
                **_m_layout_kw(_msa.pwa_rows),
            )
            del bias
            m_ += _msa.msa_transition_rows(
                transition,
                m_,
                lay,
                shard_tokens=True if tok else _msa_trans_shard(),
                token_dim=-2,
                **_m_layout_kw(_msa.msa_transition_rows),
            )
            return m_

        return msa_update

    def opm_of(blk):
        opm = blk.outer_product_mean_msa

        def opm_fn(m_, z_):
            ln = opm.layer_norm(m_)
            a, b = opm.linear_1(ln), opm.linear_2(ln)
            if tok:
                b = _shard.unshard_rows(b, lay, dim=-2)
            S = int(m_.shape[-3])

            def outer_fn(a_rows, b_full):
                o = torch.einsum("sic,sjd->ijcd", a_rows, b_full)
                return opm.linear_out(o.reshape(*o.shape[:-2], -1)) / (float(S) + opm.eps)

            return _msa.opm_rows_budgeted(
                a, b, lay, outer_fn, C_z=C, out=z_, add=True, **({"a_local": True} if tok else {})
            )

        return opm_fn

    def pair_block_of(blk):
        def pair_block(z_):
            fns = _pair_fns(blk.pair_stack, lay, triangle_attention=triangle_attention, chunk_size=chunk_size)
            z_out, _ = _ps.pair_block_(fns, z_, None, lay, transition_mask=False)
            STATS["direct_blocks"] += 1
            STATS["presharded_calls"] += 1
            STATS["blocks"] += 1
            return z_out

        return pair_block

    blocks = [
        dict(opm=opm_of(blk), pair_block=pair_block_of(blk), msa_update=msa_update_of(blk), opm_first=False)
        for blk in mm.blocks
    ]

    def between(i):
        STATS["msa_blocks_rows"] += 1

    z_sh = _msa.msa_module_sharded(m, z_sh, lay, blocks, between_blocks=between)
    del m
    return z_sh


def _make_trunk_forward(orig):
    """Wrap `OpenDDE.get_pairformer_output` to keep the pair track row-sharded across recycles."""

    def get_pairformer_output(self, input_feature_dict, N_cycle, inplace_safe=False, chunk_size=None):
        if not in_rank_process():
            return orig(self, input_feature_dict, N_cycle, inplace_safe=inplace_safe, chunk_size=chunk_size)
        import time
        import torch
        from opt_core.mem.rowpair import shard as _shard, trunk as _trunk

        s_inputs = self.input_embedder(input_feature_dict, inplace_safe=False, chunk_size=chunk_size)
        s_init = self.linear_no_bias_sinit(s_inputs)
        if s_init.dim() != 2:
            _note_unsharded(f"trunk: s_init {tuple(s_init.shape)} has a batch dim")
            return orig(self, input_feature_dict, N_cycle, inplace_safe=inplace_safe, chunk_size=chunk_size)
        N = int(s_init.shape[-2])
        lay = _layout(N)
        r0, r1 = lay.r0, lay.r0 + lay.R
        _guard_weights_once(self)
        t0 = time.perf_counter()
        STATS["feat_resident_gb"] = _feats_device_gb(input_feature_dict)
        z_init = _zinit_rows(self, input_feature_dict, s_init, lay)
        zinit = _trunk.ShardPark(z_init, park=None, name="z_init", log=_log)
        del z_init
        STATS["zinit_where"], STATS["zinit_park_gb"], STATS["zinit_park_s"] = (
            zinit.where,
            (round(zinit.nbytes / 1e9, 3) if zinit.park else 0.0),
            zinit.park_s,
        )
        z = None
        s = torch.zeros_like(s_init)
        tm, ta = self.configs.triangle_multiplicative, self.configs.triangle_attention
        if self.template_embedder.n_blocks > 0:
            _slice_template_feats(input_feature_dict, lay, device=s_init.device)
        _TRUNK["lay"] = lay
        STATS["trunk_rows"] += 1
        _apply_rank_threads()
        _record_schedule(lay)
        _mark("trunk_entry")
        dump_s = os.environ.get("ROWPAIR_HANG_DUMP_S", "").strip()
        if dump_s:
            import faulthandler

            faulthandler.dump_traceback_later(float(dump_s), repeat=True, file=sys.stderr)
        try:
            for _cycle in range(N_cycle):
                with torch.set_grad_enabled(False):
                    if s_init.is_cuda:
                        torch.cuda.synchronize(s_init.device)
                    print(
                        f"[{TAG}] ROWPAIR event=trunk_cycle rank={STATS.get('rank')} cycle={_cycle} N={N} R={lay.R} "
                        f"r0={r0} alloc_gib={(torch.cuda.memory_allocated() / 2**30 if s_init.is_cuda else 0):.2f} "
                        f"t={time.perf_counter() - t0:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                    z = _trunk.recycle_shard_(
                        z, zinit, lambda zb: self.linear_no_bias_z_cycle(self.layernorm_z_cycle(zb)), lay
                    )
                    STATS["recycle_rows_calls"] += 1
                    if self.template_embedder.n_blocks > 0:
                        z = _template_rows(
                            self.template_embedder,
                            input_feature_dict,
                            z,
                            lay,
                            triangle_attention=ta,
                            triangle_multiplicative=tm,
                            inplace_safe=inplace_safe,
                            chunk_size=chunk_size,
                        )
                    _mark("after_template")
                    z = _msa_rows(
                        self.msa_module,
                        input_feature_dict,
                        z,
                        s_inputs,
                        lay,
                        triangle_attention=ta,
                        triangle_multiplicative=tm,
                        inplace_safe=inplace_safe,
                        chunk_size=chunk_size,
                    )
                    _mark("after_msa")
                    s = s_init + self.linear_no_bias_s(self.layernorm_s(s))
                    s, z = self.pairformer_stack(
                        s,
                        z,
                        pair_mask=None,
                        triangle_multiplicative=tm,
                        triangle_attention=ta,
                        inplace_safe=inplace_safe,
                        chunk_size=chunk_size,
                    )
                    _mark("after_pairstack")
        finally:
            _TRUNK["lay"] = None
            zinit.release()
            _template_rows_to_host(input_feature_dict)
            if dump_s:
                faulthandler.cancel_dump_traceback_later()
        if z.is_cuda:
            torch.cuda.synchronize(z.device)
        STATS["trunk_s"] = round(STATS.get("trunk_s", 0.0) + time.perf_counter() - t0, 3)
        _mark("no_gather")
        _TRUNK["configs"] = self.configs
        _ensure_model_wraps()
        return s_inputs, s, RowShard(z.contiguous(), lay)

    get_pairformer_output._rowpair_tp = True
    return get_pairformer_output


CONF_TARGET = "opendde.model.modules.confidence"
EMB_TARGET = "opendde.model.modules.embedders"


def _make_relp_forward_rows_only(orig):
    """Wrap RelativePositionEncoding.forward to raise rather than materialize a lazy feature."""

    def forward(self, relp_feature):
        emb = sys.modules.get(EMB_TARGET)
        lazy_cls = getattr(emb, "LazyRelativePositionEncodingFeatures", None) if emb is not None else None
        if lazy_cls is not None and isinstance(relp_feature, lazy_cls):
            from opt_core.mem.rowpair import RowpairRefused

            raise RowpairRefused(
                f"{LEVER}: RelativePositionEncoding.forward does not support lazy features with n_gpu > 1. Use "
                "relp.materialize(row_slice=...) and linear_no_bias."
            )
        return orig(self, relp_feature)

    forward._rowpair_tp = True
    return forward


TEMPLATE_ROWS_KEY = "_rowpair_template_rows"  # Marks template pair features already sliced to this rank's rows.
TEMPLATE_PAIR_FEATS = (
    "template_distogram",
    "template_unit_vector",
    "template_pseudo_beta_mask",
    "template_backbone_frame_mask",
)
# Keys that differ across ranks by design, excluded from the feature hash.
PER_RANK_FEATS = TEMPLATE_PAIR_FEATS + (INPUT_ROWS_KEY, HOST_FEATS_KEY, TEMPLATE_ROWS_KEY)


FEATS_WHAT = "feats"
FEATS_EQUAL = _rankdata.agree_word(FEATS_WHAT, None).partition("=")[0]
FEATS_DIGEST = "feats_digest"
DATA_FORM = "rank0_bcast"  # Rank 0 featurizes each item and broadcasts it to the other ranks.
ERROR_ITEM = "erroritem"  # Status sent to the other ranks when upstream reports an error for an item.
ATOM_ARRAY_KEY = "_rowpair_atom_array"  # Key of the item's AtomArray in the dict that rank 0 broadcasts.


def feats_digest(fd) -> str:
    """Hash the model-input features, excluding PER_RANK_FEATS."""
    return _rankdata.feature_digest(fd, exclude=PER_RANK_FEATS)


def _feats_census(fd) -> None:
    """Raise on every rank if the replicated input features differ across ranks."""
    if rank_world() <= 1:
        return
    _group()  # Ensure the process group exists before comparing feature hashes.
    digest = feats_digest(fd)
    equal = _rankdata.assert_ranks_agree(digest, what=FEATS_WHAT, mode="census", log=_log)
    STATS["feats_batches"] += 1
    STATS["feats_unequal"] += 1 if equal is False else 0
    STATS[FEATS_DIGEST] = digest[: _rankdata.DIGEST_HEX]
    STATS[FEATS_EQUAL] = "no" if STATS["feats_unequal"] else _rankdata.agree_word(FEATS_WHAT, equal).partition("=")[2]
    if equal is False:
        # Every rank raises, so none is left waiting in a collective.
        raise _rankdata.differ_refusal(FEATS_WHAT, STATS.get("rank"), digest)


def data_form_fields() -> str:
    return _rankdata.data_form_word(DATA_FORM)


def _bcast_record(fb) -> None:
    STATS["feats_bcast_gib"] = round(STATS["feats_bcast_gib"] + fb.nbytes / 2**30, 6)
    STATS["feats_bcast_s"] = round(STATS["feats_bcast_s"] + fb.bcast_s, 2)
    STATS["feats_wait_s"] = round(STATS["feats_wait_s"] + fb.wait_s, 2)
    if STATS["feats_rng"] != "carried":  # Keep `carried` once set, since error items carry no RNG state.
        STATS["feats_rng"] = fb.rng


# Same prefix as the errors raised by opt_core's rankdata.check_received.
BCAST_MALFORMED = f"refused: {FEATS_WHAT}_bcast_malformed:"


def _malformed(key: str, why: str):
    from opt_core.mem.rowpair import RowpairRefused

    return RowpairRefused(f"{BCAST_MALFORMED} {key} ({why})", lever="n_gpu")


def _make_jobs_in_step(orig):
    """Wrap InferenceJobSampler.__iter__ to keep the ranks in step between jobs."""

    def __iter__(self):
        from opt_core.mem.rowpair import dist as _dist

        for index in orig(self):
            if _JOBS["unfinished"]:
                _exit_unless_all_failed(Path(self.data_source.dump_dir))
            _JOBS["tried"] += 1
            if _JOBS["tried"] <= max(failed_jobs(), default=0):  # It ran before the restart.
                continue
            _JOBS["unfinished"] = self.data_source.inputs[index]["name"]
            yield index
            # Wait for rank 0's results, since the launcher stops it soon after another rank exits with an error.
            if rank() == 0:
                _dist.host_signal(f"written/{_JOBS['tried']}")
            elif not _JOBS["unfinished"]:
                _dist.host_wait(f"written/{_JOBS['tried']}", _rankdata.FEATS_WAIT_S)

    return __iter__


def _exit_unless_all_failed(out_dir: Path) -> None:
    """After a failed job, exit and ask for a restart, unless every rank soon reports that it failed there too."""
    import torch
    from opt_core.mem.rowpair import RowpairRefused, dist as _dist

    from . import carryon

    name, tried = _JOBS["unfinished"], _JOBS["tried"]
    # If another rank never joined this rank's last collective, block here, so that its wait below times out.
    torch.cuda.synchronize()
    _dist.host_signal(f"failed/{tried}/{rank()}")
    with contextlib.suppress(RowpairRefused):
        for r in range(rank_world()):
            _dist.host_wait(f"failed/{tried}/{r}", 60)
        return
    _log(f"ERROR: {name!r} failed on GPU {rank()} while another GPU was still running it")
    if out_dir.parent.name == RANK_SUBDIR:  # This rank's folder is hidden, so point to it from rank 0's.
        with contextlib.suppress(OSError), open(out_dir.parents[1] / f"ERR/{name}.txt", "ab") as report:
            report.write(b"The job failed on another GPU, whose report is in %s/ERR\n" % bytes(out_dir))
    if failed_jobs()[-2:] != [tried - 2, tried - 1]:
        env = {ENV_FAILED_JOBS: " ".join(map(str, [*failed_jobs(), tried]))}
        carryon.restart("big", {}, f"with the predictions after {name!r}, which failed", env)
    _log("ERROR: three predictions in a row failed that way, so the rest were not run")
    os._exit(1)


def _make_getitem_rank0(orig):
    """Wrap InferenceDataset.__getitem__ to use rank 0's broadcast items in rank processes."""

    def __getitem__(self, index):
        if not in_rank_process():
            return orig(self, index)
        return _rank0_item(self, index, orig)

    return __getitem__


def _rank0_item(ds, index: int, orig):
    """Featurize an item on rank 0 and broadcast it to the other ranks.

    The process group must be created after the DataLoader, or the sampler would split items across ranks.
    """
    import torch.utils.data
    from opt_core.mem.rowpair import RowpairRefused

    if torch.utils.data.get_worker_info() is not None:  # A loader worker would join the rendezvous as a duplicate rank.
        raise RowpairRefused(
            f"{LEVER}: n_gpu > 1 requires num_workers=0, but this input is being read in DataLoader worker "
            f"{torch.utils.data.get_worker_info().id}"
        )
    P, r = _group()
    call = STATS["feats_bcast_calls"]
    STATS["feats_bcast_calls"] += 1
    key = f"{FEATS_WHAT}/{call}"
    if r == 0:
        try:  # Report any failure to the other ranks so they stop waiting.
            data, atom_array, error_message = orig(ds, index)
            if error_message:
                tree, status = (
                    None,
                    f"{ERROR_ITEM} {int(index)} " + " ".join(str(error_message).split())[: _rankdata.STATUS_MAX],
                )
            else:
                fd = data["input_feature_dict"]
                tree, status = (
                    {
                        **{k: v for k, v in data.items() if k != "input_feature_dict"},
                        "input_feature_dict": {k: v for k, v in fd.items() if k not in PER_RANK_FEATS},
                        ATOM_ARRAY_KEY: atom_array,
                    },
                    None,
                )
        except BaseException as e:
            _rankdata.broadcast_features(None, key=key, status=_rankdata.status_word(e), what=FEATS_WHAT)
            raise  # Kept so no path continues past a failure, though broadcast_features normally raises first.
        fb = _rankdata.broadcast_features(tree, key=key, status=status, what=FEATS_WHAT)
        if status is not None:
            STATS["feats_error_items"] += 1
        _bcast_record(fb)
        return data, atom_array, error_message
    fb = _rankdata.broadcast_features(None, key=key, what=FEATS_WHAT)
    _bcast_record(fb)
    if fb.status.split()[0] == ERROR_ITEM:
        STATS["feats_error_items"] += 1
        _w, idx0, msg = (fb.status.split(" ", 2) + ["", ""])[:3]
        if str(idx0) != str(int(index)):
            raise _malformed(
                "sample_index", f"rank 0 reported an error for input {idx0}, but this rank expected input {int(index)}"
            )
        sample = ds.inputs[index] if 0 <= int(index) < len(ds.inputs) else {}
        return {"sample_name": sample.get("name", f"job_{index}"), "sample_index": index}, None, f"rank 0: {msg}"
    from . import tp_feats as _tf

    data = fb.feats
    if not isinstance(data, dict) or not isinstance(data.get("input_feature_dict"), dict) or ATOM_ARRAY_KEY not in data:
        raise _malformed(
            "input_feature_dict"
            if isinstance(data, dict) and ATOM_ARRAY_KEY in data
            else ATOM_ARRAY_KEY
            if isinstance(data, dict)
            else "<tree>",
            f"input {int(index)} from rank 0 arrived as "
            f"{sorted(map(str, data))[:8] if isinstance(data, dict) else type(data).__name__}, expected a dict "
            f"containing an input_feature_dict mapping and {ATOM_ARRAY_KEY}",
        )
    if int(data.get("sample_index", index)) != int(index):
        raise _malformed(
            "sample_index", f"rank 0 sent input {data.get('sample_index')}, but this rank expected input {int(index)}"
        )
    atom_array = data.pop(ATOM_ARRAY_KEY)
    _tf.rows_for_rank(data["input_feature_dict"])
    return data, atom_array, ""


class RowShard:
    """This rank's rows of a residue or structural pair tensor.

    `z` is [R, N, c_z]. A shard offloaded to host memory is reloaded on the next `z` read.
    """

    __slots__ = ("_z", "lay", "contact_rows", "_park", "_released")

    def __init__(self, z, lay):
        self._z, self.lay, self.contact_rows, self._park, self._released = z, lay, None, None, None

    def release_device(self, why: str) -> float:
        """Free the device rows for good and return the GB freed.

        A later `z` read raises.
        """
        gb = 0.0
        if self._park is not None:
            park, self._park = self._park, None
            park.release()
        if self._z is not None:
            gb = self._z.numel() * self._z.element_size() / 1e9
            self._released = (tuple(self._z.shape), str(why), STATS.get("last_mark"))
            self._z = None
        return gb

    @property
    def z(self):
        if self._z is None and self._park is None and self._released is not None:
            from opt_core.mem.rowpair import RowpairRefused

            raise RowpairRefused(
                f"{LEVER}: pair shard {self._released[0]} was released at {self._released[2]} ({self._released[1]}) "
                f"but read again at {STATS.get('last_mark')}. Set ODDE_TP_KEEP_ZSTRUCT=1 to keep it in memory."
            )
        if self._park is not None:
            park, self._park = self._park, None
            self._z = park.full()
            park.release()
            STATS["zres_unpark"] += 1
            STATS["zres_unpark_at"] = STATS.get("last_mark")
            _log(
                f"ROWPAIR event=zres_unpark rank={STATS.get('rank')} at={STATS.get('last_mark')} "
                f"gb={self._z.numel() * self._z.element_size() / 1e9:.2f}"
            )
        return self._z

    @property
    def parked(self) -> bool:
        return self._park is not None

    def park(self) -> bool:
        """Offload the shard to pinned host memory if ROWPAIR_PARK_ZRES is set."""
        if self._park is not None or not _dist_env_flag("ROWPAIR_PARK_ZRES"):
            return False
        from opt_core.mem.rowpair import trunk as _trunk

        self._park = _trunk.ShardPark(self._z, park=True, name="z_res", log=_log)
        STATS["zres_park"] += 1
        STATS["zres_where"], STATS["zres_park_gb"] = (
            self._park.where,
            (round(self._park.nbytes / 1e9, 3) if self._park.park else 0.0),
        )
        _log(
            f"ROWPAIR event=zres_park rank={STATS.get('rank')} where={self._park.where} gb={STATS['zres_park_gb']} "
            f"at={STATS.get('last_mark')}"
        )
        return bool(self._park.park)

    @property
    def shape(self):
        if self._z is None and self._park is None and self._released is not None:
            return self._released[0]
        return self._z.shape if self._park is None else self._park.shape

    def numel(self) -> int:
        import math

        return int(math.prod(self.shape))

    def cpu(self):
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(
            f"{LEVER}: trunk checkpoints (ODDE_OFFLOAD_CKPT_DIR, ODDE_OFFLOAD_RESUME) are not supported with n_gpu > 1"
        )


def _pwa_schunk() -> int:
    from opt_core.mem.rowpair import dist as _dist

    v = (
        _dist.env_int(ENV_PWA_SCHUNK, PWA_SCHUNK_DEFAULT)
        if hasattr(_dist, "env_int")
        else int(os.environ.get(ENV_PWA_SCHUNK) or PWA_SCHUNK_DEFAULT)
    )
    if v < 1:
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(f"{LEVER}: {ENV_PWA_SCHUNK} must be >= 1, got {v}")
    return v


def _det_level_on() -> bool:
    if os.environ.get("ODDE_SERVED_DETERMINISTIC", "").strip() == "1":
        return True
    try:
        import torch

        return bool(torch.are_deterministic_algorithms_enabled())
    except Exception:
        return False


def _noise_sync() -> str:
    """Return the policy that keeps random draws and diffusion state identical across ranks.

    `bcast` copies rank 0's values. `guard`, the default in deterministic mode, raises on a mismatch.
    """
    v = (os.environ.get(ENV_NOISE_SYNC) or "").strip().lower()
    if not v:
        return "guard" if _det_level_on() else "bcast"
    if v not in ("bcast", "guard"):
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(f"{LEVER}: invalid {ENV_NOISE_SYNC}={v!r}, expected bcast or guard")
    return v


def _layout_b():
    v = os.environ.get(ENV_LAYOUT_B, "").strip()
    if not v:
        return None
    if not v.isdigit() or int(v) < 1:
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(f"{LEVER}: {ENV_LAYOUT_B} must be a positive integer, got {v!r}")
    return int(v)


def _m_layout() -> str:
    """Return the MSA representation layout, `token_sharded` by default."""
    v = (os.environ.get(ENV_MSA_M_LAYOUT) or "token_sharded").strip()
    if v not in ("replicated", "token_sharded"):
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(f"{LEVER}: invalid {ENV_MSA_M_LAYOUT}={v!r}, expected replicated or token_sharded")
    return v


def _m_layout_kw(fn) -> dict:
    import inspect

    want = _m_layout()
    if "m_layout" in inspect.signature(fn).parameters:
        return {"m_layout": want}
    if want != "replicated":
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(
            f"{LEVER}: {ENV_MSA_M_LAYOUT}={want} is not supported by this version of opt_core ({fn.__name__} "
            "has no m_layout argument)"
        )
    return {}


def _msa_trans_shard() -> bool:
    v = os.environ.get(ENV_MSA_TRANS_SHARD, "1")
    if v not in ("0", "1"):
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(f"{LEVER}: {ENV_MSA_TRANS_SHARD} must be 0 or 1, got {v!r}")
    return v == "1"


def _hostgather_rows(lay) -> int:
    """Return the number of rows that tp_struct.fetch_rows_ring sends per step."""
    v = int(os.environ.get(ENV_RING_ROWS) or 0) or int(lay.B)
    if v < 1:
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(f"{LEVER}: {ENV_RING_ROWS} must be >= 1, got {v}")
    return v


def _record_schedule(lay) -> None:
    STATS["schedule"] = {
        "layout_B": int(lay.B),
        "layout_B_source": "env" if os.environ.get(ENV_LAYOUT_B, "").strip() else "auto",
        "pwa_schunk": _pwa_schunk(),
        "pwa_schunk_source": "env" if os.environ.get(ENV_PWA_SCHUNK) else "fixed",
        "hostgather_rows": _hostgather_rows(lay),
        "hostgather_rows_source": "env" if os.environ.get(ENV_RING_ROWS) else "layout_B",
        "msa_transition": "token_sharded" if _msa_trans_shard() else "replicated",
        "diff_noise": ("bcast_rank0_state" if _noise_sync() == "bcast" else "guard_strict")
        + ("" if os.environ.get(ENV_NOISE_SYNC, "").strip() else f"(det{int(_det_level_on())}_default)"),
        "msa_m": _m_layout(),
        "conf_logits": f"reducer:{_conf_finish()}",
        "conf_rows": _conf_rows(lay),
        "conf_rows_source": "env" if os.environ.get(ENV_CONF_ROWS) else "fixed",
        "contact_probs": "rows",
        "struct_stage": "rowshard(expand_rows+refine_rows)+zcond_rows",
        "dit_queries": "local_rows",
        "atom_band": "rows",
        "trunk_init": "row_blocks(trunk_init_rows)",
        "input_feats": _input_feats_word(),
        "inputs": _inputs_word(),
        "diffz": "replaced_by_rowpair",
        "struct_pair_dtype": _struct_pair_dtype(),
        "zinit": ("host_parked" if _dist_env_flag("ROWPAIR_PARK_ZINIT") else "device"),
        "recycle": "rows_inplace",
        "template": "embed_rows_inplace",
        "zres": ("host_parked_struct_rollout" if _dist_env_flag("ROWPAIR_PARK_ZRES") else "device"),
        "template_rows_after_trunk": "host",
        "struct_trimul_rb": (os.environ.get("ODDE_TP_STRUCT_TRIMUL_RB") or "budget"),
        "nccl_timeout_s": (os.environ.get("ROWPAIR_NCCL_TIMEOUT_S") or "core_default"),
        "transpose_inplace": (os.environ.get("ROWPAIR_TRANSPOSE_INPLACE") or "0"),
    }


def _zinit_rows(model, feats, s_init, lay):
    """Build this rank's rows of the initial pair representation.

    Follows `z_init` of `get_pairformer_output` in opendde.py.
    """
    from opt_core.mem.rowpair import trunk as _trunk

    zi = model.linear_no_bias_zinit1(s_init)  # [N, c_z]
    zj = model.linear_no_bias_zinit2(s_init)
    relp = feats["relp"]
    bonds = feats["token_bonds"]
    rpe = model.relative_position_encoding

    def rows_fn(g0, g1):
        relp_rows = relp.materialize(row_slice=slice(g0, g1)) if hasattr(relp, "materialize") else relp[g0:g1]
        blk = _trunk.outer_sum_rows(zi, zj, g0, g1) + rpe.linear_no_bias(relp_rows)
        del relp_rows
        STATS["zinit_blocks"] += 1
        return blk + model.linear_no_bias_token_bond(
            _trunk.feature_rows(bonds, g0, g1, zi.device, row_dim=-2).unsqueeze(dim=-1)
        )

    n_relp = int(getattr(rpe.linear_no_bias, "in_features", 0) or 0)
    return _trunk.init_pair_shard(lay, rows_fn, like=zi, channels=3 * int(zi.shape[-1]) + n_relp)


def _inputs_word() -> str:
    lay = STATS.get("layout") or {}
    born = (
        "born_rows"
        if STATS.get("template_rows_born")
        else ("host_rows_cut_at_move" if STATS.get("feat_host_keys") else "none_seen")
    )
    return (
        f"template_pair={born}(R={lay.get('R', '?')},N={lay.get('N', '?')}):"
        f"{STATS.get('inputs_born_gb', 0.0):.3f}GB/full={STATS.get('inputs_full_gb', 0.0):.3f}GB "
        "token_bonds=replicated(4*N^2B) msa=replicated([S,N]) bond_mask=stock_transient"
    )


def _input_feats_word() -> str:
    ps = STATS.get("input_patches") or []
    return (
        "template_pair_host_rows"
        if ps and all(p.state == "installed" for p in ps)
        else "template_pair_rows_at_trunk_entry"
    )


def _feats_device_gb(feats) -> float:
    import torch

    n = 0
    for v in feats.values():
        if torch.is_tensor(v) and v.is_cuda:
            n += v.numel() * v.element_size()
    return round(n / 1e9, 3)


def _make_to_device_host_feats(orig):
    """Wrap the runner's to_device to leave this rank's template pair rows on the host."""

    def to_device(obj, device, non_blocking=False):
        import torch
        from opt_core.mem.rowpair import trunk as _trunk

        if not in_rank_process() or not isinstance(obj, dict):
            return orig(obj, device, non_blocking=non_blocking)
        fd = obj.get("input_feature_dict") if isinstance(obj.get("input_feature_dict"), dict) else obj
        already = fd.get(HOST_FEATS_KEY) is not None
        if not already:
            _feats_census(fd)
        held = {k: fd[k] for k in TEMPLATE_PAIR_FEATS if torch.is_tensor(fd.get(k)) and fd[k].dim() >= 3}
        if not held:
            return orig(obj, device, non_blocking=non_blocking)
        rest = {k: v for k, v in fd.items() if k not in held and k != INPUT_ROWS_KEY}
        moved = orig(rest if fd is obj else {**obj, "input_feature_dict": rest}, device, non_blocking=non_blocking)
        out_fd = moved if fd is obj else moved["input_feature_dict"]
        from opt_core.mem.rowpair import RowpairRefused
        from . import tp_feats as _tf

        born = None if already else _tf.born_rows(fd)
        lay = None
        full = rows_b = 0
        for k, v in held.items():
            hv = v if v.device.type == "cpu" else v.cpu()
            if born is not None:
                r0, R, N = born
                lay = lay or _layout(N)
                if (int(lay.r0), int(lay.R)) != (r0, R):
                    raise RowpairRefused(
                        f"{LEVER}: template feature {k} was built for rows [{r0}, {r0 + R}), expected [{lay.r0}, "
                        f"{lay.r0 + lay.R}) on this rank (N={N})"
                    )
                if hv.dim() < 3 or int(hv.shape[1]) != R or int(hv.shape[2]) != N:
                    raise RowpairRefused(
                        f"{LEVER}: sharded template feature {k} has shape {tuple(hv.shape)}, "
                        f"expected [T, R={R}, N={N}(, *)]"
                    )
                full += (
                    _tf.full_pair_bytes(1, N)
                    // sum(_tf.PAIR_CHANNELS.values())
                    * _tf.PAIR_CHANNELS[k]
                    * int(hv.shape[0])
                )
            elif not already:
                N = int(hv.shape[1])
                if hv.dim() < 3 or int(hv.shape[2]) != N:
                    raise RowpairRefused(
                        f"{LEVER}: template feature {k} has shape {tuple(hv.shape)}, expected [T, N, N(, *)]"
                    )
                # A full [T, N, N] feature here means the featurizer is not patched.
                if os.environ.get(ENV_ALLOW_UNSHARDED) != "1":
                    raise RowpairRefused(
                        f"{LEVER}: template feature {k} {tuple(hv.shape)} was built unsharded because "
                        f"{_tf.TEMPL_TARGET}.Templates.as_opendde_dict is not patched. Set "
                        f"{ENV_ALLOW_UNSHARDED}=1 to shard it on the host."
                    )
                _note_unsharded(f"template feature {k} built whole on the host, not as a row shard")
                lay = lay or _layout(N)
                full += hv.numel() * hv.element_size()
                hv = _trunk.feature_rows(hv, lay.r0, lay.r0 + lay.R, None, row_dim=1 - hv.dim()).contiguous()
            out_fd[k] = hv
            rows_b += hv.numel() * hv.element_size()
        out_fd[HOST_FEATS_KEY] = fd[HOST_FEATS_KEY] if already else ("rows", int(lay.r0), int(lay.R))
        out_fd.pop(_tf.ROWS_KEY, None)
        if not already:
            STATS["feat_host_keys"] += len(held)
            STATS["template_full_gb"] = round(full / 1e9, 6)
            STATS["feat_host_gb"] = round(rows_b / 1e9, 6)
            if born is not None:
                STATS["template_rows_born"] += len(held)
            STATS["inputs_born_gb"] = round(rows_b / 1e9, 6)
            STATS["inputs_full_gb"] = round(full / 1e9, 6)
        return moved

    return to_device


def _slice_template_feats(feats, lay, device=None) -> None:
    """Move this rank's template pair rows to `device`, slicing full tensors if needed."""
    if "template_aatype" not in feats:
        return
    import torch
    from opt_core.mem.rowpair import RowpairRefused, trunk as _trunk

    if feats.get(TEMPLATE_ROWS_KEY):
        h2d = 0
        for k in TEMPLATE_PAIR_FEATS:
            tt = feats.get(k)
            if (
                device is not None
                and torch.is_tensor(tt)
                and tt.device != torch.device(device)
                and str(device) != "cpu"
            ):
                feats[k] = tt.to(device, non_blocking=False)
                h2d += tt.numel() * tt.element_size()
        STATS["template_rows_h2d_gb"] = round(STATS["template_rows_h2d_gb"] + h2d / 1e9, 3)
        return
    r0, r1 = lay.r0, lay.r0 + lay.R
    held = feats.get(HOST_FEATS_KEY)
    if held is not None and (tuple(held[:1]) != ("rows",) or int(held[1]) != r0 or int(held[2]) != lay.R):
        raise RowpairRefused(f"{LEVER}: host template rows {held} do not match this rank's rows [{r0}, {r1})")
    n, h2d = 0, 0
    for k in TEMPLATE_PAIR_FEATS:
        t = feats.get(k)
        if held is not None:
            if (
                t is None
                or not torch.is_tensor(t)
                or t.dim() < 3
                or int(t.shape[1]) != lay.R
                or int(t.shape[2]) != lay.N
            ):
                raise RowpairRefused(
                    f"{LEVER}: host template feature {k} has shape {None if t is None else tuple(t.shape)}, expected "
                    f"[T, R={lay.R}, N={lay.N}(, *)]"
                )
            rows_t = t if device is None else t.to(device, non_blocking=False)
        else:
            if (
                t is None
                or not torch.is_tensor(t)
                or t.dim() < 3
                or int(t.shape[1]) != lay.N
                or int(t.shape[2]) != lay.N
            ):
                raise RowpairRefused(
                    f"{LEVER}: template feature {k} has shape {None if t is None else tuple(t.shape)}, "
                    f"expected [T, N={lay.N}, N(, *)]"
                )
            if t.is_cuda and os.environ.get(ENV_ALLOW_UNSHARDED) != "1":
                raise RowpairRefused(
                    f"{LEVER}: template feature {k} {tuple(t.shape)} reached the GPU unsharded because "
                    f"{RUNNER_TARGET}.to_device is not patched. Set {ENV_ALLOW_UNSHARDED}=1 to shard it on the GPU."
                )
            if t.is_cuda:
                _note_unsharded(f"template feature {k} whole on the card")
            rows_t = _trunk.feature_rows(t, r0, r1, device, row_dim=1 - t.dim(), non_blocking=False).contiguous()
        if rows_t.device != t.device:
            h2d += rows_t.numel() * rows_t.element_size()
        feats[k] = rows_t
        n += 1
    feats[TEMPLATE_ROWS_KEY] = True
    feats.pop(HOST_FEATS_KEY, None)
    STATS["template_rows_h2d_gb"] = round(STATS["template_rows_h2d_gb"] + h2d / 1e9, 3)
    STATS["template_feats_rows"] += n


def _struct_trimul_rb():
    v = (os.environ.get(ENV_STRUCT_TRIMUL_RB) or "").strip()
    if v in ("", "0"):
        return None
    if not v.isdigit() or int(v) < 8 or int(v) % 8:
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(
            f"{LEVER}: {ENV_STRUCT_TRIMUL_RB} must be a positive multiple of 8, or 0 for automatic, got {v!r}"
        )
    return int(v)


def _template_rows_to_host(feats) -> None:
    """Move the template pair rows back to host memory after the trunk."""
    import torch

    if not feats.get(TEMPLATE_ROWS_KEY):
        return
    freed = 0
    for k in TEMPLATE_PAIR_FEATS:
        tt = feats.get(k)
        if torch.is_tensor(tt) and tt.is_cuda:
            freed += tt.numel() * tt.element_size()
            feats[k] = tt.to("cpu")
    STATS["template_rows_released_gb"] = round(STATS["template_rows_released_gb"] + freed / 1e9, 3)


def _make_expand_rows(inner):
    """Wrap expand_to_structural_tokens to run on this rank's structural rows."""

    def expand_to_structural_tokens(
        self, input_feature_dict, s_inputs, s, z, inplace_safe=False, chunk_size=None, lazy_relp=False
    ):
        # Signature follows opendde.py:422-431.
        if not isinstance(z, RowShard) or not self.enable_structural_token_expansion:
            return inner(
                self,
                input_feature_dict,
                s_inputs,
                s,
                z,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                lazy_relp=lazy_relp,
            )
        from . import tp_struct as _ts

        STATS["trunk_exit"] = "rowshard"
        _mark("diffusion_start")
        return _ts.expand_to_structural_tokens_rows(
            self,
            input_feature_dict,
            s_inputs,
            s,
            z,
            chunk_size=chunk_size,
            inplace_safe=inplace_safe,
            lazy_relp=lazy_relp,
        )

    expand_to_structural_tokens._rowpair_tp = True
    return expand_to_structural_tokens


def _guard_weights_once(model) -> None:
    """Check once that model parameters match on every rank."""
    if STATS.get("weights_guarded"):
        return
    import torch
    from opt_core.mem.rowpair import trunk as _trunk

    with torch.no_grad():
        chk = torch.stack([p.detach().double().sum() for p in model.parameters()])
    _trunk.guard_replicated(chk, "model_parameters")
    STATS["weights_guarded"] = True


def _n_sample_per_call(model) -> int:
    """Return samples per denoiser call, as chunked by generator.sample_diffusion."""
    cfg = model.configs
    n = int(getattr(cfg.sample_diffusion, "N_sample", 1) if hasattr(cfg, "sample_diffusion") else 1)
    ch = getattr(getattr(cfg, "infer_setting", None), "sample_diffusion_chunk_size", None)
    return max(1, min(n, int(ch)) if ch else n)


def _make_diffusion_cache_rows(inner):
    """Wrap OpenDDE.prepare_diffusion_cache_for_sampling to condition on this rank's structural rows."""

    def prepare_diffusion_cache_for_sampling(
        self, *, input_feature_dict, z, foldcp_mesh=None, diffusion_z_spec=None, **extra
    ):
        if STATS["n_gpu"] <= 1 or not STATS.get("group"):
            return inner(
                self,
                input_feature_dict=input_feature_dict,
                z=z,
                foldcp_mesh=foldcp_mesh,
                diffusion_z_spec=diffusion_z_spec,
                **extra,
            )
        if foldcp_mesh is not None:
            from opt_core.mem.rowpair import RowpairRefused

            raise RowpairRefused(f"{LEVER}: Fold-CP is not supported with n_gpu > 1")
        import torch
        from . import tp_diffusion as _td

        _mark("struct_stage_done")
        n_struct = int(z.lay.N) if isinstance(z, RowShard) else int(z.shape[-2])
        lay = _td.struct_layout(n_struct)
        # Shard the structural extra attention bias before prime() keeps a reference to it.
        _td.shard_extra_bias(input_feature_dict, lay)
        ctx = _td.prime(self, input_feature_dict, z, lay=lay, n_sample=_n_sample_per_call(self))
        _mark("diffusion_primed")
        cache = _td.prepare_cache_sharded(self, input_feature_dict, ctx)
        if isinstance(z, RowShard) and os.environ.get(ENV_KEEP_ZSTRUCT, "").strip() != "1":
            ctx.zsrc = None
            gb = z.release_device("no longer needed after diffusion conditioning")
            STATS["zstruct_released_gb"] = round(STATS.get("zstruct_released_gb", 0.0) + gb, 3)
            STATS["zstruct_release"] = "after_prime"
        else:
            STATS["zstruct_release"] = "kept" if isinstance(z, RowShard) else "n/a"
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        _mark("diffusion_resident")
        return cache

    prepare_diffusion_cache_for_sampling._rowpair_tp = True
    return prepare_diffusion_cache_for_sampling


def _make_sample_rows(inner):
    """Wrap OpenDDE.run_sample_diffusion_stage to run the diffusion transformer on this rank's query rows."""

    def run_sample_diffusion_stage(self, **kw):
        from . import tp_diffusion as _td

        cache = kw.get("cache") or {}
        if not isinstance(cache.get("pair_z"), _td.StructDiffusion):
            return inner(self, **kw)
        from opt_core.mem.rowpair import RowpairRefused

        for key in ("atom_window_spec", "diffusion_attn_bias"):
            if cache.get(key) is not None:
                raise RowpairRefused(
                    f"{LEVER}: Fold-CP and atom-window sampling are not supported with n_gpu "
                    f"> 1 (cache[{key!r}] is set)"
                )
        if getattr(self, "_maybe_foldcp_mesh", None) is not None and self._maybe_foldcp_mesh() is not None:
            raise RowpairRefused(
                f"{LEVER}: diffusion sampling with Fold-CP (foldcp_group) is not supported with n_gpu > 1"
            )
        sd_cfg = getattr(getattr(self, "configs", None), "sample_diffusion", None)
        g_cfg = sd_cfg.get("guidance") if (sd_cfg is not None and hasattr(sd_cfg, "get")) else None
        if g_cfg is not None and bool(
            g_cfg.get("enable", False) if hasattr(g_cfg, "get") else getattr(g_cfg, "enable", False)
        ):
            raise RowpairRefused(
                f"{LEVER}: training-free guidance (sample_diffusion.guidance.enable) is not supported with n_gpu > 1"
            )
        ctx = cache["pair_z"]
        try:
            out = _td.run_sample_diffusion_stage(self, inner, ctx, **kw)
        finally:
            _td.release(ctx)
            import torch

            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        _mark("diffusion_peak")
        return out

    run_sample_diffusion_stage._rowpair_tp = True
    return run_sample_diffusion_stage


def _diffusion_fields() -> list:
    from . import tp_diffusion as _td
    from . import tp_struct as _ts

    return list(_td.fields()) + list(_ts.fields())


def _ensure_model_wraps() -> None:
    """Wrap the model methods that consume a RowShard.

    Other optimizations may rebind these methods after import, so this is rechecked at every trunk exit.
    """
    m = sys.modules.get(MODEL_TARGET)
    cls = getattr(m, "OpenDDE", None) if m is not None else None
    if cls is None:
        return
    for name, maker in (
        ("expand_to_structural_tokens", _make_expand_rows),
        ("compute_distogram_contact_probs", _make_distogram_rows),
        ("run_post_confidence_outputs_stage", _make_post_conf),
        ("prepare_diffusion_cache_for_sampling", _make_diffusion_cache_rows),
        ("run_sample_diffusion_stage", _make_sample_rows),
    ):
        f = getattr(cls, name, None)
        if f is not None and not getattr(f, "_rowpair_tp", False):
            setattr(cls, name, maker(f))
            STATS["model_rewraps"] = STATS.get("model_rewraps", 0) + 1


def upstream_stage_cast(t):
    """Cast shard rows to fp32 where upstream disables autocast.

    The cast follows opendde/utils/torch_utils.py:166-186.
    """
    import torch

    if (
        torch.is_tensor(t)
        and torch.is_floating_point(t)
        and t.dtype != torch.float32
        and not torch.is_autocast_enabled()
    ):
        return t.to(dtype=torch.float32)
    return t


def _make_distogram_rows(orig):
    """Wrap OpenDDE.compute_distogram_contact_probs to run on this rank's rows of a RowShard.

    Logits follow DistogramHead. The wrapper returns this rank's contact probabilities, [R, N].
    """

    def compute_distogram_contact_probs(self, pair_z, pair_z_spec=None):
        if not isinstance(pair_z, RowShard):
            return orig(self, pair_z, pair_z_spec=pair_z_spec)
        from opendde.model import sample_confidence as SC
        from opt_core.mem.rowpair import dist as _dist, shard as _shard

        lay, z_sh = pair_z.lay, upstream_stage_cast(pair_z.z)
        l_rows = self.distogram_head.linear(z_sh).contiguous()
        l_rows = l_rows + _dist.transpose_shards(l_rows, lay)  # Symmetrize the logits as in head.py.
        c_rows = SC.compute_contact_prob(
            distogram_logits=l_rows, **SC.get_bin_params(self.configs.confidence.distogram)
        )
        del l_rows
        STATS["distogram_rows"] += 1
        _mark("distogram")
        pair_z.contact_rows = c_rows.contiguous()
        return pair_z.contact_rows

    compute_distogram_contact_probs._rowpair_tp = True
    return compute_distogram_contact_probs


def _make_conf_forward(orig):
    """Wrap the confidence head to run on a RowShard without full [N, N] logits.

    Follows `ConfidenceHead.forward` (confidence.py:201-486 with memory_efficient_forward :649-814).
    PAE and PDE logits are reduced in row blocks and finished by the post-confidence stage.
    """

    def forward(
        self,
        input_feature_dict,
        s_inputs,
        s_trunk,
        z_trunk,
        pair_mask,
        x_pred_coords,
        z_trunk_spec=None,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
        compute_plddt=True,
        compute_pae=True,
        compute_pde=True,
        compute_resolved=True,
    ):
        if not isinstance(z_trunk, RowShard):
            return orig(
                self,
                input_feature_dict,
                s_inputs,
                s_trunk,
                z_trunk,
                pair_mask,
                x_pred_coords,
                z_trunk_spec=z_trunk_spec,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                compute_plddt=compute_plddt,
                compute_pae=compute_pae,
                compute_pde=compute_pde,
                compute_resolved=compute_resolved,
            )
        import torch
        from opendde.model.utils import broadcast_token_to_atom, one_hot
        from opt_core.mem.rowpair import dist as _dist, shard as _shard

        lay, z_src = z_trunk.lay, z_trunk.z
        r0, r1 = lay.r0, lay.r0 + lay.R
        s_inputs = s_inputs.detach()
        s_trunk = self.input_strunk_ln(torch.clamp(s_trunk.detach(), min=-512, max=512))
        if s_trunk.dim() != 2 or int(s_trunk.shape[0]) != lay.N:
            from opt_core.mem.rowpair import RowpairRefused

            raise RowpairRefused(
                f"{LEVER}: confidence head s_trunk must be [N={lay.N}, C] with no batch dimension, "
                f"got {tuple(s_trunk.shape)}"
            )
        x_rep_atom_mask = self._select_distogram_rep_atom_mask(
            input_feature_dict=input_feature_dict, n_token=s_trunk.shape[-2]
        )
        x_rep = x_pred_coords[..., x_rep_atom_mask, :]
        N_sample = x_rep.size(-3)
        p1, p2 = self.linear_no_bias_s1(s_inputs), self.linear_no_bias_s2(s_inputs)[r0:r1]

        def _sample_pair_rows():
            """Build the initial pair rows for one sample.

            Sum p1 and p2 before adding them to z, to match upstream's rounding.
            """
            zc_ = upstream_stage_cast(z_src)
            if zc_ is z_src:  # Copy, since the pair stack updates rows in place.
                zc_ = z_src.detach().clone()
            zc_ = zc_.detach()
            for i0 in range(0, int(zc_.shape[0]), step):
                i1 = min(int(zc_.shape[0]), i0 + step)
                zc_[i0:i1] += (p1[None, :, :] + p2[i0:i1, None, :])
            return zc_

        atom_to_token_idx = input_feature_dict["atom_to_token_idx"]
        atom_to_tokatom_idx = input_feature_dict["atom_to_tokatom_idx"]
        extra = input_feature_dict.get("structural_pair_attn_bias", None)
        plddt_preds, resolved_preds, reducers = [], [], []
        from opt_core.mem.rowpair import confidence as _conf

        finish, step = _conf_finish(), _conf_rows(lay)
        contact_rows = getattr(z_trunk, "contact_rows", None)
        if (compute_pae or compute_pde) and contact_rows is None:
            from opt_core.mem.rowpair import RowpairRefused

            raise RowpairRefused(
                f"{LEVER}: RowShard.contact_rows is not set. compute_distogram_contact_probs must run on this shard "
                "before the confidence head."
            )
        cfg = _TRUNK.get("configs")
        if cfg is None:
            from opt_core.mem.rowpair import RowpairRefused

            raise RowpairRefused(
                f"{LEVER}: cannot get the PAE/PDE bins because the model config was not recorded after the trunk"
            )
        from opendde.model import sample_confidence as _sc

        bins = {
            k: tuple(_sc.get_bin_params(getattr(cfg.confidence, k))[n] for n in ("min_bin", "max_bin", "no_bins"))
            for k in ("pae", "pde")
        }
        is_lig_atom = input_feature_dict["is_ligand"].long()
        # A token is a ligand if any atom is, as in sample_confidence.py:95-99.
        tok_is_lig = (
            torch.zeros_like(input_feature_dict["asym_id"], dtype=torch.long).scatter_add(
                0, atom_to_token_idx.long(), is_lig_atom
            )
            > 0
        )
        chains = _conf.ChainIndex(input_feature_dict["asym_id"], input_feature_dict["has_frame"], tok_is_lig)
        _TRUNK["lay"] = lay
        try:
            for i in range(N_sample):
                zc = _sample_pair_rows()
                sc = s_trunk.clone() if inplace_safe else s_trunk
                with torch.amp.autocast("cuda", enabled=False):
                    xi = x_rep[..., i, :, :].to(torch.float32)
                    d_rows = torch.cdist(xi[..., r0:r1, :], xi)
                zc += self.linear_no_bias_d(
                    one_hot(x=d_rows, lower_bins=self.lower_bins, upper_bins=self.upper_bins).to(
                        dtype=self.linear_no_bias_d.weight.dtype
                    )
                )
                zc += self.linear_no_bias_d_wo_onehot(
                    d_rows.unsqueeze(dim=-1).to(dtype=self.linear_no_bias_d_wo_onehot.weight.dtype)
                )
                del d_rows
                sc, zc = self.pairformer_stack(
                    sc,
                    zc,
                    pair_mask,
                    triangle_multiplicative=triangle_multiplicative,
                    triangle_attention=triangle_attention,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                    extra_attn_bias=extra,
                )
                if compute_pae or compute_pde:
                    zc = zc.to(torch.float32)
                if compute_plddt or compute_resolved:
                    sc = sc.to(torch.float32)
                with torch.amp.autocast("cuda", enabled=False):
                    if compute_pae or compute_pde:
                        red = _conf.RowBlockReducer(
                            chains, r0, r1, zc.device, pae_bins=bins["pae"], pde_bins=bins["pde"], finish=finish
                        )
                        zc_c = zc.contiguous()
                        for i0, i1, zt_blk in _dist.transpose_blocks(zc_c, lay, step=step):
                            blk = zc_c[i0:i1]
                            pae_c = self.linear_no_bias_pae(self.pae_ln(blk))
                            pde_c = self.linear_no_bias_pde(self.pde_ln((blk + zt_blk).contiguous()))
                            red.consume(
                                r0 + i0,
                                r0 + i1,
                                pae_c,
                                pde_c,
                                contact_rows[i0:i1].to(device=zc.device, dtype=torch.float32),
                            )
                            del blk, zt_blk, pae_c, pde_c
                        reducers.append(red)
                        del zc_c
                    if compute_plddt or compute_resolved:
                        a = broadcast_token_to_atom(x_token=sc, atom_to_token_idx=atom_to_token_idx)
                        if compute_plddt:
                            plddt_preds.append(
                                torch.einsum(
                                    "...nc,ncb->...nb", self.plddt_ln(a), self.plddt_weight[atom_to_tokatom_idx]
                                )
                            )
                        if compute_resolved:
                            resolved_preds.append(
                                torch.einsum(
                                    "...nc,ncb->...nb", self.resolved_ln(a), self.resolved_weight[atom_to_tokatom_idx]
                                )
                            )
                        del a
                del zc, sc
                STATS["conf_samples_rows"] += 1
        finally:
            _TRUNK["lay"] = None
        STATS["conf_rows"] += 1
        STATS["conf_logits"] = f"reducer:{finish}"
        _mark("confidence")
        if reducers:
            _PENDING["conf"] = {"reducers": reducers, "lay": lay, "finish": finish, "n": lay.N}
        return (
            torch.stack(plddt_preds, dim=-3) if compute_plddt else None,
            None,
            None,
            torch.stack(resolved_preds, dim=-3) if compute_resolved else None,
        )

    forward._rowpair_tp = True
    return forward


_PENDING = {}
ENV_CONF_FINISH = "ROWPAIR_CONF_FINISH"
ENV_CONF_ROWS = "ROWPAIR_CONF_ROWS"
ENV_RANK_THREADS = "ROWPAIR_RANK_THREADS"
ENV_KEEP_ZSTRUCT = "ODDE_TP_KEEP_ZSTRUCT"
CONF_ROWS_DEFAULT = 128


def _conf_finish() -> str:
    v = os.environ.get(ENV_CONF_FINISH) or "exact"
    if v not in ("exact", "rowsum"):
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(f"{LEVER}: invalid {ENV_CONF_FINISH}={v!r}, expected exact or rowsum")
    return v


def _conf_rows(lay) -> int:
    v = int(os.environ.get(ENV_CONF_ROWS) or CONF_ROWS_DEFAULT)
    if v < 1:
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(f"{LEVER}: {ENV_CONF_ROWS} must be >= 1, got {v}")
    return min(v, int(lay.Rmax))


def _make_post_conf(inner):
    """Finish pending confidence reducers and broadcast rank 0's summaries.

    Follows `OpenDDE.run_post_confidence_outputs_stage` (opendde.py:1590-1645). Summaries are
    finished with upstream's own code, following sample_confidence._compute_full_data_and_summary
    term by term. Other ranks get empty full_data.
    """

    def run_post_confidence_outputs_stage(self, *, pred_dict, input_feature_dict, pair_input_feature_dict, N_cycle):
        # Signature as in opendde.py:1590.
        pend = _PENDING.pop("conf", None)
        if pend is None:
            return inner(
                self,
                pred_dict=pred_dict,
                input_feature_dict=input_feature_dict,
                pair_input_feature_dict=pair_input_feature_dict,
                N_cycle=N_cycle,
            )
        import torch
        from opt_core.mem.rowpair import dist as _dist

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.add_shape_complementarity_predictions(
            pred_dict=pred_dict,
            input_feature_dict=pair_input_feature_dict,
            coordinate=pred_dict["coordinate"],
            label_dict=None,
        )
        feats = pair_input_feature_dict
        dev = pred_dict["plddt"].device
        need_full = bool(getattr(self.configs, "need_atom_confidence", False))
        summaries, full = [], []
        for i, red in enumerate(pend["reducers"]):
            stats = red.finalize(pend["lay"].bounds, collect_full=need_full)  # Collective call on every rank.
            if _dist.world()[1] == 0:
                import torch

                # Run with autocast disabled, as upstream does.
                summary = torch.autocast("cuda", enabled=False)(_summary_rank0)
                s_i, f_i = summary(
                    self.configs,
                    stats,
                    red,
                    plddt_logits=pred_dict["plddt"][i : i + 1],
                    token_asym_id=feats["asym_id"].to(dev),
                    token_has_frame=feats["has_frame"].to(dev),
                    atom_coordinate=pred_dict["coordinate"][i : i + 1],
                    atom_to_token_idx=feats["atom_to_token_idx"].to(dev),
                    atom_is_polymer=1 - input_feature_dict["is_ligand"],
                    N_recycle=N_cycle,
                    return_full_data=need_full,
                )
                summaries.extend(s_i)
                full.extend(f_i)
            del stats
        if _dist.world()[1] == 0:
            payload = [{k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in s.items()} for s in summaries]
        else:
            payload = None
        payload = _dist.broadcast_obj(payload, src=0)
        _JOBS["unfinished"] = None
        if _dist.world()[1] != 0:
            summaries = [{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in s.items()} for s in payload]
            full = [{} for _ in summaries]
        pred_dict["summary_confidence"], pred_dict["full_data"] = summaries, full
        pred_dict.pop("per_sample_contact_probs", None)
        # Drop contact_probs, since it holds only this rank's rows, not the full matrix.
        pred_dict.pop("contact_probs", None)
        STATS["conf_summaries"] = STATS.get("conf_summaries", 0) + len(summaries)
        return pred_dict

    run_post_confidence_outputs_stage._rowpair_tp = True
    return run_post_confidence_outputs_stage


def _summary_rank0(
    configs,
    stats,
    red,
    *,
    plddt_logits,
    token_asym_id,
    token_has_frame,
    atom_coordinate,
    atom_to_token_idx,
    atom_is_polymer,
    N_recycle,
    return_full_data,
):
    """Build one sample's summary and full_data from the reducer's statistics.

    Follows `sample_confidence._compute_full_data_and_summary` (sample_confidence.py:37-224).
    """
    import torch
    from opendde.model import sample_confidence as SC

    full_data, summary = {}, {}
    atom_plddt = SC.logits_to_score(plddt_logits, **SC.get_bin_params(configs.confidence.plddt))
    summary["plddt"] = atom_plddt.mean(dim=-1) * 100
    if red.finish == "exact":
        token_pair_pde, contact_probs = stats["token_pair_pde_f32"], stats["contact_probs_f32"]
        summary["gpde"] = (token_pair_pde * contact_probs).sum(dim=[-1, -2]) / contact_probs.sum(dim=[-1, -2])
    else:
        summary["gpde"] = stats["gpde"]
    summary["ptm"], summary["iptm"] = stats["ptm"], stats["iptm"]
    if red.finish == "exact":
        summary.update(
            SC.calculate_chain_based_gpde(
                token_pair_pde=token_pair_pde, contact_probs=contact_probs, asym_id=token_asym_id
            )
        )
    else:
        summary.update({"chain_gpde": stats["chain_gpde"], "chain_pair_gpde": stats["chain_pair_gpde"]})
    summary.update(
        {
            "chain_ptm": stats["chain_ptm"],
            "chain_iptm": stats["chain_iptm"],
            "chain_pair_iptm": stats["chain_pair_iptm"],
            "chain_pair_iptm_global": stats["chain_pair_iptm_global"],
        }
    )
    summary.update(SC.calculate_chain_based_plddt(atom_plddt, token_asym_id, atom_to_token_idx))
    summary["has_clash"] = SC.calculate_clash(
        atom_coordinate, token_asym_id, atom_to_token_idx, atom_is_polymer, configs.metrics.clash.af3_clash_threshold
    )
    summary["num_recycles"] = torch.tensor(N_recycle, device=atom_coordinate.device)
    summary["disorder"] = torch.zeros_like(summary["ptm"])
    summary["ranking_score"] = (
        0.8 * summary["iptm"] + 0.2 * summary["ptm"] + 0.5 * summary["disorder"] - 100 * summary["has_clash"]
    )
    summaries = SC.break_down_to_per_sample_dict(summary, shared_keys=["num_recycles"])
    if not return_full_data:
        return summaries, [{}]
    full_data["atom_plddt"] = atom_plddt
    for key, sk in (("token_pair_pde", "token_pair_pde_f16"), ("token_pair_pae", "token_pair_pae_f16")):
        if sk in stats:
            full_data[key] = stats[sk].float().unsqueeze(0)
    if "contact_probs_f16" in stats:
        full_data["contact_probs"] = stats["contact_probs_f16"].float()
    full_data["token_has_frame"] = token_has_frame.clone()
    full_data["token_asym_id"] = token_asym_id.clone()
    full_data["atom_to_token_idx"] = atom_to_token_idx.clone()
    full_data["atom_is_polymer"] = atom_is_polymer.clone()
    full_data["atom_coordinate"] = atom_coordinate.clone()
    return summaries, SC.break_down_to_per_sample_dict(
        full_data,
        shared_keys=["contact_probs", "token_has_frame", "token_asym_id", "atom_to_token_idx", "atom_is_polymer"],
    )


class _Unsharded(RuntimeError):
    """Raised for a call that this module does not shard."""


def _replicated(t, name: str) -> None:
    """Check that `t` is bitwise identical on every rank."""
    from opt_core.mem.rowpair import dist as _dist

    _dist.allreduce_checksum(t.detach(), name)
    STATS["guards"] = STATS.get("guards", 0) + 1


def _ensure_block_patch() -> None:
    """Rewrap `PairformerBlock.forward_source` if another optimization rebound it."""
    m = sys.modules.get(TARGET)
    cls = getattr(m, "PairformerBlock", None) if m is not None else None
    f = getattr(cls, BLOCK_ATTR.split(".")[1], None) if cls is not None else None
    if f is not None and not getattr(f, "_rowpair_tp", False):
        setattr(cls, BLOCK_ATTR.split(".")[1], _make_block_forward(f))
        STATS["block_rewraps"] = STATS.get("block_rewraps", 0) + 1


def _note_unsharded(reason: str) -> None:
    """Reject an unsharded pair-stack call unless ROWPAIR_ALLOW_UNSHARDED=1."""
    if os.environ.get(ENV_ALLOW_UNSHARDED) != "1":
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(
            f"{LEVER}: cannot shard this pair-stack call ({reason}). Set {ENV_ALLOW_UNSHARDED}=1 to "
            "run such calls unsharded."
        )
    STATS["unsharded"] += 1
    key = reason.split(":")[0][:60]
    STATS["unsharded_reasons"][key] = STATS["unsharded_reasons"].get(key, 0) + 1
    print(f"[{TAG}] ROWPAIR event=unsharded_call reason={reason!r}", file=sys.stderr, flush=True)


def _make_stack_forward(orig):
    """Run PairformerStack.forward on row shards across ranks."""

    def forward(
        self,
        s,
        z,
        pair_mask,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
        extra_attn_bias=None,
    ):
        if not in_rank_process():
            return orig(
                self,
                s,
                z,
                pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                extra_attn_bias=extra_attn_bias,
            )
        _ensure_block_patch()
        STATS["stacks"] += 1
        try:
            return _run_sharded(
                list(self.blocks),
                s,
                z,
                pair_mask,
                triangle_attention=triangle_attention,
                extra_attn_bias=extra_attn_bias,
                chunk_size=chunk_size,
            )
        except _Unsharded as e:
            _note_unsharded(str(e))
            return orig(
                self,
                s,
                z,
                pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                extra_attn_bias=extra_attn_bias,
            )

    forward._rowpair_tp = True
    return forward


def _make_block_forward(orig):
    """Wrap PairformerBlock.forward_source to shard calls made outside a PairformerStack."""

    def forward(
        self,
        s,
        z,
        pair_mask,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
        extra_attn_bias=None,
    ):
        if not in_rank_process():
            return orig(
                self,
                s,
                z,
                pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                extra_attn_bias=extra_attn_bias,
            )
        STATS["direct_blocks"] += 1
        try:
            return _run_sharded(
                [self],
                s,
                z,
                pair_mask,
                triangle_attention=triangle_attention,
                extra_attn_bias=extra_attn_bias,
                chunk_size=chunk_size,
            )
        except _Unsharded as e:
            _note_unsharded(str(e))
            return orig(
                self,
                s,
                z,
                pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                extra_attn_bias=extra_attn_bias,
            )

    forward._rowpair_tp = True
    return forward


def kit_stats() -> dict:
    _sync()
    out = {k: v for k, v in STATS.items() if k not in ("patches", "contract_stats")}
    out["unsharded_reasons"] = dict(STATS["unsharded_reasons"])
    from . import tp_kernels as _tpk

    out["tp_kernels"] = _tpk.stats()
    return out


def evidence_pairs() -> list:
    from opt_core.mem.rowpair import evidence as _ev

    pairs = list(_ev.fields(STATS["n_gpu"]))
    lay = STATS.get("layout")
    if lay:
        pairs += [
            ("N", lay["N"]),
            ("P", lay["P"]),
            ("B", lay["B"]),
            ("rank", lay["rank"]),
            ("rows", f"{lay['r0']}:{lay['r1']}"),
            ("R", lay["R"]),
        ]
    from . import tp_kernels as _tpk

    pairs += [("triatt_kernel", _tpk.TRIATT["kernel"] or "-"), ("trimul_kernels", _tpk.TRIMUL["kernels"] or "-")]
    pairs += [
        ("stacks", STATS["stacks"]),
        ("direct_blocks", STATS["direct_blocks"]),
        ("blocks", STATS["blocks"]),
        ("gathers", STATS["gathers"]),
        ("block_rewraps", STATS.get("block_rewraps", 0)),
        ("guards", STATS.get("guards", 0)),
        ("trunk_rows", STATS["trunk_rows"]),
        ("trunk_exit", STATS["trunk_exit"]),
        ("presharded_calls", STATS["presharded_calls"]),
        ("msa_blocks_rows", STATS["msa_blocks_rows"]),
        ("template_rows", STATS["template_rows"]),
        ("template_feats_rows", STATS["template_feats_rows"]),
        ("conf_rows", STATS["conf_rows"]),
        ("conf_samples_rows", STATS["conf_samples_rows"]),
        ("conf_logits", STATS["conf_logits"]),
        ("distogram_rows", STATS["distogram_rows"]),
        ("zcond_rows", STATS["zcond_rows"]),
        ("dit_local_queries", STATS["dit_local_queries"]),
        ("feat_resident_gb", STATS["feat_resident_gb"]),
        ("template_full_gb", STATS["template_full_gb"]),
        ("template_rows_h2d_gb", STATS["template_rows_h2d_gb"]),
        ("template_rows_born", STATS["template_rows_born"]),
        ("inputs_born_gb", STATS["inputs_born_gb"]),
        ("inputs_full_gb", STATS["inputs_full_gb"]),
        (FEATS_EQUAL, STATS[FEATS_EQUAL]),
        (FEATS_DIGEST, STATS[FEATS_DIGEST]),
        ("feats_batches", STATS["feats_batches"]),
        ("feats_unequal", STATS["feats_unequal"]),
        ("feats_excluded", ";".join(PER_RANK_FEATS)),
        ("data_form", DATA_FORM),
        ("feats_bcast_calls", STATS["feats_bcast_calls"]),
        ("feats_error_items", STATS["feats_error_items"]),
        ("feats_bcast_gib", STATS["feats_bcast_gib"]),
        ("feats_wait_s", STATS["feats_wait_s"]),
        ("feats_bcast_s", STATS["feats_bcast_s"]),
        ("feats_rng", STATS["feats_rng"]),
        ("host_peak_gib", host_peak_gib()),
        *_diffusion_fields(),
        ("model_rewraps", STATS.get("model_rewraps", 0)),
        ("trunk_s", STATS.get("trunk_s", 0.0)),
        ("kit_schedule", dict(STATS["schedule"]) or None),
        ("core_schedule", dict(_ev.schedule_fields()) or None),
        ("replicated_by_design", ";".join(REPLICATED_BY_DESIGN)),
        ("unsharded", STATS["unsharded"]),
        ("stack_s", {k: v[1] for k, v in STATS["stack_s"].items()} or None),
        ("stack_calls", {k: v[0] for k, v in STATS["stack_s"].items()} or None),
    ]
    return pairs


def fallbacks(planned) -> list:
    if LEVER not in planned or STATS["n_gpu"] <= 1:
        return []
    from . import tp_kernels as _tpk

    out = list(_tpk.undeclared())
    if STATS["unsharded"]:
        out.append(
            f"{LEVER}: {STATS['unsharded']} pair-stack call(s) ran unsharded "
            f"({','.join(sorted(STATS['unsharded_reasons']))})"
        )
    return out


def notes(planned) -> list:
    if LEVER not in planned:
        return []
    if STATS["n_gpu"] <= 1:
        return [f"{LEVER}: not used with n_gpu=1"]
    if not STATS["calls"]:
        return [f"{LEVER}: no pair stack was reached in this process"]
    return []
