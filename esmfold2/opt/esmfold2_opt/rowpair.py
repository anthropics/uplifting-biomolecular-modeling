# Parts are from modeling_esmfold2.py and modeling_esmfold2_common.py in Biohub's fork of transformers.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): splits the pair representation by
# rows across several GPUs.
"""Shard ESMFold2's pair tensors by rows across GPUs for `--mode big --n_gpu P`.

Each rank builds its own rows of the pair inputs, including the random initial pair state. The
Parcae loop runs on row shards and follows `ESMFold2Model._run_one_loop`. Triangle multiplication is
upstream's code, run per row block unless fused kernels replace it.

The per-element code is upstream's, but results may differ slightly from single-GPU results, partly
because tiling and summation order differ.

Every rank runs `pred` with the same seed or, if unseeded, rank 0's RNG state. Random pair tensors
are rows of upstream's full-tensor CUDA Philox draw (see `opt_core.mem.rowpair.rng`), and the
default generator advances as it does upstream. The replicated diffusion sampler therefore draws the
same noise on every rank.

Just before the structure module draws its noise, the `rng_state@structure_module` check raises an
error if the CPU or CUDA default generator state differs across ranks. The `features@S1` check
compares `x_inputs` bitwise across ranks. With `--det >= 1`, a mismatch raises an error. Otherwise
the result is only recorded as `features_replicated=`.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import os
import sys
import time
import types
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from opt_core.mem import ngpu, torch_alloc
from opt_core.mem.patchset import PatchSet
from opt_core.mem.rowpair import RowpairRefused, refuse_unless_visible
from opt_core.mem.rowpair import evidence as EV
from opt_core.mem.rowpair import launch as RL

from . import report as _report
from . import rowpair_feats as RF
from .stack import MODEL_MODULE

LEVER = "rowpair"
# The pair blocks are defined in transformers.models.esmfold2.modeling_esmfold2_common:
# PairUpdateBlock / FoldingTrunk / TriangleMultiplicativeBlock.
COMMON_MODULE = MODEL_MODULE + "_common"
W4_MODULE = "ef2_w4"
XL_MODULE = "ef2_xl"
# FoldingTrunks whose PairUpdateBlocks run on row shards.
SHARDED_TRUNKS = ("folding_trunk", "lm_encoder", "parcae_coda", "confidence_head.folding_trunk")
DIFF_RANK_SPREAD_MAX_A = 1.0  # Maximum sampled-coordinate difference from rank 0, in angstroms.
KIT_LEVERS_REPLACED = {"mk": "the row-sharded diffusion forward pass"}
NOT_FOR_ROUTE: Dict[str, str] = {  # Optimizations left out of rank processes when n_gpu > 1, with reasons.
    "ls": "recycle_loop_resharded:rowpair._run_one_loop_sharded_issues_the_recycle_on_row_shards(ef2_opt's_static_loop_I/O_stages_the_graphed_trunk's_inputs;the_sharded_trunks_run_eager)",
    "rg": "recycle_graph_not_capturable_on_shards:the_sharded_recycle_issues_NCCL_ring/all_to_all_traffic_with_host-decided_block_plans_and_replicated-state_guards(host_reads);its_pool_would_pin_the_shard_transients",
    "m16": "pwa_on_rows:opt_core.mem.rowpair.msa.pwa_rows(bias+softmax_complete_per_local_query_row_block,out_rows_all_gathered);m16's_bias/softmax_kernel_takes_one_L(square_[H,L,L]_logits)",
    "m17": "opm_on_rows:opt_core.mem.rowpair.msa.opm_rows_budgeted(a[rows]_x_b[all]_per_row_block,in_place);m17's_projection+residual_epilogue_takes_one_L(square_pair)",
    "trimul": "msa_trimul_on_rows:opt_core.mem.rowpair.trimul.trimul_update_(per-row-block_projections+ring_contraction_from_the_module's_weights);the_engine_forward_is_not_called_on_a_shard",
    "glue": "msa_trimul_on_rows:rides_on_trimul's_engine_forward(not_called_on_a_shard)",
    "mh": "msa_encoder_on_rows:the_sharded_loop_calls_rowpair_msa.msa_encoder_rows(the_hoist_wraps_the_whole-pair_encoder_forward)",
    "disto": "distogram_rows:x10_on_rows_owns_the_distogram_move",
}
# Optimizations that run without their CUDA graphs when n_gpu > 1, since graphs would capture collectives.
EAGER_UNDER_SHARDING: Dict[str, str] = {
    "tg": "folding_trunk, lm_encoder, parcae_coda and confidence_head.folding_trunk run without CUDA graphs",
    "eg": "lm_encoder and msa_encoder run without CUDA graphs",
    "sg": "structure_head.sample runs without CUDA graphs",
    "ro": "the ef2_dit sampling loop runs without CUDA graphs",
}
SAMPLER_SITE_BUDGET_SHARDED = 1  # Token limit for sampler CUDA graphs, set low to force eager sampling.


FOR_ROUTE: Tuple[str, ...] = ("injrows", "confrows", "confbf16", "pdeskip", "confmem", "biasfree", "zbf16")
# Row-chunking optimizations added when n_gpu > 1, in install order.


def for_route(P: int) -> Tuple[str, ...]:
    """Return the row-chunking optimizations added for `P` GPUs."""
    return tuple(FOR_ROUTE) if int(P) > 1 else ()


def not_for_route(P: int) -> Dict[str, str]:
    """Return the optimizations left out for `P` GPUs, with reasons."""
    return dict(NOT_FOR_ROUTE) if int(P) > 1 else {}


XL_LEVERS_REPLACED = ("x3", "x6", "x7", "x8", "x2b")  # Single-GPU XL optimizations replaced by the row-sharded path.
# Tensors kept whole on every rank.
REPLICATED = (
    "x_inputs", "lm_activations", "pair_mask_nxn", "token_bonds_nxn", "msa_m", "atoms", "diffusion_a", "x_pred",
)
D_PAIR = 256  # Pair width required for sharding with the fused backend.
RANK_ENV = {
    "ROWPAIR_TRIMUL_GRID": "rank",
    "ROWPAIR_RANK_THREADS": "auto",  # Cap each rank's CPU threads at cores / ranks.
    "ROWPAIR_DIFF_BIAS": "ln_proj_fp32",
    # Size sampler buffers from free GPU memory, using one value shared by all ranks.
    "ROWPAIR_DIFF_BIAS_CACHE_GB": "auto",
    "ROWPAIR_DIFF_WORK_GB": "auto",
    "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}
RUN_TIMEOUT_S = None
NCCL_TIMEOUT_S = 1800.0

BELOW_FLOOR_WORD = "none:below_floor"
PATCHES = PatchSet(LEVER)  # Original values of the attributes patched by install().
STATE: Dict[str, object] = {
    "P": 1,
    "rank": 0,
    "installed": False,
    "backend": None,
    "refused": None,
    "layouts": {},
    "folds": [],
    "install_line": None,
    "x_pred_mismatch": 0,
    "group": False,
}


def is_rank_process() -> bool:
    """Return True inside a rank process of a multi-GPU run."""
    return RL.world_size() > 1


def is_output_rank() -> bool:
    return RL.is_output_rank()


def launch(argv: Sequence[str], mode: str, P: int, *, stream=None) -> int:
    """Launch `P` rank processes of this command and return the run's exit code."""
    stream = stream or sys.stderr
    P = ngpu.refuse_unless_big(P, mode)
    if P == 1:
        raise RowpairRefused("launch: requires n_gpu > 1")
    refuse_unless_visible(P)
    cmd = [sys.executable, "-m", "esmfold2_opt", "pred", *list(argv)]
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"{_report.PREFIX} rowpair launch: {EV.fields_text(P)} ranks={P} isolate_devices=1 "
            "cmd=python -m esmfold2_opt pred ... (rank r uses visible GPU r, rank 0 writes the "
            "output, logs in <log_dir>/rank<r>.log)",
            file=stream,
            flush=True,
        )
    defaults = {**RANK_ENV, torch_alloc.ENV: torch_alloc.with_users_cap(RANK_ENV[torch_alloc.ENV])}
    t0 = time.time()
    try:
        recs = RL.run_rank_processes(
            P,
            cmd,
            mode=mode,
            isolate_devices=True,
            run_timeout_s=RUN_TIMEOUT_S,
            nccl_timeout_s=NCCL_TIMEOUT_S,
            env={**defaults, **os.environ, RL.ENV_TAG: _report.TAG},
            on_line=lambda s: RL.is_shown(s) and (stream.write(s if s.endswith("\n") else s + "\n"), stream.flush()),
            what="esmfold2 rowpair rank",
        )
    except RL.RankFailed as exc:
        print(EV.rank_failed_line(_report.TAG, exc), file=stream, flush=True)
        rc = exc.exitcode if exc.exitcode in (_report.EXIT_USAGE, _report.EXIT_NOT_ACTIVE) else _report.EXIT_FAIL
        print(
            f"{_report.PREFIX} rowpair launch: FAILED event={exc.event} rank={exc.rank} exitcode={exc.exitcode} "
            f"(exiting with code {rc}, see log {exc.log})",
            file=stream,
            flush=True,
        )
        return rc
    _relay_lost(recs, stream)
    walls = ",".join(f"r{r['rank']}:{r['wall_s']:.0f}s" for r in recs)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"{_report.PREFIX} rowpair launch: ranks_ok={sum(1 for r in recs if r['ok'])}/{P} walls={walls} "
            f"wall_s={time.time() - t0:.0f} logs={os.path.dirname(recs[0]['log'])}",
            file=stream,
            flush=True,
        )
    return max(int(r["rc"]) for r in recs)


def _relay_lost(recs, stream) -> None:
    """Print other ranks' warnings of unused optimizations, as only rank 0's output is shown."""
    seen = set()
    for rec in sorted(recs, key=lambda r: r["rank"]):
        try:
            with open(rec["log"], errors="replace") as log:
                lines = {
                    line.strip()
                    for line in log
                    if line.startswith(f"{_report.PREFIX} WARNING") and "couldn't use" in line
                }
        except OSError:
            continue
        for line in sorted(lines - seen) if rec["rank"] else ():
            print(f"{line} (On GPU {rec['rank']}.)", file=stream, flush=True)
        seen |= lines


def install_rank(model, P: int, builder=None) -> dict:
    """Join the process group and install the sharded pair stack on `model`."""
    P = ngpu.check_n_gpu(P)
    if P == 1:
        return install(model, 1, builder=builder)
    import faulthandler
    import signal

    if not faulthandler.is_enabled():
        faulthandler.enable(file=sys.stderr, all_threads=True)
    # SIGUSR1 dumps every thread's stack, for debugging hangs.
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True, chain=False)
    from opt_core.mem.rowpair import dist as RD

    t0 = time.time()
    if not RD.is_dist():
        RD.init_from_env(timeout_s=NCCL_TIMEOUT_S)
        STATE["group"] = True
        import atexit

        atexit.register(finish)  # Leave the group on exit, since teardown can otherwise block.
        STATE["warm_s"] = _warm_collectives()  # Set up communicators before the model's large allocations.
    print(
        f"{_report.PREFIX} rowpair rank: {EV.fields_text(P)} rank={RL.rank()} "
        f"group_joined_s={time.time() - t0:.1f} store={'file' if os.environ.get(RL.ENV_STORE) else 'tcp'} "
        f"log_dir={os.environ.get(RL.ENV_LOG_DIR, '-')} pid={os.getpid()}",
        file=sys.stderr,
        flush=True,
    )
    # The sharded pair init uses a rows replica of torch's REJECTION-form trunc_normal_. On torch
    # versions with the inverse-CDF form, a rejection sampler is patched in, so init values differ
    # from native torch.
    from .rowchunk import tn_shim as _tn

    STATE["trunc_normal"] = "shim" if _tn.apply().get("applied") else "native"
    out = install(model, P, builder=builder)
    # Row chunking must follow install(), whose patches could otherwise override it.
    from .rowchunk import install as _rowchunk

    out["rowchunk"] = _rowchunk.install(model, P, _route_levers_wanted())
    try:
        from . import stack as _stack

        _stack.settle_route(out["rowchunk"], model)
    except ImportError:
        pass
    return out


def _route_levers_wanted() -> Tuple[str, ...]:
    """Return the active mode's row-chunking optimizations, or all if no mode is active."""
    try:
        from . import stack as _stack

        res = (_stack.status() or {}).get("resolution")
    except Exception:  # noqa: BLE001
        res = None
    if res is None or not getattr(res, "levers", None):
        return tuple(FOR_ROUTE)
    return tuple(n for n in FOR_ROUTE if n in set(res.levers))


def _trimul_rows_word() -> str:
    try:
        from opt_core.mem.rowpair import trimul_fused as RTF
    except ImportError as e:
        return f"statements:provider_absent:{type(e).__name__}"
    mt = (os.environ.get(ENV_TRIMUL_MIN_TOKENS, "") or "").strip()
    gate = f"min_tokens={mt}:env" if mt else "min_tokens=0:cc>=9|core_default"
    return f"provider:{RTF.LEVER}:{os.environ.get(RTF.ENV_KERNELS, 'fpf_v4')}:{gate}"


def _warm_collectives() -> float:
    """Run small collectives so NCCL allocates its buffers early."""
    import torch
    import torch.distributed as tdist
    from opt_core.mem.rowpair import dist as RD

    t0 = time.time()
    P, r = RD.world()
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    x = torch.ones(8, device=dev)
    tdist.all_reduce(x)
    out = [torch.empty_like(x) for _ in range(P)]
    tdist.all_gather(out, x)
    y = torch.empty(8 * P, device=dev)
    tdist.all_to_all_single(y, torch.ones(8 * P, device=dev))
    nxt, prv = (r + 1) % P, (r - 1) % P
    recv = torch.empty_like(x)
    for w in tdist.batch_isend_irecv([tdist.P2POp(tdist.isend, x, nxt), tdist.P2POp(tdist.irecv, recv, prv)]):
        w.wait()
    _all_gather_object((r, P), torch)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return time.time() - t0


def count_write() -> None:
    """Count a fold's write. The output rank calls this after writing, and the others instead of writing."""
    from opt_core.mem.rowpair import dist as RD

    STATE["writes"] = STATE.get("writes", 0) + 1
    if is_output_rank():
        RD.host_signal(f"written/{STATE['writes']}")


def finish(exit_code: Optional[int] = None) -> None:
    """Leave this rank's process group and record its exit code.

    Idempotent. If teardown hangs and `exit_code` is nonzero, the process still exits with it.
    """
    clean = sys.exc_info()[0] is None
    STATE.setdefault("finished_clean", clean)
    if TRIMUL_PROVIDER.get("bound") and not STATE.get("trimul_rows_line"):
        STATE["trimul_rows_line"] = True
        try:
            from opt_core.mem.rowpair import trimul_fused as RTF

            RTF.emit_line(_report.TAG, rank=STATE.get("rank"))
        except Exception as e:  # Reporting must not block leaving the process group.
            print(
                f"{_report.PREFIX} Failed to report trimul_rows statistics: {type(e).__name__}: {e}",
                file=sys.stderr,
                flush=True,
            )
    from opt_core.mem.rowpair import dist as RD

    if exit_code is not None:
        STATE["exit_code"] = int(exit_code)
    RD.exit_code(STATE.get("exit_code", 0 if STATE["finished_clean"] else RD.EXIT_TEARDOWN_STUCK))
    if STATE.get("group"):
        if exit_code and "writes" in STATE:  # The launcher stops all ranks soon after one fails, even during a write.
            with contextlib.suppress(Exception):
                RD.host_wait(f"written/{STATE['writes']}")
        try:
            verdict = RD.destroy()  # No device sync first: it could hang on a stuck stream.
            if verdict not in ("destroyed", "none"):
                STATE["group_abandoned"] = verdict
        finally:
            STATE["group"] = False


def _modules():
    return importlib.import_module(COMMON_MODULE), importlib.import_module(MODEL_MODULE)


def _trunk_backend(model) -> Optional[str]:
    blocks = getattr(getattr(model, "folding_trunk", None), "blocks", None)
    if not blocks:
        raise RowpairRefused("install: model.folding_trunk has no blocks")
    return getattr(blocks[0], "_kernel_backend", None)


def _w4():
    return sys.modules.get(W4_MODULE)


def _tx_ready() -> str:
    """Return the TriMul kernel label, or raise if ef2_w4's `tx` optimization is not active."""
    W4 = _w4()
    if W4 is None or not W4._STATE.get("enabled"):
        raise RowpairRefused(
            "install: n_gpu > 1 with the 'fused' kernel backend requires the tx optimization, but ef2_w4 is not enabled"
        )
    st = W4.tx_state() if hasattr(W4, "tx_state") else {}
    if not (W4._STATE.get("tx") and st.get("bound")):
        raise RowpairRefused(
            "install: n_gpu > 1 with the 'fused' kernel backend requires the tx optimization, which is not enabled "
            f"for this configuration or GPU ({st.get('why')})"
        )
    return "tx:" + "".join(str(st.get("word")).split())


def install(model, n_gpu, builder=None) -> dict:
    """Install the row-sharded pair stack on `model` for `n_gpu > 1`.

    Does nothing at `n_gpu == 1`. Needs an existing process group. With `builder`, rank 0 featurizes
    for all ranks.
    """
    P = ngpu.check_n_gpu(n_gpu)
    if P == 1:
        STATE.update(P=1, rank=0, installed=False, backend=None)
        return report()
    from opt_core.mem.rowpair import dist as RD

    if STATE["installed"]:
        raise RowpairRefused("install: already installed in this process (one model per rank process)")
    if not RD.is_dist():
        raise RowpairRefused(f"install: n_gpu={P} requires a process group (use install_rank instead)")
    world, rank = RD.world()
    if world != P:
        raise RowpairRefused(f"install: process group size {world} does not match n_gpu={P}")
    msa_rows = None
    if getattr(model, "msa_encoder", None) is not None:
        try:
            from . import rowpair_msa as msa_rows
        except ImportError:
            raise RowpairRefused(
                "install: variant full_msa with n_gpu > 1 requires esmfold2_opt.rowpair_msa, which could not be "
                "imported (supported variants: fast, full_nomsa)"
            ) from None
    _guard_weights_replicated(model)
    if getattr(model, "training", False):
        raise RowpairRefused("install: the model must be in eval() mode when n_gpu > 1")
    d_pair = int(model.parcae_input_norm.normalized_shape[0])
    backend = _trunk_backend(model)
    CMN, MOD = _modules()
    if backend == CMN.BACKEND_CUEQ:
        raise RowpairRefused(
            "install: kernel backend 'cuequivariance' is not supported with n_gpu > 1 (supported: fused, reference)"
        )
    XL = sys.modules.get(XL_MODULE)
    xl_own = bool(XL is not None and XL._CFG.get("own"))
    xl_loopfree = bool(XL is not None and XL._CFG.get("loopfree"))
    if backend == CMN.BACKEND_FUSED:
        if d_pair != D_PAIR:
            raise RowpairRefused(f"install: sharded TriMul requires d_pair={D_PAIR}, got {d_pair}")
        trimul_impl = _tx_ready()
    else:
        trimul_impl = "reference:einsum-split"
    ch = getattr(model, "confidence_head", None)
    STATE["compose"] = _composition_census(model, CMN)  # Inspect forwards before the patches below replace them.
    # Bypass CUDA graph wrappers, which would capture collectives.
    eager_forced = []

    def eager_of(mod, label):
        """Return the module's eager forward, bypassing any graph wrapper."""
        if getattr(mod, "_ef2opt_graphed", False) and "forward" in vars(mod):
            eager_forced.append(label)
            return mod._ef2opt_eager_forward
        return mod.forward

    for label in ("folding_trunk", "lm_encoder"):
        mod = getattr(model, label, None)
        if mod is not None:
            fwd = eager_of(mod, label)
            if label in eager_forced:
                _patch(mod, "forward", fwd, f"model.{label}")
    sh = getattr(model, "structure_head", None)
    EO = sys.modules.get("ef2_opt")
    DIT = sys.modules.get("ef2_dit")
    STATE["sampler"] = "stock"
    # Lower the sampler graph budget so the sharded diffusion forward runs eagerly.
    if EO is not None and hasattr(getattr(EO, "CFG", None), "graph_budget_tokens_sampler"):
        STATE["sampler_budget_prev"] = EO.CFG.graph_budget_tokens_sampler
        EO.CFG.graph_budget_tokens_sampler = SAMPLER_SITE_BUDGET_SHARDED
        STATE["sampler_budget"] = SAMPLER_SITE_BUDGET_SHARDED
    dit_rollout = bool(
        DIT is not None
        and sh is not None
        and "sample" in vars(sh)
        and getattr(vars(sh)["sample"], "__func__", None) is getattr(DIT, "_sample_dit", None)
    )
    if dit_rollout:
        if STATE.get("sampler_budget") != SAMPLER_SITE_BUDGET_SHARDED:
            raise RowpairRefused(
                "install: cannot disable CUDA graph capture in the ef2_dit sampler for n_gpu > 1 "
                "(ef2_opt.CFG.graph_budget_tokens_sampler not found)"
            )
        eager_forced.append("structure_head.sample(ef2_dit.rollout:eager_boundaries)")
        STATE["sampler"] = "ef2_dit.rollout:eager"
    elif sh is not None and "sample" in vars(sh) and hasattr(sh, "_ef2opt_eager_sample"):
        eager_forced.append("structure_head.sample")
        _patch(sh, "sample", sh._ef2opt_eager_sample, "model.structure_head")
        STATE["sampler"] = "ef2_opt.eager"
    _patch(model, "forward", types.MethodType(_forward_rows, model), "model")
    _patch(model, "_run_one_loop", types.MethodType(_run_one_loop_sharded, model), "model")
    _patch(model.parcae_coda, "forward", _coda_forward(eager_of(model.parcae_coda, "parcae_coda")), "model.parcae_coda")
    if ch is not None and getattr(ch, "folding_trunk", None) is not None:
        _patch(
            ch,
            "forward",
            _conf_head_rows(ch, eager_of(ch.folding_trunk, "confidence_head.folding_trunk")),
            "model.confidence_head",
        )
    sh = getattr(model, "structure_head", None)
    dm = getattr(sh, "diffusion_module", None) if sh is not None else None
    if dm is not None:
        inst = vars(dm).get("forward")
        inst_fn = getattr(inst, "__func__", inst)
        if inst is None:
            STATE["dm_forward_replaced"] = "stock"
        elif DIT is not None and inst_fn is getattr(DIT, "_dm_forward_dit", None):
            STATE["dm_forward_replaced"] = "ef2_dit.fused_step"
        elif getattr(dm, "_mk_state", None) is not None:
            STATE["dm_forward_replaced"] = "mk_sampler"
        else:
            STATE["dm_forward_replaced"] = "instance:" + getattr(inst_fn, "__name__", "?")
        _patch(dm, "forward", _dm_forward(dm), "model.structure_head.diffusion_module")
    STATE["msa_census"] = {}
    if msa_rows is not None:
        STATE["msa_rows"] = msa_rows.install_msa_rows(model, None, STATE["msa_census"]) or "installed"
        STATE["msa_model"] = model
    try:
        from . import atom_swa
    except ImportError:
        atom_swa = None
    STATE["atom_swa"] = atom_swa.install(model, P)["path"] if atom_swa is not None else "absent:stock_dense_swa_masks"
    STATE["atom_swa_fields"] = (
        list(atom_swa.census_fields().items()) if atom_swa is not None else [("atom_swa", STATE["atom_swa"])]
    )
    STATE["graphs_off"] = eager_forced
    if backend == CMN.BACKEND_FUSED:
        # Non-sharded calls still use the kernel that this replaces.
        PATCHES.replace(CMN, "_fused_trimul_with_residual", _trimul_fused_dispatch)
    # The sharded MSA encoder requires this patch with every backend.
    PATCHES.replace(CMN.TriangleMultiplicativeBlock, "forward", _tmb_forward_dispatch)
    PATCHES.replace(CMN.Transition, "forward", _transition_dispatch)
    if builder is not None:
        # Featurize on rank 0 for all ranks. This is the outermost `prepare_input` wrapper, outside
        # the kit's feature cache.
        _patch(builder, "prepare_input", RF.prepare_input_rank0(builder.prepare_input), "builder")
    STATE.update(
        P=P,
        rank=rank,
        installed=True,
        backend=backend or "reference",
        trimul=trimul_impl,
        layouts={},
        folds=[],
        xl_own=xl_own,
        xl_loopfree=xl_loopfree,
        lm_encoder=getattr(model, "lm_encoder", None) is not None,
        coda_layers=len(model.parcae_coda.blocks),
        conf_trunk=bool(ch is not None and getattr(ch, "folding_trunk", None) is not None),
    )
    line = EV.lever_line(
        _report.TAG,
        "on",
        P,
        name=LEVER,
        with_schedule=False,
        rank=rank,
        trimul=trimul_impl,
        backend=STATE["backend"],
        trunks=",".join(t for t in SHARDED_TRUNKS if t != "confidence_head.folding_trunk" or STATE["conf_trunk"]),
        replicated=",".join(REPLICATED),
        graphs_off=",".join(STATE.get("graphs_off") or []) or "none",
        pair_rng="philox_rows|rank_rows(cpu)",
        mode_s="born_rows,no_gather,distogram_rows,zcond_rows,dit_local_q|dit_whole_when_fits,conf_rows",
        dm_forward_replaced=STATE.get("dm_forward_replaced", "none"),
        alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "unset"),
        msa_rows=("on" if STATE.get("msa_rows") else "n/a"),
        xl_own=int(xl_own),
        **{RF.WORD_FORM: RF.STATE["form"]},
        patches=len(PATCHES),
        trimul_rows=_trimul_rows_word(),
        empty_cache=(os.environ.get(ENV_EMPTY_CACHE, "") or EMPTY_CACHE_DEFAULT),
        sampler_route=(os.environ.get(ENV_SAMPLER, "") or "auto"),
        dit_rows=(os.environ.get("EF2_ROWPAIR_DIT_ROWS", "") or "big"),
        dit_bias=os.environ.get("ROWPAIR_DIFF_BIAS", "unset"),
        rank_threads=os.environ.get("ROWPAIR_RANK_THREADS", "unset"),
        trunc_normal=STATE.get("trunc_normal", "native"),
        sampler=STATE.get("sampler", "stock"),
        sampler_graph_budget=STATE.get("sampler_budget", "unset"),
        **dict(STATE.get("compose") or {}),
        **{k: v for k, v in list(STATE.get("atom_swa_fields") or []) + list((STATE.get("msa_census") or {}).items())},
    )
    STATE["install_line"] = line
    print(line, file=sys.stderr, flush=True)
    return report()


def _composition_census(model, CMN) -> Dict[str, str]:
    """Describe how installed single-GPU optimizations combine with the row-sharded path."""
    out: Dict[str, str] = {}
    tf = getattr(CMN.Transition, "forward", None)
    P2 = sys.modules.get("ef2_pair_v2")
    if P2 is not None and tf is getattr(P2, "_transition_forward_v2", None):
        out["compose_transition"] = "t15:per_row_block"
    elif sys.modules.get("ef2_transition_cute") is not None and tf is getattr(
        sys.modules["ef2_transition_cute"], "_transition_forward_cute", None
    ):
        out["compose_transition"] = "t16:per_row_block"
    else:
        out["compose_transition"] = (
            getattr(tf, "__module__", "?").rsplit(".", 1)[-1] + "." + getattr(tf, "__name__", "?") + ":per_row_block"
        )
    sh = getattr(model, "structure_head", None)
    dm = getattr(sh, "diffusion_module", None) if sh is not None else None
    words = []
    for label in ("atom_encoder", "atom_decoder"):
        mod = getattr(dm, label, None) if dm is not None else None
        inst = vars(mod).get("forward") if mod is not None else None
        if inst is not None:
            fn = getattr(inst, "__func__", inst)
            words.append(f"{label}={getattr(fn, '__module__', '?').rsplit('.', 1)[-1]}.{getattr(fn, '__name__', '?')}")
    out["compose_atom"] = (
        ("instance:" + "+".join(words) + ":replicated_per_rank") if words else "stock:replicated_per_rank"
    )
    enc = getattr(model, "msa_encoder", None)
    names = set()
    if enc is not None:
        for blk in getattr(enc, "blocks", []):
            for tm in (getattr(blk, "tri_mul_out", None), getattr(blk, "tri_mul_in", None)):
                for eng in ([tm] + list(tm.modules())) if tm is not None else []:
                    if isinstance(eng, CMN.TriangleMultiplicativeBlock) and "forward" in vars(eng):
                        fn = getattr(vars(eng)["forward"], "__func__", vars(eng)["forward"])
                        names.add(getattr(fn, "__name__", "?"))
    out["compose_msa_trimul"] = (
        ("instance:" + ",".join(sorted(names)) + ":bypassed_on_rows(opt_core.trimul_update_)") if names else "none"
    )
    inst = vars(model).get("_run_one_loop")
    if inst is not None:
        fn = getattr(inst, "__func__", inst)
        out["compose_loop"] = (
            f"{getattr(fn, '__module__', '?').rsplit('.', 1)[-1]}.{getattr(fn, '__name__', '?')}"
            ":shadowed_by_run_one_loop_sharded"
        )
    else:
        out["compose_loop"] = "stock:shadowed_by_run_one_loop_sharded"
    found = []
    DIT, V2, HO, EO = (sys.modules.get(n) for n in ("ef2_dit", "ef2_msa_v2", "ef2_hoist", "ef2_opt"))
    try:
        if DIT is not None and (DIT.levers_on() or {}).get("dit"):
            found.append("dit")
        if V2 is not None:
            found += [n for n in ("m16", "m17", "mh") if n in (V2.levers_on() or [])]
        if HO is not None:
            found += [n for n in ("trimul", "glue", "disto") if (HO.stats().get("levers") or {}).get(n)]
        if EO is not None and getattr(getattr(EO, "CFG", None), "loop_static", False):
            found.append("ls")
        if EO is not None and getattr(getattr(EO, "CFG", None), "recycle_graph", False):
            found.append("rg")
    except Exception as e:  # noqa: BLE001
        found.append(f"unreadable({type(e).__name__})")
    out["route_off_installed"] = ",".join(n for n in NOT_FOR_ROUTE if n in found) or "none"
    return out


def _patch(owner, name: str, new, label: str):
    """Call `PATCHES.replace`, using `label` as the name of an unnamed owner."""
    if not hasattr(owner, "__name__"):
        owner.__dict__["__name__"] = label
    return PATCHES.replace(owner, name, new)


def uninstall() -> List[str]:
    try:
        from . import atom_swa as _swa

        _swa.uninstall()
    except ImportError:
        pass
    names = PATCHES.restore()
    if "sampler_budget_prev" in STATE:
        EO = sys.modules.get("ef2_opt")
        if EO is not None:
            EO.CFG.graph_budget_tokens_sampler = STATE["sampler_budget_prev"]
        STATE.pop("sampler_budget_prev", None)
        STATE.pop("sampler_budget", None)
    STATE.pop("sampler", None)
    m = STATE.pop("msa_model", None)
    if m is not None:
        from . import rowpair_msa as _msa

        _msa.uninstall_msa_rows(m)
    TRIMUL_STATS.clear()
    RF.reset()
    STATE.update(installed=False, layouts={}, P=1, rank=0)
    return names


def report() -> dict:
    P = int(STATE["P"])
    return {
        "n_gpu": P,
        "sharding": EV.sharding_value(P),
        "installed": bool(STATE["installed"]),
        "rank": int(STATE["rank"]),
        "patches": PATCHES.names(),
        "backend": STATE.get("backend"),
        "trimul": STATE.get("trimul"),
        "replicated": list(REPLICATED),
        RF.WORD_FORM: RF.STATE["form"],
        "x_pred_mismatch": int(STATE.get("x_pred_mismatch", 0)),
        "folds": [_fold_record(f) for f in STATE.get("folds", [])],
    }


def _fold_record(f: dict) -> dict:
    return {k: v for k, v in f.items() if k != "events"}


class _Ctx:
    """Sharding context of the running fold, one fold at a time per process."""

    active: bool = False
    layout = None
    mask_loc = None  # [B, R, N] pair mask rows of this rank
    pending_coda: bool = False
    fold: Optional[dict] = None
    below_floor: bool = False  # True while folding an input too small to shard.


CTX = _Ctx()


def _layout(N: int):
    from opt_core.mem.rowpair import dist as RD

    lay = STATE["layouts"].get(int(N))
    if lay is None:
        lay = RD.require_sharded(RD.Layout.auto(int(N), int(STATE["P"]), int(STATE["rank"])), "esmfold2 rowpair layout")
        STATE["layouts"][int(N)] = lay
    return lay


def _layout_or_none(N: int):
    """Return the row layout for N, or None if N is too small to shard.

    Other layout errors still raise.
    """
    from opt_core.mem.rowpair import dist as RD

    if int(N) in STATE["layouts"]:
        lay = STATE["layouts"][int(N)]
    else:
        try:
            lay = RD.Layout.auto(int(N), int(STATE["P"]), int(STATE["rank"]))
        except RowpairRefused:
            lay = None
        STATE["layouts"][int(N)] = lay
    return None if lay is None else RD.require_sharded(lay, "esmfold2 rowpair layout")


def _forward_below_floor(self, N: int, call: dict):
    """Run the original, unsharded forward for an input too small to shard."""
    P, rank = int(STATE["P"]), int(STATE["rank"])
    print(
        f"{_report.PREFIX} n_gpu={P}: input is too small to split across GPUs (N={int(N)}). Running it unsharded on "
        f"rank {rank}. sharding={BELOW_FLOOR_WORD}",
        file=sys.stderr,
        flush=True,
    )
    f = {
        "N": int(N),
        "P": P,
        "rank": rank,
        "sharding": BELOW_FLOOR_WORD,
        "t": {},
        "events": [],
        "cuda": False,
        **RF.fold_fields(),
    }
    STATE["folds"].append(f)
    orig = PATCHES.original(self, "forward")
    prev = (CTX.active, CTX.layout, CTX.mask_loc, CTX.pending_coda, CTX.fold)
    CTX.below_floor, CTX.active, CTX.layout, CTX.mask_loc, CTX.pending_coda, CTX.fold = (
        True,
        False,
        None,
        None,
        False,
        f,
    )
    t0 = time.time()
    try:
        out = orig(**call)
    finally:
        CTX.below_floor = False
        CTX.active, CTX.layout, CTX.mask_loc, CTX.pending_coda, CTX.fold = prev
    f["wall_s"] = round(time.time() - t0, 3)
    return out


@contextlib.contextmanager
def _sharded(lay, mask_loc):
    prev = (CTX.active, CTX.layout, CTX.mask_loc)
    CTX.active, CTX.layout, CTX.mask_loc = True, lay, mask_loc
    try:
        yield
    finally:
        CTX.active, CTX.layout, CTX.mask_loc = prev


def pair_block_rows_(block, z_rows, mask_rows, layout=None):
    """Run one upstream pair block on this rank's rows [B, R, N, C]."""
    lay = layout if layout is not None else CTX.layout
    if lay is None or not _is_shard_of(z_rows, lay):
        raise RowpairRefused(
            f"pair_block_rows_: z with shape {tuple(z_rows.shape)} is not a row shard of the current layout"
        )
    m = mask_rows.float() if mask_rows is not None else None
    with _sharded(lay, m.contiguous() if m is not None else None):
        return block(z_rows, pair_attention_mask=m)


def _memfields(torch, device, tag: str, f: dict) -> None:
    if device.type != "cuda":
        return
    gib = 2**30
    f[f"max_alloc_gib_{tag}"] = torch.cuda.max_memory_allocated(device) / gib
    f[f"max_reserved_gib_{tag}"] = torch.cuda.max_memory_reserved(device) / gib
    free, total = torch.cuda.mem_get_info(device)
    f[f"driver_used_gib_{tag}"] = (total - free) / gib


def _new_fold(lay, torch, device) -> dict:
    cuda = device.type == "cuda"
    f = {
        "N": lay.N,
        **{k: v for k, v in lay.facts().items() if k != "N"},
        "t": {},
        "events": [],
        "cuda": cuda,
        "alloc_gib_entry": (torch.cuda.memory_allocated(device) / 2**30) if cuda else None,
        **RF.fold_fields(),
    }
    _memfields(torch, device, "before_loop", f)
    STATE["folds"].append(f)
    CTX.fold = f
    return f


def _timed(name: str, fn, torch):
    """Call `fn` and record its time under `name` in the fold's stats."""
    f = CTX.fold
    if f is None:
        return fn()
    if f["cuda"]:
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        f["events"].append((name, e0, e1))
        return out
    t0 = time.perf_counter()
    out = fn()
    f["t"].setdefault(name, []).append(round(time.perf_counter() - t0, 4))
    return out


def _resolve_events(f: dict, torch) -> None:
    if f.get("events"):
        torch.cuda.synchronize()
        for name, e0, e1 in f["events"]:
            f["t"].setdefault(name, []).append(round(e0.elapsed_time(e1) / 1000.0, 4))
        f["events"] = []


def _fold_line(f: dict) -> str:
    from opt_core.report import kv

    t = {k: (round(sum(v) / len(v), 3), len(v)) for k, v in f["t"].items() if v}
    pairs = [
        ("N", f["N"]),
        ("P", f["P"]),
        ("B", f["B"]),
        ("rank", f["rank"]),
        ("rows", f"{f['r0']}:{f['r1']}"),
        ("R", f["R"]),
        ("Rmax", f["Rmax"]),
        ("freed_gib", f.get("freed_gib")),
        ("alloc_gib_entry", _r2(f.get("alloc_gib_entry"))),
        ("alloc_gib_sharded", _r2(f.get("alloc_gib_sharded"))),
    ]
    for tag in ("before_loop", "after_coda", "after_conf"):
        pairs += [
            (f"max_alloc_gib_{tag}", _r2(f.get(f"max_alloc_gib_{tag}"))),
            (f"max_reserved_gib_{tag}", _r2(f.get(f"max_reserved_gib_{tag}"))),
            (f"driver_used_gib_{tag}", _r2(f.get(f"driver_used_gib_{tag}"))),
        ]
    pairs += [(f"{k}_s", f"{m}x{n}") for k, (m, n) in sorted(t.items())]
    pairs += [
        ("empty_cache_phases", f.get("empty_cache_phases") or "none"),
        ("empty_cache_phase_s", f.get("empty_cache_phase_s", 0.0)),
    ]
    pairs += [("diff_noise", f.get("diff_noise", "-")), ("diff_rank_spread_A", f.get("diff_rank_spread_A", "-"))]
    pairs += [
        ("warm_s", _r2(STATE.get("warm_s"))),
        ("empty_cache_s1_s", _r2(f.get("empty_cache_s1_s"))),
        ("empty_cache_tail_s", _r2(f.get("empty_cache_tail_s"))),
    ]
    for _d, _st in sorted(TRIMUL_STATS.items()):
        pairs += [
            (f"trimul_{_d}_{k}", ("".join(str(v).split()) if not isinstance(v, (int, float)) else v))
            for k, v in sorted(_st.facts().items())
        ]
    pairs += [
        (k, f.get(k))
        for k in (
            "sampler_route", "sampler_route_why", "sampler_word", "sampler_S", "sampler_need_gib",
            "sampler_headroom_gib", "sampler_live_gib", "sampler_avail_gib", "sampler_whole_steps",
            "sampler_z_whole_gib", "sampler_dit_steps",
        )
        if k in f
    ]
    if _DM_BOX.get("route") == "rows":
        from . import rowpair_heads as _H

        pairs += list(_H.dit_rows_facts(_DM_BOX).items())
    pairs += [
        (
            "trimul_provider",
            (
                "bound"
                if TRIMUL_PROVIDER["bound"]
                else ("stock:" + str(TRIMUL_PROVIDER["why"]) if TRIMUL_PROVIDER["bound"] is False else "unused")
            ),
        ),
        ("trimul_provider_why", TRIMUL_PROVIDER["why"]),
    ]
    pairs += list(EV.schedule_fields()) + [
        ("guards", ",".join(f.get("guards", [])) or "none"),
        ("features_replicated", f.get("features_replicated")),
        ("features_differ", f.get("features_differ", "none")),
        ("x_pred_replicated", f.get("x_pred_replicated")),
        ("rows_tiled", f.get("rows_tiled")),
        ("row_bounds", f.get("row_bounds")),
    ]
    pairs += [(k, f.get(k)) for k in RF.fold_fields()]
    _rci = sys.modules.get("esmfold2_opt.rowchunk.install")
    if _rci is not None:
        pairs += list(_rci.fold_fields(int(f["N"])))
    return f"{_report.PREFIX} rowpair fold " + kv(*pairs)


def _r2(x):
    return None if x is None else round(float(x), 2)


INJ_STATS = {"calls": 0, "chunked": 0, "blocks": 0, "rows_per_block": None, "floor_skips": 0}


def _inj_on_device(t) -> bool:
    return bool(getattr(t, "is_cuda", False))


# Row-blocked injection settings, set by `esmfold2_opt.rowchunk.install`.
INJ = {"on": False, "mb": 512, "min_tokens": 1024}


def _inject_rows_count(R, N, C, elt):
    per_row = max(1, N * C * elt)
    return max(1, min(R, int(float(INJ["mb"]) * (1 << 20)) // per_row))


def _inject_rows(self, z_loc, z_inject_pair, refined_lm_z, a, b_mat):
    """Inject the pair inputs into the recycled state `z_loc`, optionally in row blocks.

    Row blocks use less memory, but results are not bit-identical to the whole-shard path.
    """
    import torch.nn.functional as F

    R, N, C = int(z_loc.shape[-3]), int(z_loc.shape[-2]), int(z_loc.shape[-1])
    INJ_STATS["calls"] += 1
    if not INJ["on"] or N < int(INJ["min_tokens"]) or not _inj_on_device(z_loc):
        INJ_STATS["floor_skips"] += 1
        if refined_lm_z is not None:
            z_inject_pair = z_inject_pair + refined_lm_z.to(z_inject_pair.dtype)
        injected_pair = self.parcae_input_norm(z_inject_pair)
        return a * z_loc + F.linear(injected_pair.to(z_loc.dtype), b_mat)
    rows = _inject_rows_count(R, N, C, z_loc.element_size())
    INJ_STATS["chunked"] += 1
    INJ_STATS["blocks"] += -(-R // rows)
    INJ_STATS["rows_per_block"] = rows
    # The caller holds no other reference to z_loc, so update it in place.
    out = z_loc
    for s in range(0, R, rows):
        e = min(s + rows, R)
        zi = z_inject_pair[..., s:e, :, :]
        if refined_lm_z is not None:
            zi = zi + refined_lm_z[..., s:e, :, :].to(zi.dtype)
        y = F.linear(self.parcae_input_norm(zi).to(z_loc.dtype), b_mat)
        del zi
        zb = out[..., s:e, :, :]
        zb.mul_(a)
        zb.add_(y)
        del zb
        del y
    return out


def _run_one_loop_sharded(self, z, z_init, lm_z, _msa_inputs, pair_mask, a, b_mat, tok_mask, total_steps):
    """Run the Parcae loop on this rank's pair rows.

    Follows `ESMFold2Model._run_one_loop` (modeling_esmfold2.py:754-848), with the same code in the
    same order. The per-loop LM-pair dropout uses rows of upstream's Philox stream
    (`rowpair_heads.lm_dropout_rows`). z, z_init and lm_z are [B, R, N, C] and pair_mask is
    [B, R, N]. Returns this rank's z rows [B, R, N, C].
    """
    if CTX.below_floor:
        return PATCHES.original(self, "_run_one_loop")(
            z=z,
            z_init=z_init,
            lm_z=lm_z,
            _msa_inputs=_msa_inputs,
            pair_mask=pair_mask,
            a=a,
            b_mat=b_mat,
            tok_mask=tok_mask,
            total_steps=total_steps,
        )
    import torch
    import torch.nn.functional as F
    from . import rowpair_heads as H

    CMN, MOD = _modules()
    lay = CTX.layout
    if lay is None or not _is_shard_of(z, lay):
        raise RowpairRefused(f"_run_one_loop: expected this rank's row shard of z, got shape {tuple(z.shape)}")
    if _msa_inputs is not None and STATE.get("msa_rows") is None:
        raise RowpairRefused("_run_one_loop: MSA inputs with n_gpu > 1 require the rowpair_msa module")
    N = lay.N
    f = CTX.fold
    mask_loc = pair_mask if int(pair_mask.shape[-2]) == lay.R and lay.R != N else None
    if mask_loc is None:
        from opt_core.mem.rowpair import shard as RS

        mask_loc = RS.shard_mask(pair_mask, lay)
    mask_loc = mask_loc.contiguous()
    if STATE.get("xl_loopfree"):
        sys.modules[XL_MODULE]._STATS["loop_calls"] += 1
    if f is not None and f["cuda"]:
        f["alloc_gib_sharded"] = torch.cuda.memory_allocated(z.device) / 2**30
    z_loc, z_init_loc, lm_loc = z, z_init, lm_z
    del z, z_init, lm_z
    lm_cfg = self.config.lm_encoder
    _per_loop_lm_dropout = (
        lm_loc is not None
        and getattr(lm_cfg, "per_loop_lm_dropout", False)
        and getattr(lm_cfg, "lm_dropout", 0.0) > 0.0
    )
    _lm_dropout_p = getattr(lm_cfg, "lm_dropout", 0.0)
    own = bool(STATE.get("xl_own"))
    if (
        (not _per_loop_lm_dropout)
        and lm_loc is not None
        and self.lm_encoder is not None
        and lm_loc.dtype != z_init_loc.dtype
    ):
        lm_loc = lm_loc.to(z_init_loc.dtype)
    for _step in range(total_steps):
        if _per_loop_lm_dropout:
            lm_z_i, rng_mode = H.lm_dropout_rows(lay, lm_loc, _lm_dropout_p, N)
            if f is not None:
                f["lm_dropout"] = rng_mode
        else:
            lm_z_i = lm_loc
        refined_lm_z = None
        if lm_z_i is not None and self.lm_encoder is not None:
            # Copy `lm_loc` because the encoder works in place. If `own` is set, the encoder pops
            # this list to free its input early.
            xin = [lm_z_i.to(z_init_loc.dtype, copy=lm_z_i is lm_loc)]
            if lm_z_i is not lm_loc:
                lm_z_i = None
            arg = xin if own else xin[0]
            with _sharded(lay, mask_loc):
                refined_lm_z = _timed("lm_encoder", lambda: self.lm_encoder(arg, pair_attention_mask=mask_loc), torch)
            del xin, arg
        z_inject_pair = z_init_loc
        if lm_z_i is not None and self.lm_encoder is None:
            z_inject_pair = z_inject_pair + lm_z_i.to(z_inject_pair.dtype)
        if self.msa_encoder is not None and _msa_inputs is not None:
            msa_i, mask_i, hd_i, dv_i = CMN.maybe_subsample_msa(
                _msa_inputs["msa"],
                _msa_inputs["msa_attention_mask"],
                _msa_inputs["has_deletion"],
                _msa_inputs["deletion_value"],
                max_depth=_msa_inputs["max_depth"],
                enabled=_msa_inputs["subsample_enabled"],
            )
            B_msa, M, L_msa = msa_i.shape
            msa_oh = F.one_hot(msa_i.permute(0, 2, 1).long(), num_classes=MOD.NUM_RES_TYPES).float()
            msa_attn = (
                mask_i.permute(0, 2, 1).float()
                if mask_i is not None
                else tok_mask[:, :, None].expand(-1, -1, M).float()
            )
            msa_oh = msa_oh * msa_attn.unsqueeze(-1)
            hd = (
                hd_i.permute(0, 2, 1).float() if hd_i is not None else torch.zeros(B_msa, L_msa, M, device=msa_i.device)
            )
            dv = (
                dv_i.permute(0, 2, 1).float() if dv_i is not None else torch.zeros(B_msa, L_msa, M, device=msa_i.device)
            )
            with _sharded(lay, mask_loc):
                msa_pair = _timed(
                    "msa_encoder",
                    lambda: self.msa_encoder(
                        x_pair=z_inject_pair,
                        x_inputs=_msa_inputs["x_inputs"],
                        msa_oh=msa_oh,
                        has_deletion=hd,
                        deletion_value=dv,
                        msa_attention_mask=msa_attn,
                    ),
                    torch,
                ).to(z_inject_pair.dtype)
            z_inject_pair = msa_pair if self.config.msa_encoder_overwrite else (z_inject_pair + msa_pair)
            del msa_pair, msa_oh, msa_attn, hd, dv
        z_loc = _inject_rows(self, z_loc, z_inject_pair, refined_lm_z, a, b_mat)
        if f is not None:
            f["reached_inject"] = int(f.get("reached_inject", 0)) + 1
        del lm_z_i, refined_lm_z, z_inject_pair
        zin = [z_loc]
        del z_loc
        arg = zin if own else zin[0]
        _release_cached(torch, mask_loc.device if hasattr(mask_loc, "device") else arg.device, "loop")
        with _sharded(lay, mask_loc):
            z_loc = _timed("folding_trunk", lambda: self.folding_trunk(arg, pair_attention_mask=mask_loc), torch)
        del zin, arg
    CTX.mask_loc, CTX.pending_coda = mask_loc, True
    return z_loc


def _guard_weights_replicated(model) -> None:
    """Check that the model weights have the same checksum on every rank."""
    import torch
    from opt_core.mem.rowpair import trunk as RTR

    dev = next(model.parameters()).device
    with torch.no_grad():
        acc = torch.zeros((1,), dtype=torch.float64, device=dev)
        for t in list(model.parameters()) + list(model.buffers()):
            if t.device == dev and (
                t.is_floating_point() or t.dtype in (torch.int64, torch.int32, torch.bool, torch.uint8)
            ):
                acc += t.detach().sum(dtype=torch.float64)
    RTR.guard_replicated(acc, "esmfold2.weights")


def _empty_cache_wanted(phase: str) -> bool:
    word = (os.environ.get(ENV_EMPTY_CACHE, "") or EMPTY_CACHE_DEFAULT).strip().lower()
    if word in ("all", "1", "on"):
        return True
    if word in ("none", "0", "off"):
        return False
    return phase in {w.strip() for w in word.split(",") if w.strip()}


def _release_cached(torch, device, phase: str) -> None:
    """Empty the CUDA cache at a phase boundary, if enabled for `phase`."""
    if getattr(device, "type", "") != "cuda" or not _empty_cache_wanted(phase):
        return
    t0 = time.time()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    f = CTX.fold
    if f is not None:
        f["empty_cache_phases"] = f.get("empty_cache_phases", "") + ("," if f.get("empty_cache_phases") else "") + phase
        f["empty_cache_phase_s"] = round(float(f.get("empty_cache_phase_s", 0.0)) + time.time() - t0, 3)


def _is_shard_of(pair, lay) -> bool:
    return pair.dim() == 4 and int(pair.shape[-3]) == lay.R and int(pair.shape[-2]) == lay.N and lay.R != lay.N


def _coda_forward(inner: Callable):
    """Wrap parcae_coda to run on this rank's rows, without gathering."""

    def forward(pair, pair_attention_mask=None):
        import torch

        lay = CTX.layout
        if not (CTX.pending_coda and lay is not None and _is_shard_of(pair, lay)):
            return inner(pair, pair_attention_mask=pair_attention_mask)
        mask_loc = CTX.mask_loc
        CTX.pending_coda = False
        with _sharded(lay, mask_loc):
            out_loc = _timed("parcae_coda", lambda: inner(pair, pair_attention_mask=mask_loc), torch)
        f = CTX.fold
        if f is not None:
            if f["cuda"]:
                _memfields(torch, out_loc.device, "after_coda", f)
                t_ec = time.time()
                torch.cuda.empty_cache()
                f["empty_cache_tail_s"] = time.time() - t_ec
            census = dict(EV.rows_census(lay))  # Collective call: every rank must reach it, or the others hang.
            f["rows_tiled"], f["row_bounds"] = census["rows_tiled"], census["row_bounds"]
            f["coda_gather"] = "none"
        # The sampler draws noise next, so RNG states must match on all ranks.
        _guard_rng_state(out_loc.device, torch, f)
        return out_loc

    forward.__wrapped_forward__ = inner
    return forward


def _guard_features(feats: dict, torch, f: Optional[dict]) -> None:
    """Check that the given features are identical across ranks.

    A mismatch raises when deterministic algorithms are on, else it is only recorded.
    """
    from opt_core.mem.rowpair import bcast as RB

    feats = {k: v for k, v in feats.items() if v is not None}
    if torch.are_deterministic_algorithms_enabled():
        RB.assert_replicated(feats, "features@S1")
        if f is not None:
            f.setdefault("guards", []).append("features@S1")
            f["features_replicated"] = True
        return
    local = RB.tensordict_checksum(feats)
    from opt_core.mem.rowpair import dist as RD

    allv = RD.all_gather_obj(local) if hasattr(RD, "all_gather_obj") else _all_gather_object(local, torch)
    same = all(v == allv[0] for v in allv)
    if f is not None:
        f["features_replicated"] = bool(same)
        if not same:
            f["features_differ"] = ",".join(sorted(k for k in local if any(v.get(k) != local[k] for v in allv)))


def _all_gather_object(obj, torch):
    import torch.distributed as tdist

    if not (tdist.is_available() and tdist.is_initialized()):
        return [obj]
    allv = [None] * tdist.get_world_size()
    tdist.all_gather_object(allv, obj)
    return allv


def _guard_rng_state(device, torch, f: Optional[dict]) -> None:
    """Require identical CPU and CUDA RNG states on all ranks before sampling."""
    from opt_core.mem.rowpair import dist as RD

    RD.allreduce_checksum(torch.get_rng_state(), "rng_state@structure_module(cpu)")
    if device.type == "cuda":
        RD.allreduce_checksum(torch.cuda.get_rng_state(device), "rng_state@structure_module(cuda)")
    if f is not None:
        f.setdefault("guards", []).append("rng_state@structure_module")


def _conf_head_rows(head, trunk_eager: Callable):
    """Wrap the confidence head to run on this rank's pair rows, using rank 0's x_pred."""

    def run_trunk(trunk, pair_rows, mask_rows):
        import torch

        lay = CTX.layout
        with _sharded(lay, mask_rows.contiguous()):
            return _timed("confidence_trunk", lambda: trunk_eager(pair_rows, pair_attention_mask=mask_rows), torch)

    def forward(*args, **kwargs):
        import torch
        from opt_core.mem.rowpair import bcast as RB
        from opt_core.mem.rowpair import dist as RD
        from . import rowpair_heads as H

        if CTX.below_floor:
            return PATCHES.original(head, "forward")(*args, **kwargs)
        if args:
            raise RowpairRefused("confidence_head accepts only keyword arguments when n_gpu > 1")
        x_pred = kwargs["x_pred"]
        same = True
        try:
            RD.allreduce_checksum(x_pred.contiguous(), "x_pred", raise_on_mismatch=True)
        except Exception as e:  # noqa: BLE001  # Record a mismatch, then use rank 0's x_pred from the broadcast below.
            from opt_core.oom import is_oom

            if is_oom(e):
                raise
            same = False
            STATE["x_pred_mismatch"] = int(STATE.get("x_pred_mismatch", 0)) + 1
        x0 = RB.broadcast_tensordict({"x_pred": x_pred.contiguous()}, src=0)["x_pred"]
        spread = (
            (x_pred.float() - x0.float()).abs().reshape(-1).max().reshape(1)
            if x_pred.numel()
            else torch.zeros(1, device=x0.device)
        )
        RD.allreduce_(spread, "max")
        spread_a = float(spread.item())
        if CTX.fold is not None:
            CTX.fold["diff_rank_spread_A"] = round(spread_a, 6)
            CTX.fold["diff_noise"] = "guard" if H.diffusion_sync_mode(torch) == "guard" else "bcast_rank0_state"
        if spread_a > DIFF_RANK_SPREAD_MAX_A:
            raise RowpairRefused(
                f"sampler exit: coordinate spread across ranks is {spread_a:.3f} A, above the "
                f"{DIFF_RANK_SPREAD_MAX_A} A limit (diffusion states diverged)"
            )
        kwargs["x_pred"] = x0
        atom = sys.modules.get("ef2_atom")
        if atom is not None and hasattr(atom, "release_statics_if_eager"):
            released = float(atom.release_statics_if_eager("confidence"))
            if CTX.fold is not None:
                CTX.fold["atom_statics_released_gib"] = round(released, 3)
        _release_cached(torch, x_pred.device, "confidence")
        out = H.confidence_forward_rows(head, CTX.layout, run_trunk, **kwargs)
        f = CTX.fold
        if f is not None:
            f["x_pred_replicated"] = bool(same)
            if f["cuda"]:
                _memfields(torch, x_pred.device, "after_conf", f)
            _resolve_events(f, torch)
            print(_fold_line(f), file=sys.stderr, flush=True)
        return out

    forward.__wrapped_forward__ = head.forward
    return forward


def _dm_forward(dm):
    """Wrap the diffusion module's forward for sharded folds."""
    box = _DM_BOX

    def forward(*args, **kwargs):
        from . import rowpair_heads as H

        if CTX.below_floor:
            return PATCHES.original(dm, "forward")(*args, **kwargs)
        route = box.get("route")
        if route is None:
            route = _sampler_route(dm, box, args, kwargs)
        if route == "whole":
            return H.dm_forward_whole(
                dm, PATCHES.original(dm, "forward"), CTX.layout, box, sys.modules.get("ef2_dit"), *args, **kwargs
            )
        DIT = sys.modules.get("ef2_dit")
        if DIT is not None and box.get("dit_ready") == "ready":
            DIT.STATS["dit_fallback"] += 1
            DIT.STATS["dit_fallback_rows_route_n_gpu"] += 1
        return H.dm_forward_rows(dm, CTX.layout, box, *args, **kwargs)

    forward.__wrapped_forward__ = dm.forward
    return forward


def _sampler_route(dm, box, args, kwargs) -> str:
    """Choose the diffusion sampler's `whole` or `rows` path for this fold."""
    import torch
    from . import rowpair_heads as H

    DIT = sys.modules.get("ef2_dit")
    inner = PATCHES.original(dm, "forward")
    inner_fn = getattr(inner, "__func__", inner)
    if DIT is None:
        ready = "dit_absent"
    elif inner_fn is not getattr(DIT, "_dm_forward_dit", None) or getattr(dm, "_dit", None) is None:
        ready = "dit_not_installed"
    elif not (getattr(DIT, "_CFG", {}) or {}).get("dit"):
        ready = "dit_off"
    else:
        ready = "ready"
    cache = kwargs.get("inference_cache")
    x_noisy = kwargs.get("x_noisy", args[0] if args else None)
    S = int(kwargs.get("num_diffusion_samples", 1) or 1)
    word = (os.environ.get(ENV_SAMPLER, "") or "auto").strip().lower()
    if word not in H.SAMPLER_ROUTE_WORDS:
        raise RowpairRefused(f"invalid {ENV_SAMPLER} value {word!r}, expected one of {'|'.join(H.SAMPLER_ROUTE_WORDS)}")
    route, facts = H.sampler_route_decide(
        dm,
        CTX.layout,
        S=S,
        word=word,
        dit_ready=ready,
        has_cache=cache is not None,
        device=(x_noisy.device if x_noisy is not None else None),
        torch=torch,
    )
    box["route"] = route
    box["dit_ready"] = ready
    box["dm"] = dm
    f = CTX.fold
    if f is not None:
        f.update(facts)
    return route


_DM_BOX: Dict[str, object] = {}


def _release_lm_cache() -> None:
    """Clear the cached LM hidden states when running on several GPUs."""
    if int(STATE.get("P") or 1) <= 1:
        return
    opt = sys.modules.get("ef2_opt")
    cache = getattr(opt, "_ESMC_CACHE", None) if opt is not None else None
    if cache is not None and getattr(cache, "d", None):
        cache.clear()


def _release_sampler_rows() -> None:
    cache = _DM_BOX.get("bias_cache")
    if cache is not None:
        cache.clear()
    if _DM_BOX.get("route") == "whole":
        dm, DIT = _DM_BOX.get("dm"), sys.modules.get("ef2_dit")
        st = getattr(dm, "_dit", None)
        if st is not None and getattr(st, "hoist", None) is not None:
            st.hoist.clear()
            st.cur = None
        f = CTX.fold
        if f is not None:
            f["sampler_whole_steps"] = int(_DM_BOX.get("whole_steps", 0))
            f["sampler_z_whole_gib"] = _DM_BOX.get("z_whole_gib")
            if DIT is not None:
                f["sampler_dit_steps"] = int(DIT.STATS.get("dit_steps", 0))


def _forward_rows(self, token_index, residue_index, asym_id, sym_id, entity_id, mol_type, res_type, token_bonds, token_attention_mask, ref_pos,
                  ref_element, ref_charge, ref_atom_name_chars, ref_space_uid, atom_attention_mask, atom_to_token, distogram_atom_idx,
                  deletion_mean=None, msa=None, has_deletion=None, deletion_value=None, msa_attention_mask=None, input_ids=None,
                  lm_hidden_states=None, num_loops=None, num_diffusion_samples=None, num_sampling_steps=None, lm_mask_pct=None,
                  msa_max_depth: int = 1024, msa_column_mask_rate: float = 0.1, msa_subsample_at_inference: bool = True, **kwargs):
    """Run `ESMFold2Model.forward` (modeling_esmfold2.py:851-1082) on row-sharded pair tensors.

    Repeats upstream's statements in the same order. Token-level and atom-level statements are verbatim.
    """
    _call = {k: v for k, v in locals().items() if k not in ("self", "kwargs")}; _call.update(kwargs)
    if RF.STATE["form"] == RF.FORM_PER_RANK:
        RF.census_per_rank(_call)
    import torch
    import torch.nn.functional as F
    from . import rowpair_heads as H
    tok_mask = token_attention_mask
    atm_mask = atom_attention_mask
    disto_idx = distogram_atom_idx
    n_loops: int = num_loops if num_loops is not None else self.config.num_loops
    n_samples: int = (num_diffusion_samples if num_diffusion_samples is not None else self.config.num_diffusion_samples)
    total_steps = max(1, n_loops + 1)
    if int(tok_mask.shape[0]) != 1:
        raise RowpairRefused(f"batch size {int(tok_mask.shape[0])} is not supported with n_gpu={STATE.get('P')}. Run the inputs separately (one input and one seed per "
                             "call) or use --n_gpu 1")
    N = int(tok_mask.shape[1])
    lay = _layout_or_none(N)
    if lay is None:  # Too small to shard: fold unsharded on every rank.
        return _forward_below_floor(self, N, _call)
    CMN, MOD = _modules()
    f = _new_fold(lay, torch, ref_pos.device)
    CTX.layout, CTX.fold = lay, f
    _DM_BOX.clear()
    H.mark("trunk_entry")
    with torch.inference_mode():
        if res_type.dim() == 2:
            res_type_oh = F.one_hot(res_type.long(), num_classes=MOD.NUM_RES_TYPES).float()
            res_type_oh = res_type_oh * tok_mask.unsqueeze(-1).float()
        else:
            res_type_oh = res_type.float()
        if msa is not None:
            msa_oh_profile = F.one_hot(msa.long(), num_classes=MOD.NUM_RES_TYPES).float()
            if msa_attention_mask is not None:
                mask_f = msa_attention_mask.float().unsqueeze(-1)
                msa_oh_profile = msa_oh_profile * mask_f
                valid_seq_count = msa_attention_mask.float().sum(dim=1).clamp(min=1)
                profile = msa_oh_profile.sum(dim=1) / valid_seq_count.unsqueeze(-1)
                del mask_f, valid_seq_count
            else:
                profile = msa_oh_profile.mean(dim=1)
            del msa_oh_profile  # Free the replicated one-hot MSA now, not at the end of the fold.
        else:
            profile = res_type_oh
        if deletion_mean is None:
            deletion_mean = torch.zeros(res_type.shape[0], res_type.shape[1], device=res_type.device)
        ref_element_oh = F.one_hot(ref_element.long(), num_classes=CMN.MAX_ATOMIC_NUMBER).float()
        ref_atom_name_chars_oh = F.one_hot(ref_atom_name_chars.long(), num_classes=CMN.CHAR_VOCAB_SIZE).float()
        atm_mask_f = atm_mask.float()
        ref_element_oh = ref_element_oh * atm_mask_f.unsqueeze(-1)
        ref_atom_name_chars_oh = ref_atom_name_chars_oh * atm_mask_f.unsqueeze(-1).unsqueeze(-1)
        atom_to_token = atom_to_token * atm_mask.long()
        use_amp = ref_pos.device.type == "cuda"
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
            x_inputs = self.inputs_embedder(aatype=res_type_oh, profile=profile.float(), deletion_mean=deletion_mean.float(), ref_pos=ref_pos,
                                            atom_attention_mask=atm_mask, ref_space_uid=ref_space_uid, ref_charge=ref_charge, ref_element=ref_element_oh,
                                            ref_atom_name_chars=ref_atom_name_chars_oh, atom_to_token=atom_to_token)
            _guard_features({"x_inputs": x_inputs}, torch, f)
            z_init = H.z_init_rows(self, lay, x_inputs)  # Rows [B, R, N, c_z].
            relative_position_encoding = H.in_row_blocks(lambda span: H.relpos_rows(self.rel_pos, span, residue_index=residue_index, asym_id=asym_id, sym_id=sym_id,
                                                       entity_id=entity_id, token_index=token_index), lay)
            # Accumulate in place so only one shard-sized sum is alive.
            z_init += H.token_bonds_rows(self, lay, token_bonds)
            z_init += relative_position_encoding
            if (lm_hidden_states is None and input_ids is not None and self._esmc is not None):
                lm_hidden_states = self._compute_lm_hidden_states(input_ids, asym_id, residue_index, mol_type, tok_mask,
                                                                  lm_mask_pct=(lm_mask_pct if lm_mask_pct is not None else self.config.lm_mask_pct))
            lm_z = None
            if lm_hidden_states is not None:
                lm_z = H.lm_pair_rows(self.language_model, lay, lm_hidden_states.detach())
            del lm_hidden_states
            _release_lm_cache()
            pair_mask = H.pair_mask_rows(lay, tok_mask)  # Rows [B, R, N].
            z, rng_mode = H.init_pair_state_rows(lay, z_init)
            f["pair_rng"] = rng_mode
            a, b = self._discretized_dynamics()
            a = a.view(1, 1, 1, -1).to(device=z.device, dtype=z.dtype)
            b_mat = b.to(device=z.device, dtype=z.dtype)
            _msa_inputs = None
            if self.msa_encoder is not None and msa is not None:
                msa_attention_mask = CMN.maybe_apply_msa_column_masking(msa_attention_mask, rate=msa_column_mask_rate)
                _msa_inputs = dict(msa=msa, msa_attention_mask=msa_attention_mask, has_deletion=has_deletion, deletion_value=deletion_value,
                                   x_inputs=x_inputs, max_depth=msa_max_depth, subsample_enabled=msa_subsample_at_inference)
            H.mark("after_msa" if _msa_inputs is not None else "after_template")
            _release_cached(torch, z.device, "born")
            z = self._run_one_loop(z=z, z_init=z_init, lm_z=lm_z, _msa_inputs=_msa_inputs, pair_mask=pair_mask, a=a, b_mat=b_mat, tok_mask=tok_mask,
                                   total_steps=total_steps)
            del z_init, lm_z, _msa_inputs, a, b_mat
            z = self.parcae_readout(z)
            z = self.parcae_coda(z, pair_attention_mask=pair_mask)
            z = z.float()
        H.mark("after_pairstack"); H.mark("no_gather")
        distogram_logits = _timed("distogram", lambda: H.distogram_rows(self, lay, z), torch)  # Rows [B, R, N, bins].
        H.mark("distogram")
        _release_cached(torch, z.device, "heads")
        structure_output = self.structure_head.sample(
            z_trunk=z, s_inputs=x_inputs, s_trunk=None, relative_position_encoding=relative_position_encoding, ref_pos=ref_pos, ref_charge=ref_charge,
            ref_mask=atm_mask, ref_element=ref_element_oh, ref_atom_name_chars=ref_atom_name_chars_oh, ref_space_uid=ref_space_uid, tok_idx=atom_to_token,
            asym_id=asym_id, residue_index=residue_index, entity_id=entity_id, token_index=token_index, sym_id=sym_id, token_attention_mask=tok_mask,
            num_diffusion_samples=n_samples, num_sampling_steps=num_sampling_steps, return_atom_repr=False, denoising_early_exit_rmsd=None)
        f["reached_sample"] = 1
        _release_sampler_rows()
        sample_coords = structure_output["sample_atom_coords"]
        assert sample_coords is not None
        output = {"distogram_logits": distogram_logits}
        output["sample_atom_coords"] = sample_coords
        # Recompute token-bond rows rather than keep them alive through the trunk.
        confidence_output = self.confidence_head(
            s_inputs=x_inputs.detach(), z=z.detach().float(), x_pred=sample_coords.detach(), distogram_atom_idx=disto_idx, token_attention_mask=tok_mask,
            atom_to_token=atom_to_token, atom_attention_mask=atm_mask, asym_id=asym_id, mol_type=mol_type, num_diffusion_samples=n_samples,
            relative_position_encoding=relative_position_encoding.detach(), token_bonds_encoding=H.token_bonds_rows(self, lay, token_bonds).detach())
        f["reached_confidence"] = 1
        output.update(confidence_output)
        output["atom_pad_mask"] = (atm_mask.unsqueeze(0) if atm_mask.dim() == 1 else atm_mask)
        output["residue_index"] = residue_index
        output["entity_id"] = entity_id
        sched = _DM_BOX.get("sched")
        f["diffusion"] = dict(sched.fields()) if sched is not None else {"diff_schedule": "none"}
        f["distogram_logits"] = "rows"
        output["_rowpair"] = {"rows": (lay.r0, lay.r1), "N": N, "P": lay.P, "distogram_logits": "rows", "pair_rng": f.get("pair_rng")}
    return output


def fold_evidence_flush() -> Optional[str]:
    """Print and return the current fold's statistics line."""
    f = CTX.fold
    if f is None:
        return None
    try:
        import torch

        _resolve_events(f, torch)
    except Exception:  # noqa: BLE001
        pass
    line = _fold_line(f)
    print(line, file=sys.stderr, flush=True)
    return line


# Rows per chunk when projecting the left operand of triangle multiplication. The incoming direction
# ignores it when ROWPAIR_TRIMUL_GRID is `rank`.
ENV_TRIMUL_CHUNK = "EF2_ROWPAIR_TRIMUL_CHUNK"
ENV_TRANSITION_ROWS = "EF2_ROWPAIR_TRANSITION_ROWS"  # Rows per pair-transition block on a shard.
ENV_EMPTY_CACHE = "EF2_ROWPAIR_EMPTY_CACHE"  # Phases that call torch.cuda.empty_cache(), as a comma list.
EMPTY_CACHE_PHASES = ("born", "loop", "heads", "confidence", "tail")
EMPTY_CACHE_DEFAULT = "all"
ENV_SAMPLER = "EF2_ROWPAIR_SAMPLER"  # Diffusion sampler sharding: `auto`, `whole` or `rows`.
# Minimum N for the fused row-block triangle-multiplication kernels.
ENV_TRIMUL_MIN_TOKENS = "EF2_ROWPAIR_TRIMUL_MIN_TOKENS"
_FUSED_TRIMUL: Dict[object, object] = {}
TRIMUL_PROVIDER: Dict[str, object] = {"bound": None, "why": None}
TRANSITION_ROWS_DEFAULT = 256
TRIMUL_STATS: Dict[str, object] = {}


def _trimul_fns(
    *,
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    g_in_weight,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    g_out_weight,
    eps: float,
    key=None,
):
    """Split `TriangleMultiplicativeBlock.forward`'s statements (modeling_esmfold2_common) into TriMulFns callbacks.

    `p_in_weight` and `g_in_weight` come from `split_kernel_weights()`.
    """
    import torch
    import torch.nn.functional as F

    C_h = int(p_in_weight.shape[0]) // 2
    C_z = int(norm_in_weight.shape[0])

    def proj(zb, mb, is_a):
        o = 0 if is_a else C_h
        n = F.layer_norm(zb, (C_z,), norm_in_weight, norm_in_bias, eps)
        p = F.linear(n, p_in_weight[o : o + C_h]) * torch.sigmoid(F.linear(n, g_in_weight[o : o + C_h]))
        return (p * mb.to(p.dtype)).to(zb.dtype)  # Cast to z's dtype, since F.linear yields bf16 under autocast.

    def out(x):
        return F.linear(F.layer_norm(x, (C_h,), norm_out_weight, norm_out_bias, eps), p_out_weight).to(x.dtype)

    def gate(zb):
        return torch.sigmoid(F.linear(F.layer_norm(zb, (C_z,), norm_in_weight, norm_in_bias, eps), g_out_weight)).to(
            zb.dtype
        )

    from opt_core.mem.rowpair import trimul as RT

    stock = RT.TriMulFns(proj, out, gate, C_h)
    return _with_trimul_provider(
        stock,
        key,
        eps,
        C_h,
        norm_in_weight=norm_in_weight,
        norm_in_bias=norm_in_bias,
        p_in_weight=p_in_weight,
        g_in_weight=g_in_weight,
        norm_out_weight=norm_out_weight,
        norm_out_bias=norm_out_bias,
        p_out_weight=p_out_weight,
        g_out_weight=g_out_weight,
    )


def _with_trimul_provider(
    stock,
    key,
    eps: float,
    C_h: int,
    *,
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    g_in_weight,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    g_out_weight,
):
    """Wrap `stock` with opt_core's fused row-block kernels, which fall back to `stock`.

    A non-None `key` caches the result and should identify the block and its direction.
    """
    if TRIMUL_PROVIDER["bound"] is False:
        return stock
    hit = _FUSED_TRIMUL.get(key) if key is not None else None
    if hit is not None:
        return hit
    try:
        from opt_core.mem.rowpair import trimul_fused as RTF
    except ImportError as e:  # opt_core may lack the fused kernels.
        TRIMUL_PROVIDER.update(bound=False, why=f"absent:{type(e).__name__}")
        return stock
    mt = (os.environ.get(ENV_TRIMUL_MIN_TOKENS, "") or "").strip()
    if not mt:  # On compute capability 9.0 and newer, default to the fused kernels at every size.
        try:
            import torch

            if p_in_weight.is_cuda and torch.cuda.get_device_capability(p_in_weight.device)[0] >= 9:
                mt = "0"
        except Exception:
            mt = ""
    weights = dict(
        ln_in_w=norm_in_weight,
        ln_in_b=norm_in_bias,
        w_ap=p_in_weight[:C_h],
        w_bp=p_in_weight[C_h : 2 * C_h],
        w_ag=g_in_weight[:C_h],
        w_bg=g_in_weight[C_h : 2 * C_h],
        ln_out_w=norm_out_weight,
        ln_out_b=norm_out_bias,
        w_o=p_out_weight,
        w_og=g_out_weight,
    )
    fns = RTF.fused_trimul_fns(weights, stock, eps=float(eps), min_tokens=(int(mt) if mt else None))
    TRIMUL_PROVIDER.update(bound=True, why=f"{RTF.LEVER}:{RTF.KERNEL} min_tokens={fns.min_tokens}")
    if key is not None:
        if len(_FUSED_TRIMUL) > 512:
            _FUSED_TRIMUL.clear()
        _FUSED_TRIMUL[key] = fns
    return fns


def _mask_rows2d(mask, b: int, R: int, N: int, torch):
    if mask is None:
        return None
    m = mask if mask.dim() == 2 else mask[min(b, int(mask.shape[0]) - 1)]
    if tuple(m.shape) != (R, N):
        raise RowpairRefused(f"pair mask rows {tuple(mask.shape)} do not match the shard rows [{R}, {N}]")
    return m.to(torch.float32).contiguous()


def _trimul_rows_(fns, z_rows, mask, lay, *, outgoing: bool, add: bool, torch):
    """Run `trimul_update_` in place on each batch element of `z_rows` [B, R, N, C].

    `z_rows` must be contiguous.
    """
    from opt_core.mem.rowpair import trimul as RT

    B, R, N = int(z_rows.shape[0]), int(z_rows.shape[1]), int(z_rows.shape[2])
    st = TRIMUL_STATS.setdefault("outgoing" if outgoing else "incoming", RT.ContractStats())
    chunk = int(os.environ.get(ENV_TRIMUL_CHUNK, "256") or 256)
    for b in range(B):
        RT.trimul_update_(
            fns,
            z_rows[b],
            _mask_rows2d(mask, b, R, N, torch),
            lay,
            outgoing=outgoing,
            add=add,
            inplace_chunk=chunk,
            stats=st,
        )
    return z_rows


def _trimul_fused_dispatch(
    pair,
    direction,
    residual,
    drop_mask,
    *,
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    g_in_weight,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    g_out_weight,
    mask=None,
    eps=1e-5,
    precision=0,
):
    """Run a sharded, in-place version of `modeling_esmfold2_common._fused_trimul_with_residual`.

    Outside a sharded trunk call, the original runs unchanged.
    """
    CMN = sys.modules[COMMON_MODULE]
    orig = PATCHES.original(CMN, "_fused_trimul_with_residual")
    if not CTX.active:
        return orig(
            pair,
            direction,
            residual,
            drop_mask,
            norm_in_weight=norm_in_weight,
            norm_in_bias=norm_in_bias,
            p_in_weight=p_in_weight,
            g_in_weight=g_in_weight,
            norm_out_weight=norm_out_weight,
            norm_out_bias=norm_out_bias,
            p_out_weight=p_out_weight,
            g_out_weight=g_out_weight,
            mask=mask,
            eps=eps,
            precision=precision,
        )
    import torch

    lay = CTX.layout
    if direction not in ("outgoing", "incoming"):
        raise RowpairRefused(f"trimul: invalid direction {direction!r}, expected outgoing or incoming")
    if not (residual is pair and drop_mask is None and int(precision) == 0):
        raise RowpairRefused(
            f"trimul {direction}: the row-sharded update requires residual==pair, no drop mask and precision 0, got "
            f"residual_is_pair={residual is pair} drop_mask={drop_mask is not None} precision={precision}"
        )
    if not _is_shard_of(pair, lay) or int(pair.shape[-1]) != D_PAIR:
        raise RowpairRefused(
            f"trimul {direction}: expected pair with this rank's shard shape [B, {lay.R}, {lay.N}, "
            f"{D_PAIR}], got {tuple(pair.shape)}"
        )
    if not pair.is_contiguous():
        raise RowpairRefused(f"trimul {direction}: the shard must be contiguous (it is updated in place)")
    W4 = _w4()
    if W4 is not None:
        W4.STATS["tx_rowpair_calls"] += 1
    fns = _trimul_fns(
        norm_in_weight=norm_in_weight,
        norm_in_bias=norm_in_bias,
        p_in_weight=p_in_weight,
        g_in_weight=g_in_weight,
        norm_out_weight=norm_out_weight,
        norm_out_bias=norm_out_bias,
        p_out_weight=p_out_weight,
        g_out_weight=g_out_weight,
        eps=eps,
        key=(
            (W4._TX.get("cur_key") if W4 is not None and isinstance(getattr(W4, "_TX", None), dict) else None) or None
        ),
    )
    return _trimul_rows_(fns, pair, mask, lay, outgoing=(direction == "outgoing"), add=True, torch=torch)


def trimul_residual_rows_(module, pair, visibility=None):
    """Add a TriangleMultiplicativeBlock update in place to this rank's pair rows."""
    import torch

    lay = CTX.layout
    if not CTX.active or lay is None:
        raise RowpairRefused("trimul_residual_rows_: must be called inside the sharded context")
    module = getattr(module, "_engine", module)
    if getattr(module, "_use_kernels", False):
        raise RowpairRefused("TriangleMultiplicativeBlock: the cuequivariance kernel is not supported with n_gpu > 1")
    if not _is_shard_of(pair, lay) or not pair.is_contiguous():
        raise RowpairRefused(
            f"trimul_residual_rows_: pair {tuple(pair.shape)} is not this rank's contiguous shard "
            f"[B, {lay.R}, {lay.N}, C]"
        )
    p_in, g_in = module.split_kernel_weights()
    fns = _trimul_fns(
        norm_in_weight=module.norm_start.weight,
        norm_in_bias=module.norm_start.bias,
        p_in_weight=p_in,
        g_in_weight=g_in,
        norm_out_weight=module.norm_mix.weight,
        norm_out_bias=module.norm_mix.bias,
        p_out_weight=module.proj_emit.weight,
        g_out_weight=module.proj_gate.weight,
        eps=float(module.norm_start.eps),
        key=("tmb", id(module), module.flow),
    )
    return _trimul_rows_(fns, pair, visibility, lay, outgoing=(module.flow == "outgoing"), add=True, torch=torch)


def transition_residual_rows_(module, pair, rows: int):
    """Compute `pair += module(pair)` one row block at a time.

    `module` must treat rows independently.
    """
    from opt_core.mem.rowpair import pairstack as RPS

    lay = CTX.layout
    if not CTX.active or lay is None or not _is_shard_of(pair, lay) or not pair.is_contiguous():
        raise RowpairRefused(
            f"transition_residual_rows_: pair {tuple(pair.shape)} is not this rank's contiguous shard "
            "inside the sharded context"
        )
    for b in range(int(pair.shape[0])):
        RPS.transition_update_(lambda zb, mb: module(zb.unsqueeze(0))[0], pair[b], None, max(1, int(rows)), add=True)
    return pair


def _tmb_forward_dispatch(self, pair_grid, visibility=None):
    """Return `TriangleMultiplicativeBlock.forward`'s update computed on this rank's pair rows."""
    CMN = sys.modules[COMMON_MODULE]
    orig = PATCHES.original(CMN.TriangleMultiplicativeBlock, "forward")
    if not CTX.active:
        return orig(self, pair_grid, visibility)
    import torch

    lay = CTX.layout
    if getattr(self, "_use_kernels", False):
        raise RowpairRefused("TriangleMultiplicativeBlock: the cuequivariance kernel is not supported with n_gpu > 1")
    if not _is_shard_of(pair_grid, lay):
        raise RowpairRefused(
            f"TriangleMultiplicativeBlock: expected pair with this rank's shard shape [B, {lay.R}, {lay.N}, C], got "
            f"{tuple(pair_grid.shape)}"
        )
    p_in, g_in = self.split_kernel_weights()
    fns = _trimul_fns(
        norm_in_weight=self.norm_start.weight,
        norm_in_bias=self.norm_start.bias,
        p_in_weight=p_in,
        g_in_weight=g_in,
        norm_out_weight=self.norm_mix.weight,
        norm_out_bias=self.norm_mix.bias,
        p_out_weight=self.proj_emit.weight,
        g_out_weight=self.proj_gate.weight,
        eps=float(self.norm_start.eps),
        key=("tmr", id(self), self.flow),
    )
    update = pair_grid.contiguous().clone()  # Write the update into a copy so the caller's pair rows stay unchanged.
    return _trimul_rows_(fns, update, visibility, lay, outgoing=(self.flow == "outgoing"), add=False, torch=torch)


def _transition_dispatch(self, x):
    """Run `Transition.forward` in place per row block on this rank's pair shard."""
    CMN = sys.modules[COMMON_MODULE]
    orig = PATCHES.original(CMN.Transition, "forward")
    lay = CTX.layout
    if not CTX.active or not _is_shard_of(x, lay) or not x.is_contiguous():
        return orig(self, x)
    from opt_core.mem.rowpair import pairstack as RP

    rows = int(os.environ.get(ENV_TRANSITION_ROWS, "") or TRANSITION_ROWS_DEFAULT)
    for b in range(int(x.shape[0])):
        RP.transition_update_(lambda zb, mb: orig(self, zb.unsqueeze(0))[0], x[b], None, rows, add=False)
    return x
