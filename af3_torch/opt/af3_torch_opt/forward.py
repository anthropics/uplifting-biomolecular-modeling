#!/usr/bin/env python
"""Run the af3_torch model on featurized batches, writing result files and a JSON report.

    python forward.py --kit DIR --dtk-home DIR --params FILE --report FILE --item NAME=SEED=BATCH.npz=RESULT.npz
"""

import argparse
import json
import os
import sys
import time
import traceback
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:  # Make sibling modules importable however the script is launched.
    sys.path.insert(0, _HERE)
from forward_impl import _load_rowpair_xfold, _reset_item_state, _forward_samples, _clock, _stage, _run_trunk_prev_free
import pipeline_stream as PS


RANK_TIMEOUT_S = 1800.0  # Collective timeout in seconds for multi-GPU runs.
ROWPAIR_BLOCK = None  # Row block size for multi-GPU runs. None chooses it automatically.


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kit", required=True, help="directory of the model code (opt/forward/af3t)")
    ap.add_argument("--dtk-home", required=True, help="directory of the fused diffusion transformer (opt/forward/dtk)")
    ap.add_argument("--params", required=True, help="path to the weights file (not a directory)")
    ap.add_argument("--weights-sha256", default=None, help="SHA-256 of the weights file (only recorded in the report)")
    ap.add_argument("--weights-pinned", type=int, choices=(0, 1), default=None, help="1 = the weights match the checksum in stock/PINS.json (only recorded in the report)")
    ap.add_argument("--levers", default="", help="comma-separated optimizations to pass to build_model (default: none)")
    ap.add_argument("--dtk", type=int, default=0, help="1 = use the fused diffusion transformer")
    ap.add_argument("--fastnn", type=int, choices=(0, 1), default=0, help="1 = use xfold's fastnn Triton kernels")
    ap.add_argument("--num_recycles", type=int, default=None, help="number of recycles (default: the model's default)")
    ap.add_argument("--num_samples", type=int, default=None)
    ap.add_argument("--edited", type=int, choices=(0, 1), default=0, help="1 = call AlphaFold3.forward itself, because xfold was edited")
    ap.add_argument("--diffusion_steps", type=int, default=None)
    ap.add_argument("--item", action="append", default=[], help="NAME=SEED=<batch.npz>=<result.npz> (can be repeated; items run in order)")
    ap.add_argument("--report", required=True, help="path of the JSON report to write (optimizations, timings, memory use and the result for each item)")
    ap.add_argument("--big", default="", help="comma-separated memory optimizations for mode big")
    ap.add_argument("--alloc", default="", help="CUDA memory allocator setting to apply at startup, such as 'expandable'")
    ap.add_argument("--paircond-rows", type=int, default=0, help="compute the sampler's pair conditioning this many rows at a time, to save memory (0 = all at once)")
    ap.add_argument("--graph-drop-tokens", type=int, default=0, help="turn off the step graph for inputs with at least this many tokens after padding (0 = never)")
    ap.add_argument("--templates-declared", action="append", default=[], help="NAME=k, where k is the number of templates listed in the input for item NAME (used in the report)")
    ap.add_argument("--n-gpu", type=int, default=1, help="number of GPUs to split the pair representation across, with one process per GPU (mode big)")
    ap.add_argument("--opt-core", default=None, help="directory that contains the opt_core package")
    ap.add_argument("--padding", default="none", help="how the inputs were padded: none or kernel_tile (recorded in the report)")
    ap.add_argument("--stream-root", default=None, help="shared work directory, used when featurization or output writing runs at the same time as the model")
    ap.add_argument("--package-levers", default="", help="comma-separated optimizations from this package to apply")
    ap.add_argument("--route", default="", help="comma-separated kernels to load from opt_core")
    return ap.parse_args(PS.arguments(argv))


def _canonical_noise():
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import canonical_noise

    return canonical_noise


def _tri_layout():
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import tri_layout

    return tri_layout


def _ln_rows():
    import ln_rows

    return ln_rows


def _attn_layout():
    import attn_layout

    return attn_layout


def _gate_fuse():
    import gate_fuse

    return gate_fuse


def _castcache():
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import castcache

    return castcache


def _dev_scalars():
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import dev_scalars

    return dev_scalars


def _template_dedupe():
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import template_dedupe

    return template_dedupe


def templates_declared_map(specs):
    out = {}
    for spec in specs or []:
        name, k = PS.fields(spec)
        out[name] = int(k)
    return out


def template_slots_total(batch) -> int:
    """Return the number of template slots T in `template_atom_mask` [T, N, 24]."""
    m = batch.get("template_atom_mask") if hasattr(batch, "get") else None
    return int(m.shape[0]) if m is not None and getattr(m, "ndim", 0) >= 1 else 0


def template_slots_live(batch) -> int:
    """Count template slots whose atom mask has any atom."""
    m = batch.get("template_atom_mask") if hasattr(batch, "get") else None
    if m is None:
        return 0
    T = int(m.shape[0]) if getattr(m, "ndim", 0) >= 1 else 0
    if T == 0:
        return 0
    flat = m.reshape(T, -1)
    live = (flat != 0).any(1)
    return int(live.sum().item() if hasattr(live.sum(), "item") else live.sum())


def template_entries_live(batch) -> int:
    """Count each chain's non-empty templates and return the total."""
    m = batch.get("template_atom_mask") if hasattr(batch, "get") else None
    a = batch.get("asym_id") if hasattr(batch, "get") else None
    if m is None or a is None or getattr(m, "ndim", 0) != 3:
        return template_slots_live(batch)
    import numpy as np

    m = m.detach().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
    a = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
    tok_live = (m != 0).any(-1)
    n = 0
    for chain in np.unique(a[a != 0]):  # asym_id 0 marks padding tokens.
        n += int(tok_live[:, a == chain].any(-1).sum())
    return n


def kit_sys_path(kit, dtk_home):
    """Return the sys.path entries for the kit and the DTK modules."""
    return [
        os.path.join(kit, "af3_torch"),
        os.path.join(kit, "kernels"),
        os.path.join(kit, "kernels", "third_party"),
        dtk_home,
    ]


ROUTE_KEYS = (
    "core_copy", "resolved", "routed", "already_imported", "runtime_imports", "exports", "differing", "missing",
)


def route_kernels(names, opt_core_dir=None):
    """Make the named kernels import from opt_core's bundled copies and check them.

    Must run before the kit is imported. Returns ({name: record}, error or None).
    """
    if not names:
        return {}, None
    if opt_core_dir and opt_core_dir not in sys.path:
        sys.path.insert(0, opt_core_dir)
    try:
        from opt_core import kernels as CK
    except Exception as e:  # noqa: BLE001
        return {
            n: {"ok": False, "reason": f"opt_core not importable: {e!r}"} for n in names
        }, f"--route {','.join(names)}: opt_core is not importable ({e!r}). Pass its directory with --opt-core"
    recs, bad = {}, []
    for name in names:
        try:
            CK.route(name)
            g = CK.route_check(name)
            rec = {
                "ok": bool(g.ok),
                "reason": g.reason,
                "version": CK.sums(name).get("version"),
                **{k: g.details.get(k) for k in ROUTE_KEYS},
            }
        except Exception as e:  # noqa: BLE001
            rec = {"ok": False, "reason": f"{type(e).__name__}: {e}"[:400]}
        recs[name] = rec
        print(
            f"[forward] kernel_route name={name} ok={int(rec['ok'])} version={rec.get('version')} "
            f"resolved={rec.get('resolved')}" + ("" if rec["ok"] else f" reason={rec['reason']}"),
            flush=True,
        )
        if not rec["ok"]:
            bad.append(name)
    err = (
        ("could not load kernels from opt_core: " + "; ".join(f"{n}: {recs[n]['reason']}" for n in bad))
        if bad
        else None
    )
    return recs, err


def _autotune_cache_on():
    """Enable Triton's on-disk autotune cache and count cache hits.

    Must run before any kernel module is imported.
    """
    os.environ["TRITON_CACHE_AUTOTUNING"] = "1"
    try:
        import triton.knobs as knobs
        from triton.runtime.autotuner import Autotuner

        knobs.autotuning.cache = True
        check = Autotuner.check_disk_cache
    except Exception as e:  # noqa: BLE001
        return {"knob": 0, "reason": f"triton_knob_absent:{type(e).__name__}"}
    census = {
        "knob": 1,
        "hits": 0,
        "benched": 0,
        "dir": str(getattr(knobs.cache, "dir", None) or os.environ.get("TRITON_CACHE_DIR") or ""),
    }
    if not getattr(Autotuner, "_af3t_counted", False):

        def counted(self, *args, **kwargs):
            hit = check(self, *args, **kwargs)
            census["hits" if hit else "benched"] += 1
            return hit

        Autotuner.check_disk_cache = counted
        Autotuner._af3t_counted = True
    return {"knob": 1, "census": census}


def imported_from(names):
    return {n: getattr(sys.modules.get(n), "__file__", None) for n in names}


def _xfold_dtk_class(torch, M):
    class XfoldDTK:
        """Run xfold's DiffusionTransformer through fused DTK kernels, using the module's weights."""

        def __init__(self, tr):
            self.tr = tr
            W = types.SimpleNamespace()
            W.h = tr.num_head
            W.c = tr.c_act
            W.c_s = tr.c_single_cond
            W.d = tr.c_act // tr.num_head
            W.blocks = []
            hid = 2 * tr.c_act
            for i in range(tr.num_blocks):
                sa = tr.self_attention[i]
                tb = tr.transition_block[i]
                W.blocks.append(
                    dict(
                        ln_s_w1=sa.adaptive_layernorm.single_cond_layer_norm.weight,
                        W_scale1=sa.adaptive_layernorm.single_cond_scale.weight,
                        b_scale1=sa.adaptive_layernorm.single_cond_scale.bias,
                        W_shift1=sa.adaptive_layernorm.single_cond_bias.weight,
                        Wq=sa.q_projection.weight,
                        bq=sa.q_projection.bias,
                        Wk=sa.k_projection.weight,
                        Wv=sa.v_projection.weight,
                        Wg=sa.gating_query.weight,
                        Wo=sa.adaptive_zero_init.transition2.weight,
                        W_zero1=sa.adaptive_zero_init.adaptive_zero_cond.weight,
                        b_zero1=sa.adaptive_zero_init.adaptive_zero_cond.bias,
                        ln_s_w2=tb.adaptive_layernorm.single_cond_layer_norm.weight,
                        W_scale2=tb.adaptive_layernorm.single_cond_scale.weight,
                        b_scale2=tb.adaptive_layernorm.single_cond_scale.bias,
                        W_shift2=tb.adaptive_layernorm.single_cond_bias.weight,
                        W1=tb.transition1.weight[:hid],
                        W2=tb.transition1.weight[hid:],
                        W3=tb.adaptive_zero_init.transition2.weight,
                        W_zero2=tb.adaptive_zero_init.adaptive_zero_cond.weight,
                        b_zero2=tb.adaptive_zero_init.adaptive_zero_cond.bias,
                    )
                )
            with torch.no_grad():
                self.fused = M.FusedDiT(W, torch.bfloat16, "xfold")
            self.fused.apb_word = _provider_tier_word()
            # With `apb_word` set, batched attention expects the key mask to be folded into the pair logits.
            self.fold_key_mask = self.fused.apb_word is not None
            self.calls = 0
            self.stock = None
            self.dead = None  # Error text once the fused path fails. Later calls then use xfold's forward.

        def forward(self, act, mask, single_cond, pair_cond, pair_logits=None):
            if self.dead is not None:
                return self.stock(self.tr, act, mask, single_cond, pair_cond, pair_logits=pair_logits)
            self.calls += 1
            try:
                if pair_logits is None:
                    pair_logits = self.tr.precompute_pair_logits(pair_cond)
                    if self.fold_key_mask:  # Logits weren't precomputed by the caller, so apply the key mask here.
                        pair_logits = pair_logits.masked_fill(
                            (mask == 0).reshape((1,) * (pair_logits.dim() - 1) + (-1,)), -1e9
                        )
                bias = pair_logits.to(torch.bfloat16).contiguous()
                km = mask.to(torch.float32).contiguous()
                with torch.autocast("cuda", enabled=False):
                    out = self.fused.forward(
                        act.float().contiguous(), single_cond.float().contiguous(), bias, key_mask=km
                    )
                return out
            except Exception as e:
                # Re-raise on OOM or during graph capture, and fall back otherwise.
                if _is_oom(e, torch) or self.stock is None or torch.cuda.is_current_stream_capturing():
                    raise
                self.dead = f"{type(e).__name__}: {(str(e).splitlines() or [''])[0][:160]}"
                print(
                    f"[forward] lever_dead name=dtk reason={self.dead!r} (using the original diffusion transformer "
                    "for the rest of this run)",
                    flush=True,
                )
                return self.stock(self.tr, act, mask, single_cond, pair_cond, pair_logits=pair_logits)

    return XfoldDTK


def _provider_tier_word() -> str:
    """Return the kernel set selected in af3_kernels, `fast` or `big`. Defaults to `fast`."""
    try:
        import af3_kernels as K  # noqa: N811

        return str(getattr(K, "provider_tier", lambda: "fast")())
    except Exception:  # noqa: BLE001
        return "fast"


def _is_oom(e, torch) -> bool:
    try:
        from opt_core.oom import is_oom

        return bool(is_oom(e))
    except Exception:  # noqa: BLE001
        types_ = tuple(
            t
            for t in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None))
            if isinstance(t, type)
        )
        return (bool(types_) and isinstance(e, types_)) or "CUDA out of memory" in str(e)


def swap_in_dtk(model, torch):
    """Replace DiffusionTransformer.forward with the DTK adapter.

    Drops any captured step graph so it is recaptured with the fused transformer.
    """
    import dtk_modules as M
    from xfold.nn import diffusion_transformer as DT

    XfoldDTK = _xfold_dtk_class(torch, M)
    dtk = XfoldDTK(model.diffusion_head.transformer)
    dtk.fused.apb_graph = bool(getattr(model.diffusion_head, "use_step_graph", True))
    dtk.stock = DT.DiffusionTransformer.forward
    model.diffusion_head.fold_key_mask_into_pair_logits = bool(dtk.fold_key_mask)
    DT.DiffusionTransformer.forward = lambda self, act, mask, single_cond, pair_cond, pair_logits=None: dtk.forward(act, mask, single_cond, pair_cond, pair_logits)
    model._af3t_dtk = dtk
    st = getattr(model.diffusion_head, "_static", None)
    if st is not None:
        st.pop("graph", None)
    torch.cuda.synchronize()
    return dtk


def _np_out(result, np, torch):
    def arr(v):
        return v.detach().float().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)

    out = {"atom_positions": arr(result["atom_positions"])}
    conf = result.get("confidence") or {}
    for k, v in conf.items():
        if torch.is_tensor(v) or isinstance(v, np.ndarray):
            out[f"conf_{k}"] = arr(v)
    dg = result.get("distogram")
    if isinstance(dg, dict):
        for k, v in dg.items():
            if torch.is_tensor(v) or isinstance(v, np.ndarray):
                out[k] = arr(v)
    elif dg is not None:
        out["distogram"] = arr(dg)
    return out


FASTNN_SWITCHES = (
    "layer_norm_implementation",
    "dot_product_attention_implementation",
    "gated_linear_unit_implementation",
)


def apply_fastnn(on) -> dict:
    """Set xfold's three fastnn implementations to Triton when `on`, and return them.

    The settings follow the upstream CLI's own code (run_alphafold.py:224-226, verbatim below).
    """
    from xfold.fastnn import config as fastnn_config

    if on:
        fastnn_config.layer_norm_implementation = 'triton'
        fastnn_config.dot_product_attention_implementation = 'triton'
        fastnn_config.gated_linear_unit_implementation = 'triton'
    return {k: getattr(fastnn_config, k) for k in FASTNN_SWITCHES}


def main(argv=None):
    a = parse_args(argv)
    if int(a.n_gpu) > 1:
        return main_sharded(a, argv)
    return run(a)


# How each optimization behaves when the pair stack is sharded across GPUs (see rowpair_xfold.py).
PACKAGE_LEVERS_SKIPPED_SHARDED = {
    "template_dedupe": "template_rows_per_slot",
    "dev_scalars": "rowpair_trunk",
    "tri_layout": "rowpair_rows",
    "ln_rows": "rowpair_ranks",
    "attn_layout": "rowpair_flash_rows",
    "gate_fuse": "rowpair_rows",
    "canonical_noise": "rowpair_sampler",
    "prefetch": "rowpair_ranks",
    "write_behind": "rowpair_ranks",
    "feat_par": "rowpair_ranks",
}
ROWPAIR_GATES = (
    ("trimul", "replaced:rowpair_rows"),
    ("triattn", "composes:flash_rows"),
    ("transition", "composes:row_local"),
    ("apb", "composes:sdpa_local_query_rows"),
    ("resid_fold", "skipped:rowpair_rows"),
    ("attn_epi", "skipped:rowpair_rows"),
    ("trimul_exact", "skipped:rowpair_rows"),
    ("tmpl_trimul", "skipped:template_rows"),
    ("pwa_lnl", "skipped:msa_rows"),
    ("pwa_msa", "skipped:msa_rows"),
    ("opm", "composes:opm_row_blocks"),
    ("glu_proj", "composes:row_local"),
    ("bf16w", "composes"),
    ("compile", "composes:row_local_modules"),
    ("hoist", "replaced:zcond_rows+bias_cache+band_statics"),
    ("stepgraph", "off:collectives"),
    ("dtk", "skipped:dit_local_query_rows"),
    ("template_dedupe", "skipped:template_rows_per_slot"),
    ("canonical_noise", "skipped:rowpair_sampler"),
    ("prefetch", "skipped:rowpair_ranks"),
    ("write_behind", "skipped:rowpair_ranks"),
    ("autotune_cache", "composes:rank_env"),
    ("feat_par", "skipped:rowpair_ranks"),
    ("sbatch", "skipped:rowpair_sampler"),
    ("dev_scalars", "skipped:rowpair_trunk"),
    ("tri_layout", "skipped:rowpair_rows"),
    ("atom_window", "skipped:rowpair_hoist"),
    ("ln_rows", "skipped:rowpair_ranks"),
    ("attn_layout", "skipped:rowpair_flash_rows"),
    ("gate_fuse", "skipped:rowpair_rows"),
    ("castcache", "n/a:exact_only"),
    ("token_agg", "composes:row_local"),
    ("atom_rows", "skipped:rowpair_hoist"),
    ("prologue", "skipped:rowpair_sampler"),
    # Rounding can differ between ranks, so rank 0 broadcasts its positions.
    ("positions_sync", "bcast:rank0_state_in+out_per_denoiser_call+exit_spread_gate"),
    ("prev_free", "subsumed:rowpair_carry"),
    ("paircond_chunk", "skipped:rowpair_sampler"),
    ("diff_free", "composes"),
    ("expandable_segments", "composes"),
)


def main_sharded(a, argv=None):
    """Run the model with the pair stack row-sharded over `--n-gpu` GPUs."""
    if a.stream_root:
        PS.exit_with_parent()
    if a.opt_core and a.opt_core not in sys.path:
        sys.path.insert(0, a.opt_core)
    from opt_core.mem.rowpair import launch, RowpairRefused

    if a.alloc:  # Export before spawning so that every rank inherits the setting.
        from opt_core.mem import torch_alloc as TA

        try:
            TA.export(a.alloc, lever="expandable_segments", cuda_initialized=False)
        except Exception as e:  # noqa: BLE001
            _write(
                a.report,
                {
                    "error": f"could not apply --alloc {a.alloc}: {type(e).__name__}: {e}",
                    "items": [],
                    "ok": False,
                    "dtk": bool(a.dtk),
                    "n_gpu": int(a.n_gpu),
                },
            )
            return 2
    log_dir = os.path.join(os.path.dirname(os.path.abspath(a.report)), "ranks")
    os.makedirs(log_dir, exist_ok=True)
    t0 = time.time()
    try:
        rc, records = launch.run_sharded(
            int(a.n_gpu),
            _rank_entry,
            list(sys.argv[1:] if argv is None else argv),
            mode="big",
            nccl_timeout_s=RANK_TIMEOUT_S,
            log_dir=log_dir,
            return_records=True,
        )
        rep = _read(a.report)
        if rep is not None:
            rep["world"] = len(records)
            rep["ranks"] = [
                {k: r.get(k) for k in ("rank", "ok", "rc", "exitcode", "wall_s", "log", "reason") if k in r}
                for r in records
            ]
            _write(a.report, rep)
    except (launch.RankFailed, RowpairRefused) as e:
        rep = _read(a.report) or {"items": [], "dtk": bool(a.dtk)}
        rep.update(
            ok=False,
            error=f"the multi-GPU run failed: {type(e).__name__}: {str(e)[:2000]}",
            n_gpu=int(a.n_gpu),
            rank_logs=log_dir,
            launch_s=round(time.time() - t0, 3),
        )
        for rank in range(int(a.n_gpu)):  # Keep a startup error, so that pred can fall back.
            if "error" in (own := _read(_rank_report(a.report, rank)) or {}):
                rep.update(error=own["error"], traceback=own.get("traceback", ""))
        for it in rep.get("items") or []:
            if it.get("ok") is not True:
                it.setdefault("error", f"rank_failed: {type(e).__name__}")
        _write(a.report, rep)
        print(f"[forward] n_gpu={a.n_gpu} FAILED {rep['error'][:400]}", flush=True)
        return 1
    return int(rc if rc is not None else 1)


def _rank_entry(argv):
    import faulthandler, signal

    faulthandler.register(signal.SIGUSR1, all_threads=True)
    a = parse_args(argv)
    from opt_core.mem.rowpair import launch

    rc = run(a, tp={"P": int(a.n_gpu), "rank": int(launch.rank()), "B": ROWPAIR_BLOCK})
    if rc and "failed" not in (_read(_rank_report(a.report, launch.rank())) or {}):
        raise RuntimeError("The model couldn't start on this GPU.")  # Otherwise the other ranks wait for it.
    return rc


def _read(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def warm_core_imports(opt_core_dir=None):
    """Preload slow-to-import libraries before the model is built."""
    if opt_core_dir and opt_core_dir not in sys.path:
        sys.path.insert(0, opt_core_dir)
    try:
        import opt_core
    except ImportError as e:
        return {"skipped": f"core_not_importable:{getattr(e, 'name', None) or 'opt_core'}"}
    import torch  # noqa: F401  # Import torch before the libraries that link against its CUDA runtime.

    return {
        "core": getattr(opt_core, "__version__", "?"),
        "report": dict(opt_core.warm_imports(libraries=WARM_LIBRARIES, origin="af3_torch_opt.forward")),
    }


WARM_LIBRARIES = ("torch", "cuequivariance_ops_torch", "cuequivariance_torch")


def run(a, tp=None):
    """Run the model on one GPU, or as one rank of a sharded run."""
    rank = int(tp["rank"]) if tp else 0
    for p in reversed(kit_sys_path(a.kit, a.dtk_home)):
        sys.path.insert(0, p)
    routes = [t.strip() for t in a.route.split(",") if t.strip()]
    if a.stream_root:
        PS.exit_with_parent()
    # Triton's autotuners read the cache setting on import, so enable it before importing kernels.
    autotune_cache = (
        _autotune_cache_on()
        if "autotune_cache" in [t.strip() for t in a.package_levers.split(",") if t.strip()]
        else None
    )
    kernel_routes, route_error = route_kernels(routes, a.opt_core)  # Must run before any kit module is imported.
    if route_error:
        _write(
            a.report,
            {"kernel_routes": kernel_routes, "error": route_error, "items": [], "ok": False, "dtk": bool(a.dtk)},
        )
        return 2
    big_levers = [t.strip() for t in a.big.split(",") if t.strip()]
    big = (
        {
            "levers": big_levers,
            "alloc": None,
            "diff_free_calls": 0,
            "prev_free_calls": 0,
            "items_ok": 0,
            "items": 0,
            "graph_drop_items": 0,
            "paircond_rows": (int(a.paircond_rows) if "paircond_chunk" in big_levers else 0),
            "paircond_items": 0,
            "paircond_blocks": 0,
            "graph_drop_min_tokens": (a.graph_drop_tokens or None),
        }
        if (big_levers or a.alloc)
        else None
    )
    if a.alloc:  # The allocator policy must be exported before torch initializes CUDA.
        if a.opt_core and a.opt_core not in sys.path:
            sys.path.insert(0, a.opt_core)
        try:
            from opt_core.mem import torch_alloc as TA

            if tp is None:
                g_on = "stepgraph" in [t.strip() for t in a.levers.split(",")]
                TA.export(a.alloc, lever="expandable_segments", graphs_on=g_on, allow_with_graphs=g_on)
                big["alloc"] = {
                    "policy": a.alloc,
                    "conf": os.environ.get(TA.ENV),
                    "effective": None,
                    "source": "exported",
                }
            else:  # Ranks inherit the policy that main_sharded exported.
                if os.environ.get(TA.ENV) != TA.conf_for(a.alloc):
                    raise RuntimeError(
                        f"{TA.ENV}={os.environ.get(TA.ENV)!r} in rank {rank}, but expected "
                        f"{TA.conf_for(a.alloc)!r} from the parent process"
                    )
                big["alloc"] = {
                    "policy": a.alloc,
                    "conf": os.environ.get(TA.ENV),
                    "effective": None,
                    "source": "inherited",
                }
        except Exception as e:  # noqa: BLE001
            _write(
                _rank_report(a.report, rank),
                {
                    "kernel_routes": kernel_routes,
                    "big": big,
                    "error": f"could not apply --alloc {a.alloc}: {type(e).__name__}: {e}",
                    "items": [],
                    "ok": False,
                    "dtk": bool(a.dtk),
                },
            )
            return 2
        print(f"[forward] alloc policy={a.alloc} conf={big['alloc']['conf']}", flush=True)
    import numpy as np
    import torch
    import af3_torch_api as A

    levers = tuple(t.strip() for t in a.levers.split(",") if t.strip())
    warm = warm_core_imports(a.opt_core)
    # main_sharded later overwrites `world` with the launcher's rank count.
    rep = {
        "graph_resets": 0,
        "graph_captures": 0,
        "levers_requested": list(levers),
        "template_dedupe": {"calls": 0, "slots": 0, "evaluated": 0, "scans": 0, "tables": 0},
        "dev_scalars": {"norm_calls": 0, "eps_tensors": 0, "bond_calls": 0},
        "tri_layout": {"calls": 0, "tiled": 0, "generic": 0, "scope": None},
        "ln_rows": {"calls": 0, "served": 0, "wide": 0, "generic": 0, "modules": 0},
        "attn_layout": {"calls": 0, "regrouped": 0, "small": 0, "generic": 0, "modules": 0},
        "gate_fuse": {"calls": 0, "fused": 0, "generic": 0, "form": None, "hosts": None},
        "castcache": {"linears": 0, "mib": 0.0, "served": 0, "stock": 0},
        "canonical_noise": {"trajectories": 0, "model_len": None, "canonical_len": None},
        "prefetch": {
            "streamed": int(bool(a.stream_root)),
            "items": 0,
            "waited": 0,
            "wait_s": 0.0,
            "first_wait_s": None,
            "withdrawn": 0,
        },
        "write_behind": {"streamed": int(bool(a.stream_root)), "published": 0},
        "autotune_cache": {"knob": 0, "hits": 0, "benched": 0},
        "padding": a.padding,
        "dtk": bool(a.dtk),
        "params": a.params,
        "weights": {
            "file": a.params,
            "sha256": a.weights_sha256,
            "pinned": (None if a.weights_pinned is None else bool(a.weights_pinned)),
        },
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "env_prefixes_present": sorted(k for k in os.environ if k.startswith("AF3_TORCH_OPT")),
        "items": [],
        "ok": False,
        "kernel_routes": kernel_routes,
        "warm_imports": warm,
        "big": big,
        "n_gpu": int(tp["P"]) if tp else 1,
        "rank": rank,
        "world": int(tp["P"]) if tp else 1,
    }
    report_path = _rank_report(a.report, rank)  # Rank r > 0 writes <report>.rank<r>.json.
    if not torch.cuda.is_available():
        rep["error"] = "no CUDA device"
        _write(report_path, rep)
        return 1
    if cap := os.environ.get("AF3_TORCH_MEMORY_FRACTION"):  # From the allocator setting that big replaced.
        torch.cuda.set_per_process_memory_fraction(float(cap))
    if not os.path.isfile(a.params):  # Require a file, since the kit's loader takes the first *.bin.zst of a directory.
        rep["error"] = f"--params {a.params} is not a file. Pass the weights file itself, not its directory."
        _write(report_path, rep)
        return 2
    rep["fastnn"] = apply_fastnn(a.fastnn)
    kw = {
        k: v
        for k, v in (
            ("num_recycles", a.num_recycles),
            ("num_samples", a.num_samples),
            ("diffusion_steps", a.diffusion_steps),
        )
        if v is not None
    }
    if hasattr(A, "set_provider_tier"):  # Pick opt_core's `big` or `fast` kernel variants to match the mode.
        A.set_provider_tier("big" if big_levers else "fast")
    t0 = time.time()
    try:
        model = A.build_model(a.params, levers=levers, **kw)
    except Exception as e:
        rep["error"] = f"build_model failed: {e!r}"
        rep["traceback"] = traceback.format_exc()[-4000:]
        _write(report_path, rep)
        return 1
    rep["build_s"] = round(time.time() - t0, 3)
    rep["levers_applied"] = list(getattr(model, "_af3t_levers", ()))
    rep["package_levers"] = [t.strip() for t in a.package_levers.split(",") if t.strip()]
    rep["package_levers_applied"] = []
    for pl in rep["package_levers"]:
        try:
            if int(a.n_gpu) > 1 and pl in PACKAGE_LEVERS_SKIPPED_SHARDED:
                rep.setdefault("package_levers_skipped", {})[pl] = "n_gpu>1:" + PACKAGE_LEVERS_SKIPPED_SHARDED[pl]
                continue
            if pl == "template_dedupe":
                rep["template_dedupe"]["tables"] = len(_template_dedupe().install(model).get("tables") or ())
            elif pl == "dev_scalars":
                _dev_scalars().install(model)
            elif pl == "tri_layout":
                tl_ = _tri_layout().install(model)
                rep["tri_layout"]["scope"] = tl_.get("scope")
                if tl_.get("reason"):
                    rep["tri_layout"]["reason_scope"] = tl_["reason"]
            elif pl == "ln_rows":
                lr = _ln_rows().install(model)
                rep["ln_rows"]["modules"] = int(lr.get("modules") or 0)
                if lr.get("reason"):
                    rep["ln_rows"]["reason_scope"] = lr["reason"]
            elif pl == "attn_layout":
                alr = _attn_layout().install(model)
                rep["attn_layout"]["modules"] = int(alr.get("modules") or 0)
                if alr.get("reason"):
                    rep["attn_layout"]["reason_scope"] = alr["reason"]
            elif pl == "gate_fuse":
                gfr = _gate_fuse().install(model)
                rep["gate_fuse"]["form"] = gfr.get("form")
                rep["gate_fuse"]["hosts"] = "+".join(gfr.get("hosts") or ()) or "none"
                if gfr.get("reason"):
                    rep["gate_fuse"]["reason_scope"] = gfr["reason"]
            elif pl == "castcache":
                cc = _castcache().install(model)
                rep["castcache"]["linears"] = int(cc.get("linears") or 0)
                rep["castcache"]["mib"] = float(cc.get("mib") or 0.0)
                if cc.get("reason"):
                    rep["castcache"]["reason_scope"] = cc["reason"]
            elif pl == "canonical_noise":  # Draw sampler noise at the unpadded token count.
                _canonical_noise().install(model)
            elif pl in ("prefetch", "write_behind", "feat_par"):
                pass
            elif pl == "autotune_cache":
                if not autotune_cache or not autotune_cache.get("knob"):
                    rep.setdefault("package_levers_skipped", {})["autotune_cache"] = (autotune_cache or {}).get(
                        "reason"
                    ) or "triton_knob_absent"
                    continue
                rep["autotune_cache"] = autotune_cache["census"]
            else:
                raise ValueError(f"unknown optimization {pl!r}")
            rep["package_levers_applied"].append(pl)
        except Exception as e:
            rep["error"] = f"could not apply optimization {pl}: {e!r}"
            rep["traceback"] = traceback.format_exc()[-4000:]
            _write(_rank_report(a.report, rank), rep)
            return 1
    rep["kernels_enabled"] = bool(getattr(model, "_af3t_kernels", None))
    census0 = _census(model)
    rep["compiled"] = getattr(model, "_af3t_compiled", None)
    # DTK does not support the sharded diffusion transformer, which splits query rows across ranks.
    if a.dtk and tp is not None:
        rep["dtk_state"] = "skipped:n_gpu>1:dit_local_query_rows"
        print(f"[forward] LEVER dtk state=skipped reason=n_gpu>1:dit_local_query_rows rank={rank}", flush=True)
    elif a.dtk:
        t0 = time.time()
        try:
            swap_in_dtk(model, torch)
            rep["dtk_swap_s"] = round(time.time() - t0, 3)
        except Exception as e:  # If DTK cannot be imported or built, fall back to xfold's transformer.
            if _is_oom(e, torch):
                raise
            model._af3t_dtk_dead = f"swap_failed: {type(e).__name__}: {(str(e).splitlines() or [''])[0][:160]}"
            rep["dtk_state"] = "dead:swap_failed"
            rep["dtk_error"] = traceback.format_exc()[-2000:]
            print(
                f"[forward] lever_dead name=dtk reason={model._af3t_dtk_dead!r} (using the "
                "original diffusion transformer)",
                flush=True,
            )
    RPX = None
    if tp is not None:
        try:
            RPX = _load_rowpair_xfold()
            st = RPX.install(model, P=tp["P"], rank=rank, align=tp.get("B"))
            rep["rowpair"] = {
                "P": tp["P"],
                "rank": rank,
                "align": st["align"],
                "impl": "opt_core.mem.rowpair",
                "core_version": _core_version(),
                "trimul": "rowpair_rows",
                "triattn": "flash_rows",
                "heads": "sharded_rows",
                "diffusion": "zcond_rows+dit_local_queries",
                "prev_free": "rowpair_carry" if (big and "prev_free" in big_levers) else False,
                "dtk": "skipped:n_gpu>1" if a.dtk else "off",
                "gates": dict(ROWPAIR_GATES),
            }
        except Exception as e:  # noqa: BLE001
            rep["error"] = f"multi-GPU setup failed: {e!r}"
            rep["traceback"] = traceback.format_exc()[-4000:]
            _write(report_path, rep)
            return 2
        print(
            f"[forward] rowpair P={tp['P']} rank={rank} align={st['align']} "
            + " ".join(f"{k}={v}" for k, v in ROWPAIR_GATES),
            flush=True,
        )
    if big is not None:
        if big["alloc"] is not None:
            eff = TA.effective()
            big["alloc"].update(effective=eff.get("expandable"), source=eff.get("source"))
        print(f"[forward] big levers={','.join(big_levers) or 'none'} alloc={big['alloc']}", flush=True)
    print(
        f"[forward] levers={'+'.join(rep['levers_applied']) or 'none'} "
        f"package_levers={','.join(rep['package_levers_applied']) or 'none'} dtk={int(a.dtk)} build_s={rep['build_s']}",
        flush=True,
    )
    failed = 0
    declared = templates_declared_map(a.templates_declared)
    for spec in a.item:
        try:
            name, seed_s, batch_path, out_path = PS.fields(spec)
            seed = int(seed_s)
        except ValueError:
            failed += 1
            rep["items"].append(
                {"name": spec, "ok": False, "error": f"--item must be NAME=SEED=<batch.npz>=<result.npz>, got {spec!r}"}
            )
            continue
        it = {"name": name, "seed": seed, "batch": batch_path, "result": out_path, "ok": False}
        if a.stream_root and "prefetch" in rep["package_levers_applied"]:
            w = PS.await_batch(batch_path, a.stream_root)
            pf = rep["prefetch"]
            if not w["ready"]:
                pf["withdrawn"] += 1
                print(
                    f"[forward] {name} seed={seed} withdrawn reason={w.get('reason')} wait_s={w['wait_s']}", flush=True
                )
                continue
            it["batch_wait_s"] = w["wait_s"]
            pf["items"] += 1
            pf["waited"] += int(w["wait_s"] >= 0.05)
            pf["wait_s"] = round(pf["wait_s"] + w["wait_s"], 3)
            if pf["first_wait_s"] is None:
                pf["first_wait_s"] = w["wait_s"]
        rep["items"].append(it)
        met = True  # False while this rank is partway through a sharded item.
        try:
            torch.cuda.reset_peak_memory_stats()
            t_load = time.time()
            batch = A.batch_from_npz(batch_path)
            it["load_s"] = round(time.time() - t_load, 3)
            n_tok = int(batch["seq_length"].reshape(-1)[0].item()) if "seq_length" in batch else None
            bucket = int(batch["token_index"].shape[-1]) if "token_index" in batch else None
            it["templates_live"], it["templates_declared"], it["templates_slots"], it["templates_slots_live"] = (
                template_entries_live(batch),
                declared.get(name, 0),
                template_slots_total(batch),
                template_slots_live(batch),
            )
            # Seed once per item, as upstream does. Random draws that upstream doesn't make would change the samples.
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            it["rng"] = "seeded_per_item"
            # Drop the previous item's captured step graph and cached state.
            it["graph_reset"] = _reset_item_state(model, torch)
            rep["graph_resets"] += it["graph_reset"]
            # Disable the step graph for items at or above the token threshold.
            if big and "graph_drop" in big_levers and a.graph_drop_tokens and "stepgraph" in levers:
                drop = bucket is not None and int(bucket) >= int(a.graph_drop_tokens)
                model.diffusion_head.use_step_graph = not drop
                it["graph_drop"] = int(drop)
                big["graph_drop_items"] += int(drop)
            if big and big.get("paircond_rows") and RPX is None:
                model.diffusion_head.pair_cond_rows = int(big["paircond_rows"])
                model.diffusion_head._paircond_blocks = 0
            if "template_dedupe" in rep["package_levers_applied"]:  # Forget the previous item's template slot map.
                _template_dedupe().begin_item()
            if RPX is not None:
                lay = RPX.begin_item(bucket)
                it["layout"] = {
                    "N": lay.N,
                    "P": lay.P,
                    "B": lay.B,
                    "rank": lay.rank,
                    "r0": lay.r0,
                    "r1": lay.r1,
                    "R": lay.R,
                    "Rmax": lay.Rmax,
                }
                met = False
                # Check that every rank loaded the same featurized batch.
                it["guards"] = {"features": RPX.assert_features_replicated(batch)}
                if not RPX.STATE.get("params_guard"):  # Check once that every rank loaded identical weights.
                    RPX.STATE["params_guard"] = it["guards"]["params"] = RPX.assert_params_replicated(model)
            torch.cuda.synchronize()
            t0 = time.time()
            with A.inference():
                if a.edited:
                    from postprocess import CONF_RANK

                    result = model(batch)
                    result = dict(
                        result["diffusion_samples"],
                        distogram=result["distogram"],
                        confidence={k: result.get(k) for k in CONF_RANK},
                    )
                else:
                    # Run all `num_samples` samples, not only sample 0 as `A.forward` does.
                    result = _forward_samples(A, model, batch, None, torch, diff_free=bool(big and "diff_free" in big_levers), item=it,
                                              prev_free=bool(big and "prev_free" in big_levers), rpx=RPX, fastnn=a.fastnn)
            torch.cuda.synchronize()
            it["forward_s"] = round(time.time() - t0, 3)
            if RPX is not None:  # Gather peak memory from all ranks, then sync before the next item.
                pk = max(
                    [torch.cuda.max_memory_allocated() / 2**30]
                    + [v["peak_gb"] for v in (it.get("phases") or {}).values()]
                )
                it["peak_mem_gb_ranks"] = {str(k): round(float(v), 3) for k, v in sorted(RPX.gather_peaks(pk).items())}
                RPX.barrier()
                RPX.end_item()
                met = True
            it["graph_capture"] = _has_step_graph(model) or int((it.get("diff_freed") or {}).get("step_graph") or 0)
            rep["graph_captures"] += it["graph_capture"]
            if "template_dedupe" in rep["package_levers_applied"]:
                td = _template_dedupe().take()
                it["template_calls"], it["template_slots"], it["template_slots_evaluated"], it["template_scans"] = (
                    td["calls"],
                    td["slots"],
                    td["evaluated"],
                    td["scans"],
                )
                for k in ("calls", "slots", "evaluated", "scans"):
                    rep["template_dedupe"][k] += td[k]
            if "dev_scalars" in rep["package_levers_applied"]:
                ds = _dev_scalars().take()
                it["dev_scalars"] = ds
                for k in ("norm_calls", "eps_tensors", "bond_calls"):
                    rep["dev_scalars"][k] += int(ds.get(k) or 0)
            if "tri_layout" in rep["package_levers_applied"]:
                tly = _tri_layout().take()
                it["tri_layout"] = tly
                for k in ("calls", "tiled", "generic"):
                    rep["tri_layout"][k] += int(tly.get(k) or 0)
            if "ln_rows" in rep["package_levers_applied"]:
                lrt = _ln_rows().take()
                it["ln_rows"] = lrt
                for k in ("calls", "served", "wide", "generic"):
                    rep["ln_rows"][k] += int(lrt.get(k) or 0)
            if "attn_layout" in rep["package_levers_applied"]:
                alt = _attn_layout().take()
                it["attn_layout"] = alt
                for k in ("calls", "regrouped", "small", "generic"):
                    rep["attn_layout"][k] += int(alt.get(k) or 0)
            if "gate_fuse" in rep["package_levers_applied"]:
                gft = _gate_fuse().take()
                it["gate_fuse"] = gft
                for k in ("calls", "fused", "generic"):
                    rep["gate_fuse"][k] += int(gft.get(k) or 0)
            if "castcache" in rep["package_levers_applied"]:
                cct = _castcache().take()
                it["castcache"] = cct
                for k in ("served", "stock"):
                    rep["castcache"][k] += int(cct.get(k) or 0)
            if "canonical_noise" in rep["package_levers_applied"]:
                cn = _canonical_noise().take()
                it["noise_model_len"], it["noise_canonical_len"] = cn["model_len"], cn["canonical_len"]
                rep["canonical_noise"]["trajectories"] += int(cn["trajectories"] or 0)
                rep["canonical_noise"]["model_len"] = cn["model_len"]
                rep["canonical_noise"]["canonical_len"] = cn["canonical_len"]
            it["graph_retries"] = list(getattr(getattr(model, "diffusion_head", None), "graph_retries", ()) or ())
            sb = getattr(model, "_sbatch_counts", None)
            if sb is not None:
                dtk_ = getattr(getattr(model, "_af3t_dtk", None), "fused", None)
                it["sbatch"] = dict(
                    sb,
                    dtk_route=getattr(dtk_, "batched_route", None),
                    dtk_attn=getattr(dtk_, "batched_attn", None),
                    dtk_attn_event=getattr(dtk_, "batched_attn_event", None),
                    dtk_apb_word=getattr(dtk_, "apb_word", None),
                    dtk_apb_rows=(dtk_.apb_rows() if hasattr(dtk_, "apb_rows") else None),
                )
                sb.update(batched_calls=0, single_calls=0, trajectories=0)
            census1 = _census(model)
            it["fallbacks"], it["dead"] = _fallback_delta(census0, census1)
            census0 = census1
            if rank == 0:  # Only rank 0 holds and writes the outputs.
                t_d2h = time.time()
                arrays = _np_out(result, np, torch)
                it["d2h_s"] = round(time.time() - t_d2h, 3)
                arrays["seed"] = np.asarray(seed)
                arrays["model_id"] = _model_id(model, np, torch)
                os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
                t_write = time.time()
                np.savez(out_path, **arrays)
                it["write_s"] = round(time.time() - t_write, 3)
                result = None  # Free the device outputs so they don't raise the next item's peak memory.
                if a.stream_root:
                    PS.touch(os.path.join(os.path.dirname(os.path.abspath(out_path)), PS.RESULT_READY))
                    rep["write_behind"]["published"] += 1
            else:
                arrays = {}
            it.update(
                ok=True,
                n_tokens=n_tok,
                bucket=bucket,
                peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 3),
                arrays=sorted(arrays),
            )
            if it.get("phases"):
                it["peak_mem_gb_phases"] = it.pop("phases")
                # Peak memory is reset between stages, so take the max.
                it["peak_mem_gb"] = max([it["peak_mem_gb"]] + [v["peak_gb"] for v in it["peak_mem_gb_phases"].values()])
            if big is not None:
                big["items"] += 1
                big["diff_free_calls"] += int(it.get("diff_free") or 0)
                big["prev_free_calls"] += int(it.get("prev_free") or 0)
                if big.get("paircond_rows") and RPX is None:
                    blocks = int(getattr(model.diffusion_head, "_paircond_blocks", 0) or 0)
                    it["paircond_blocks"] = blocks
                    big["paircond_blocks"] += blocks
                    big["paircond_items"] += int(blocks > 1)
                big["items_ok"] = big.get("items_ok", 0) + 1
            print(
                f"[forward] {name} seed={seed} ok tokens={n_tok} bucket={bucket} forward_s={it['forward_s']} "
                f"peak_gb={it['peak_mem_gb']} reserved_gb={it['peak_reserved_gb']}",
                flush=True,
            )
        except Exception as e:
            failed += 1
            it["error"] = repr(e)[:400]
            it["traceback"] = traceback.format_exc()[-4000:]
            print(f"[forward] {name} seed={seed} FAILED {it['error']}", flush=True)
            if a.stream_root:  # Unblock writers waiting for this result.
                PS.touch(os.path.join(os.path.dirname(os.path.abspath(out_path)), PS.RESULT_FAILED))
            # This rank left the item early, so stop all ranks rather than leave the others waiting.
            if RPX is not None and not met:
                _write(report_path, rep)
                raise
    rep["ok"] = bool(a.item) and failed == 0
    rep["failed"] = failed
    rep["census"] = _census(model)
    rep["fallback_events"] = _events(rep["census"])
    rep["dead"] = dict((rep["census"] or {}).get("dead") or {})
    for name, src in imported_from(routes).items():
        rep["kernel_routes"][name]["imported_from"] = src
        print(f"[forward] kernel_import name={name} from={src}", flush=True)
    if RPX is not None:
        rep["rowpair"]["stats"] = dict(RPX.STATE["stats"])
        from opt_core.mem.rowpair import launch as _launch

        rep["rowpair"]["trimul_rows"] = RPX.trimul_rows_record()
        rep["rowpair"]["trimul_rows_line"] = RPX.emit_trimul_rows_line(os.environ.get(_launch.ENV_TAG, "rowpair"))
    _write(report_path, rep)
    return 0 if rep["ok"] else 1


def _rank_report(report, rank):
    return report if int(rank) == 0 else f"{report}.rank{int(rank)}.json"


def _core_version():
    try:
        from opt_core import __version__ as v

        return v
    except Exception:  # noqa: BLE001
        return None


_EVENT_KEYS = ("fallback:", "kernel_error")


def _model_id(model, np, torch):
    """Return the loaded parameters' identifier record (uint8[64]) as a numpy array."""
    ident = getattr(model, "__identifier__", None)
    if ident is None:
        raise RuntimeError("the loaded model carries no __identifier__ record (xfold/params.py import_params_dict_)")
    return np.asarray(ident.detach().cpu().numpy() if torch.is_tensor(ident) else ident)


def _has_step_graph(model) -> int:
    st = getattr(getattr(model, "diffusion_head", None), "_static", None)
    return int(isinstance(st, dict) and st.get("graph") is not None)


def _census(model):
    """Return the kernel counters, with runtime-disabled optimizations under the `dead` key."""
    K = getattr(model, "_af3t_kernels", None)
    census = K.census() if K is not None else None
    if getattr(model, "_atom_window_state", None) is not None:
        from xfold.nn.diffusion_transformer import DiffusionCrossAttTransformer as _DCAT

        c = _DCAT.WINDOW_COUNTS
        census = dict(census or {})
        census["atom_window"] = {"served:calls": int(c["calls"]), **{"fallback:%s" % k: int(v) for k, v in c["refused"].items()},
                                 "kernel_error": 0, "blocks_real": int(c["blocks_real"]), "blocks_total": int(c["blocks_total"]), "cell": c.get("cell")}
    if getattr(model, "_token_agg_state", None) is not None:
        from xfold.nn.atom_cross_attention import AtomCrossAttEncoder as _ACE

        c = _ACE.TOKEN_AGG_COUNTS
        census = dict(census or {})
        census["token_agg"] = {
            "served:calls": int(c["calls"]),
            **{"fallback:%s" % k: int(v) for k, v in c["refused"].items()},
            "kernel_error": 0,
        }
    if getattr(model, "_atom_rows_state", None) is not None:
        from xfold.nn.diffusion_transformer import DiffusionCrossAttTransformer as _DCT2

        c = _DCT2.ROWS_COUNTS
        census = dict(census or {})
        census["atom_rows"] = {
            "served:calls": int(c["calls"]),
            **{"fallback:%s" % k: int(v) for k, v in c["refused"].items()},
            "kernel_error": 0,
        }
    dead = _runtime_dead(model)
    if dead:
        census = dict(census or {})
        census["dead"] = {**dict(census.get("dead") or {}), **dead}
    return census


def _runtime_dead(model) -> dict:
    """Return {optimization: reason} for optimizations that could not run and fell back."""
    out = {}
    for name in "tri_layout", "ln_rows", "attn_layout", "gate_fuse":
        if why := getattr(sys.modules.get(name), "_STATE", {}).get("dead"):
            out[name] = why
    dh = getattr(model, "diffusion_head", None)
    fails = getattr(dh, "graph_failures", None)
    if fails:
        out["stepgraph"] = f"capture_failed x{len(fails)}: {fails[-1]}"
    cf = getattr(model, "_af3t_compile_fallbacks", None)
    if cf:
        out["compile"] = f"eager x{len(cf)}: " + "; ".join(f"{k}={v}" for k, v in sorted(cf.items())[:3])
    dtk = getattr(model, "_af3t_dtk", None)
    if getattr(dtk, "dead", None):
        out["dtk"] = dtk.dead
    elif getattr(model, "_af3t_dtk_dead", None):
        out["dtk"] = model._af3t_dtk_dead
    aw = getattr(model, "_atom_window_state", None)
    if aw not in (None, "on"):
        out["atom_window"] = aw
    ta = getattr(model, "_token_agg_state", None)
    if ta not in (None, "on"):
        out["token_agg"] = ta
    ar = getattr(model, "_atom_rows_state", None)
    if ar not in (None, "on"):
        out["atom_rows"] = ar
    pl = getattr(model, "_prologue_state", None)
    if pl not in (None, "on"):
        out["prologue"] = pl
    return out


def _events(census):
    out = {}
    for lever, counts in (census or {}).items():
        if isinstance(counts, dict) and lever not in ("dead", "graphs", "hoist", "arch"):
            ev = {k: v for k, v in counts.items() if k.startswith(_EVENT_KEYS[0]) or k == _EVENT_KEYS[1]}
            if ev:
                out[lever] = ev
    return out


def _fallback_delta(before, after):
    """Return one item's new fallback and kernel-error counts, and the disabled optimizations."""
    b, a_ = _events(before), _events(after)
    delta = {}
    for lever, counts in a_.items():
        d = {k: v - b.get(lever, {}).get(k, 0) for k, v in counts.items() if v - b.get(lever, {}).get(k, 0) > 0}
        if d:
            delta[lever] = d
    return delta, sorted((after or {}).get("dead") or {})


def _write(path, rep):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, sort_keys=True, default=str)


if __name__ == "__main__":
    import faulthandler, signal  # `kill -USR1 <pid>` dumps every thread's Python stack to stderr.

    faulthandler.register(signal.SIGUSR1, all_threads=True)
    sys.exit(main())
