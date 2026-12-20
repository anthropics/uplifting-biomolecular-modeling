"""Log lines and exit codes for esmfold2_opt."""

from __future__ import annotations

import os
import sys

TAG = "esmfold2-opt"
PREFIX = f"[{TAG}]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = 0, 1, 2, 3
N_GPU = {"P": 1}  # The --n_gpu value for this process, 1 unless the CLI sets it.


def set_n_gpu(p: int) -> int:
    N_GPU["P"] = int(p)
    return N_GPU["P"]


def n_gpu_fields(p: int | None = None) -> str:
    from .tp import active_fields

    return active_fields(N_GPU["P"] if p is None else int(p))


OPT_KEY_WORDS = (
    "capture", "replay", "fallback", "oom", "miss", "hit", "generation", "clears", "pops", "reset", "evict", "cache",
    "verify_n", "budget", "eager", "launches",
)


def _join(items) -> str:
    if not items:
        return "none"
    return ",".join(str(x) for x in items)


def gpu_label(gpu) -> str:
    if isinstance(gpu, dict):
        name = gpu.get("name")
        sm = gpu.get("sm")
        if not name:
            return "none"
        if sm in (None, ""):
            return str(name)
        sm = str(sm)
        return f"{name}({sm})" if sm.startswith("sm") else f"{name}(sm{sm})"
    return str(gpu) if gpu else "none"


def partial_phrase(rep: dict) -> str:
    g = rep.get("gpu") or {}
    return (
        f"(partial on {g.get('name')}, compute capability {g.get('cc')}, kernel optimizations unavailable: "
        f"{', '.join(rep.get('levers_unavailable') or rep.get('levers_fallback') or [])})"
    )


def verdict(rc: int, rep: dict | None, incomplete: str | None = None) -> dict:
    """Return the exit code and details of a run.

    An `rc` of 0 becomes EXIT_FAIL if outputs are missing, else EXIT_NOT_ACTIVE if a required
    optimization failed to apply.
    """
    rep = rep or {}
    partial = list(rep.get("partial") or [])
    code = int(rc)
    refused = False
    if code == EXIT_OK and incomplete:
        code = EXIT_FAIL
    elif code == EXIT_OK and partial:
        code, refused = EXIT_NOT_ACTIVE, True
    return {
        "exit_code": code,
        "partial": partial,
        "gated": list(rep.get("gated") or []),
        "incomplete": incomplete,
        "refused_partial": refused,
    }


PARTIAL_REFUSED = (
    "{prefix} NOT ACTIVE: some optimizations required by this mode could not be enabled on this "
    "GPU: {detail}. Exit code " + str(EXIT_NOT_ACTIVE)
)


def partial_detail(v: dict, reasons: dict | None = None) -> str:
    why = "; ".join(f"{n}: {(reasons or {}).get(n) or 'no reason recorded'}" for n in v["partial"])
    return f"levers={_join(v['partial'])} ({why})"


def partial_line(v: dict, reasons: dict | None = None) -> str | None:
    """Return the NOT ACTIVE line for a rejected partial activation, or None."""
    if not v["partial"] or not v.get("refused_partial"):
        return None
    return PARTIAL_REFUSED.format(prefix=PREFIX, detail=partial_detail(v, reasons))


def attn_words(st: dict, forward: bool | None = None) -> str:
    from .attn import words

    return words(st, forward=forward)


def _versions(rep: dict) -> str:
    up = rep.get("upstream") or {}
    return f"esm={up.get('esm')} transformers={up.get('transformers')}"


def not_active_line(reason: str) -> str:
    return f"{PREFIX} NOT ACTIVE: {reason}"


COMPILE_WORD = "compile=n/a"  # No mode adds torch.compile.


def graph_words(rep: dict | None) -> str:
    """Return the compile and CUDA graph budget fields of the activation line."""
    eff = (rep or {}).get("effective") or {}
    out = " " + COMPILE_WORD
    out += f" graph_lru_sampler={eff['graph_lru_sampler']}" if "graph_lru_sampler" in eff else ""
    if str(eff.get("graph_capture", 1)) == "0":
        out += " graph_capture=off"
    elif "graph_budget_tokens_trunk_effective" in eff:
        # Token budgets for trunk/encoder/sampler graphs, 0 means no cap.
        out += " graph_budgets={}/{}/{}".format(
            *(eff[f"graph_budget_tokens_{s}_effective"] for s in ("trunk", "encoder", "sampler"))
        )
    return out


def route_word(rep) -> str:
    """Return the not_for_route field for multi-GPU runs, or ''."""
    if int((rep or {}).get("n_gpu") or N_GPU["P"] or 1) <= 1:
        return ""
    return " not_for_route=" + (",".join((rep or {}).get("levers_not_for_route") or {}) or "none")


def class_word(rep: dict | None) -> str:
    """Return the not_for_class field, or '' if no optimization was dropped by GPU class."""
    off = (rep or {}).get("levers_not_for_class") or {}
    return (" not_for_class=" + ",".join(off)) if off else ""


def ablate_word(rep: dict | None) -> str:
    """Return the ablate field, or '' if nothing was ablated."""
    toks = (rep or {}).get("ablate_tokens") or []
    return (" ablate=" + ",".join(str(t) for t in toks)) if toks else ""


def activation_line(rep: dict | None) -> str:
    rep = rep or {}
    mode, variant = rep.get("mode"), rep.get("variant")
    head = f"mode={mode} variant={variant}" + (f" line={rep['line']}" if rep.get("line") else "")
    if rep.get("active"):
        axis = n_gpu_fields(rep.get("n_gpu"))
        levers = rep.get("levers_applied") if rep.get("applied") == "configured" else rep.get("levers_planned")
        line = (
            f"{PREFIX} ACTIVE {head} server_mode={rep.get('server_line')} {_versions(rep)} "
            f"gpu={gpu_label(rep.get('gpu'))} {axis} levers={_join(levers)} "
            f"fallbacks={_join(rep.get('levers_fallback'))} applied={rep.get('applied')}{ablate_word(rep)}"
        )
        if rep.get("attn"):
            line += " " + attn_words(rep["attn"], forward=False)
        if rep.get("partial"):
            line += " " + partial_phrase(rep)
        return line + graph_words(rep)
    reason = rep.get("reason") or "no reason given by esmfold2_opt.enable()"
    if rep.get("dry_run") and rep.get("server_mode"):
        tg = rep.get("target_gpu")
        axis = n_gpu_fields(rep.get("n_gpu"))
        return (
            f"{PREFIX} DRY-RUN {head} server_mode={rep.get('server_line')} {_versions(rep)} "
            f"gpu={gpu_label(rep.get('gpu'))} {axis}"
            + (f" target_gpu={tg}" if tg else "")
            + f" levers={_join(rep.get('levers_planned'))} "
            f"not_for_variant={_join(rep.get('levers_not_for_variant'))}{class_word(rep)}"
            f"{route_word(rep)}{ablate_word(rep)}"
            + f" kernel_key={rep.get('kernel_key') or 'unknown'} env_vars={len(rep.get('env') or {})}"
            + (f" {rep['attn_metadata']}" if rep.get("attn_metadata") else "" + graph_words(rep))
            + (f" would_refuse={rep['would_refuse']!r}" if rep.get("would_refuse") else "")
            + (" notes=" + "; ".join(rep["notes"]) if rep.get("notes") else "")
        )
    return f"{PREFIX} NOT ACTIVE: {reason}" + (f" ({head})" if mode else "")


def _seed_word(seed):
    return "none" if seed is None else int(seed)


def fold_line(name: str, seed: int, n_samples: int, wall_s: float) -> str:
    return f"{PREFIX} fold {name} s{_seed_word(seed)} samples={int(n_samples)} {float(wall_s):.2f}s"


def done_line(n_predictions: int, n_items: int, out_dir: str) -> str:
    return f"{PREFIX} DONE predictions={int(n_predictions)} items={int(n_items)} out_dir={out_dir}"


def ready_line(variant, t_load_s: float) -> str:
    return f"{PREFIX} ready variant={variant} t={float(t_load_s):.2f}"


def applied_line(rep: dict, rec: dict) -> str:
    sub = ",".join(f"{a}->{b}" for a, b in (rec.get("levers_substituted") or {}).items())
    line = (
        f"{PREFIX} APPLIED model#{rec.get('model_index')} "
        f"{('msa_encoder' if rec.get('has_msa_encoder') else 'no_msa_encoder')} mode={rep.get('mode')} "
        f"variant={rep.get('variant')} server_mode={rep.get('server_line')} levers={_join(rec.get('levers_applied'))} "
        f"fallbacks={_join(rec.get('levers_fallback'))} substituted={sub or 'none'} "
        f"not_for_variant={_join(rec.get('levers_not_for_variant'))}{class_word(rep)}"
        f"{route_word(rep)}{ablate_word(rep)}"
    )
    if rec.get("attn"):
        line += " " + attn_words(rec["attn"], forward=True)
    if rec.get("levers_fallback"):
        line += " " + partial_phrase(dict(rep, levers_unavailable=rec["levers_fallback"]))
    return line


def _slug(text) -> str:
    """Replace whitespace with '_'."""
    import re as _re

    return _re.sub(r"\s+", "_", str(text).strip()) or "none"


def lever_lines(rep: dict, rec: dict, include_deferred: bool = True) -> list:
    """Return per-optimization status lines with state and reason."""
    from opt_core import arch
    from opt_core.report import lever_line
    from . import cards
    from .registry import LEVERS, STRATEGY

    g = rep.get("gpu") or {}
    sm = arch.sm_of(g.get("cc") or g.get("sm")) or arch.current_sm()[0]
    applied = set(rec.get("levers_applied") or ())
    fallback = set(rec.get("levers_fallback") or ())
    substituted = dict(rec.get("levers_substituted") or {})
    not_for_variant = set(rec.get("levers_not_for_variant") or ())
    out_of_scope = dict(rec.get("levers_out_of_scope") or {})
    ablated = set(rep.get("ablate") or ())
    dropped = set(rep.get("levers_dropped") or ())
    off_route = dict(rep.get("levers_not_for_route") or {})
    off_class = dict(rep.get("levers_not_for_class") or {})
    deferred = set(rec.get("levers_deferred") or ())
    from .registry import class_word as _class_word

    why = dict(rec.get("fallback_reasons") or {})
    planned = set(rep.get("levers_planned") or ())
    from .registry import FIELD_RC as _FIELD_RC

    out = []
    for name, lv in LEVERS.items():
        if lv.field == _FIELD_RC and name not in (planned | ablated | deferred | applied | fallback):
            continue  # Omit row-chunking optimizations that this run did not plan or use.
        if name in applied:
            state, reason = "on", None
        elif name in substituted:
            state, reason = "skipped", f"substituted_by:{substituted[name]}"
        elif name in fallback:
            state, reason = "skipped", "fallback:" + _slug(why.get(name) or "not recorded after configure()")
        elif name in out_of_scope:
            state, reason = "skipped", "guard:" + _slug(out_of_scope[name])
        elif name in not_for_variant:
            state, reason = "skipped", f"not_for_variant:{rep.get('variant')}"
        elif name in off_route:
            state, reason = "skipped", f"not_for_route:n_gpu={rep.get('n_gpu') or N_GPU['P']}:{_slug(off_route[name])}"
        elif name in off_class:
            state, reason = "skipped", f"not_for_class:{_class_word(rep.get('class_cc'))}:{_slug(off_class[name])}"
        elif name in deferred:
            if not include_deferred:
                continue
            state, reason = "skipped", "deferred:rowpair.install_rank"
        elif name in ablated:
            state, reason = "off", "ablated"
        elif name in dropped:
            state, reason = "off", f"dropped_by_line:{rep.get('line') or rep.get('mode')}"
        else:
            state, reason = "off", None
        fields = cards.words_for(name, sm)
        if state == "on":
            fields.update(lever_evidence(name))
        out.append(
            lever_line(
                TAG,
                name,
                state,
                reason=reason,
                impl=lv.kit_file,
                origin="kit",
                strategy=STRATEGY.get(name, "LOCAL.unfiled"),
                mode=rep.get("mode"),
                variant=rep.get("variant"),
                model=rec.get("model_index"),
                tier_vs_stock=lv.tier_vs_stock,
                **fields,
            )
        )
    return out


def lever_evidence(name: str) -> dict:
    """Return k=v fields from an enabled optimization's module state."""
    ev = {}
    try:
        if name in ("t15", "t15msa", "xtr"):
            m = sys.modules.get("ef2_pair_v2")
            if m is not None and hasattr(m, "bind_words"):
                ev.update({k: _slug(v) for k, v in m.bind_words().items()})
        elif name == "af":
            m = sys.modules.get("ef2_atom")
            ev["gemm"] = str((getattr(m, "_CFG", {}) or {}).get("gemm")) if m else "unknown"
        elif name in ("ro", "kd", "dit"):
            m = sys.modules.get("ef2_dit")
            if m is not None:
                sc = (m.lever_scope(name) if hasattr(m, "lever_scope") else getattr(m, "SCOPE", {})) or {}
                ev["scope"] = f"nds{sc.get('num_diffusion_samples')}_batch{sc.get('batch')}"
                if name == "dit":
                    ev.update({k: _slug(v) for k, v in m.knobs().items()})
                if name == "ro":
                    ev["kabsch"] = str((getattr(m, "_CFG", {}) or {}).get("kabsch"))
        elif name == "glue":
            m = sys.modules.get("ef2_hoist")
            ev["sigmoid_check"] = m.sigmoid_check_word() if m else "unknown"
        elif name == "rg":
            m = sys.modules.get("ef2_opt")
            ev["max_tokens"] = int(getattr(getattr(m, "CFG", None), "recycle_graph_max_tokens", 0)) if m else 0
            ev["engages"] = "per_shape"
        elif name == "mh":
            ev["engages"] = "per_fold"
        elif name == "xte":
            m = sys.modules.get("ef2_xte")
            if m is not None:
                ev.update({k: _slug(v) for k, v in m.evidence().items()})
        elif name in ("injrows", "confrows", "confbf16", "pdeskip", "confmem", "biasfree", "zbf16"):
            m = sys.modules.get("esmfold2_opt.rowchunk.install")
            if m is not None:
                ev.update({k: _slug(v) for k, v in m.evidence(name).items()})
        elif name == "xln":
            m = sys.modules.get("ef2_xln")
            if m is not None:
                ev.update({k: _slug(v) for k, v in m.evidence().items()})
        elif name == "t16":
            m = sys.modules.get("ef2_transition_cute")
            if m is not None:
                ev.update({k: _slug(v) for k, v in m.kernel_evidence().items()})
        elif name == "tx":
            w4 = sys.modules.get("ef2_w4")
            st = (w4.describe() or {}).get("tx_state") if w4 is not None else None
            if st:
                rows = sorted((st.get("rows") or {}).items())
                ev["word"] = _slug(st.get("word"))
                ev["row"] = _slug("+".join(r for r, _ in rows) or st.get("row") or "upstream")
                ev["cell"] = _slug(st.get("cell"))
                ev["stack"] = _slug(st.get("stack"))
                ev["abi"] = _slug(st.get("abi"))
                ev["cc"] = _slug(st.get("cc"))
                if st.get("prefer_rule"):
                    ev["prefer"] = _slug(st.get("prefer_rule"))
                ev["refused"] = _slug(
                    ",".join(f"{k}:{v}" for k, v in sorted((st.get("refused") or {}).items())) or "none"
                )
                ev["stock_classes"] = int(st.get("stock_classes") or 0)
                if not st.get("on") and st.get("why"):
                    ev["why"] = _slug(st.get("why"))
    except Exception as e:  # noqa: BLE001
        ev["evidence_error"] = _slug(repr(e))[:80]
    return {k: v for k, v in ev.items() if v is not None}


def log_activation(rep: dict | None, stream=None) -> str:
    line = activation_line(rep)
    if not (rep or {}).get("logged"):
        if (
            not (rep or {}).get("active")
            or rep.get("partial")
            or "atom_attn=sdpa" in line
            or "esmc_mlp=torch" in line
            or "esmc_rope=torch" in line
            or rep.get("ablate_tokens")
            or os.environ.get("MODEL_OPT_VERBOSE") == "1"
        ):
            print(line, file=stream or sys.stderr, flush=True)
    return line


def _counters(mod, attr: str):
    m = sys.modules.get(mod)
    if m is None:
        return None
    v = getattr(m, attr, None)
    try:
        d = v() if callable(v) else v
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}
    return dict(d) if isinstance(d, dict) else None


def memory_stats() -> dict | None:
    out = {}
    opt = _counters("ef2_opt", "stats")
    if opt is not None:
        out["ef2_opt"] = {k: v for k, v in opt.items() if any(w in str(k) for w in OPT_KEY_WORDS)} or opt
        inv = _counters("ef2_opt", "invariant_report")
        if inv is not None:
            out["graph_invariant"] = inv
    w4 = _counters("ef2_w4", "stats")
    if w4 is not None:
        out["ef2_w4"] = {k: v for k, v in w4.items() if k not in ("probe",)}
    msa = _counters("ef2_msa", "STATS")
    if msa is not None:
        out["ef2_msa"] = msa
    mk = _counters("ef2_mk_sampler", "stats")
    if mk is not None:
        out["ef2_mk_sampler"] = mk
    xl = _counters("ef2_xl", "stats")
    if xl is not None:
        out["ef2_xl"] = xl
    for mod in LEVER_MODULES_V2:
        d = _counters(mod, "stats")
        if d is not None:
            out[mod] = d
    rc = _counters("esmfold2_opt.rowchunk.install", "counters")
    if rc is not None:
        out["rowchunk"] = rc
    return out or None


LEVER_MODULES_V2 = (
    "ef2_atom", "ef2_feats", "ef2_msa_v2", "ef2_pair_v2", "ef2_transition_cute", "ef2_xte",
    "ef2_hoist", "ef2_xln", "ef2_dit",
)


CACHE_KEYS = ("feature_cache_hits", "feature_cache_stores", "esmc_cache_hits", "esmc_cache_stores")
ENV_CACHE_SCOPE = "ESMFOLD2_OPT_CACHE_SCOPE"
CACHE_SCOPES = ("global", "input")


def cache_scope(environ=None) -> str:
    """Return the cache scope from ESMFOLD2_OPT_CACHE_SCOPE, `input` (default) or `global`."""
    environ = os.environ if environ is None else environ
    w = (environ.get(ENV_CACHE_SCOPE) or "input").strip().lower()
    if w not in CACHE_SCOPES:
        raise ValueError(
            f"Invalid {ENV_CACHE_SCOPE} value {environ.get(ENV_CACHE_SCOPE)!r}, expected one of "
            f"{'|'.join(CACHE_SCOPES)}"
        )
    return w


def cache_counts() -> dict | None:
    m = sys.modules.get("ef2_opt")
    st = getattr(m, "STATS", None) if m is not None else None
    if st is None:
        return None
    return {k: int(st.get(k, 0)) for k in CACHE_KEYS}


def cache_clear() -> bool:
    """Clear the feature, ESM-C and ef2_msa_v2 caches, or return False if ef2_opt isn't loaded."""
    m = sys.modules.get("ef2_opt")
    if m is None:
        return False
    for name in ("_FEATURE_CACHE", "_ESMC_CACHE"):
        c = getattr(m, name, None)
        if c is not None:
            c.clear()
    mh = sys.modules.get("ef2_msa_v2")
    if mh is not None and callable(getattr(mh, "mh_clear", None)):
        mh.mh_clear()
    return True


def graphs_held() -> int:
    """Return how many captured CUDA graphs ef2_opt holds."""
    m = sys.modules.get("ef2_opt")
    if m is None:
        return 0
    n = sum(len(getattr(x, "_ef2opt_graphs", None) or ()) for x in list(getattr(m, "_GRAPHED_MODULES", None) or ()))
    n += sum(
        len(getattr(x, "_ef2opt_step_graphs", None) or ()) for x in list(getattr(m, "_GRAPHED_SAMPLERS", None) or ())
    )
    return n


def graphs_clear(reason: str = "new_input") -> int:
    """Release the captured CUDA graphs and return how many were held."""
    m = sys.modules.get("ef2_opt")
    n = graphs_held()
    # A large input can leave sampler graphs and static buffers that graphs_held() doesn't count.
    if n == 0 and "ef2_dit" in sys.modules and getattr(sys.modules.get("ef2_atom"), "_STATIC", None):
        sys.modules["ef2_dit"]._drop_rolls()
        sys.modules["ef2_atom"].clear_static()
    if m is None or n == 0 or not callable(getattr(m, "clear_graphs", None)):
        return 0
    m.clear_graphs(reason=reason)
    return n


def graphs_line(item_id, released: int) -> str:
    return (
        f"{PREFIX} GRAPHS item={item_id} released={int(released)} reason=new_input (released the CUDA graphs "
        "captured for the previous input)"
    )


# State of the CUDA graphs captured for the current token count, MSA depth and sample count.
GENERATION = {
    "sig": None,
    "atoms": [],
    "reuse": 0,
    "rebuild": 0,
    "armed": None,
    "decided": None,
    "base_alloc": None,
    "prologue_seen": False,
    "prologue_need": {},
    "headroom_events": [],
    "headroom_budget": None,
}

# Captured graphs are released if a new input's prologue (the eager work before the recycle loop)
# won't fit in free memory.
HEADROOM_MARGIN_FRAC = 0.03  # Safety margin, as a fraction of total device memory.
HEADROOM_MARGIN_MIN = 512 * 2**20  # Minimum margin in bytes.


def _cuda_mem():
    """Return (free, total, allocated, max_allocated) in bytes, or None without CUDA."""
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None) if torch is not None else None
    try:
        if cuda is None or not cuda.is_available():
            return None
        free, total = cuda.mem_get_info()
        return int(free), int(total), int(cuda.memory_allocated()), int(cuda.max_memory_allocated())
    except Exception:  # noqa: BLE001
        return None


def headroom_fold_begin() -> None:
    m = _cuda_mem()
    GENERATION["base_alloc"] = None if m is None else (m[2], m[3])
    GENERATION["prologue_seen"] = False


def headroom_probe() -> None:
    """Record the prologue's peak memory for the current input shape."""
    if GENERATION["prologue_seen"] or GENERATION["base_alloc"] is None or GENERATION["sig"] is None:
        GENERATION["prologue_seen"] = True
        return
    GENERATION["prologue_seen"] = True
    m = _cuda_mem()
    if m is None:
        return
    base, peak0 = GENERATION["base_alloc"]
    peak = m[3]
    if peak <= peak0:  # The peak predates this fold, so it says nothing about the prologue.
        return
    key = (GENERATION["sig"][0], GENERATION["sig"][2], GENERATION["sig"][3])
    need = max(0, peak - base)
    if need > GENERATION["prologue_need"].get(key, 0):
        GENERATION["prologue_need"][key] = need


def headroom_check(sig: tuple):
    """Return a dict of byte counts if the prologue plus margin exceeds free memory, else None."""
    key = (sig[0], sig[2], sig[3])
    need = GENERATION["prologue_need"].get(key)
    m = _cuda_mem()
    if need is None or m is None:
        return None
    free, total = m[0], m[1]
    margin = max(HEADROOM_MARGIN_MIN, int(HEADROOM_MARGIN_FRAC * total))
    if need + margin <= free:
        return None
    return {"need": need, "free": free, "total": total, "margin": margin}


def headroom_apply(sig: tuple, verdict: dict) -> int:
    """Release captured graphs and lower the global graph budget below this token count."""
    tok = int(sig[0])
    released = graphs_clear(reason="headroom")
    m = sys.modules.get("ef2_opt")
    cfg = getattr(m, "CFG", None)
    budget = tok - 1
    try:
        cur = int(getattr(cfg, "graph_budget_tokens", 0) or 0)
    except (TypeError, ValueError):
        cur = 0
    if cfg is not None and (cur <= 0 or budget < cur):
        try:
            cfg.graph_budget_tokens = budget
        except Exception:  # noqa: BLE001
            pass
    else:
        budget = cur if cur > 0 else budget
    GENERATION["headroom_budget"] = budget
    GENERATION["headroom_events"].append(dict(tok=tok, released=released, budget=budget, **verdict))
    return released


def headroom_line(item_id, released: int, ev: dict) -> str:
    g = float(2**30)
    return (
        f"{PREFIX} GRAPHS item={item_id} released={int(released)} reason=headroom need_gib={ev['need'] / g:.2f} "
        f"free_gib={ev['free'] / g:.2f} budget_tokens={int(ev['budget'])} (the steps before the trunk used "
        f"{ev['need'] / g:.2f} GiB on the first prediction of this size, and the CUDA graphs leave "
        f"{ev['free'] / g:.2f} GiB free. Released the graphs to make room. Inputs of {int(ev['budget']) + 1} tokens "
        "or more now run without CUDA graph capture)"
    )


def _dim(t, axis: int) -> int:
    shape = getattr(t, "shape", None)
    return int(shape[axis]) if shape is not None and len(shape) >= abs(axis) else 0


# Upstream's per-recycle MSA subsampling defaults, as in ESMFold2Model.forward(msa_max_depth=1024,
# msa_subsample_at_inference=True).
MSA_MAX_DEPTH_DEFAULT = 1024
MSA_SUBSAMPLE_DEFAULT = True


def msa_rows(kwargs: dict) -> int:
    """Return the MSA rows per recycle after maybe_subsample_msa, or 0 without an MSA."""
    msa = kwargs.get("msa")
    if msa is None:
        return 0
    depth = _dim(msa, -2)
    max_depth = kwargs.get("msa_max_depth", MSA_MAX_DEPTH_DEFAULT)
    enabled = kwargs.get("msa_subsample_at_inference", MSA_SUBSAMPLE_DEFAULT)
    if enabled and max_depth is not None and depth > 1 and depth > int(max_depth):
        return int(max_depth)
    return depth


def shape_signature(kwargs: dict) -> tuple | None:
    """Return (tokens, atoms, MSA rows, diffusion samples) for a model call.

    Returns None if the call has no token mask.
    """
    tm = kwargs.get("token_attention_mask")
    if getattr(tm, "shape", None) is None:
        return None
    return (
        _dim(tm, -1),
        _dim(kwargs.get("atom_attention_mask"), -1),
        msa_rows(kwargs),
        int(kwargs.get("num_diffusion_samples") or 1),
    )


def signature_word(sig: tuple) -> str:
    tok, atom, msa, nds = sig
    return f"tok:{tok},atom:{atom},msa:{msa},nds:{nds}"


def sampler_budget() -> int:
    m = sys.modules.get("ef2_opt")
    try:
        return max(1, int(getattr(getattr(m, "CFG", None), "lru_sampler", 8)))
    except (TypeError, ValueError):
        return 8


def sampler_graphs_held() -> int:
    m = sys.modules.get("ef2_opt")
    if m is None:
        return 0
    return sum(
        len(getattr(x, "_ef2opt_step_graphs", None) or ()) for x in list(getattr(m, "_GRAPHED_SAMPLERS", None) or ())
    )


def graphgen_arm(item_id) -> None:
    GENERATION["armed"] = item_id


def graphgen_decide(sig: tuple) -> tuple:
    """Decide whether to reuse or rebuild the captured CUDA graphs for shape `sig`.

    Returns (decision, number of graphs released).
    """
    tok, atom, msa, nds = sig
    live = GENERATION["sig"]
    key = (tok, msa, nds)
    if live is not None and (live[0], live[2], live[3]) == key:
        if True:
            verdict = headroom_check(sig) if graphs_held() > 0 else None
            if verdict is not None:
                released = headroom_apply(sig, verdict)
                GENERATION["sig"] = sig
                GENERATION["atoms"] = [atom]
                GENERATION["rebuild"] += 1
                return "headroom", released
            if atom not in GENERATION["atoms"]:
                GENERATION["atoms"].append(atom)
            GENERATION["sig"] = sig
            GENERATION["reuse"] += 1
            return "reuse", 0
    released = graphs_clear() if live is not None else 0
    GENERATION["sig"] = sig
    GENERATION["atoms"] = [atom]
    GENERATION["rebuild"] += 1
    return "rebuild", released


def graphgen_line(item_id, sig: tuple) -> str:
    return (
        f"{PREFIX} GRAPHGEN item={item_id} reuse={GENERATION['reuse']} rebuild={GENERATION['rebuild']} "
        f"shape={signature_word(sig)}"
    )


def graphgen_observe(kwargs: dict) -> list:
    """Reuse or release captured graphs for one model call, and return the log lines."""
    if sys.modules.get("ef2_opt") is None or cache_scope() != "input":
        return []
    sig = shape_signature(kwargs)
    if sig is None:
        return []
    item = GENERATION["armed"] if GENERATION["armed"] is not None else GENERATION["decided"]
    first_call = GENERATION["armed"] is not None
    headroom_fold_begin()
    if not first_call and sig == GENERATION["sig"]:
        return []
    n_ev = len(GENERATION["headroom_events"])
    decision, released = graphgen_decide(sig)
    GENERATION["armed"], GENERATION["decided"] = None, item
    if decision == "headroom" and len(GENERATION["headroom_events"]) > n_ev:
        lines = [headroom_line(item, released, GENERATION["headroom_events"][-1])]
    else:
        lines = [graphs_line(item, released)] if released else []
    lines.append(graphgen_line(item, sig))
    return lines


def release_before_large_inputs(model) -> None:
    """Register a hook that frees captured CUDA graphs as large input shapes accumulate."""
    large = set()

    def hook(module, args, kwargs):
        sig, m = shape_signature(kwargs), sys.modules.get("ef2_opt")
        if sig and m and sig not in large and 0 < m._site_budget("trunk_") < sig[0]:
            # Clearing also frees smaller inputs' graphs, which take time to record again.
            if len(large) >= (4 if graphs_held() else 1):
                graphs_clear()
                large.clear()
            large.add(sig)

    if hasattr(model, "register_forward_pre_hook"):
        model.register_forward_pre_hook(hook, with_kwargs=True)


def graphgen_install(model):
    """Register forward pre-hooks for graph reuse decisions and headroom probes."""
    reg = getattr(model, "register_forward_pre_hook", None)
    if not callable(reg):
        return None

    def _hook(module, args, kwargs):
        for line in graphgen_observe(kwargs):
            if "reason=headroom" in line or os.environ.get("MODEL_OPT_VERBOSE") == "1":
                sys.stderr.write(line + "\n")
        sys.stderr.flush()
        return None

    handles = [reg(_hook, with_kwargs=True)]
    for name in HEADROOM_PROBE_MODULES:
        sub = getattr(model, name, None)
        sreg = getattr(sub, "register_forward_pre_hook", None)
        if callable(sreg):
            handles.append(sreg(lambda _m, _a: headroom_probe()))
    return _Handles(handles)


HEADROOM_PROBE_MODULES = ("lm_encoder", "msa_encoder", "folding_trunk")


class _Handles:
    def __init__(self, handles):
        self.handles = list(handles)

    def remove(self):
        for h in self.handles:
            try:
                h.remove()
            except Exception:  # noqa: BLE001
                pass
        self.handles = []


def cache_line(item_id, seed: int, before: dict | None, after: dict | None) -> str:
    if before is None or after is None:
        return f"{PREFIX} CACHE item={item_id} seed={_seed_word(seed)} window=fold caches=absent"
    d = " ".join(f"{k}={int(after.get(k, 0)) - int(before.get(k, 0))}" for k in CACHE_KEYS)
    return f"{PREFIX} CACHE item={item_id} seed={_seed_word(seed)} window=fold {d} scope={cache_scope()}"


LEVERFOLD_KEYS = {
    "ef2_msa_v2": ("mh_fills", "mh_hits", "mh_subsample_rows", "m15_fallthrough", "m16_fallthrough", "m17_fallthrough"),
    "ef2_opt": (
        "recycle_graph_captures",
        "recycle_graph_replays",
        "recycle_eager",
        "loop_static_calls",
        "graph_budget_eager_recycle",
        "sampler_graph_captures",
        "sampler_graph_clears_lru",
    ),
    "ef2_dit": (
        "rollout_folds", "rollout_fallback", "roll_captures", "roll_replays", "roll_eager_boundaries", "dit_steps",
        "dit_fallback", "kabsch_device",
    ),
    "ef2_atom": (
        "a2_prefix_folds", "a2_nonprefix_folds", "a5_rowprefix_folds", "a5_nonprefix_folds", "a5_layout_fallbacks",
        "a5_static_reregistered", "a6_sorted_folds", "a6_unsorted_folds",
    ),
    "ef2_hoist": (
        "trimul_calls",
        "trimul_fallthrough",
        "glue_calls",
        "glue_fallthrough",
        "disto_swapped",
        "disto_waits",
    ),
    "ef2_pair_v2": (
        "t15_calls",
        "t15_msa_pair_transition_calls",
        "t15_fallthrough",
        "xtr_calls",
        "xtr_fallthrough",
        "packs",
    ),
    "ef2_transition_cute": (
        "face_calls",
        "face_refused",
        "transition_calls",
        "pair_transition_calls",
        "fallthrough_transition",
        "fallthrough_pair_transition",
    ),
    "ef2_xte": ("xte_calls", "xte_fallthrough"),
    "ef2_w4": ("tx_calls", "tx_refused", "tx_class_stock", "tx_upstream_calls"),
    "ef2_feats": (
        "calls",
        "general_path",
        "fallback_non_ascii",
        "pair_calls",
        "pair_selfcheck_identical",
        "pair_selfcheck_mismatch",
        "pair_fallback",
    ),
}


def leverfold_counts() -> dict | None:
    out = {}
    for mod, keys in LEVERFOLD_KEYS.items():
        m = sys.modules.get(mod)
        if m is None:
            continue
        st = getattr(m, "STATS", None)
        if st is None:
            continue
        for k in keys:
            try:
                out[f"{mod}.{k}"] = int(st.get(k, 0) or 0)
            except (TypeError, ValueError):
                continue
    return out or None


def leverfold_line(item_id, seed, before: dict | None, after: dict | None) -> str | None:
    """Format the LEVERFOLD line of per-fold counter deltas."""
    if before is None and after is None:
        return None
    before, after = before or {}, after or {}
    keys = sorted(set(before) | set(after))
    d = " ".join(f"{k}={int(after.get(k, 0)) - int(before.get(k, 0))}" for k in keys)
    return f"{PREFIX} LEVERFOLD item={item_id} seed={_seed_word(seed)} window=fold {d}"


def tally_fields(stats: dict) -> list[str]:
    out = []
    for mod in ("ef2_opt", "ef2_w4", "ef2_msa", "ef2_mk_sampler", "ef2_xl") + LEVER_MODULES_V2 + ("rowchunk",):
        d = stats.get(mod)
        if isinstance(d, dict):
            items = sorted((str(k), v) for k, v in d.items() if not isinstance(v, (dict, list)))
            out.append(
                f"{mod}={{" + ",".join(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in items) + "}"
            )
    inv = stats.get("graph_invariant")
    if isinstance(inv, dict):
        out.append(
            f"graph_invariant={'ok' if inv.get('ok') else 'VIOLATED'}(pops="
            f"{inv.get('individual_graph_pops')},generations={inv.get('graph_generations')})"
        )
    return out


def exit_tally_line(pid: int | None = None) -> str:
    pid = os.getpid() if pid is None else pid
    stats = memory_stats()
    line = (
        f"{PREFIX} EXIT pid={pid} {n_gpu_fields()} source=memory " + " ".join(tally_fields(stats))
        if stats
        else (
            f"{PREFIX} EXIT pid={pid} {n_gpu_fields()} no optimization counters: the kit's optimization modules were "
            "never loaded in this process"
        )
    )
    try:
        from . import stack

        st = stack.status() or {}
        if st.get("partial") or st.get("levers_fallback"):
            line += f" PARTIAL fallbacks={','.join(st.get('levers_fallback') or []) or 'none'}"
    except Exception:  # noqa: BLE001
        pass
    return line


def register_exit_tally() -> None:
    """Register the EXIT counter line to print at interpreter exit in verbose mode."""
    from opt_core.report import register_exit_tally as _register

    _register(TAG, exit_tally_line, verbose_only=True)
