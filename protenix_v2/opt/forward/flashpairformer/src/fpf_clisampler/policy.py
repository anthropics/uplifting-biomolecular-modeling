"""Choose the diffusion sampler's code path for each item from its projected memory peak."""

from __future__ import annotations
import os, sys, time
from typing import Optional
from collections import namedtuple
import torch

POLICY_VERSION = "3"
ADMIT_MODEL = {  # Memory model in GiB. The *_n2 coefficients multiply the squared token count.
    "hoist_static_n2": 3.5e-6,
    "hoist_trans_n2": 2.0e-7,
    "hoist_trans_hi_n2": 1.0e-6,
    "dit_maxtok": 2560,  # Token count above which hoist_trans_hi_n2 applies.
    "hoist_atom": 0.0,
    "graph_n2": 6.2e-6,
    "tstock_n2": 3.2e-6,
    # Above conf_alltok tokens, upstream's confidence head saves memory by offloading PAE and PDE.
    "conf_n2": 5.35e-6,
    "conf_hi_n2": 2.9e-6,
    "conf_alltok": 2000,
    "slack_gib": 1.0,
    "miss_gib": 0.5,
    "reach_floor_tokens": 1536,  # Must match REACH_FLOOR_TOKENS in sampler_prep.
    "headroom": 0.85,
    "reserve_gib": 1.0,
    "n_sample_fit": 5,
}
ROUTES = ("graph", "hoist_eager", "stock")
ADMIT_VALUES, RELEASE_VALUES, FLAG_VALUES = ("", "item", "memory"), ("", "item", "reach"), ("", "0", "1")
WORDS = {
    "admit": (os.environ.get("PTX_SAMPLER_ADMIT", "") or "").strip().lower(),
    "release": (os.environ.get("PTX_SAMPLER_RELEASE", "") or "").strip().lower(),
    "hoist_eager": os.environ.get("PTX_SAMPLER_HOIST_EAGER", "0") not in ("", "0"),
}
for _k, _env, _vals in (
    ("admit", "PTX_SAMPLER_ADMIT", ADMIT_VALUES),
    ("release", "PTX_SAMPLER_RELEASE", RELEASE_VALUES),
):
    if WORDS[_k] not in _vals:
        raise ValueError(
            f"invalid {_env} value {os.environ.get(_env)!r}, expected one of {'|'.join(v or 'unset' for v in _vals)}"
        )
if os.environ.get("PTX_SAMPLER_HOIST_EAGER", "0") not in FLAG_VALUES:
    raise ValueError(f"PTX_SAMPLER_HOIST_EAGER must be 0 or 1, got {os.environ.get('PTX_SAMPLER_HOIST_EAGER')!r}")
ST = {
    "installed": False,
    "verdicts": {"graph": 0, "hoist_eager": 0, "stock": 0},
    "releases": 0,
    "released_gib": 0.0,
    "misses": 0,
    "items": [],
}
Admission = namedtuple("Admission", "route limit_gib projected_gib why terms")


def _say(msg):
    print(f"[fpf_clisampler] {msg}", file=sys.stderr, flush=True)


def active() -> bool:
    return WORDS["admit"] in ("item", "memory") or WORDS["release"] in ("item", "reach") or WORDS["hoist_eager"]


def words() -> str:
    """Return the policy settings for log lines."""
    return (
        f"admit={WORDS['admit'] or 'cap'} release={WORDS['release'] or 'retain'} "
        f"hoist_eager={int(WORDS['hoist_eager'])}"
    )


def project(n_tok: int, n_atom: int, allocated_gib: float, n_sample: int = 5, m=ADMIT_MODEL) -> dict:
    """Project the sampler's peak memory in GiB for each code path.

    `n_sample` is only recorded, as the constants assume 5 samples.
    """
    n2 = float(n_tok) * float(n_tok)
    Hs = m["hoist_static_n2"] * n2
    Ht = (m["hoist_trans_n2"] if n_tok <= m["dit_maxtok"] else m["hoist_trans_hi_n2"]) * n2
    H = Hs + Ht + m["hoist_atom"] * n_atom
    Gx = m["graph_n2"] * n2
    T = m["tstock_n2"] * n2
    Cx = (m["conf_n2"] if n_tok <= m["conf_alltok"] else m["conf_hi_n2"]) * n2
    return {
        "graph": allocated_gib + H + Gx,
        "hoist_eager": allocated_gib + H,
        "stock": allocated_gib + T,
        "need_hoist": H,
        "hoist_statics": Hs,
        "hoist_transient": Ht,
        "graph_extra": Gx,
        "stock_transient": T,
        "conf_extra": Cx,
        "conf_proj": allocated_gib + Cx,
        "allocated": allocated_gib,
        "n_sample": n_sample,
    }


def limit(word: str, *, n_tok: int, allocated_gib: float, trunk_peak_gib: float, total_gib: float, m=ADMIT_MODEL):
    """Return the sampler's memory limit in GiB and a string explaining it."""
    if word == "memory":
        return m["headroom"] * total_gib - m[
            "reserve_gib"
        ], f"{m['headroom']:.2f} x GPU memory {total_gib:.1f} - reserve {m['reserve_gib']:.1f}"
    if word == "item":
        p = project(n_tok, 0, allocated_gib, m=m)
        ref = max(trunk_peak_gib, p["conf_proj"], p["stock"])
        return ref + m["slack_gib"], (
            f"peak without sampler optimizations {ref:.1f} = max(trunk {trunk_peak_gib:.1f}, projected confidence head "
            f"{p['conf_proj']:.1f}, projected original sampler {p['stock']:.1f}) + margin {m['slack_gib']:.1f}"
        )
    raise ValueError(f"invalid admission rule {word!r}, expected item or memory")


def admit(
    *,
    n_tok: int,
    n_atom: int,
    allocated_gib: float,
    trunk_peak_gib: float,
    total_gib: float,
    word=None,
    candidates=ROUTES,
    graph_cap: int = 0,
    graph_peak_gib=None,
    hoist_bound: bool = True,
    n_sample: int = 5,
    say: bool = True,
    m=ADMIT_MODEL,
) -> Admission:
    """Choose the sampler's code path for one item.

    `candidates` lists code paths in order of preference.
    """
    word = WORDS["admit"] if word is None else word
    t = project(n_tok, n_atom, allocated_gib, n_sample, m)
    if graph_peak_gib is not None:
        t["graph"] = float(graph_peak_gib)
        t["graph_from_caller"] = True
    t["trunk_peak"] = trunk_peak_gib
    t["total"] = total_gib
    t["word"] = word
    t["n_tok"] = int(n_tok)
    t["n_atom"] = int(n_atom)
    cands = [c for c in candidates if c in ROUTES]
    if not (hoist_bound and WORDS["hoist_eager"]):
        cands = [c for c in cands if c != "hoist_eager"]
    cap_ok = not (graph_cap and n_tok > graph_cap)
    if not cap_ok:
        cands = [c for c in cands if c != "graph"]
    gtag = "graph+hoist" + (" (estimate from caller)" if t.get("graph_from_caller") else "")
    if word not in ("item", "memory"):
        t["limit"] = float("nan")
        route = "graph" if "graph" in cands else "stock"
        why = (
            "token limit only (no memory check)"
            if route == "graph"
            else (
                f"size: N_token {n_tok} > PTX_SAMPLER_GRAPH_MAXTOK {graph_cap}"
                if not cap_ok
                else "CUDA graph not available"
            )
            + " (no memory check)"
        )
    else:
        lim, basis = limit(
            word, n_tok=n_tok, allocated_gib=allocated_gib, trunk_peak_gib=trunk_peak_gib, total_gib=total_gib, m=m
        )
        t["limit"] = lim
        route, why = "stock", None
        for c in cands:
            if c == "stock":
                break
            if t[c] <= lim:
                route = c
                why = (
                    f"projected sampler peak with {gtag if c == 'graph' else 'dit_hoist'} {t[c]:.1f} "
                    f"<= {lim:.1f} GiB ({basis})"
                )
                if c == "hoist_eager":
                    why += (
                        f"; {gtag} {t['graph']:.1f} > {lim:.1f}"
                        if ("graph" in cands)
                        else (
                            f"; CUDA graph not used: N_token {n_tok} > limit {graph_cap}"
                            if not cap_ok
                            else "; CUDA graph not available"
                        )
                    )
                break
        if why is None:
            tried = (
                " / ".join(f"{t[c]:.1f} ({'graph+hoist' if c == 'graph' else 'hoist'})" for c in cands if c != "stock")
                or "(no optimized code path available)"
            )
            why = f"projected sampler peak {tried} > {lim:.1f} GiB ({basis})" + (
                "" if hoist_bound else " (dit_hoist not enabled)"
            )
    ST["verdicts"][route] += 1
    adm = Admission(route, t["limit"], t.get(route, float("nan")) if route != "stock" else t["stock"], why, t)
    if say:
        if (word == "memory" and route == "stock") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _say(
                f"ADMIT item N_token={n_tok} N_atom={n_atom}: {route.upper()}, {why} [rule={word or 'none'}; memory "
                f"in GiB (estimator v{POLICY_VERSION}): allocated before sampling {allocated_gib:.1f}, dit_hoist "
                f"cache {t['hoist_statics']:.1f} (= {m['hoist_static_n2']:g}*N^2) + temporary buffers "
                f"{t['hoist_transient']:.1f} (= "
                f"{(m['hoist_trans_n2'] if n_tok <= m['dit_maxtok'] else m['hoist_trans_hi_n2']):g}*N^2, "
                f"{'<=' if n_tok <= m['dit_maxtok'] else '>'} {m['dit_maxtok']} tokens), CUDA graph pool and copies "
                f"{t['graph_extra']:.1f} (= {m['graph_n2']:g}*N^2), temporary buffers for the original sampler "
                f"{t['stock_transient']:.1f} (= {m['tstock_n2']:g}*N^2), projected confidence head peak "
                f"{t['conf_proj']:.1f} (= allocated + "
                f"{(m['conf_n2'] if n_tok <= m['conf_alltok'] else m['conf_hi_n2']):g}*N^2, N "
                f"{'<=' if n_tok <= m['conf_alltok'] else '>'} {m['conf_alltok']}), trunk peak {trunk_peak_gib:.1f}, "
                f"GPU total {total_gib:.1f}]"
            )
    return adm


def note_measured(
    adm: Admission,
    measured_peak_gib: float,
    *,
    n_tok: int = 0,
    n_atom: int = 0,
    alloc_at_exit_gib=None,
    sampler_wall_s=None,
    released: str = "",
    alloc_after_release_gib=None,
    say: bool = True,
    m=ADMIT_MODEL,
) -> dict:
    """Record the item's peak memory so far and compare it with the limit."""
    lim = adm.limit_gib
    n_tok = n_tok or int(adm.terms.get("n_tok") or 0)
    n_atom = n_atom or int(adm.terms.get("n_atom") or 0)
    over = lim == lim and measured_peak_gib > lim + m["miss_gib"]
    miss = adm.route != "stock" and over
    if miss:
        ST["misses"] += 1
    if over and adm.route == "stock":
        ST["stock_over"] = ST.get("stock_over", 0) + 1
    trunk = adm.terms.get("trunk_peak", float("nan"))
    a0 = adm.terms.get("allocated", float("nan"))
    rec = {
        "n_tok": n_tok,
        "n_atom": n_atom,
        "route": adm.route,
        "limit_gib": round(lim, 2) if lim == lim else None,
        "trunk_peak_gib": round(trunk, 2),
        "stock_over_limit": bool(over and adm.route == "stock"),
        "alloc_at_entry_gib": round(a0, 2),
        "projected_peak_gib": round(adm.projected_gib, 2),
        "item_peak_after_sampler_gib": round(measured_peak_gib, 2),
        "admit_miss": bool(miss),
        "sampler_wall_s": None if sampler_wall_s is None else round(sampler_wall_s, 2),
        "released": released,
    }
    ST["items"].append(rec)
    del ST["items"][:-16]
    if say and (over or os.environ.get("MODEL_OPT_VERBOSE") == "1"):
        _say(
            f"SAMPLER-MEM item N_token={n_tok} N_atom={n_atom} route={adm.route} "
            f"{('ADMIT_MISS: measured sampler-phase peak %.2f > limit %.2f + %.1f GiB' % (measured_peak_gib, lim, m['miss_gib'])) if miss else (('STOCK_OVER_LIMIT: measured sampler-phase peak %.2f > limit %.2f + %.1f GiB with the original sampler' % (measured_peak_gib, lim, m['miss_gib'])) if over else 'admit_ok')} "
            f"limit_gib={lim:.2f} trunk_peak_gib={trunk:.2f} alloc_at_entry_gib={a0:.2f} "
            f"projected_peak_gib={adm.projected_gib:.2f} item_peak_after_sampler_gib={measured_peak_gib:.2f} ("
            f"{'sampler above trunk peak' if measured_peak_gib > trunk + 0.01 else 'sampler did not exceed trunk peak'})"
            + ("" if alloc_at_exit_gib is None else f" alloc_at_exit_gib={alloc_at_exit_gib:.2f}")
            + ("" if sampler_wall_s is None else f" sampler_wall_s={sampler_wall_s:.2f}")
            + (
                f" {released}"
                if released
                else " kept(any cached CUDA graph and its memory pool remain for the next input)"
            )
            + ("" if alloc_after_release_gib is None else f" alloc_after_release_gib={alloc_after_release_gib:.2f}")
        )
    return rec


def should_release(adm: Admission, n_tok: int, graph_cap: int = 0, word: Optional[str] = None) -> bool:
    """Return whether to free the sampler's cached memory after this item."""
    word = WORDS["release"] if word is None else word
    if word == "item":
        return True
    if word != "reach":
        return False
    if adm.route == "hoist_eager":
        return True
    envelope = int(graph_cap) if graph_cap else int(ADMIT_MODEL["reach_floor_tokens"])
    return adm.route == "graph" and int(n_tok) > envelope


def release(loop) -> str:
    """Free graph entries and bias caches, then empty the CUDA cache."""
    n = 0
    while getattr(loop, "order", None):
        loop._evict_oldest()
        n += 1
    try:
        loop.entries.clear()
    except Exception:
        pass
    if getattr(loop, "_prep_chain", None) is not None:
        loop._prep_chain = None
        n += 1
    H = getattr(loop, "biascache", None)
    g2 = 0
    if H is not None and hasattr(H, "release"):
        H.release()
        pb = getattr(H, "_padbias", None)
        if isinstance(pb, dict):
            g2 = len(pb)
            pb.clear()
    alloc1 = torch.cuda.memory_allocated()
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    try:
        loop.ec_guard.flush_if_safe()
    except Exception:
        pass
    ST["releases"] += 1
    ST["released_gib"] += max(0.0, (alloc1 - torch.cuda.memory_allocated()) / 2**30)
    return f"released={n} g2_cleared={g2}"


def run_hoist_eager(loop, stock_fn, /, *a, **k):
    """Run `stock_fn` eagerly with the loop's bias cache enabled.

    `loop` and `stock_fn` are positional-only so that keywords of those names pass through.
    """
    H = getattr(loop, "biascache", None)
    if H is not None:
        H._eager_driving = True
        H._x_shape = None
        H.step = -1
    try:
        return stock_fn(*a, **k)
    finally:
        if H is not None:
            H._eager_driving = False
            H.set_mode("off")


def run_stock(loop, stock_fn, /, *a, **k):
    return stock_fn(*a, **k)


def _bypass(loop, cls_sample):
    """Return `cls_sample` with `max_tokens` lowered so that it takes the non-graph path."""

    def fn(denoise_net, input_feature_dict, s_inputs, *a, **k):
        saved = loop.max_tokens
        loop.max_tokens = max(1, int(s_inputs.shape[-2]) - 1)
        try:
            return cls_sample(loop, denoise_net, input_feature_dict, s_inputs, *a, **k)
        finally:
            loop.max_tokens = saved

    return fn


def install(loop, hoist=None) -> str:
    """Wrap `loop.sample` to pick each item's code path and log its peak memory."""
    if not active():
        return "policy:off(" + words() + ")"
    if getattr(type(loop), "drives_admission", False):
        ST["installed"] = True
        return "policy:on(" + words() + "; driven by the graphed loop)"
    if getattr(loop, "_fpf_policy", False):
        return "policy:already"
    cls_sample = type(loop).sample
    reach_floor = None  # Token count above which the graphed loop chooses the code path itself.
    prep = getattr(loop, "prep", None)
    if prep is not None and getattr(prep, "reach", False):
        from infopt_graphs.protenix import sampler_prep as _sp

        reach_floor = int(_sp.REACH_FLOOR_TOKENS)

    def sample(denoise_net, input_feature_dict, s_inputs, *a, **k):
        n_tok = int(s_inputs.shape[-2])
        if reach_floor is not None and n_tok > reach_floor:
            return cls_sample(loop, denoise_net, input_feature_dict, s_inputs, *a, **k)
        try:
            n_atom = int(input_feature_dict["atom_to_token_idx"].size(-1))
        except Exception:
            n_atom = 0
        try:
            n_sample = int(k.get("N_sample", 5))
        except Exception:
            n_sample = 5
        dev = torch.cuda.current_device()
        total = torch.cuda.get_device_properties(dev).total_memory / 2**30
        alloc0 = torch.cuda.memory_allocated() / 2**30
        # Assumes peak memory stats were reset at the start of this item.
        trunk_peak = torch.cuda.max_memory_allocated() / 2**30
        H = getattr(loop, "biascache", None)
        adm = admit(
            n_tok=n_tok,
            n_atom=n_atom,
            allocated_gib=alloc0,
            trunk_peak_gib=trunk_peak,
            total_gib=total,
            graph_cap=int(getattr(loop, "max_tokens", 0) or 0),
            hoist_bound=H is not None,
            n_sample=n_sample,
        )
        t0 = time.time()
        try:
            if adm.route == "graph":
                return cls_sample(loop, denoise_net, input_feature_dict, s_inputs, *a, **k)
            if adm.route == "hoist_eager":
                return run_hoist_eager(
                    loop, _bypass(loop, cls_sample), denoise_net, input_feature_dict, s_inputs, *a, **k
                )
            return run_stock(loop, _bypass(loop, cls_sample), denoise_net, input_feature_dict, s_inputs, *a, **k)
        finally:
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
            alloc1 = torch.cuda.memory_allocated() / 2**30
            rel = (
                release(loop) if should_release(adm, n_tok, graph_cap=int(getattr(loop, "max_tokens", 0) or 0)) else ""
            )
            note_measured(
                adm,
                peak,
                n_tok=n_tok,
                n_atom=n_atom,
                alloc_at_exit_gib=alloc1,
                sampler_wall_s=time.time() - t0,
                released=rel,
                alloc_after_release_gib=(torch.cuda.memory_allocated() / 2**30) if rel else None,
            )

    loop.sample = sample  # graphed_sample_diffusion reads loop.sample on each call.
    loop._fpf_policy = True
    ST["installed"] = True
    ST["reach_floor"] = reach_floor
    return (
        "policy:on("
        + words()
        + (f"; items above {reach_floor} tokens admitted by sampler_reach" if reach_floor is not None else "")
        + ")"
    )


def summary() -> dict:
    return {
        "words": words(),
        "verdicts": dict(ST["verdicts"]),
        "releases": ST["releases"],
        "released_gib": round(ST["released_gib"], 2),
        "admit_misses": ST["misses"],
        "items": ST["items"][-8:],
        "model": dict(ADMIT_MODEL),
    }
