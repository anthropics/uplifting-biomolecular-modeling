"""Install fused diffusion-sampler optimizations for Protenix 1.1.0.

Call apply() after the sampler graph optimizations and apb_ptx1 are installed.
"""

from __future__ import annotations

import os
import sys
import time

LEVERS = ("cond_dedupe", "dit_fused", "dit_lowp", "atom_fused", "atom_attn_exact")
CLASS = {
    "cond_dedupe": "tolerance",
    "dit_fused": "tolerance",
    "dit_lowp": "precision",
    "atom_fused": "tolerance",
    "atom_attn_exact": "exact",
}
SERVED_CC = {  # Compute capabilities that each optimization supports.
    "cond_dedupe": ("9.0",),
    "dit_fused": ("9.0",),
    "dit_lowp": ("9.0",),
    "atom_fused": ("9.0",),
}
# An optimization is skipped unless its prerequisite is installed.
REQUIRES = {"dit_fused": "ditattn", "dit_lowp": "dit_fused", "atom_fused": "atomattn"}
SLOT_OWNERS = ("atomattn", "atom_fused")  # atom_attn_exact is skipped when either of these owns atom attention.
LOWP_WORD = "fp16"
# Environment variables read by protenix_fpf_ditfast.
ENV = {
    "dit_attn": "PTX_DIT_ATTN",
    "dit_attn_fp16": "PTX_DIT_ATTN_FP16",
    "dit_fast": "PTX_DIT_FAST",
    "dit_lowp": "PTX_DIT_LOWP",
    "atom_attn": "PTX_ATOM_ATTN",
    "atom_fast": "PTX_ATOM_FAST",
}
# `probe_tokens` is used only at install time. Forward calls select a kernel per input size.
ATOM_FACE = {"cell": ("atom", 4, 32), "dtype": "fp32", "word": "exact", "samples": 5, "probe_tokens": 400}
ATOM_COUNTS = {}


class LeverRefused(RuntimeError):
    """Raised when an optimization is skipped by design and upstream code runs.

    _install matches it by class name.
    """


def _blank():
    return {
        "requested": False,
        "engaged": False,
        "card": None,
        "named": None,
        "dep": None,
        "error": None,
        "seconds": None,
        "report": {},
    }


STATE = {w: _blank() for w in LEVERS}
CARD = {"cc": None, "name": None}


def card_key():
    """Return (cc, sm_name) of the current CUDA device, or (None, None) without CUDA."""
    if CARD["cc"] is None:
        try:
            import torch

            if torch.cuda.is_available():
                mj, mn = torch.cuda.get_device_capability()
                CARD.update(cc="%d.%d" % (mj, mn), name="sm_%d%d" % (mj, mn))
        except Exception:
            pass
    return CARD["cc"], CARD["name"]


def _say(msg):
    print("[ditfast_ptx1] " + msg, file=sys.stderr, flush=True)


def _apb_state():
    """Return which attention optimizations apb_ptx1 installed, or {} if it isn't loaded."""
    m = sys.modules.get("apb_ptx1")
    if m is None:
        return {}
    st = getattr(m, "STATE", {}) or {}
    d, a = st.get("dit") or {}, st.get("atom") or {}
    return {
        "ditattn": bool(d.get("installed_on")),
        "ditattnfp16": bool(d.get("installed_on")) and bool(d.get("fp16")),
        "atomattn": bool(a.get("installed_on")),
    }


APB_ALIAS = {}


def _alias_apb():
    """Import `protenix_fpf_apb`, or register opt_core's attention package under that name.

    With the alias, `dit_fused` and `atom_fused` use the same module objects as apb_ptx1.
    """
    if "protenix_fpf_apb" in sys.modules:
        return sys.modules["protenix_fpf_apb"]
    import importlib

    try:
        return importlib.import_module("protenix_fpf_apb")
    except ImportError:
        pass
    name = getattr(sys.modules.get("apb_ptx1"), "PACKAGE", None) or "opt_core.kernels.apb.fpf_apb"
    try:
        core = importlib.import_module(name)
    except ImportError:
        return None
    sys.modules["protenix_fpf_apb"] = core
    for sub in ("install", "apb_triton", "atom_triton", "pf_triton", "loadcheck"):
        try:
            sys.modules["protenix_fpf_apb." + sub] = importlib.import_module(name + "." + sub)
        except ImportError:
            pass
    APB_ALIAS["protenix_fpf_apb"] = name
    return core


def apb_face():
    """Return opt_core's attention-with-pair-bias module, or None if it lacks the needed API."""
    try:
        from opt_core.kernels import apb as APB
    except Exception:  # noqa: BLE001
        return None
    return (
        APB
        if all(hasattr(APB, n) for n in ("select", "atom_attention", "describe", "STOCK_ROWS", "cell_word"))
        else None
    )


def atom_exact_selection(APB, cc, n_tokens, capture=True):
    """Select the exact-mode atom attention implementation and return (selection, description)."""
    kind, heads, hd = ATOM_FACE["cell"]
    try:
        stack = APB.stack_word()
    except Exception:  # noqa: BLE001
        stack = None
    sel = APB.select(
        cc,
        ATOM_FACE["dtype"],
        APB.cell_word(kind, heads=heads, head_dim=hd),
        int(n_tokens),
        word=ATOM_FACE["word"],
        samples=ATOM_FACE["samples"],
        capture=bool(capture),
        stack=stack,
        heads=heads,
        head_dim=hd,
    )
    return sel, APB.describe(sel)


def _is_stock(APB, sel):
    return getattr(sel, "cls", None) == "stock" or getattr(sel, "row", None) in getattr(APB, "STOCK_ROWS", ())


def _wrap_atom_sites(model, APB, cc):
    """Wrap atom attention modules with the exact kernel and return how many were wrapped."""
    import math
    import apb_ptx1 as AP

    sites, why = AP._site_modules(model, "atom")
    if not sites:
        raise LeverRefused("no_atom_sites:%s" % (why or "none found"))
    cache = {}

    def make(att, orig):
        H = int(att.num_heads)

        def forward(
            q_x,
            kv_x,
            attn_bias=None,
            trunked_attn_bias=None,
            n_queries=None,
            n_keys=None,
            inf=1e10,
            inplace_safe=False,
            chunk_size=None,
        ):
            miss = AP.atom_route(
                tuple(q_x.shape),
                tuple(kv_x.shape),
                None if attn_bias is None else tuple(attn_bias.shape),
                None if trunked_attn_bias is None else tuple(trunked_attn_bias.shape),
                H,
                n_queries,
                n_keys,
                dtype=str(q_x.dtype).rsplit(".", 1)[-1],
                is_cuda=bool(q_x.is_cuda),
            )
            if miss is None:
                N = int(q_x.shape[-2])
                S = max(1, int(q_x.numel() // (N * q_x.shape[-1])))
                sel = cache.get((N, S))
                if sel is None:
                    sel = cache[(N, S)] = APB.select(
                        cc,
                        ATOM_FACE["dtype"],
                        APB.cell_word(*ATOM_FACE["cell"][:1], heads=H, head_dim=int(att.linear_q.out_features) // H),
                        max(1, N // 8),
                        word=ATOM_FACE["word"],
                        samples=S,
                        capture=True,
                        stack=APB.stack_word(q_x.device),
                        heads=H,
                        head_dim=int(att.linear_q.out_features) // H,
                    )
                if _is_stock(APB, sel):
                    miss = "stock:%s" % sel.row
            if miss is not None:  # Fall back to upstream when no exact kernel applies.
                ATOM_COUNTS[miss if miss.startswith("stock:") else "original:%s" % miss] = (
                    ATOM_COUNTS.get(miss if miss.startswith("stock:") else "original:%s" % miss, 0) + 1
                )
                return orig(
                    q_x,
                    kv_x,
                    attn_bias=attn_bias,
                    trunked_attn_bias=trunked_attn_bias,
                    n_queries=n_queries,
                    n_keys=n_keys,
                    inf=inf,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                )
            q = att.linear_q(q_x)
            k = att.linear_k(kv_x)
            v = att.linear_v(kv_x)
            g = att.linear_g(q_x) if att.gating else None
            C = q.shape[-1]
            D = C // H
            lead = q.shape[:-2]
            N = q.shape[-2]
            q4, k4, v4 = (t.reshape(-1, N, H, D) for t in (q, k, v))
            g4 = g.reshape(-1, N, H, D) if g is not None else None
            b = trunked_attn_bias
            while b.dim() > 4:
                b = b[0]
            if b.stride(-1) != 1:
                b = b.contiguous()
            o, _ = APB.atom_attention(
                q4,
                k4,
                v4,
                b,
                g4,
                word=ATOM_FACE["word"],
                selection=sel,
                n_queries=int(n_queries),
                n_keys=int(n_keys),
                scale=1.0 / math.sqrt(D),
                capture=True,
                out_dtype=q.dtype,
            )
            ATOM_COUNTS["kernel:%s" % sel.row] = ATOM_COUNTS.get("kernel:%s" % sel.row, 0) + 1
            return att.linear_o(o.view(*lead, N, C))

        forward.__wrapped__ = orig
        forward._ditfast_ptx1 = "atom_attn_exact"
        return forward

    n = 0
    for _name, att in sites:
        cur = att.__dict__.get("forward")
        if getattr(cur, "_ditfast_ptx1", None) == "atom_attn_exact":
            n += 1
            continue
        if cur is not None and (getattr(cur, "_apb_ptx1", None) or getattr(cur, "__wrapped__", None)):
            # Never wrap a forward that another optimization already patched.
            raise LeverRefused("slot_served_by:%s" % (getattr(cur, "_apb_ptx1", None) or "another_patch"))
        att.forward = make(att, att.forward)
        n += 1
    return n


def install_atom_exact_by_word(model):
    """Install atom_attn_exact if opt_core selects an exact kernel."""
    st = STATE["atom_attn_exact"]
    APB = apb_face()
    cc, _ccname = card_key()
    sel, token = (None, None)
    if APB is not None:
        sel, token = atom_exact_selection(APB, cc, ATOM_FACE["probe_tokens"])
        st["apb"] = token
        st["row"] = getattr(sel, "row", None)
        if not _is_stock(APB, sel):
            n = _wrap_atom_sites(model, APB, cc)
            return {"installed": bool(n), "source": "opt_core.kernels.apb", "row": sel.row, "apb": token, "modules": n}
    if APB is None:
        raise LeverRefused("no_apb_face(opt_core.kernels.apb)")
    raise LeverRefused("exact_word:%s" % sel.row)


def _install(word, fn, model):
    """Run one install function and record whether it installed, was skipped or failed."""
    st = STATE[word]
    t0 = time.time()
    try:
        rep = fn(model)
        st["report"] = dict(rep or {})
        st["engaged"] = bool((rep or {}).get("installed"))
        if not st["engaged"] and not st["named"]:
            st["named"] = "install_returned_not_installed"
    except Exception as e:  # noqa: BLE001
        refused = type(e).__name__ == "LeverRefused"
        if refused:
            st["named"] = str(e)[:300]
            if word != "atom_attn_exact" or os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _say("%s skipped: %s" % (word, st["named"]))
        else:
            st["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
            _say("%s failed to install, falling back to the original code: %s" % (word, st["error"]))
    st["seconds"] = round(time.time() - t0, 2)
    return st


def apply(model, cond_dedupe=False, dit_fused=False, dit_lowp=False, atom_fused=False, atom_attn_exact=False) -> dict:
    """Install the requested optimizations on a Protenix model.

    Optimizations that are already installed are left as they are.
    """
    want = {
        "cond_dedupe": bool(cond_dedupe),
        "dit_fused": bool(dit_fused),
        "dit_lowp": bool(dit_lowp),
        "atom_fused": bool(atom_fused),
        "atom_attn_exact": bool(atom_attn_exact),
    }
    for w, on in want.items():
        STATE[w]["requested"] = on
    if not any(want.values()):
        return describe()
    cc, ccname = card_key()
    apb = _apb_state()
    for w in LEVERS:
        st = STATE[w]
        if not st["requested"] or st["engaged"]:
            continue
        if cc is None:
            st["named"] = "no_cuda"
            continue
        if w in SERVED_CC and cc not in SERVED_CC[w]:
            st["card"] = "%s: no tuned configuration for %s (supported: %s)" % (
                ccname,
                w,
                ",".join("sm_" + c.replace(".", "") for c in SERVED_CC[w]),
            )
            continue
        base = REQUIRES.get(w)
        if base in ("ditattn", "atomattn") and not apb.get(base):
            st["dep"] = "requires:%s(%s)" % (base, "not enabled" if sys.modules.get("apb_ptx1") else "not requested")
            continue
        if w == "dit_lowp":  # dit_lowp is installed by dit_fused, which runs earlier in the loop.
            fused = STATE["dit_fused"]
            if not want["dit_fused"]:
                st["dep"] = "rides_dit_fused(not requested)"
            elif not fused["engaged"] and not (st["dep"] or st["error"]):
                st["dep"] = "rides_dit_fused(%s)" % ("skipped" if fused["named"] else "not enabled")
            continue
        if w == "atom_attn_exact":
            owners = [
                o
                for o in SLOT_OWNERS
                if (o == "atomattn" and apb.get("atomattn")) or (o == "atom_fused" and want["atom_fused"])
            ]
            if owners:
                st["named"] = "slot_served_by:%s" % owners[0]
                continue
            _install(w, install_atom_exact_by_word, model)
        elif w == "cond_dedupe":
            from protenix_fpf_ditfast import install_cond_dedupe as fn

            _install(w, fn, model)
        elif w == "dit_fused":
            _alias_apb()
            os.environ[ENV["dit_attn"]] = "1"
            if apb.get("ditattnfp16"):
                os.environ[ENV["dit_attn_fp16"]] = "1"
            os.environ[ENV["dit_fast"]] = "1"
            os.environ[ENV["dit_lowp"]] = LOWP_WORD if want["dit_lowp"] else "off"
            from protenix_fpf_ditfast import install_dit_fast as fn

            _install(w, fn, model)
            lp = STATE["dit_lowp"]
            if want["dit_lowp"] and st["engaged"]:
                if str(st["report"].get("lowp")) == LOWP_WORD:
                    lp["engaged"] = True
                    lp["report"] = {"word": LOWP_WORD, "act": st["report"].get("act")}
                else:
                    lp["error"] = "dit_fused enabled with lowp=%s instead of fp16" % st["report"].get("lowp")
        elif w == "atom_fused":
            _alias_apb()
            os.environ[ENV["atom_attn"]] = "1"
            os.environ[ENV["atom_fast"]] = "1"
            from protenix_fpf_ditfast import install_atom_fast as fn

            _install(w, fn, model)
    on = [w for w in LEVERS if STATE[w]["engaged"]]
    off = [
        "%s(%s)" % (w, STATE[w]["card"] or STATE[w]["named"] or STATE[w]["dep"] or STATE[w]["error"])
        for w in LEVERS
        if STATE[w]["requested"] and not STATE[w]["engaged"]
    ]
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _say("card=%s engaged=%s not_engaged=%s" % (ccname, ",".join(on) or "-", ";".join(off) or "-"))
    return describe()


def _exits():
    try:
        from protenix_fpf_ditfast import report

        return report() or {}
    except Exception:
        return {}


def word_account(w) -> dict:
    """Return one optimization's status and counters."""
    st = STATE[w]
    out = {
        "requested": st["requested"],
        "engaged": st["engaged"],
        "class": CLASS[w],
        "served": 0,
        "gated": {},
        "fallback": {},
        "facts": {},
        "card": None,
        "aside": None,
        "state": "off",
        "reason": None,
        "seconds": st["seconds"],
    }
    if not st["requested"]:
        return out
    if st["card"]:
        out.update(state="skipped", reason="card_off", card=st["card"])
        return out
    if st["named"] and not st["engaged"]:
        out.update(state="skipped", reason="aside", aside=st["named"])
        if w == "atom_attn_exact" and st.get("apb"):
            out["facts"] = {"row": _fact_token(st.get("row")), "apb": _fact_token(st.get("apb"))}
        return out
    if st["dep"]:
        out.update(state="skipped", reason=st["dep"].split("(")[0], fallback={"requires": st["dep"]})
        return out
    if st["error"]:
        out.update(state="skipped", reason="fallback", fallback={"install": st["error"]})
        return out
    if not st["engaged"]:
        out.update(state="skipped", reason="not_installed", fallback={"install": "not installed"})
        return out
    ex = _exits()
    rep = st["report"]
    idle = None
    if w == "cond_dedupe":
        c = dict((rep.get("census") or {}))
        try:
            from protenix_fpf_ditfast import cond_dedupe as C

            c = dict(C.REPORT.get("census") or c)
        except Exception:
            pass
        out["served"] = int(c.get("dedupe_calls") or 0)
        sp, rows_in = int(c.get("stock_path_calls") or 0), int(c.get("rows_in") or 0)
        if sp:
            out["gated"] = {"stock_path": sp}
        out["facts"] = {"rows_in": rows_in, "rows_computed": int(c.get("rows_computed") or 0), "guard": "stride0"}
        # Every call had one sample, so there was nothing to deduplicate.
        if not out["served"] and sp and rows_in == sp:
            idle = "n_sample:1"
    elif w == "dit_fused":
        e = ex.get("dit_fused") or {}
        out["served"] = int(e.get("stack_calls") or 0)
        out["facts"] = {
            "blocks": rep.get("blocks"),
            "act": str(rep.get("act")),
            "lowp": rep.get("lowp"),
            "attention": rep.get("attention"),
            "bias_slots": e.get("bias_slots") or rep.get("bias_slots"),
            "packed_mb": rep.get("packed_param_MB"),
        }
    elif w == "dit_lowp":
        e = ex.get("dit_fused") or {}
        out["served"] = int(e.get("stack_calls") or 0)
        out["facts"] = {"word": LOWP_WORD, "act": str(rep.get("act")), "rides": "dit_fused"}
    elif w == "atom_fused":
        e = ex.get("atom_fused") or {}
        calls = e.get("stack_calls") or {}
        out["served"] = int(sum(int(v) for v in calls.values())) if isinstance(calls, dict) else int(calls or 0)
        stacks = rep.get("stacks") or {}
        out["facts"] = {
            "enc_blocks": (stacks.get("enc") or {}).get("blocks"),
            "dec_blocks": (stacks.get("dec") or {}).get("blocks"),
            "act": str(rep.get("act")),
            "attention": rep.get("attention"),
            "cond_slots": rep.get("cond_slots"),
        }
    elif w == "atom_attn_exact":
        served, gated = 0, {}
        for k2, v2 in sorted(ATOM_COUNTS.items()):
            if k2.startswith("kernel:"):
                served += int(v2)
            else:
                gated[k2] = int(v2)
        out["facts"] = {
            "source": "apb:%s" % st.get("row"),
            "row": st.get("row"),
            "apb": st.get("apb"),
            "modules": rep.get("modules"),
        }
        out["served"] = served
        if gated:
            out["gated"] = gated
    out["facts"] = {k: _fact_token(v) for k, v in out["facts"].items() if v is not None}
    if idle:
        out.update(state="skipped", reason="aside", aside=idle)
        return out
    out["state"] = "on"
    return out


def _fact_token(v):
    if isinstance(v, dict):
        return ",".join("%s:%s" % (k, _fact_token(x)) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))) or "-"
    if isinstance(v, (list, tuple, set)):
        return ",".join(str(_fact_token(x)) for x in v) or "-"
    return str(v).replace(" ", "") if not isinstance(v, (int, float, bool)) else v


def describe() -> dict:
    cc, ccname = card_key()
    vers = {}
    for pkg in ("protenix_fpf_ditfast",):
        m = sys.modules.get(pkg)
        vers[pkg] = getattr(m, "__version__", None) if m else None
    APB = apb_face()
    vers["opt_core.kernels.apb"] = "present" if APB is not None else None
    return {
        "card": ccname,
        "versions": vers,
        "served_cc": {w: list(v) for w, v in SERVED_CC.items()},
        "apb_package": APB_ALIAS.get("protenix_fpf_apb"),
        "words": {w: word_account(w) for w in LEVERS},
    }
