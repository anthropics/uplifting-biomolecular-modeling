"""Diffusion-sampler optimizations for OpenDDE.

Token and atom attention use opt_core's pair-bias attention dispatcher.
"""

from __future__ import annotations

import os
import sys

__version__ = "0.2.0"
HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.join(HERE, "third_party")

REPORT: dict = {"installed": [], "aside": {}, "records": {}, "errors": {}, "probe": False}
SECTIONS: dict = {}  # Counters that odde_accel_v2 merges into its STATS.
SWITCHES = (
    "ODDE_DIT_ATTN",
    "ODDE_ATOM_ATTN",
    "ODDE_COND_DEDUPE",
    "ODDE_DIT_FUSED",
    "ODDE_DIT_LOWP",
    "ODDE_ATOM_FUSED",
    "ODDE_DIT_ATTN_EXACT",
)  # Alias for ODDE_DIT_ATTN=exact.
PROBE_SWITCH = "ODDE_SAMPLER_PROBE"


def _log(msg):
    print(f"[odde_sampler] {msg}", file=sys.stderr, flush=True)


def _env(k, default=""):
    return os.environ.get(k, default).strip()


def _flag(k):
    return _env(k, "0") not in ("", "0", "off")


def requested() -> dict:
    """Return the requested optimizations as {name: setting value}."""
    import odde_apb_bind as B

    r = {}
    wd = B.word("dit")
    if wd is not None:
        r["dit_attn_exact" if B.KA.split_word(wd)[0] in ("exact", "faithful") else "dit_attn_apb"] = wd
    wa = B.word("atom")
    if wa is not None:
        r["atom_attn_apb"] = wa
    if _flag("ODDE_COND_DEDUPE"):
        r["cond_dedupe"] = "1"
    if _flag("ODDE_DIT_FUSED"):
        r["dit_fused"] = "1"
        if _env("ODDE_DIT_LOWP", "off") != "off":
            r["dit_lowp"] = _env("ODDE_DIT_LOWP")
    elif _env("ODDE_DIT_LOWP", "off") not in ("", "off"):
        r["dit_lowp"] = _env("ODDE_DIT_LOWP")
    if _flag("ODDE_ATOM_FUSED"):
        r["atom_fused"] = "1"
    return r


def _third_party_on_path():
    if TP not in sys.path:
        sys.path.insert(0, TP)


def install(model) -> dict:
    """Install the requested optimizations on `model` and return REPORT.

    Raises RuntimeError naming the optimization that failed.
    """
    req = requested()
    probe = _flag(PROBE_SWITCH)
    if not req and not probe:
        return REPORT
    _third_party_on_path()
    # Reject invalid combinations before installing anything.
    if "dit_lowp" in req and "dit_fused" not in req:
        raise RuntimeError("dit_lowp: requires the dit_fused optimization (ODDE_DIT_FUSED=1)")
    if "dit_fused" in req and "dit_attn_apb" not in req:
        raise RuntimeError(
            "dit_fused: requires the dit_attn_apb optimization (ODDE_DIT_ATTN=fast, big or a kernel name), got "
            f"{_env('ODDE_DIT_ATTN')!r}"
        )
    if "atom_fused" in req and "atom_attn_apb" not in req:
        raise RuntimeError(
            "atom_fused: requires the atom_attn_apb optimization (ODDE_ATOM_ATTN=fast, big or a kernel name), got "
            f"{_env('ODDE_ATOM_ATTN')!r}"
        )
    import odde_apb_bind as B

    SECTIONS["apb_launch"] = B.LAUNCHES  # Kernel launch counts per attention site.
    SECTIONS["apb_state_dit"] = B.COUNTS["dit"]
    SECTIONS["apb_state_atom"] = B.COUNTS["atom"]
    SECTIONS["dit_attn_exact"] = B.COUNTS["exact"]
    if "dit_attn_exact" in req:
        marker = B.install_exact()
        ex = B.COUNTS["exact"]
        REPORT["records"]["dit_attn_exact"] = {
            "marker": marker,
            "selection": ex.get("selection"),
            "aside": ex.get("aside"),
            "word": ex.get("word"),
        }
        if ex.get("aside"):  # Keep upstream's attention if the dispatcher selected it or the self-test failed.
            REPORT["aside"]["dit_attn_exact"] = ex["aside"]
            _log(marker)
        else:
            REPORT["installed"].append("dit_attn_exact")
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log(marker)
    if "dit_attn_apb" in req:
        st = B.install_dit(model)
        REPORT["records"]["dit_attn_apb"] = {
            "modules": st.get("installed_on"),
            "word": st.get("word"),
            "row": st.get("row"),
            "selection": st.get("selection"),
            "version": B.__version__,
        }
        REPORT["installed"].append("dit_attn_apb")
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(
                f"DITATTN_APB:on(word={st.get('word')} row={st.get('row')} modules={st.get('installed_on')} "
                f"selection: {st.get('selection')}; {B.NAME} {B.__version__})"
            )
    if "atom_attn_apb" in req:
        st = B.install_atom(model)
        REPORT["records"]["atom_attn_apb"] = {
            "modules": st.get("installed_on"),
            "word": st.get("word"),
            "row": st.get("row"),
            "selection": st.get("selection"),
            "version": B.__version__,
        }
        REPORT["installed"].append("atom_attn_apb")
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(
                f"ATOMATTN_APB:on(word={st.get('word')} row={st.get('row')} modules={st.get('installed_on')} "
                f"selection: {st.get('selection')}; {B.NAME} {B.__version__})"
            )
    if "cond_dedupe" in req or "dit_fused" in req or "atom_fused" in req:
        import opendde_fpf_ditfast as D

        try:
            if "cond_dedupe" in req:
                D.install_cond_dedupe(model)
                SECTIONS["cond_dedupe"] = D.cond_dedupe.COUNTS
                REPORT["records"]["cond_dedupe"] = {"guard": "stride0"}
                REPORT["installed"].append("cond_dedupe")
            if "dit_fused" in req:
                rep = D.install_dit_fast(model)
                SECTIONS["dit_fused"] = D.dit_fast.COUNTS
                REPORT["records"]["dit_fused"] = {
                    k: rep.get(k)
                    for k in ("blocks", "act", "lowp", "attention", "bias_slots", "strip", "packed_param_MB")
                }
                REPORT["installed"].append("dit_fused")
                if "dit_lowp" in req:
                    REPORT["records"]["dit_lowp"] = {"word": rep.get("lowp")}
                    REPORT["installed"].append("dit_lowp")
            if "atom_fused" in req:
                rep = D.install_atom_fast(model)
                SECTIONS["atom_fused"] = D.atom_fast.COUNTS
                REPORT["records"]["atom_fused"] = {k: rep.get(k) for k in ("stacks", "act", "attention", "cond_slots")}
                REPORT["installed"].append("atom_fused")
        except D.LeverRefused as e:
            raise RuntimeError(str(e)) from e
    if probe:
        _install_probe(model)
    import atexit

    atexit.register(_exit_census)
    return REPORT


def _exit_census():
    """Log installed optimizations and CUDA allocator statistics at exit."""
    try:
        import torch

        st = torch.cuda.memory_stats() if torch.cuda.is_available() and torch.cuda.is_initialized() else {}
        alloc = {
            k: st.get(k)
            for k in ("num_alloc_retries", "num_ooms", "num_device_alloc", "num_device_free", "num_sync_all_streams")
        }
        alloc["reserved_peak_gib"] = round(st.get("reserved_bytes.all.peak", 0) / 2**30, 2)
        alloc["allocated_peak_gib"] = round(st.get("allocated_bytes.all.peak", 0) / 2**30, 2)
    except Exception as e:  # noqa: BLE001
        alloc = {"error": repr(e)[:120]}
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(f"EXIT installed={','.join(REPORT['installed']) or '-'} allocator={alloc}")


_PROBE_SEEN: dict = {}


def _sig(*tensors, **named):
    import torch

    parts = []
    for k, t in named.items():
        if torch.is_tensor(t):
            parts.append(f"{k}={tuple(t.shape)}:{str(t.dtype).replace('torch.', '')}:strides{tuple(t.stride())}")
        elif t is not None:
            parts.append(f"{k}={t!r}")
    return " ".join(parts)


def _probe_wrap(site, fn, argnames):
    def w(*a, **k):
        named = dict(zip(argnames, a))
        named.update(
            {
                kk: vv
                for kk, vv in k.items()
                if kk in argnames or kk in ("n_queries", "n_keys", "enable_efficient_fusion", "inplace_safe")
            }
        )
        s = _sig(**named)
        key = (site, s)
        if key not in _PROBE_SEEN:
            _PROBE_SEEN[key] = 0
            _log(f"PROBE site={site} {s}")
        _PROBE_SEEN[key] += 1
        return fn(*a, **k)

    w.__wrapped__ = fn
    return w


def _install_probe(model):
    """Wrap parts of the sampler to log each distinct call signature, for debugging.

    Call after installing optimizations so these wrappers are outermost.
    """
    import opendde.model.modules.primitives as PR

    dm = model.diffusion_module
    for i, blk in enumerate(dm.diffusion_transformer.blocks):
        if i in (0, 23):
            att = blk.attention_pair_bias.attention
            att.forward = _probe_wrap(
                f"tok{i}.attention.forward",
                att.forward,
                ("q_x", "kv_x", "attn_bias", "trunked_attn_bias", "n_queries", "n_keys"),
            )
    for tag, part in (("enc", dm.atom_attention_encoder), ("dec", dm.atom_attention_decoder)):
        at = part.atom_transformer
        at.forward = _probe_wrap(f"{tag}.atom_transformer.forward", at.forward, ("q", "c", "p"))
        blk = at.diffusion_transformer.blocks[0]
        att = blk.attention_pair_bias.attention
        att.forward = _probe_wrap(
            f"{tag}0.attention.forward",
            att.forward,
            ("q_x", "kv_x", "attn_bias", "trunked_attn_bias", "n_queries", "n_keys"),
        )
    dc = dm.diffusion_conditioning
    dc.forward = _probe_wrap(
        "diffusion_conditioning.forward",
        dc.forward,
        ("t_hat_noise_level", "relp_feature", "s_inputs", "s_trunk", "z_trunk", "pair_z"),
    )
    dt = dm.diffusion_transformer
    dt.forward = _probe_wrap(
        "diffusion_transformer.forward",
        dt.forward,
        (
            "a", "s", "z", "n_queries", "n_keys", "inplace_safe", "chunk_size",
            "enable_efficient_fusion", "extra_attn_bias",
        ),
    )
    orig_att = PR._attention
    PR._attention = _probe_wrap(
        "primitives._attention", orig_att, ("q", "k", "v", "attn_bias", "use_efficient_implementation")
    )
    import atexit

    atexit.register(
        lambda: _log("PROBE call counts: " + "; ".join(f"{site} x{n}" for (site, _s), n in sorted(_PROBE_SEEN.items())))
    )
    REPORT["probe"] = True
    _log(
        "PROBE enabled by ODDE_SAMPLER_PROBE: token blocks 0 and 23, atom encoder/decoder block 0, conditioning, "
        "token stack, primitives._attention"
    )
