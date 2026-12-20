"""Run the FlashPairformer launcher for `fast` mode and report kernel usage at exit.

FlashPairformer silently falls back for unsupported inputs. The report counts these fallbacks.
"""

import atexit
import importlib.util
import os
import runpy
import sys

PREFIX = "[af3-jax-opt]"
HERE = os.path.dirname(os.path.abspath(__file__))
_HOIST = {"installed": False, "counted": False, "calls": 0, "probe_error": None}
_TREE = {
    "cond_share": None,
    "atom_cond_hoist": None,
    "dattn": None,
    "ttr": None,
    "triatt_xla": None,
    "sampler_bf16": None,
    "atom_attn": None,
    "trimul_cd": None,
    "lnp": None,
    "hoist_logits": None,
}
# Install order matters. cond_share replaces diffusion_head.sample, which later modules wrap.
# atom_cond_hoist, triatt_xla and trimul_cd patch classes that af3_flashpairformer subclasses at
# import, so they install before that import. hoist_logits subclasses HoistTransformer from
# af3_flashpairformer, so it installs after.
TREE_LEVERS = (
    ("cond_share", "COND_SHARE"),
    ("atom_cond_hoist", "ATOM_COND_HOIST"),
    ("dattn", "DATTN"),
    ("ttr", "TTR"),
    ("triatt_xla", "TRIATT_XLA"),
    ("sampler_bf16", "SAMPLER_BF16"),
    ("atom_attn", "ATOM_ATTN"),
    ("trimul_cd", "TRIMUL_CD"),
    ("lnp", "LNP"),
    ("hoist_logits", "HOIST_LOGITS"),
)
INSTALL_AFTER_ADDON_MODULES = ("hoist_logits",)  # Modules installed after importing af3_flashpairformer.
FPF_LEVERS = {"trimul": "FPF_TRIMUL", "triatt": "FPF_TRIATT"}
EXIT_NOT_ACTIVE = 3  # Must match opt_core.report.EXIT_NOT_ACTIVE.


def load_inprocess(name: str):
    """Load inprocess/<name>.py by file path.

    This runs in upstream's environment, where af3_jax_opt isn't installed.
    """
    spec = importlib.util.spec_from_file_location(
        f"af3_jax_opt.inprocess.{name}", os.path.join(HERE, "inprocess", f"{name}.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def install_cache_key() -> str:
    """Install the portable compilation cache key before anything compiles."""
    return load_inprocess("portable_cache_key").main_guard()


def install_template_guard() -> None:
    """Wrap template featurization to print template statistics for each input."""
    try:
        load_inprocess("templates").install()
    except Exception as e:  # noqa: BLE001
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        print(f"{PREFIX} TEMPLATES guard=failed:{type(e).__name__}:{str(e).replace(' ', '_')[:200]}", flush=True)
    else:
        print(
            f"{PREFIX} TEMPLATES guard=installed site=alphafold3.model.features.Templates.compute_features", flush=True
        )


def _install_tree_levers(late: bool = False) -> None:
    """Install enabled optimizations.

    Call before importing af3_flashpairformer, and again with `late=True` after.
    """
    for name, lever in TREE_LEVERS:
        try:
            mod = (_TREE.get(name) if late else None) or load_inprocess(name)
        except Exception as e:
            from opt_core.oom import is_oom

            if is_oom(e):
                raise
            print(f"{PREFIX} SERVED warning=inprocess/{name}.py failed to load: {type(e).__name__}: {e}", flush=True)
            continue
        _TREE[name] = mod
        if bool(getattr(mod, "INSTALL_AFTER_ADDON", False)) != late:
            continue
        if mod.wanted():
            try:
                mod.install()
            except Exception as e:
                from opt_core.oom import is_oom

                if is_oom(e):
                    raise
                print(f"{PREFIX} SERVED warning={lever} install failed: {type(e).__name__}: {e}", flush=True)


def _count_hoist() -> None:
    """Wrap the hoisted diffusion sampler with a call counter."""
    try:
        from af3_flashpairformer import diffusion_hoist as dh
        from alphafold3.model import model as af3_model
    except Exception as e:
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        _HOIST["probe_error"] = type(e).__name__
        return
    stock = (getattr(dh, "_STOCK", None) or {}).get("sample")
    current = af3_model.Model._sample_diffusion
    if stock is None or current is stock:
        return
    _HOIST["installed"] = True

    def _sample_diffusion_counted(self, *args, **kwargs):
        _HOIST["calls"] += 1
        return current(self, *args, **kwargs)

    try:
        import haiku as hk

        _sample_diffusion_counted = hk.transparent(_sample_diffusion_counted)
    except Exception as e:
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        return
    af3_model.Model._sample_diffusion = _sample_diffusion_counted
    _HOIST["counted"] = True


def _served_line() -> str:
    try:
        import af3_flashpairformer as fpf

        sites = fpf.served_report()
    except Exception as e:
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        return f"{PREFIX} SERVED error={type(e).__name__}: {e}"
    counts = {(k, t): 0 for k in ("trimul", "triatt") for t in ("fused", "fallback")}
    shapes = []
    for (kernel, tag, shape, dtype), n in sorted(sites.items(), key=str):
        counts[(kernel, tag)] = counts.get((kernel, tag), 0) + int(n)
        if tag == "fallback":
            shapes.append(f"{kernel}:{'x'.join(str(d) for d in shape)}:{dtype}")
    hoist = (
        (f"probe_error:{_HOIST['probe_error']}" if _HOIST["probe_error"] else "off")
        if not _HOIST["installed"]
        else (str(_HOIST["calls"]) if _HOIST["counted"] else "uncounted")
    )
    held = {}
    try:
        st = fpf.status()
        tiles = str(st.get("tile_table") or "unknown").replace(" ", "_")
        cc = str(st.get("compute_capability") or "unknown").replace(" ", "")
        held = dict(st.get("held") or {})
    except Exception as e:
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        tiles, cc = f"error:{type(e).__name__}", "unknown"
    d = _TREE["dattn"].report() if _TREE["dattn"] else {"installed": False, "traced": 0, "sites": {}}
    dattn = str(d["traced"]) if d["installed"] else "off"
    sites = ",".join(f"{k}:{v}" for k, v in sorted(d["sites"].items())) or "none"
    t = _TREE["ttr"].report() if _TREE["ttr"] else {"installed": False, "fused": 0, "routed": 0, "fallback": {}}
    ttr = str(t["fused"]) if t["installed"] else "off"
    ttr_fb = ",".join(f"{k}:{v}" for k, v in sorted(t["fallback"].items())) or "none"
    b = _TREE["sampler_bf16"].report() if _TREE["sampler_bf16"] else {"installed": False, "traced": 0, "sites": {}}
    sbf16 = str(b["traced"]) if b["installed"] else "off"
    sbf16_sites = ",".join(f"{k}:{v}" for k, v in sorted(b["sites"].items())) or "none"
    x = (
        _TREE["triatt_xla"].report()
        if _TREE["triatt_xla"]
        else {"installed": False, "traced": 0, "rows": {}, "aside": {}}
    )
    txla = str(x["traced"]) if x["installed"] else "off"
    txla_rows = ",".join(f"{k}:{v}" for k, v in sorted(x["rows"].items())) or "none"
    txla_aside = ",".join(f"{k}:{v}" for k, v in sorted(x["aside"].items())) or "none"
    aa = (
        _TREE["atom_attn"].report()
        if _TREE["atom_attn"]
        else {"installed": False, "traced": 0, "sites": {}, "fallback": {}}
    )
    atomattn = str(aa["traced"]) if aa["installed"] else "off"
    atomattn_sites = ",".join(f"{k}:{v}" for k, v in sorted(aa["sites"].items())) or "none"
    atomattn_fb = ",".join(f"{k}:{v}" for k, v in sorted(aa["fallback"].items())) or "none"
    h = (
        _TREE["hoist_logits"].report()
        if _TREE["hoist_logits"]
        else {"installed": False, "traced": {"step": 0}, "skipped": "", "dtype": None}
    )
    hlog = str(h["traced"]["step"]) if h["installed"] else ("skipped" if h["skipped"] else "off")
    hlog_dtype = (h["dtype"] or "none") if h["installed"] else (h["skipped"] or "none")
    c = _TREE["cond_share"].report() if _TREE["cond_share"] else {"installed": False, "traced": 0}
    cshare = str(c["traced"]) if c["installed"] else "off"
    a = (
        _TREE["atom_cond_hoist"].report()
        if _TREE["atom_cond_hoist"]
        else {"installed": False, "precomputed": 0, "enc": 0, "dec": 0, "passed": 0, "aside": {}}
    )
    ach_aside = ",".join(f"{k}:{v}" for k, v in sorted((a.get("aside") or {}).items())) or "none"
    achoist = (
        (str(a["precomputed"]) if (a["precomputed"] or "no_hoist_step" not in (a.get("aside") or {})) else "skipped")
        if a["installed"]
        else "off"
    )
    achoist_sites = (f"enc:{a['enc']},dec:{a['dec']},passed:{a['passed']}") if a["installed"] else "none"
    cd = (
        _TREE["trimul_cd"].report()
        if _TREE["trimul_cd"]
        else {"installed": False, "traced": 0, "rows": {}, "aside": {}}
    )
    tcd = str(cd["traced"]) if cd["installed"] else "off"
    tcd_rows = ",".join(f"{k}:{v}" for k, v in sorted(cd["rows"].items())) or "none"
    tcd_aside = ",".join(f"{k}:{v}" for k, v in sorted(cd["aside"].items())) or "none"
    tcd_word = (cd.get("word") or "none") if cd["installed"] else "none"
    tcd_uncov = ",".join(f"{k}:{v}" for k, v in sorted((cd.get("uncovered") or {}).items())) or "none"
    return (
        f"{PREFIX} SERVED trimul fused={counts[('trimul', 'fused')]} fallback={counts[('trimul', 'fallback')]} triatt "
        f"fused={counts[('triatt', 'fused')]} fallback={counts[('triatt', 'fallback')]} "
        f"fallback_shapes={','.join(shapes) or 'none'} hoist={hoist} tiles={tiles} cc={cc} dattn={dattn} "
        f"dattn_sites={sites} ttr={ttr} ttr_routed={t['routed']} ttr_fallback={ttr_fb} sbf16={sbf16} "
        f"sbf16_sites={sbf16_sites} txla={txla} txla_rows={txla_rows} txla_aside={txla_aside} atomattn={atomattn} "
        f"atomattn_sites={atomattn_sites} atomattn_fallback={atomattn_fb} hlog={hlog} hlog_dtype={hlog_dtype} "
        f"cshare={cshare} achoist={achoist} achoist_sites={achoist_sites} "
        f"achoist_aside={ach_aside if a['installed'] else 'none'} tcd={tcd} tcd_rows={tcd_rows} tcd_aside={tcd_aside} "
        f"tcd_word={tcd_word} tcd_uncovered={tcd_uncov}"
        + (" held=" + ",".join(f"{k}:{w}" for k, w in sorted(held.items())) if held else "")
    )


def held_kernels() -> dict:
    """Return FlashPairformer kernels that cannot run on this GPU."""
    try:
        import af3_flashpairformer as fpf

        return dict((fpf.status() or {}).get("held") or {})
    except Exception as e:  # noqa: BLE001
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        return {}


def refusal_line(held: dict) -> str:
    names = ",".join(
        f"{FPF_LEVERS.get(k, k)}={w}" for k, w in sorted(held.items(), key=lambda kw: FPF_LEVERS.get(kw[0], kw[0]))
    )
    return (
        f"{PREFIX} NOT ACTIVE: {names}: this GPU's compute capability isn't supported. Use --mode off, or --mode "
        f"exact on compute capability 8.0 or newer; exit {EXIT_NOT_ACTIVE}"
    )


def refuse_held() -> None:
    """Exit with an error if a FlashPairformer kernel cannot run on this GPU."""
    held = held_kernels()
    if held:
        print(refusal_line(held), flush=True)
        sys.exit(EXIT_NOT_ACTIVE)


def _lnp_line() -> str:
    """Return the LayerNorm optimization's report line."""
    mod = _TREE.get("lnp")
    if mod is None:
        return f"{PREFIX} LNP served=off word=none rows=none units=none routed=none aside=none uncovered=none"
    try:
        return mod.line()
    except Exception as e:
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        return (
            f"{PREFIX} LNP served=error:{type(e).__name__} word=none rows=none units=none routed=none "
            "aside=none uncovered=none"
        )


def _report() -> None:
    sys.stdout.flush()
    print(_served_line(), flush=True)
    print(_lnp_line(), flush=True)


def _upstream_code() -> list:
    """List upstream's network code as (owner, name, value), before optimizations replace it."""
    from alphafold3.model import model

    found = [(model.Model, "_sample_diffusion", model.Model._sample_diffusion)]
    for path, module in list(sys.modules.items()):
        if path.startswith(("alphafold3.model.network.", "alphafold3.model.components.")):
            found += [(module, name, value) for name, value in vars(module).items() if callable(value)]
    return found


def main() -> None:
    args = sys.argv[1:]
    if len(args) < 2:
        sys.exit(f"usage: {sys.argv[0]} <add-on launcher> <script> [flags...]")
    atexit.register(_report)
    launcher = args[0]
    install_cache_key()
    install_template_guard()
    upstream = _upstream_code()
    _install_tree_levers()
    if _TREE.get("hoist_logits"):
        _TREE["hoist_logits"].UPSTREAM = upstream
    sys.path.insert(0, os.path.dirname(os.path.abspath(launcher)))  # af3_flashpairformer is next to its launcher.
    try:
        import af3_flashpairformer  # noqa: F401
    except Exception as e:
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        print(
            f"{PREFIX} SERVED warning=af3_flashpairformer import failed before launch: {type(e).__name__}: {e}",
            flush=True,
        )
    else:
        _install_tree_levers(late=True)
        _count_hoist()
        refuse_held()
    sys.argv = args
    runpy.run_path(launcher, run_name="__main__")


if __name__ == "__main__":
    main()
