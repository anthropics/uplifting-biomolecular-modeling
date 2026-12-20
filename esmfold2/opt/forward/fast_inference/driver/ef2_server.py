#!/usr/bin/env python3
"""Apply ESMFold2 optimizations to a loaded model and write prediction outputs."""

import os, sys, datetime

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_ef2_om as KIT

MODES = {'opt7x': ('fused', 'tg+sg+eg+ec+fc+pb+ls+rg', 't6,t3,t5', 'atom:ax;fz;msa2:mh;pair:xtr,xte;hoist:trimul,glue,disto;ln:xln;dit:ro'),
         'opt14_msa': ('fused', 'tg+sg+eg+ec+fc+pb+msa+ls+rg', 't3,t5,t10', 'trimul:tx;atom:ax,af;fz;msa2:m15,m16,m17,mh;pair:t15,t15msa,t16;hoist:disto;ln:xln;dit:ro,kd,dit')}
TRIMUL_TIER = {'opt7x': 'exact', 'opt14_msa': 'fast'}  # TriMul mode to use when a MODES entry enables `tx`.
# Each MODES entry is (base, ef2_opt flags, ef2_w4 flags, "<group>:<flags>;...").
GROUPS = ("trimul", "atom", "fz", "msa2", "pair", "hoist", "ln", "dit", "mk", "msa")
TX_WORDS = ("tx",)
TRIMUL_LEVERS = TX_WORDS
PACKAGE_MODE_ENV = "ESMFOLD2_OPT"
TRIMUL_TIER_ENV = "EF2_TRIMUL_TIER"
PAIR_V2_LEVERS = ("t15", "t15msa", "xtr")
XTE_LEVERS = ("xte",)
# Sub-options accepted by configure(knobs=), keyed as `<flag>.<option>`.
KNOBS = {
    "af.gemm": ("ef2_atom", "gemm"),
    "dit.gemm": ("ef2_dit", "gemm"),
    "dit.cond": ("ef2_dit", "cond"),
    "dit.attn": ("ef2_dit", "attn"),
    "dit.attn_precision": ("ef2_dit", "attn_precision"),
}
KNOB_DEFAULTS = {
    "af.gemm": "bf16",
    "dit.gemm": "bf16",
    "dit.cond": "bf16",
    "dit.attn": "flash",
    "dit.attn_precision": "bf16",
}


def utc():
    return datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"


def parse_extra(extra):
    """Parse the fourth MODES field into {group: [flags]}."""
    out = {}
    for tok in [t.strip() for t in str(extra or "").split(";") if t.strip()]:
        name, _, flags = tok.partition(":")
        if name not in GROUPS:
            raise ValueError(f"ef2_server.MODES: unknown group {name!r} in {extra!r} (known: {', '.join(GROUPS)})")
        out[name] = [f for f in flags.replace("+", ",").split(",") if f]
    return out


def _keep(flags, off):
    return [f for f in flags if f not in off]


def check_composition(mode, off=()):
    """Validate the `trimul` and `pair` groups of MODES[mode], excluding flags in `off`."""
    if mode not in MODES:
        raise ValueError(f"ef2_server: unknown mode {mode!r} (known: {sorted(MODES)})")
    w4 = MODES[mode][2]
    groups = parse_extra(MODES[mode][3] if len(MODES[mode]) > 3 else "")
    fl4 = set(_keep([f for f in (w4 or "").replace("+", ",").split(",") if f], off))
    trimul_flags = _keep(groups.get("trimul", []), off)
    if trimul_flags:
        unknown = [f for f in trimul_flags if f not in TX_WORDS]
        if unknown:
            raise ValueError(
                f"ef2_server.MODES[{mode!r}]: trimul:{','.join(trimul_flags)} contains unknown optimizations "
                f"{unknown} (known: {', '.join(TX_WORDS)})"
            )
    pair_flags = _keep(groups.get("pair", []), off)
    unknown = [f for f in pair_flags if f not in PAIR_V2_LEVERS + ("t16",) + XTE_LEVERS]
    if unknown:
        raise ValueError(
            f"ef2_server.MODES[{mode!r}]: pair:{','.join(pair_flags)} contains unknown optimizations {unknown} "
            f"(known: {', '.join(PAIR_V2_LEVERS + ('t16',) + XTE_LEVERS)})"
        )
    if "xte" in pair_flags and ("t16" in pair_flags or "t15" in pair_flags):
        raise ValueError(
            f"ef2_server.MODES[{mode!r}]: pair:{','.join(pair_flags)} cannot combine xte with t16 or t15 (xte is for "
            "exact mode, t16 and t15 for fast mode)"
        )
    if "xtr" in pair_flags and ("t16" in pair_flags or "t15msa" in pair_flags):
        raise ValueError(
            f"ef2_server.MODES[{mode!r}]: pair:{','.join(pair_flags)} cannot combine xtr with t16 or t15msa (xtr is "
            "for exact mode, t16 and t15msa for fast mode)"
        )
    if "t16" in pair_flags and ("t15" in pair_flags or "t15msa" in pair_flags):
        raise ValueError(
            f"ef2_server.MODES[{mode!r}]: pair:{','.join(pair_flags)} cannot combine t16 with t15 or t15msa (t16 is "
            "for compute capability 9.0 GPUs, t15 and t15msa for other GPUs)"
        )
    return dict(w4=sorted(fl4), trimul=trimul_flags, pair=pair_flags)


def trimul_tier(mode):
    """Return the TriMul mode, which EF2_TRIMUL_TIER or ESMFOLD2_OPT=big can override."""
    ov = (os.environ.get(TRIMUL_TIER_ENV) or "").strip()
    if ov:
        return ov
    if (os.environ.get(PACKAGE_MODE_ENV) or "").strip().lower() == "big":
        return "big"
    return TRIMUL_TIER.get(mode, "fast")


def configure(model, mode, builder=None, off=(), knobs=None):
    """Install the optimizations of MODES[mode], minus those in `off`, on `model`.

    Returns a description of what was installed.
    """
    check_composition(mode, off)
    base, opt, w4 = MODES[mode][0], MODES[mode][1], MODES[mode][2]
    groups = parse_extra(MODES[mode][3] if len(MODES[mode]) > 3 else "")
    off = set(off or ())
    kn = dict(KNOB_DEFAULTS)
    kn.update(knobs or {})
    unknown = sorted(set(kn) - set(KNOBS))
    if unknown:
        raise ValueError(f"ef2_server.configure: unknown knob(s) {unknown} (known: {sorted(KNOBS)})")
    desc = []
    if base == "fused":
        model.set_kernel_backend("fused")
        model.set_chunk_size(None)
        desc.append("set_kernel_backend('fused'); set_chunk_size(None)")
    else:
        raise ValueError(f"configure({mode}): base {base!r} is not supported, expected 'fused'")
    # Install in this order, before any graph capture, or replayed graphs would miss optimizations.
    _captured = [n for n, m in model.named_modules() if getattr(m, "_ef2opt_graphs", None)]
    assert not _captured, (
        f"configure({mode}): ef2_opt already has captured graphs on {len(_captured)} module(s) ({_captured[:3]}). "
        "Call ef2_opt.clear_graphs(model) before configuring again."
    )
    if "ef2_opt" in sys.modules:
        sys.modules["ef2_opt"].drop_graphs_before_a_configure()
    env_mk = os.environ.get("EF2_MK")  # When set, "1" enables ef2_mk_sampler and other values disable it.
    env_msa = os.environ.get("EF2_MSA")  # When set, overrides the flags passed to ef2_msa.
    want_mk = (env_mk == "1") if env_mk is not None else ("mk" in groups)
    want_mk = want_mk and "mk" not in off
    msa_flags = env_msa if env_msa is not None else ",".join(groups.get("msa", []))
    msa_flags = ",".join(_keep([f for f in msa_flags.split(",") if f], off))
    if want_mk:  # ef2_mk_sampler must be enabled before ef2_opt.install.
        import ef2_mk_sampler

        desc.append(f"ef2_mk_sampler.enable(model) -> {ef2_mk_sampler.enable(model)}")
    if msa_flags and msa_flags.lower() not in ("0", "off", "none"):
        import ef2_msa  # ef2_msa.enable must run before ef2_w4.enable and ef2_opt.install.

        if getattr(model, "msa_encoder", None) is not None:
            desc.append(
                f"ef2_msa.enable(model, {msa_flags}) -> {ef2_msa.enable(model, **ef2_msa.parse_flags(msa_flags))}"
            )
        else:
            desc.append("ef2_msa: skipped, the Fast model has no msa_encoder")
    fl4 = set(_keep([f for f in (w4 or "").replace("+", ",").split(",") if f], off))
    if fl4:
        import ef2_w4  # enable() patches kernels process-wide and must run before ef2_opt graph capture.

        d4 = ef2_w4.enable(
            model,
            transition_nolin=("t1" in fl4),
            tiles=(True if "t3" in fl4 else None),
            weight_cache=("t5" in fl4),
            transition_rowblock=("t6" in fl4),
            transition_fused=("t10" in fl4),
        )
        desc.append(f"ef2_w4.enable({sorted(fl4)}) -> {d4}")
    trimul_flags = _keep(groups.get("trimul", []), off)
    if "tx" in trimul_flags:
        import ef2_w4

        word = trimul_tier(mode)
        desc.append(f"ef2_w4.enable_tx({word!r}) -> {ef2_w4.enable_tx(word)}")
    atom_flags = _keep(groups.get("atom", []), off)
    if atom_flags:  # ef2_atom must be installed before ef2_opt.install.
        import ef2_atom

        kw = ef2_atom.parse_flags(",".join(atom_flags))
        if kw.get("fused_block"):
            kw["gemm"] = kn["af.gemm"]
        desc.append(
            f"ef2_atom.install(model, {atom_flags}{', gemm=' + kn['af.gemm'] if kw.get('fused_block') else ''}) -> "
            f"{ef2_atom.install(model, **kw)}"
        )
    if "fz" in groups and "fz" not in off:
        import ef2_feats

        desc.append(f"ef2_feats.enable() -> {ef2_feats.enable()}")
    if opt:
        import ef2_opt

        fl = set(_keep(opt.split("+"), off))
        info = ef2_opt.install(
            model,
            trunk_graphs=("tg" in fl),
            sampler_graphs=("sg" in fl),
            fuse_msa_trimul=("msa" in fl),
            encoder_graphs=("eg" in fl),
            pair_bias_cache=("pb" in fl),
            esmc_cache=("ec" in fl),
            builder=(builder if "fc" in fl else None),
            loop_static=("ls" in fl or "rg" in fl),
            recycle_graph=("rg" in fl),
        )
        desc.append(f"ef2_opt.install({sorted(fl)}) -> {info}")
    msa2_flags = _keep(groups.get("msa2", []), off)
    if msa2_flags:
        import ef2_msa_v2

        desc.append(
            f"ef2_msa_v2.install(model, {','.join(msa2_flags)}) -> {ef2_msa_v2.install(model, ','.join(msa2_flags))}"
        )
    pair_flags = _keep(groups.get("pair", []), off)
    v2_flags = [f for f in pair_flags if f in PAIR_V2_LEVERS]
    if v2_flags:
        import ef2_pair_v2

        desc.append(
            f"ef2_pair_v2.install(model, {','.join(v2_flags)}) -> "
            f"{ef2_pair_v2.install(model, trunk='t15' in v2_flags, msa='t15msa' in v2_flags, xtr='xtr' in v2_flags)}"
        )
    if "t16" in pair_flags:
        import ef2_transition_cute

        desc.append(
            f"ef2_transition_cute.install(model, t16) -> {ef2_transition_cute.install(model, trunk=True, msa=True)}"
        )
    if "xte" in pair_flags:
        import ef2_xte

        desc.append(f"ef2_xte.install(model) -> {ef2_xte.install(model)}")
    hoist_flags = _keep(groups.get("hoist", []), off)
    if hoist_flags:
        import ef2_hoist

        desc.append(
            f"ef2_hoist.install(model, {','.join(hoist_flags)}) -> "
            f"{ef2_hoist.install(model, strict=True, **{f: True for f in hoist_flags})}"
        )
    ln_flags = _keep(groups.get("ln", []), off)
    if ln_flags:
        import ef2_xln

        desc.append(
            f"ef2_xln.install(model, {','.join(ln_flags)}) -> {ef2_xln.install(model, **{f: True for f in ln_flags})}"
        )
    if os.environ.get("EF2_CONF_PER_SAMPLE", "0") == "1":
        import ef2_conf

        desc.append(f"ef2_conf.install(model) -> {ef2_conf.install(model)}")
    dit_flags = _keep(groups.get("dit", []), off)
    if dit_flags:
        import ef2_dit  # Install last, since it wraps the already patched sampler.

        if "ro" not in dit_flags:
            raise ValueError(
                f"ef2_server.MODES[{mode!r}]: dit:{','.join(dit_flags)} requires ro (kd and dit depend on "
                "the sampling optimization)"
            )
        fast = "dit" in dit_flags
        kw = dict(
            rollout=True,
            graph=True,
            static_once=True,
            bias_f32=True,
            kabsch=("device" if "kd" in dit_flags else "torch"),
            graph_budget_tokens=None,
            dit=fast,
            gemm=(kn["dit.gemm"] if fast else "fp32"),
            cond=(kn["dit.cond"] if fast else "fp32"),
            attn=(kn["dit.attn"] if fast else "sdpa"),
            attn_precision=(kn["dit.attn_precision"] if fast else "ieee"),
            fused_ew=fast,
        )
        # bf16 attention gives wrong results on float32 inputs.
        if kw["gemm"] != "bf16" and kw["attn_precision"] == "bf16":
            kw["attn_precision"] = "ieee"
        desc.append(f"ef2_dit.install(model, {','.join(dit_flags)}: {kw}) -> {ef2_dit.install(model, **kw)}")
    if off:
        desc.append(f"off={','.join(sorted(off))}")
    return "; ".join(desc)


NPZ_SUFFIX = "_pae.npz"
ROW_RESULT_FIELDS = ("iptm", "ptm")
NPZ_RESULT_FIELDS = ("pair_chains_iptm",)


def result_array(r, name, dtype):
    """Return an upstream result field as a numpy array, or None if absent."""
    v = getattr(r, name, None)
    if v is None:
        return None
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    elif hasattr(v, "numpy"):
        v = v.numpy()
    return np.asarray(v, dtype=dtype)


def write_outputs(res, item, variant, seed, meta, cif_dir, save_struct, gpu_name, wall):
    """Return a result row per sample and, if `save_struct`, write its mmCIF and npz files.

    `meta` is (msa_depths, asym_id, mol_type, n_tokens).
    """
    depths, asym, mol, ntok = meta
    rows = []
    for si, r in enumerate(res if isinstance(res, list) else [res]):
        pae = r.pae.numpy().astype(np.float32)
        plddt = r.plddt.numpy().astype(np.float32)
        stem = f"{item['complex_id']}__{variant}__s{'none' if seed is None else seed}_x{si}"
        if save_struct:
            with open(os.path.join(cif_dir, stem + ".cif"), "w") as f:
                f.write(r.complex.to_mmcif())
            arrays = dict(pae=pae.astype(np.float16), plddt=plddt.astype(np.float16), asym_id=asym, mol_type=mol)
            for name in NPZ_RESULT_FIELDS:
                a = result_array(r, name, np.float32)
                if a is not None:
                    arrays[name] = a
            np.savez_compressed(os.path.join(cif_dir, stem + NPZ_SUFFIX), **arrays)
        rows.append(
            dict(
                complex_id=item["complex_id"],
                variant=variant,
                seed=seed,
                sample_index=si,
                status="ok",
                **{name: KIT.fget(r, name) for name in ROW_RESULT_FIELDS},
                n_tokens=int(pae.shape[0]),
                msa_depths=depths,
                pred_file=(f"{stem}.cif" if save_struct else None),
                gpu=gpu_name,
                wall_s=round(wall, 3),
                utc=utc(),
            )
        )
    return rows
