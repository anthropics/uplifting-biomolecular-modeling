"""Map each package mode to the optimizations it enables."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

from . import kit as K

MODES: Tuple[str, ...] = ("exact", "fast", "big", "off")
DETERMINISM: Tuple[Tuple[str, str], ...] = (  # How each mode's outputs compare with upstream's under `--det 1`.
    ("exact", "bitwise"),
    ("fast", "band"),  # Within upstream's seed-to-seed spread, not bit-identical.
    ("big", "band"),
    ("off", "stock"),
)
DEFAULT_MODE = "fast"
STOCK_ARM = "stock"


@dataclass(frozen=True)
class KitMode:
    mode: str
    arm: str  # Optimizations to enable, joined with `+`.
    line: str
    # 1 = bitwise equal to upstream under `--det 1`, 2 = small numerical differences, None = upstream.
    tier: Optional[int]
    promise: str
    memory_preset: Optional[Dict[str, object]] = None  # Upstream inference settings applied in `big` mode.
    triattn_floor: Optional[int] = None  # Minimum token count for flash triangle attention (currently unused).


TRIATTN_FLOOR: Optional[int] = None

# Fixed chunk size for `big` mode, one of upstream's sizes, as in configs_base.py infer_setting.
MEMORY_PRESET: Dict[str, object] = {"infer_setting.chunk_size": 128, "infer_setting.dynamic_chunk_size": False}

KIT_MODES: Dict[str, KitMode] = {
    "exact": KitMode(
        "exact",
        "exact+gblock+triexact+xtr+sg+hoist+keep_pool+summary_hostidx+dit_attn_exact+lazy_init+template_dedupe+sampler_prep+atom_attn_exact+tmpl_triatt+tmpl_xtr+tmpl_trimul_exact",
        "T1+hoist",
        1,
        "bit-identical to the original Protenix with --det 1 and the required library versions",
    ),
    "fast": KitMode(
        "fast",
        "fast+gflash+tricuda+ttr+sg+hoist+keep_pool+summary_hostidx+ditattn+ditattnfp16+atomattn+lazy_init+template_dedupe+tmpl_triatt+sampler_prep+pfattn+opm_fused+pwa_fused+cond_dedupe+dit_fused+dit_lowp+atom_fused+tmpl_trimul+tmpl_xtr+tmpl_pairfused",
        "T2+hoist",
        2,
        "numerical error comparable to the original Protenix, but not bit-identical",
        triattn_floor=TRIATTN_FLOOR,
    ),
    "big": KitMode(
        "big",
        "fast+gflash+tricuda+ttr+sg+hoist+keep_pool+summary_hostidx+ditattn+ditattnfp16+atomattn+lazy_init+template_dedupe+tmpl_triatt+sampler_prep+pfattn+opm_fused+pwa_fused+cond_dedupe+dit_fused+dit_lowp+atom_fused+tmpl_trimul+tmpl_xtr+tmpl_pairfused",
        "big",
        2,
        "uses less memory to fit larger inputs on the same GPU, with accuracy similar to fast mode but lower speed",
        MEMORY_PRESET,
        TRIATTN_FLOOR,
    ),
    "off": KitMode(
        "off",
        STOCK_ARM,
        "stock",
        None,
        "the original Protenix at the required version, without the kit's optimizations",
    ),
}

# Each optimization's numerics class and where it is implemented.
LEVERS: Dict[str, dict] = {
    # the exact-class triangle multiplication (c_z = c_hidden = 128) served through the shared
    # core's TriMul provider by the `exact` TIER word per (cc, precision, N-bucket, direction) key
    # (kit 0.2.38: opt_core.kernels.trimul select(word='exact') names the row,
    # triangle_multiplication(selection=...) serves it): `native_exact` where the pinned stack's
    # table vouches it bit for bit against the stock kernel (bf16 trunk keys on H100 and A100 at
    # opt_core >= 0.5.104), the cuEquivariance library row `cueq` at the fp32 / tf32
    # confidence-head keys; a key the provider refuses by name keeps upstream's statement
    # (`stock:trimul:<refusal>`); no row word, no size floor, no kit-side kernel statement; LEVER
    # `row=` / `served_by=` / `selections=` / `bind=tier:exact`
    "exact": {"class": "exact", "file": "opt_core/kernels/trimul"},
    "fast": {"class": "tolerance", "file": "opt_core/kernels/trimul"},
    "gblock": {"class": "exact", "file": "opt_core/attn/pair_fused.py"},
    "gflash": {"class": "tolerance", "file": "opt_core/attn/pair_fused.py"},
    "tricuda": {"class": "tolerance", "file": "opt_core/kernels/triattn"},
    "triexact": {"class": "exact", "file": "opt_core/kernels/triattn"},
    "xtr": {"class": "exact", "file": "opt_core/kernels/transition"},
    "ttr": {"class": "tolerance", "file": "opt_core/kernels/transition"},
    "sg": {"class": "exact", "file": "lib/graphs_src/infopt_graphs"},
    "sampler_prep": {"class": "exact", "file": "lib/graphs_src/infopt_graphs"},
    "hoist": {"class": "exact", "file": "lib/graphs_src/dit_hoist.py"},
    "lazy_init": {"class": "exact", "file": "lib/ptx1_lazy_init.py"},
    "keep_pool": {"class": "exact", "file": "lib/ptx1_keep_pool.py"},
    "template_dedupe": {"class": "exact", "file": "ptxfpf/ptx1_templ.py"},
    "tmpl_triatt": {"class": "exact", "file": "ptxfpf/ptx1_templ.py"},
    "tmpl_trimul": {"class": "tolerance", "file": "ptxfpf/ptx1_templ.py"},
    "tmpl_trimul_exact": {"class": "exact", "file": "ptxfpf/ptx1_templ.py"},
    "tmpl_pairfused": {"class": "tolerance", "file": "ptxfpf/ptx1_templ.py"},
    "tmpl_xtr": {"class": "exact", "file": "ptxfpf/ptx1_templ.py"},
    "summary_hostidx": {"class": "exact", "file": "lib/ptx1_summary_host.py"},
    "ditattn": {"class": "tolerance", "file": "ptxfpf/apb_ptx1.py"},
    "ditattnfp16": {"class": "tolerance", "file": "ptxfpf/apb_ptx1.py"},
    "atomattn": {"class": "tolerance", "file": "ptxfpf/apb_ptx1.py"},
    "dit_attn_exact": {"class": "exact", "file": "opt_core/kernels/apb/dit_exact"},
    "pfattn": {"class": "tolerance", "file": "ptxfpf/trunk2_ptx1.py"},
    "opm_fused": {"class": "tolerance", "file": "ptxfpf/trunk2_ptx1.py"},
    "pwa_fused": {"class": "tolerance", "file": "ptxfpf/trunk2_ptx1.py"},
    "cond_dedupe": {"class": "tolerance", "file": "ptxfpf/ditfast_ptx1.py"},
    "dit_fused": {"class": "tolerance", "file": "ptxfpf/ditfast_ptx1.py"},
    "dit_lowp": {"class": "tolerance", "file": "ptxfpf/ditfast_ptx1.py"},
    "atom_fused": {"class": "tolerance", "file": "ptxfpf/ditfast_ptx1.py"},
    "atom_attn_exact": {"class": "exact", "file": "ptxfpf/ditfast_ptx1.py"},
}


def check_mode(mode: Optional[str]) -> Optional[str]:
    if mode is None:
        return None
    m = str(mode).strip().lower()
    if m not in MODES:
        raise ValueError(f"unknown mode {mode!r} (expected one of {'|'.join(MODES)})")
    return m


@dataclass(frozen=True)
class Resolution:
    mode: str
    arm: str
    trimul: str
    levers: Tuple[str, ...]
    tier: Optional[int]
    line: str
    memory_preset: Optional[Dict[str, object]] = None
    triattn_floor: Optional[int] = None
    ablated: Tuple[str, ...] = ()  # Optimizations disabled by MODEL_OPT_LEVERS_OFF, in request order.
    mode_arm: Optional[str] = None  # The mode's optimization string before ablation.
    capped: Tuple[str, ...] = ()
    graph_cap: Optional[Dict[str, object]] = None


# Token caps above which the sampler CUDA graph and DiT pair-bias hoist are dropped, since their memory grows with N^2.
GRAPH_CAP_LEVERS = ("sg", "hoist", "sampler_prep")
SAMPLER_GRAPH_MAXTOK_ENV = "PTX_SAMPLER_GRAPH_MAXTOK"
SAMPLER_GRAPH_MAXTOK = {"exact": 1536, "fast": 1999}  # For GPUs with at least SAMPLER_GRAPH_MEM_MIB.
SAMPLER_GRAPH_MAXTOK_SMALL = {"exact": 768, "fast": 999}  # Upper limits for smaller GPUs.
SAMPLER_GRAPH_MEM_MIB = 64 * 1024
CAP_REASON = "above_cap"


def sampler_graph_maxtok(mode: str, memory_mib: Optional[int]) -> int:
    """Return the sampler-graph token cap for `mode`, or 0 for none.

    If `memory_mib` is None, use the large-GPU cap.
    """
    table = (
        SAMPLER_GRAPH_MAXTOK
        if memory_mib is None or int(memory_mib) >= SAMPLER_GRAPH_MEM_MIB
        else SAMPLER_GRAPH_MAXTOK_SMALL
    )
    return int(table.get(mode, 0))


def device_memory_mib() -> Optional[int]:
    """Return GPU 0's total memory in MiB from nvidia-smi, or None."""
    from opt_core import gates as G

    mem = G.nvidia_smi_probe(keys=("memory_mib",)).get("memory_mib")
    return int(mem) if mem is not None else None


def graph_cap(mode: str, environ=None) -> Dict[str, object]:
    """Return the graph token cap and its source."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(SAMPLER_GRAPH_MAXTOK_ENV, "") or "").strip()
    if raw:
        try:
            cap = int(raw)
        except ValueError:
            raise RuntimeError(
                f"invalid {SAMPLER_GRAPH_MAXTOK_ENV}={raw!r}, expected an integer >= 0 (0 means no cap)"
            ) from None
        if cap < 0:
            raise RuntimeError(f"invalid {SAMPLER_GRAPH_MAXTOK_ENV}={raw!r}, expected an integer >= 0 (0 means no cap)")
        return {"cap": cap, "source": "environment", "memory_mib": None}
    mem = device_memory_mib()
    return {"cap": sampler_graph_maxtok(mode, mem), "source": "device", "memory_mib": mem}


def _apply_graph_cap(res: "Resolution", kit_dir: Optional[str], environ) -> "Resolution":
    """Drop the GRAPH_CAP_LEVERS optimizations if the run's largest input exceeds the cap."""
    carried = tuple(lv for lv in GRAPH_CAP_LEVERS if lv in res.levers)
    if not carried:
        return res
    from . import big as B

    try:
        size = B.size_of_run(environ)
    except B.BigError as e:
        raise RuntimeError(f"{e}") from None
    cap = graph_cap(res.mode, environ)
    n = size.get("n_token")
    facts = dict(cap, n_token=n, n_token_source=size.get("source"))
    if n is None or not cap["cap"] or int(n) <= int(cap["cap"]):
        return replace(res, graph_cap=facts)
    capped = tuple(lv for lv in GRAPH_CAP_LEVERS if lv in res.levers)
    arm = "+".join(w for w in res.arm.split("+") if w not in capped)
    trimul, levers = K.parse_arm(arm, kit_dir)
    return replace(res, arm=arm, trimul=trimul, levers=levers, capped=capped, graph_cap=facts)


def resolve(mode: str, kit_dir: Optional[str] = None, environ=None) -> Resolution:
    """Resolve a mode to its validated optimizations, applying MODEL_OPT_LEVERS_OFF."""
    from . import ablation as A

    m = check_mode(mode)
    km = KIT_MODES[m]
    memory_levers: Tuple[str, ...] = ()
    if m == "big":
        from . import big as B  # Import here because big imports this module.

        try:
            comp = B.compose() if environ is None else B.compose(environ)
        except B.BigError as e:
            raise RuntimeError(f"{e}") from None
        km = KitMode(
            km.mode,
            comp["arm"],
            km.line,
            km.tier,
            km.promise,
            km.memory_preset,
            km.triattn_floor if "gflash" in comp["arm"].split("+") else None,
        )
        memory_levers = tuple(B.LINE)
    trimul, levers = K.parse_arm(km.arm, kit_dir)
    for lv in levers:
        if lv not in LEVERS:
            raise RuntimeError(f"mode {m}: optimization {lv!r} is not registered")
    if km.triattn_floor is not None and "gflash" not in levers:
        raise RuntimeError(f"mode {m}: triattn_floor={km.triattn_floor!r} requires gflash, which is not in {km.arm!r}")
    names = A.requested(environ)
    if not names:
        return _apply_graph_cap(
            Resolution(m, km.arm, trimul, levers, km.tier, km.line, km.memory_preset, km.triattn_floor, (), km.arm),
            kit_dir,
            environ,
        )
    trimuls, all_levers = K.lever_grammar(kit_dir)
    known = tuple(t for t in trimuls if t in A.TRIMUL_WORDS) + tuple(all_levers) + _memory_lever_names()
    try:
        A.validate(m, names, km.arm, memory_levers, known)
    except A.AblationError as e:
        raise RuntimeError(str(e)) from None
    arm = A.reduce_arm(km.arm, names)
    trimul, levers = K.parse_arm(arm, kit_dir)
    floor = km.triattn_floor if "gflash" in levers else None
    return _apply_graph_cap(
        Resolution(m, arm, trimul, levers, km.tier, km.line, km.memory_preset, floor, tuple(names), km.arm),
        kit_dir,
        environ,
    )


def _memory_lever_names() -> Tuple[str, ...]:
    """Return `big` mode's memory optimization names so ablation can recognize them."""
    from . import big as B

    return tuple(B.LINE)
