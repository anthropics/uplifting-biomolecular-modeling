"""Define each mode's environment variables, FPF components and optimizations.

`exact` matches upstream bitwise when both use a deterministic `scatter_mean`.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

ENV = "ROSETTAFOLD3_OPT"  # Environment variable that selects the mode.
MODES: Tuple[str, ...] = ("off", "exact", "fast", "big")
DEFAULT_MODE = "fast"
KIT_RELDIR = os.path.join("forward", "rf3_sampler_addon")
FPF_RELDIR = os.path.join("forward", "rf3_fpf_trimul_addon")
GRAPH_FLAGS_RELPATH = os.path.join("patched", "rf3", "graph_flags.py")
FPF_ADAPTER_RELPATH = os.path.join("rf3fpf", "fpf_rf3_adapter.py")
FPF_SYS_PATH = ("rf3fpf",)
FPF_RUNTIME_MEMBERS = ("rf3fpf/fpf_rf3_adapter.py",)

SWITCHES: Tuple[str, ...] = ("RF3_CUDAGRAPH", "RF3_HOIST")
FPF_KNOBS: Dict[str, str] = {"FPF_RF3_TG_MAX": "6"}
FPF_ENV_PREFIXES: Tuple[str, ...] = ("FPF_RF3_", "FPF_TRIMUL_")
FPF_ARM = "fast.fast+gflash+ttr+apb.fast+res+tg+xmul.eager+xln+msa@L1.warm"  # FPF components for `fast` mode.
# FPF components for `exact` mode, using upstream kernels or bit-identical replacements.
FPF_ARM_TG_SAPB = "tg+sapb+xatt+xmul.eager+xln+smsa@L1.warm"
# Names allowed in an FPF component string: TriMul choices and other components.
FPF_TRIMUL = ("stock", "fast")
FPF_COMPONENTS = ("gflash", "ttr", "apb", "sapb", "tg", "dattn", "res", "xmul", "xln", "xatt", "msa", "smsa")
# Allowed `.variant` suffixes per TriMul choice or component.
FPF_SUBWORDS = {
    "fast": ("v4", "tx_sm90a", "esm_v5_fwd", "esm_v61", "fast", "big"),
    "xmul": ("exact", "eager", "esm_v5_fwd", "esm_v61", "cueq"),
    "gflash": ("card", "flash", "k2b", "k2", "cuda_sm90a", "triattn_native", "fast"),
    "xatt": ("exact", "exact_headsplit", "cueq"),
    "apb": ("stmt", "sdpa", "fpf_apb", "apb_attn", "fast", "big"),
    "xln": ("exact", "fast", "big", "exactln", "exactln:triton", "exactln:widen", "fastln", "ln_rows", "aten"),
    "msa": ("card", "pwa", "opm", "both"),
}
FPF_SUBWORD_MODULES = {
    "fast": "rf3fpf/fpf_rf3_trimul_rows.py",
    "xmul": "rf3fpf/fpf_rf3_trimul_rows.py",
    "gflash": "rf3fpf/fpf_rf3_triattn.py",
    "xatt": "rf3fpf/fpf_rf3_triattn.py",
    "apb": "rf3fpf/fpf_rf3_apb_rows.py",
    "xln": "rf3fpf/fpf_rf3_ln_rows.py",
    "msa": "rf3fpf/fpf_rf3_msa_rows.py",
}
FPF_LEVER_STATE = {"L1": True}  # `@L1` means RF3_CUDAGRAPH and RF3_HOIST are on.
FPF_LEVER_SUBS: Tuple[str, ...] = ("warm",)  # `.warm` shortens the sampler's warm-up after the first graph capture.
LEVERS_OF_SUB = {"warm": ("warm",)}
SUB_LEVERS: Tuple[str, ...] = ("warm",)


@dataclass(frozen=True)
class KitMode:
    name: str
    switches: Dict[str, str]
    tree_state: str
    doc: str
    fpf_arm: Optional[str] = None  # FPF component string, such as `FPF_ARM`.
    kit_levers: Tuple[str, ...] = ()


TP_ENV: Dict[str, str] = {
    "ROWPAIR_PARK_ZINIT": "1",
    "ROWPAIR_MSA_HOST": "rank0",
    "ROWPAIR_FREE_ZTRUNK": "1",
    "ROWPAIR_CONF_PARK_ZTRUNK": "1",
    "ROWPAIR_TRANSPOSE_INPLACE": "1",
    "ROWPAIR_DIFF_WORK_GB": "2",
    "ROWPAIR_RANK_THREADS": "auto",
    "ROWPAIR_HOST_SLAB": "lease",
    "ROWPAIR_DIFF_BIAS": "ln_proj",
}


def tp_env() -> Dict[str, str]:
    return dict(TP_ENV)


def reach_env(n_gpu: int = 1) -> Dict[str, str]:
    """Return the environment needed to run on `n_gpu` GPUs."""
    return tp_env() if int(n_gpu) > 1 else {}


KIT_MODES: Dict[str, KitMode] = {
    "fast": KitMode(
        "fast",
        {"RF3_CUDAGRAPH": "1", "RF3_HOIST": "1"},
        "patched",
        "CUDA graphs and hoisting, the fused FPF trunk kernels, the MK-DiT megakernel for the diffusion transformer, "
        "and the confidence head's sample-invariant prologue computed once per input",
        fpf_arm=FPF_ARM,
        kit_levers=("mkdit", "confhoist", "confln", "hostlean", "prefetch", "awrite"),
    ),
    "exact": KitMode(
        "exact",
        {"RF3_CUDAGRAPH": "1", "RF3_HOIST": "1"},
        "patched",
        "CUDA graphs on the original kernels, an exact fused transition kernel and the confidence head's "
        "prologue computed once per input, with output identical to the original RoseTTAFold3 when "
        "scatter_mean is deterministic",
        fpf_arm=FPF_ARM_TG_SAPB,
        kit_levers=("xtr", "confhoist", "hostlean", "prefetch", "awrite"),
    ),
    "off": KitMode("off", {}, "stock", "the original RoseTTAFold3 command line, without optimizations (stock_fold.py)"),
}


def big_mode(base: str) -> KitMode:
    """Derive `big` mode from `base`, dropping CUDA graphs and some FPF components."""
    if base not in ("fast", "exact"):
        raise ValueError(f"big mode must be based on fast or exact, got {base!r}")
    from . import big as _big

    km = KIT_MODES[base]
    arm, gone = _big.fpf_arm_for(km.fpf_arm)
    switches = dict(km.switches)
    switches.update({sw: "0" for sw in _big.DISENGAGED_SWITCHES})
    # Apply big's replacements, such as dtk for mkdit, then drop disabled optimizations.
    kit_levers = tuple(
        lv for lv in (_big.REPLACED_KIT.get(x, x) for x in km.kit_levers) if lv not in _big.DISENGAGED_KIT
    )
    return KitMode(
        "big",
        switches,
        km.tree_state,
        f"the {base} mode without its CUDA graphs ({','.join(f'{k}=0' for k in _big.DISENGAGED_SWITCHES)}) plus the "
        f"memory optimizations (big.LEVERS). FPF configuration {arm!r} ({km.fpf_arm!r} without "
        f"{sorted(gone) or 'nothing'}). Package optimizations: {kit_levers}",
        fpf_arm=arm,
        kit_levers=kit_levers,
    )


BIG_SWITCHES: Dict[str, str] = {**KIT_MODES["exact"].switches, "RF3_CUDAGRAPH": "0"}
KIT_MODES["big"] = KitMode(
    "big",
    BIG_SWITCHES,
    "patched",
    "the fast mode without CUDA graphs (RF3_CUDAGRAPH=0 RF3_HOIST=1) plus the memory optimizations (big.LEVERS), "
    "with the FPF kernels that those optimizations replace disabled",
    fpf_arm=None,
)
assert KIT_MODES["fast"].switches == KIT_MODES["exact"].switches, (
    "big mode requires fast and exact modes to set the same switches (KIT_MODES in modes.py)"
)
# Optimizations installed through the FPF adapter, so they need `fpf_arm` set.
KIT_LEVERS_ON_FPF_SEAM: Tuple[str, ...] = ("dtk",)
KIT_LEVERS: Tuple[str, ...] = ("dtk", "xtr", "mkdit", "confhoist", "confln", "hostlean", "prefetch", "awrite")
DIT_LEVERS: Tuple[str, ...] = ("mkdit", "dtk")  # Diffusion transformer optimizations. A mode may enable at most one.
LEVERS_OF_SWITCH = {"RF3_CUDAGRAPH": ("graph", "graph_safe_ops"), "RF3_HOIST": ("hoist",)}
LEVERS_OF_FPF = {
    "fast": ("fpf_trimul",),
    "gflash": ("fpf_gflash",),
    "ttr": ("fpf_ttr",),
    "apb": ("fpf_apb",),
    "sapb": ("fpf_sapb",),
    "tg": ("fpf_tg",),
    "res": ("fpf_res",),
    "dattn": ("fpf_dattn",),
    "xmul": ("fpf_xmul",),
    "xln": ("fpf_xln",),
    "xatt": ("fpf_xatt",),
    "msa": ("fpf_msa",),
    "smsa": ("fpf_smsa",),
}
FPF_LEVERS: Tuple[str, ...] = (
    "fpf_trimul", "fpf_gflash", "fpf_ttr", "fpf_apb", "fpf_sapb", "fpf_tg", "fpf_res", "fpf_dattn", "fpf_xmul",
    "fpf_xln", "fpf_xatt", "fpf_msa", "fpf_smsa",
)


# cuEquivariance ops and the FPF components that replace their call sites.
CUEQ_OPS: Tuple[str, ...] = ("cueq_triattn", "cueq_trimul")
FPF_TAKES_CUEQ: Dict[str, Tuple[str, ...]] = {"cueq_triattn": ("gflash", "xatt"), "cueq_trimul": ("fast", "xmul")}


@dataclass
class Resolution:
    mode: str
    row: str
    switches: Dict[str, str]
    tree_state: str
    levers: List[str]
    levers_off: List[str]
    notes: List[str] = field(default_factory=list)
    fpf_arm: Optional[str] = None
    fpf_components: List[str] = field(default_factory=list)
    fpf_lever_state: Optional[bool] = None
    fpf_knobs: Dict[str, str] = field(default_factory=dict)
    kit_levers: List[str] = field(default_factory=list)
    withheld: List[str] = field(default_factory=list)
    absent: List[str] = field(default_factory=list)

    @property
    def interpreter(self) -> str:
        return "stock" if self.row == "off" else "opt"


def fpf_components(arm: str) -> Tuple[List[str], Optional[bool]]:
    """Parse an FPF component string into (components, `@L1` flag or None).

    Raise ValueError on unknown components.
    """
    body, _, lv = arm.partition("@")
    lever = None
    if lv:
        step, *subs = lv.split(".")
        if step not in FPF_LEVER_STATE:
            raise ValueError(
                f"FPF configuration {arm!r}: the @ suffix must be one of {tuple(FPF_LEVER_STATE)}, optionally "
                f"followed by sub-steps {FPF_LEVER_SUBS}"
            )
        bad_subs = [s for s in subs if s not in FPF_LEVER_SUBS]
        if bad_subs:
            raise ValueError(
                f"FPF configuration {arm!r}: unknown sub-step(s) {bad_subs}, expected "
                f"@L1[.{'][.'.join(FPF_LEVER_SUBS)}]"
            )
        lever = FPF_LEVER_STATE[step]
    parts = [p for p in body.split("+") if p]
    if not parts:
        parts = ["stock"]
    bad = [
        p
        for p in parts
        if p.partition(".")[0] not in FPF_TRIMUL + FPF_COMPONENTS
        or (p.partition(".")[1] and p.partition(".")[2] not in FPF_SUBWORDS.get(p.partition(".")[0], ()))
    ]
    if bad:
        raise ValueError(
            f"FPF configuration {arm!r}: unknown component(s) {bad}, expected one of {FPF_TRIMUL + FPF_COMPONENTS}"
        )
    return parts, lever


def fpf_lever_subs(arm: Optional[str]) -> List[str]:
    if not arm or "@" not in arm:
        return []
    fpf_components(arm)  # Called only to validate `arm`, raising ValueError on unknown names.
    return arm.partition("@")[2].split(".")[1:]


def fpf_levers_of(arm: Optional[str]) -> List[str]:
    """Return the optimization names that an FPF component string enables, in order."""
    if not arm:
        return []
    parts, _ = fpf_components(arm)
    out: List[str] = []
    for p in parts:
        for name in LEVERS_OF_FPF.get(p.partition(".")[0], ()):
            if name not in out:
                out.append(name)
    for s in fpf_lever_subs(arm):
        for name in LEVERS_OF_SUB.get(s, ()):
            if name not in out:
                out.append(name)
    return out


def check_mode(mode: Optional[str]) -> str:
    m = (mode or "").strip().lower() or DEFAULT_MODE
    if m not in MODES:
        raise ValueError(f"unknown mode {mode!r} (expected {'|'.join(MODES)})")
    return m


def kit_mode(name: str) -> KitMode:
    if name == "big":
        from . import big as _big

        return big_mode(_big.BASE)
    if name in KIT_MODES:
        return KIT_MODES[name]
    raise ValueError(f"unknown mode {name!r} (modes: {'|'.join(MODES)})")


def levers_of(switches: Dict[str, str]) -> Tuple[List[str], List[str]]:
    on, off = [], []
    for sw in SWITCHES:
        names = LEVERS_OF_SWITCH[sw]
        (on if switches.get(sw) == "1" else off).extend(names)
    return on, off


def resolve(mode: str, kit_home: Optional[str] = None, fpf_home: Optional[str] = None) -> Resolution:
    """Resolve a mode to its environment, optimizations and FPF components."""
    km = kit_mode(mode)
    on, off = levers_of(km.switches)
    notes: List[str] = []
    if kit_home:
        gf = os.path.join(kit_home, GRAPH_FLAGS_RELPATH)
        if os.path.exists(gf):
            table = flag_table(gf)
            missing = [s for s in SWITCHES if s not in table]
            if missing:
                notes.append(
                    f"switches {missing} are not read by {GRAPH_FLAGS_RELPATH}. The kit file in this checkout "
                    "differs from the released kit."
                )
        else:
            notes.append(
                f"{GRAPH_FLAGS_RELPATH} not found under {kit_home}. Cannot check the switches against the kit file."
            )
    components: List[str] = []
    fpf_knobs: Dict[str, str] = {}
    lever_state: Optional[bool] = None
    if km.fpf_arm:
        components, lever_state = fpf_components(km.fpf_arm)
        lever = lever_state
        want = all(km.switches.get(sw) == "1" for sw in SWITCHES)
        if lever is not None and lever != want:
            raise ValueError(
                f"mode {km.name!r}: FPF configuration {km.fpf_arm!r} turns the kit optimizations "
                f"{'on' if lever else 'off'}, but the mode exports {describe_line_of(km.switches)}"
            )
        on = on + [lv for lv in fpf_levers_of(km.fpf_arm) if lv not in on]
        fpf_knobs = dict(FPF_KNOBS)
        if fpf_home:
            ad = os.path.join(fpf_home, FPF_ADAPTER_RELPATH)
            if os.path.exists(ad):
                table = flag_table(ad)
                fpf_knobs = {k: table.get(k, v) for k, v in FPF_KNOBS.items()}
                gone = [k for k in FPF_KNOBS if k not in table]
                if gone:
                    notes.append(
                        f"FPF options {gone} are not read by {FPF_ADAPTER_RELPATH}. The adapter in this checkout "
                        "differs from the released one."
                    )
            else:
                notes.append(
                    f"{FPF_ADAPTER_RELPATH} not found under {fpf_home}. Using the module's default FPF option values."
                )
    for lv in km.kit_levers:
        if lv not in KIT_LEVERS:
            raise ValueError(f"mode {km.name!r}: unknown kit optimization {lv!r}, expected one of {KIT_LEVERS}")
        if lv in KIT_LEVERS_ON_FPF_SEAM and not km.fpf_arm:
            raise ValueError(f"mode {km.name!r}: kit optimization {lv!r} requires an FPF configuration")
        if lv == "dtk" and "dattn" in components:
            raise ValueError(
                f"mode {km.name!r}: dtk and the FPF component dattn replace the same attention block. "
                "Enable only one of them."
            )
    on = on + [lv for lv in km.kit_levers if lv not in on]
    off = off + [lv for lv in FPF_LEVERS + SUB_LEVERS + KIT_LEVERS if lv not in on]
    res = Resolution(
        mode=mode,
        row=km.name,
        switches=dict(km.switches),
        tree_state=km.tree_state,
        levers=on,
        levers_off=off,
        notes=notes,
        fpf_arm=km.fpf_arm,
        fpf_components=components,
        fpf_knobs=fpf_knobs,
        fpf_lever_state=lever_state,
        kit_levers=list(km.kit_levers),
    )
    from . import leversoff as _leversoff

    return _leversoff.withhold(res)


def describe_line_of(switches: Dict[str, str]) -> str:
    return ",".join(f"{k}={v}" for k, v in switches.items()) or "none"


def describe_line(res: Resolution) -> str:
    """Format the mode's flags, such as `RF3_CUDAGRAPH=1,RF3_HOIST=1`, or `none`."""
    return describe_line_of(res.switches)


def flag_table(graph_flags_path: str) -> Dict[str, str]:
    """Map each `os.environ.get(NAME, default)` in a file to its default, without importing it."""
    tree = ast.parse(open(graph_flags_path, "r", encoding="utf-8").read(), filename=graph_flags_path)
    out: Dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if (
            isinstance(f, ast.Attribute)
            and f.attr == "get"
            and isinstance(f.value, ast.Attribute)
            and f.value.attr == "environ"
            and isinstance(f.value.value, ast.Name)
            and f.value.value.id == "os"
            and node.args
        ):
            name = node.args[0]
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                default = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else None
                out[name.value] = default
    return out


def jit_cache_key(torch_version: Optional[str], cc: Optional[str]) -> Optional[str]:
    """Return the Triton cache key `torch<ver>-sm<cc>`, or None if either part is unknown."""
    if not torch_version or not cc:
        return None
    from . import _core

    return _core.load("jit_cache").compose("torch-sm", version=torch_version, cc=cc)
