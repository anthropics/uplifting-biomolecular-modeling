"""Registry of the kit's optimizations and settings, with their defaults.

Each entry gives an optimization's kit, class, accuracy level, environment variable and source file.
Nothing here applies an optimization.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

CLASSES = ("forward", "datapath", "serving")
TIERS = ("exact", "tolerance", "tier2")
# Parent of the cuEquivariance tuning-cache directory. No tuning table is bundled.
KL = "forward/fast_inference/levers/KIT"
# `AC` holds bf16 diffusion attention and the hook that installs optimizations on upstream's runner.
AC = "forward/fast_inference/levers/ACCEL"
AR = "forward/fast_inference/levers/PAIR_KERNELS"
DT = "forward/fast_inference/levers/DITFAST/tools"  # DITFAST tools (dit_hoist, dit_align)
SR = "forward/fast_inference/src"  # fpf_engines op adapter used by mode `exact`.
XL = "forward/fast_inference/levers/XL"  # Memory optimization for triangle attention.
OF = "forward/fast_inference/levers/OFFLOAD"  # Host offload of pair tensors, used by mode `big`.
SM = "forward/fast_inference/levers/SAMPLER"  # Diffusion sampler optimizations.


@dataclass(frozen=True)
class Lever:
    name: str
    kit: str  # Key of modes.KIT_DIRS, or HOUSE.
    cls: str  # One of CLASSES.
    tier: str  # exact | tolerance | tier2
    switch: str  # Environment variable the kit reads, or "-" if none.
    file: str  # File under opendde/opt/ that implements it.
    routes: str  # Always "cli".


# Upstream kernel call sites and the optimizations that replace them.
KERNEL_SITE_OWNERS: dict[str, tuple] = {
    "cueq_triatt": ("arm_u", "rowpair_tp", "pair_offload_trunk", "pair_offload_conf", "pair_offload_struct"),
    "cueq_trimul": (
        "arm_u", "arm_u23", "fpf_trimul_exact", "trimul_core", "trimul_exact", "rowpair_tp",
        "pair_offload_trunk", "pair_offload_conf", "pair_offload_struct",
    ),
}

# Upstream triangle-kernel flags, and the optimizations disabled when the flag is set to anything but `auto`.
STOCK_KNOB_LEVERS: dict[str, tuple] = {
    "triatt_kernel": ("triattn_core", "triattn_exact", "triattn_conf"),
    "trimul_kernel": ("trimul_core", "trimul_exact", "arm_u23", "fpf_trimul_exact"),
}

HOUSE = "house"  # Optimization implemented in opendde_opt rather than a bundled kit.

LEVERS: dict[str, Lever] = {
    # cuEquivariance tuning cache and opendde_opt optimizations.
    # the cuEquivariance TriMul tuning-cache location exported to the kit layer (no table shipped:
    # the library's own packaged per-card tiles serve, the same the stock route reads --
    # bitwise-equal outputs; a user may add tuned entries there)
    "cueq_tuned_cache": Lever(
        "cueq_tuned_cache",
        "fast_inference",
        "forward",
        "exact",
        "CUEQ_TRITON_CACHE_DIR=$KIT/levers/KIT/cueq_cache_shipped",
        f"{KL}/cueq_cache_shipped/",
        "cli",
    ),
    "drop_bond_mask": Lever("drop_bond_mask", HOUSE, "datapath", "exact", "-", "opendde_opt/bondmask.py", "cli"),
    "lnstream": Lever("lnstream", HOUSE, "forward", "exact", "-", "opendde_opt/lnstream.py", "cli"),
    "tmpl_dedup": Lever("tmpl_dedup", HOUSE, "forward", "exact", "-", "opendde_opt/tmpldedup.py", "cli"),
    "keep_pool": Lever("keep_pool", HOUSE, "datapath", "exact", "-", "opendde_opt/keeppool.py", "cli"),
    "stepgraph": Lever("stepgraph", HOUSE, "forward", "exact", "-", "opendde_opt/stepgraph.py", "cli"),
    "sampler_amp": Lever("sampler_amp", HOUSE, "forward", "tier2", "-", "opendde_opt/precision.py", "cli"),
    "sched_host": Lever("sched_host", HOUSE, "forward", "exact", "-", "opendde_opt/schedhost.py", "cli"),
    "zprep_hoist": Lever("zprep_hoist", HOUSE, "forward", "exact", "-", "opendde_opt/zprephoist.py", "cli"),
    "structok_sync": Lever("structok_sync", HOUSE, "forward", "exact", "-", "opendde_opt/structoksync.py", "cli"),
    "writer_overlap": Lever("writer_overlap", HOUSE, "datapath", "exact", "-", "opendde_opt/writer_overlap.py", "cli"),
    "json_oneshot": Lever("json_oneshot", HOUSE, "datapath", "exact", "-", "opendde_opt/writer_overlap.py", "cli"),
    "prefetch": Lever("prefetch", HOUSE, "datapath", "exact", "-", "opendde_opt/prefetch.py", "cli"),
    "chunk_lift": Lever("chunk_lift", HOUSE, "forward", "tier2", "-", "opendde_opt/chunklift.py", "cli"),
    "rowpair_tp": Lever(
        "rowpair_tp",
        HOUSE,
        "forward",
        "tier2",
        "- (--n_gpu P: opt_core.mem.rowpair over P rank processes)",
        "opendde_opt/tp.py; opendde_opt/tp_struct.py; opendde_opt/tp_diffusion.py",
        "cli",
    ),
    "alloc_auto": Lever(
        "alloc_auto",
        HOUSE,
        "datapath",
        "exact",
        "- (PYTORCH_CUDA_ALLOC_CONF via opt_core.mem.torch_alloc)",
        "opendde_opt/alloc.py",
        "cli",
    ),
    # Diffusion denoiser optimizations.
    "dit_hoist": Lever(
        "dit_hoist",
        "fast_inference",
        "forward",
        "exact",
        "ODDE_ADDON_LEVERS=dit_hoist",
        f"{DT}/odde_addon.py:456-465",
        "cli",
    ),
    "dit_align": Lever(
        "dit_align",
        "fast_inference",
        "forward",
        "exact",
        "ODDE_ADDON_LEVERS=dit_hoist,dit_align",
        f"{DT}/odde_addon.py:456-465",
        "cli",
    ),
    "arm_z": Lever(
        "arm_z", "fast_inference", "forward", "exact", "ODDE_ARM_Z=1", f"{AR}/odde_arm_t/__init__.py:20,877-891", "cli"
    ),
    "arm_u": Lever(
        "arm_u", "fast_inference", "forward", "tier2", "ODDE_ARM_U=1", f"{AR}/odde_arm_t/__init__.py:817-837", "cli"
    ),
    "arm_u23": Lever(
        "arm_u23",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_ARM_U2_TRIMUL=1 / ODDE_ARM_U3=1 / ODDE_U_TRANSITION=1 (under ODDE_ARM_U)",
        f"{AR}/odde_arm_t/__init__.py:18,21,22,838-876",
        "cli",
    ),
    # Installation hook and bf16 diffusion attention.
    "served_levers_hook": Lever(
        "served_levers_hook",
        "fast_inference",
        "serving",
        "exact",
        "ODDE_SERVED_LEVERS=1 (+ODDE_ADDON_LEVERS, ODDE_ARM_*)",
        f"{AC}/sitecustomize.py:59-66; {AC}/odde_served_levers.py:220 arm_hook, :47-141 install_on_runner",
        "cli",
    ),
    "dit_attn_bf16": Lever(
        "dit_attn_bf16",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_DIT_ATTN=bf16",
        f"{AC}/odde_accel_v2.py:72-119",
        "cli",
    ),
    # fpf_engines TriMul adapter for mode `exact`.
    "fpf_trimul_exact": Lever(
        "fpf_trimul_exact",
        "fast_inference",
        "forward",
        "exact",
        "FPF_ENGINE=opendde FPF_OPS=trimul_out,trimul_in FPF_IMPL=...odde_trimul_bind:trimul_out|in "
        "(fpf_engines.enable_from_env)",
        f"{SR}/fpf_engines/__init__.py:347-365,447-482; {AR}/odde_trimul_bind.py:trimul_out",
        "cli",
    ),
    # XL single-GPU memory optimizations.
    "xl_tri_ln": Lever(
        "xl_tri_ln", "fast_inference", "forward", "exact", "ODDE_XL=tri_ln", f"{XL}/odde_xl.py:11-87", "cli"
    ),
    # TriMul through opt_core.kernels.trimul.
    "trimul_core": Lever(
        "trimul_core",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_TRIMUL=fast",
        f"{AR}/odde_trimul_bind.py:serve; {AR}/odde_arm_t/__init__.py:make_trimul_forward",
        "cli",
    ),
    "trimul_exact": Lever(
        "trimul_exact",
        "fast_inference",
        "forward",
        "exact",
        "ODDE_TRIMUL=exact (+FPF_IMPL=...odde_trimul_bind:trimul_out|in)",
        f"{AR}/odde_trimul_bind.py:trimul_out; {SR}/fpf_engines/__init__.py:399-443",
        "cli",
    ),
    # Pair transitions through opt_core.kernels.transition.
    "transition_core": Lever(
        "transition_core",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_TRANSITION=fast",
        f"{AR}/odde_transition_bind.py:decide; {AR}/third_party/fpf_transition_odde/__init__.py:forward_sep16",
        "cli",
    ),
    "transition_exact": Lever(
        "transition_exact",
        "fast_inference",
        "forward",
        "exact",
        "ODDE_TRANSITION=exact",
        f"{AR}/odde_transition_bind.py:decide; {AR}/odde_arm_t/__init__.py:bind",
        "cli",
    ),
    # Pair LayerNorms and triangle attention through opt_core.
    "ln_core": Lever(
        "ln_core", HOUSE, "forward", "tier2", "ODDE_LN=fast|big", "opendde_opt/lncore.py:make_forward", "cli"
    ),
    "triattn_core": Lever(
        "triattn_core",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_TRIATTN=fast|big",
        f"{AR}/odde_triattn_bind.py:serve; {AR}/odde_arm_t/__init__.py:make_attn",
        "cli",
    ),
    "triattn_exact": Lever(
        "triattn_exact",
        "fast_inference",
        "forward",
        "exact",
        "ODDE_TRIATTN=exact (+ODDE_ARM_T_SCOPE=all)",
        f"{AR}/odde_triattn_bind.py:serve; {AR}/odde_arm_t/__init__.py:install",
        "cli",
    ),
    "triattn_conf": Lever(
        "triattn_conf",
        "fast_inference",
        "forward",
        "exact",
        "- (follows ODDE_TRIATTN in every mode, disable with ODDE_TRIATTN_CONF=stock)",
        f"{AR}/odde_triattn_bind.py:CONF; {AR}/odde_arm_t/__init__.py:_enter_conf; "
        f"{AR}/odde_arm_t/odde_conf_chunk.py:bind",
        "cli",
    ),
    # Optimizations specific to mode `big`.
    "tp_triatt": Lever(
        "tp_triatt",
        HOUSE,
        "forward",
        "tier2",
        "- (enabled in BIG_TP, disable with ROWPAIR_TRIATT_CORE=torch)",
        "opendde_opt/tp_kernels.py",
        "cli",
    ),
    "struct_pair_bf16": Lever(
        "struct_pair_bf16",
        HOUSE,
        "forward",
        "tier2",
        "ODDE_TP_STRUCT_PAIR_DTYPE=bf16|fp32 (BIG_TP sets bf16 with --n_gpu P>1 unless fp32 is already set)",
        "opendde_opt/tp_struct.py",
        "cli",
    ),
    "no_dit_hoist": Lever(
        "no_dit_hoist",
        HOUSE,
        "forward",
        "exact",
        "- (enabled by input size, threshold MODEL_OPT_BIG_NO_DIT_HOIST_MIN_TOKENS in configs/<gpu>.env, default 2565)",
        "opendde_opt/big.py",
        "cli",
    ),
    "sample_chunk": Lever(
        "sample_chunk",
        HOUSE,
        "forward",
        "tier2",
        "- (samples=1; follows the offload threshold MODEL_OPT_BIG_OFFLOAD_MIN_TOKENS in BIG_F)",
        "opendde_opt/big.py",
        "cli",
    ),
    # Host offload of pair tensors in single-GPU `big` mode, used when the largest input has at
    # least MODEL_OPT_BIG_OFFLOAD_MIN_TOKENS residue tokens.
    "pair_offload_struct": Lever(
        "pair_offload_struct",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_OFFLOAD=struct",
        f"{OF}/odde_offload.py:1043-1198",
        "cli",
    ),
    "pair_offload_trunk": Lever(
        "pair_offload_trunk",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_OFFLOAD=trunk",
        f"{OF}/odde_offload_trunk.py:843-939",
        "cli",
    ),
    "pair_offload_conf": Lever(
        "pair_offload_conf",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_OFFLOAD=conf",
        f"{OF}/odde_offload_trunk.py:678-840,906-939",
        "cli",
    ),
    "diffz": Lever(
        "diffz",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_OFFLOAD_DIFFZ=1 (+_PERM, _RELEASE)",
        f"{OF}/odde_offload.py:866-1029",
        "cli",
    ),
    "bigln_guard": Lever(
        "bigln_guard",
        "fast_inference",
        "forward",
        "exact",
        "ODDE_OFFLOAD_BIGLN_LIMIT=2147483648 (with diffz)",
        f"{OF}/odde_offload.py:826-862",
        "cli",
    ),
    "free_templ": Lever(
        "free_templ",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_OFFLOAD_FREE_TEMPL=1",
        f"{OF}/odde_offload.py:1061-1071",
        "cli",
    ),
    # Diffusion sampler optimizations. Attention goes through opt_core.kernels.apb.
    "dit_attn_apb": Lever(
        "dit_attn_apb",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_DIT_ATTN=fast",
        f"{SM}/odde_sampler.py:41-47; {SM}/odde_apb_bind.py:install_dit,dit_views,dit_packed",
        "cli",
    ),
    "atom_attn_apb": Lever(
        "atom_attn_apb",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_ATOM_ATTN=fast",
        f"{SM}/odde_sampler.py:43-46; {SM}/odde_apb_bind.py:install_atom,atom_views",
        "cli",
    ),
    "cond_dedupe": Lever(
        "cond_dedupe",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_COND_DEDUPE=1",
        f"{SM}/odde_sampler.py:55; {SM}/third_party/opendde_fpf_ditfast/cond_dedupe.py:12-31",
        "cli",
    ),
    "dit_fused": Lever(
        "dit_fused",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_DIT_FUSED=1",
        f"{SM}/odde_sampler.py:57; {SM}/third_party/opendde_fpf_ditfast/dit_fast.py:309-351",
        "cli",
    ),
    "dit_lowp": Lever(
        "dit_lowp",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_DIT_LOWP=fp16",
        f"{SM}/odde_sampler.py:58; {SM}/third_party/opendde_fpf_ditfast/dit_fast.py:321-330",
        "cli",
    ),
    "atom_fused": Lever(
        "atom_fused",
        "fast_inference",
        "forward",
        "tier2",
        "ODDE_ATOM_FUSED=1",
        f"{SM}/odde_sampler.py:60; {SM}/third_party/opendde_fpf_ditfast/atom_fast.py:243-298",
        "cli",
    ),
    # primitives._attention's fp32 SDPA statement at the sampler's [S,16,N,48] + [1,16,N,N]-bias
    # shape served through the core provider's EXACT tier (opt_core.kernels.apb word exact; stock's
    # decomposition kept: q pre-scaled, fp32 upcast, SDPA scale 1): the provider's bit-exact
    # prebuilt CUDA kernel row (dit_exact, reproducing the memory-efficient SDPA kernel's operation
    # order) where the provider VOUCHES it on the running card / stack -- this kit's
    # torch2.7.1-cu126 sm_90 stack -- with a two-case torch.equal probe against torch SDPA in every
    # process before the bind; on a card / stack where the provider's exact tier names the stock op
    # (sm_80: no kernel row) the lever STEPS ASIDE BY NAME -- LEVER state=off
    # reason=aside:provider_exact_names_stock:<row>@<card>, nothing installed, the stock statement
    # serves; other shapes, dtypes and call forms take the stock statement, counted by reason; exact
    # class (bitwise vs stock)
    "dit_attn_exact": Lever(
        "dit_attn_exact",
        "fast_inference",
        "forward",
        "exact",
        "ODDE_DIT_ATTN=exact",
        f"{SM}/odde_sampler.py:41-42; {SM}/odde_apb_bind.py:install_exact",
        "cli",
    ),
}

# Kit settings that are not optimizations, with their defaults.
KNOBS: dict[str, tuple[str, str]] = {  # name: (default, file:line)
    "ODDE_STEPGRAPH_MAX_TOKENS": ("unset (stepgraph.GATE_MAX)", "opendde_opt/stepgraph.py:20"),
    "ODDE_STEPGRAPH_MIN_TOKENS": ("unset (stepgraph.GATE_MIN)", "opendde_opt/stepgraph.py:20"),
    "ODDE_STEPGRAPH_HEAD": ("1", "opendde_opt/stepgraph.py:400"),
    "ODDE_STEPGRAPH_RTOL": ("1e-4", "opendde_opt/stepgraph.py:553"),
    "ODDE_STEPGRAPH_MEMFRAC": ("0.5", "opendde_opt/stepgraph.py:468"),
    "ODDE_STEPGRAPH_VERBOSE": ("0", "opendde_opt/stepgraph.py:288"),
    "MODEL_OPT_SAMPLER_AMP_MAX_TOKENS": (
        "3840 (precision.GATE_MAX, the AMP threshold of OpenDDE)",
        "opendde_opt/precision.py",
    ),
    "MODEL_OPT_LEVERS_OFF": ("unset (nothing disabled)", "opendde_opt/ablate.py:8"),
    "ODDE_LNSTREAM_PREBUILT": ("1 (load the shipped binary)", "opendde_opt/lnstream.py:38"),
    "ODDE_LN": ("unset (fast: fast; big: big)", "opendde_opt/lncore.py:19"),
    "ODDE_SERVED_LEVERS_STRICT": ("0 (the kit's modes set 1)", f"{AC}/odde_served_levers.py:74,97,112,176"),
    "ODDE_SERVED_LEVERS_REPORT": ("unset (no report file)", f"{AC}/odde_served_levers.py:38"),
    "ODDE_ARM_ZT": ("1", f"{AR}/odde_arm_t/__init__.py:19"),
    "ODDE_ARM_U3": ("1", f"{AR}/odde_arm_t/__init__.py:21"),
    "ODDE_U_TRANSITION": ("1", f"{AR}/odde_arm_t/__init__.py:22"),
    "ODDE_ARM_T_SCOPE": ("trunk", f"{AR}/odde_arm_t/__init__.py:17"),
    "ODDE_ARM_T_MIN_TOKENS": ("300", f"{AR}/odde_arm_t/__init__.py:13"),
    "ODDE_ARM_T_TRIMUL": ("fast", f"{AR}/odde_arm_t/__init__.py:17"),
    "ODDE_SAMPLER_PROBE": ("unset (off)", f"{SM}/odde_sampler.py:177-228"),
    "ODDE_ADDON_QUIET": ("0", f"{DT}/odde_addon.py:21"),
    "FPF_CROSSCHECK": ("0", f"{SR}/fpf_engines/__init__.py:1,317"),
    "MODEL_OPT_BIG_OFFLOAD_MIN_TOKENS": ("1400", "opendde_opt/big.py"),
    "MODEL_OPT_BIG_NO_DIT_HOIST_MIN_TOKENS": ("2565", "opendde_opt/big.py"),
    "MODEL_OPT_SMALL_INPUT_FLOOR_TOKENS": ("300", "opendde_opt/smalln.py"),
    "ODDE_XL_STRICT": ("1", f"{XL}/sitecustomize.py:34"),
    "ODDE_XL_CROSSCHECK": ("0", f"{XL}/odde_xl.py:29"),
    "ODDE_OFFLOAD_STRICT": ("1", f"{OF}/sitecustomize.py:63-68"),
    "ODDE_OFFLOAD_ROWS": ("256", f"{OF}/odde_offload.py:21"),
    "ODDE_OFFLOAD_CC": ("auto", f"{OF}/odde_offload.py:22"),
    "ODDE_OFFLOAD_MEMFRAC": ("0.80", f"{OF}/odde_offload.py:23"),
    "ODDE_OFFLOAD_XBUF": ("host", f"{OF}/odde_offload.py:25"),
    "ODDE_OFFLOAD_PIN": ("1", f"{OF}/odde_offload.py:30"),
    "ODDE_OFFLOAD_PITCHED": ("1", f"{OF}/odde_offload.py:305"),
    "ODDE_OFFLOAD_DIFFZ_ROWS": ("0", f"{OF}/odde_offload.py:909"),
    "ODDE_OFFLOAD_DCHUNK": ("0", f"{OF}/odde_offload.py:49"),
    "ODDE_OFFLOAD_FORCE_CHUNK": ("0", f"{OF}/odde_offload.py:50"),
    "ODDE_OFFLOAD_ZINIT": ("recompute", f"{OF}/odde_offload_trunk.py:33"),
    "ODDE_OFFLOAD_PWA_W": ("full", f"{OF}/odde_offload_trunk.py:35"),
    "ODDE_OFFLOAD_OPM_ROWS": ("0", f"{OF}/odde_offload_trunk.py:36"),
    "ODDE_OFFLOAD_DISTO": ("rows", f"{OF}/odde_offload_trunk.py:38"),
    "ODDE_OFFLOAD_LAZY_RELP": ("1", f"{OF}/odde_offload_trunk.py:43"),
    "ODDE_OFFLOAD_CYCLE_CKPT": ("1", f"{OF}/odde_offload_trunk.py:40"),
    "ODDE_OFFLOAD_CKPT_DIR": ("", f"{OF}/odde_offload.py:27"),
    "ODDE_OFFLOAD_RESUME": ("", f"{OF}/odde_offload.py:28"),
    "ODDE_OFFLOAD_CKPT_MAX_GB": ("80", f"{OF}/odde_offload.py:29"),
    "ODDE_OFFLOAD_LOG": ("", f"{OF}/odde_offload.py:31"),
    "FPF_STRICT": ("0", f"{SR}/fpf_engines/__init__.py:1,314"),
}


# Optimizations patch upstream internals, so each has a status for the pinned opendde version.
PIN = "1.1.1"  # Upstream opendde version. Must match opendde_version in stock/PINS.json.
STATUSES = ("tested", "pending", "superseded_by_upstream", "retired", "refused")
# Status of each optimization on PIN, and the reason.
PIN_STATUS: dict[str, tuple[str, str]] = {
    "cueq_tuned_cache": ("tested", ""),
    "drop_bond_mask": ("tested", ""),
    "lnstream": ("tested", ""),
    "ln_core": ("tested", ""),
    "sched_host": ("tested", ""),
    "zprep_hoist": ("tested", ""),
    "structok_sync": ("tested", ""),
    "tmpl_dedup": ("tested", ""),
    "keep_pool": ("tested", ""),
    "writer_overlap": ("tested", ""),
    "json_oneshot": ("tested", ""),
    "prefetch": ("tested", ""),
    "stepgraph": ("tested", ""),
    "sampler_amp": ("tested", ""),
    "chunk_lift": ("tested", ""),
    "rowpair_tp": ("tested", ""),
    "alloc_auto": ("tested", ""),
    "dit_hoist": ("tested", ""),
    "dit_align": ("tested", ""),
    "arm_z": ("tested", ""),
    "arm_u": ("tested", ""),
    "arm_u23": ("tested", ""),
    "served_levers_hook": ("tested", ""),
    "dit_attn_bf16": ("tested", ""),
    "fpf_trimul_exact": (
        "tested",
        (
            "binds TriangleMultiplication{Outgoing,Incoming}.forward through fpf_engines; the cuEquivariance-path "
            "body is bytes-identical to 1.0.0; equality re-taken on the pin"
        ),
    ),
    "xl_tri_ln": ("tested", ""),
    "tp_triatt": ("tested", ""),
    "trimul_core": ("tested", ""),
    "transition_core": ("tested", ""),
    "transition_exact": ("tested", ""),
    "trimul_exact": (
        "tested",
        (
            "as fpf_trimul_exact: the same two stock forwards bound by fpf_engines, the adapter's FPF_IMPL callables "
            "in levers/PAIR_KERNELS/odde_trimul_bind.py; the rows' bitwise claim is the provider's per-call equality "
            "(tests/test_trimul_bind.py, GPU) and the kit's --det 1 identity"
        ),
    ),
    "triattn_core": ("tested", ""),
    "triattn_conf": ("tested", ""),
    "triattn_exact": (
        "tested",
        (
            "as arm_u's attention bind under arm Z (layers.cuequivariance_triangular_attn re-bound); the "
            "rows' bitwise claim is the provider's per-call equality (tests/test_triattn_bind.py, GPU) and "
            "the kit's --det 1 identity"
        ),
    ),
    "struct_pair_bf16": ("tested", ""),
    "no_dit_hoist": ("tested", ""),
    "sample_chunk": ("tested", ""),
    "pair_offload_struct": ("tested", ""),
    "pair_offload_trunk": ("tested", ""),
    "pair_offload_conf": ("tested", ""),
    "diffz": ("tested", ""),
    "bigln_guard": ("tested", ""),
    "free_templ": ("tested", ""),
    # Diffusion sampler optimizations.
    # Token attention follows primitives.py:268-302.
    # The windowed atom kernel assumes the semantics of primitives._local_attention.
    "dit_attn_apb": ("tested", ""),
    "atom_attn_apb": ("tested", ""),
    "cond_dedupe": ("tested", ""),
    "dit_fused": ("tested", ""),
    "dit_lowp": ("tested", ""),
    "atom_fused": ("tested", ""),
    "dit_attn_exact": ("tested", ""),
}
# Must equal N_MIN - 1 in levers/PAIR_KERNELS/odde_trimul_bind.py. Up to this N, upstream's small-N TriMul path runs.
FPF_TRIMUL_MIN_N = 100


def _unit_const(module: str, attr: str, key: str | None = None):
    """Return `sys.modules[module].attr[key]`, or None if the module isn't loaded."""
    import sys as _sys

    m = _sys.modules.get(module)
    if m is None:
        return None
    v = getattr(m, attr, None)
    if key is not None:
        v = (v or {}).get(key) if isinstance(v, dict) else None
    return v


@dataclass(frozen=True)
class Engagement:
    """Conditions that decide whether an optimization is expected to run.

    `min_tokens` is (fn, explanation), where fn() returns the minimum token count.
    """

    min_tokens: tuple | None = None
    multi_gpu: bool = False
    single_gpu: str | None = None
    torch_layernorm: str | None = None  # Why the optimization needs torch's LayerNorm.
    fused_layernorm: str | None = None  # Why the optimization needs upstream's fused LayerNorm.
    featurising_rank: str | None = None  # Why the optimization runs only on rank 0.
    stock_knob: str | None = None  # Upstream kernel flag that disables it when set to anything but `auto`.
    # (fn, explanation), where fn() returns a reason if every call fell back to upstream.
    stepped_aside: tuple | None = None


_ARM_GATE = (
    lambda: _unit_const("odde_arm_t", "CFG", "MIN_TOKENS"),
    "ODDE_ARM_T_MIN_TOKENS (default 300): smaller inputs use the original implementation",
)
_FPF_GATE = (
    lambda: FPF_TRIMUL_MIN_N + 1,
    "for N <= 100 the original code uses the small-N torch algorithm of cuEquivariance",
)
_RANK0_FEATS = (
    "served_on=rank0: with --n_gpu > 1, only rank 0 featurizes the inputs (data_form=rank0_bcast), so "
    "bond_mask is dropped there"
)
_STRUCT_ROWPAIR = (
    "replaced_by=rowpair_tp: not needed with --n_gpu > 1, where the structural stage and the template pair "
    "features are sharded across GPUs"
)
_DIFFZ_ROWPAIR = (
    "replaced_by=rowpair_tp: with --n_gpu > 1, diffusion sampling is sharded across GPUs, so the unit's "
    "diffz hook is never called"
)
_TRIATTN_TP = ("replaced_by=tp_triatt: with --n_gpu > 1, the sharded pair stacks use their own triangle attention")


def _triattn_aside():
    """Return triangle-attention fallback reasons if every call fell back without errors, else None."""
    c = _unit_const("odde_triattn_bind", "COUNTS") or {}
    if not c or int(c.get("calls") or 0) > 0 or int(c.get("stock_calls") or 0) == 0 or c.get("errors"):
        return None
    why = "aside:" + ",".join(f"{k}:{v}" for k, v in sorted((c.get("asides") or {}).items()))
    un = c.get("unavailable") or {}
    return why + (";unavailable=" + ",".join(f"{k}:{v}" for k, v in sorted(un.items())) if un else "")


def _trimul_aside():
    """Return TriMul fallback reasons if every call fell back without errors, else None."""
    c = _unit_const("odde_trimul_bind", "COUNTS") or {}
    if not c or int(c.get("calls") or 0) > 0 or int(c.get("stock_calls") or 0) == 0 or c.get("errors"):
        return None
    return "aside:" + ",".join(f"{k}:{v}" for k, v in sorted((c.get("asides") or {}).items()))


def _fpf_aside():
    """Return fallback reasons if opt_core chose upstream's TriMul for all calls over 100 tokens."""
    asides = set((_unit_const("odde_trimul_bind", "COUNTS") or {}).get("asides") or ())
    return _trimul_aside() if asides - {"n_le_100_stock_small_n_path"} == {"cell_stock"} else None


def _lncore_aside():
    import sys as _sys

    m = _sys.modules.get("opendde_opt.lncore")
    return m.aside_word() if m is not None else None


_LNCORE_ASIDE = (
    _lncore_aside,
    (
        "every LayerNorm call in this pass used the original fused extension (the tuned configuration selects it, or "
        "the shape or CUDA graph capture is not supported)"
    ),
)


def _transition_aside():
    """Return pair-transition fallback reasons if every call fell back to upstream's module."""
    c = _unit_const("odde_transition_bind", "COUNTS") or {}
    st = (_unit_const("fpf_transition_odde", "STATS") or {})
    if not c or int(c.get("calls") or 0) > 0 or int(st.get("fallback") or 0) == 0:
        return None
    return "asides=" + ",".join(f"{k}:{v}" for k, v in sorted((st.get("fallback_reasons") or {}).items()))


_TRANSITION_ASIDE = (
    _transition_aside,
    (
        "every pair-transition call in this pass used the original module (fp32 input without bf16 autocast, "
        "or an unsupported shape)"
    ),
)
_TRANSITION_TP = (
    "with --n_gpu > 1, the pair transitions are sharded across GPUs and this optimization only "
    "applies to supported row blocks"
)
_TRIMUL_ASIDE = (
    _trimul_aside,
    (
        "for every call in this pass, the tuned configuration selects the original op, or the kernels are "
        "unavailable with these library versions"
    ),
)
_TRIMUL_TP = ("replaced_by=rowpair_tp: with --n_gpu > 1, the sharded pair stacks use their own triangle multiplication")
_TRIATTN_ASIDE = (
    _triattn_aside,
    (
        "for every call in this pass, the tuned configuration selects the original op, or the kernels are "
        "unavailable with these library versions"
    ),
)


def conf_offload_calls() -> int:
    """Return the number of confidence-head passes run by the offload path."""
    return int((_unit_const("odde_offload", "STATS") or {}).get("calls_conf") or 0)


def conf_chunk_census() -> dict | None:
    """Return confidence-stack triangle-attention counters, or None if the hook isn't installed."""
    import sys as _sys

    m = _sys.modules.get("odde_arm_t.odde_conf_chunk") or _sys.modules.get("odde_conf_chunk")
    if m is None or not int((getattr(m, "COUNTS", None) or {}).get("bound") or 0):
        return None
    try:
        return dict(m.describe())
    except Exception:  # noqa: BLE001
        return dict(getattr(m, "COUNTS", None) or {})


def _triattn_conf_aside():
    """Return why `triattn_conf` was skipped by design, or None otherwise."""
    a = _triattn_aside()
    if a is not None:
        return a
    c = _unit_const("odde_arm_t", "COUNTS") or {}
    n, served = int(c.get("att_conf_calls") or 0), int(c.get("att_conf_prov_calls") or 0)
    if n > 0 and served == 0:
        return f"conf_cells_stock:{n}"
    off = conf_offload_calls()
    if n == 0 and off > 0 and conf_chunk_census() is None:
        return (
            f"conf_path=offload_rows:{off} (replaced_by=pair_offload_conf: the pair stack of the confidence head ran "
            "in offloaded row blocks without the per-module hook)"
        )
    return None


_TRIATTN_CONF_ASIDE = (
    _triattn_conf_aside,
    (
        "every triangle-attention call in the pair stack of the confidence head used the original op, or the "
        "offloaded row blocks ran without the per-module hook"
    ),
)


def _sampler_aside(section: str, calls_key: str = "calls"):
    """Return a function that gives the fallback reasons if a sampler kernel handled no calls."""

    def read():
        sec = _unit_const("odde_accel_v2", "STATS", section) or {}
        if (sec.get(calls_key) or 0) > 0 or not (sec.get("asides") or 0):
            return None
        words = {k[len("aside_") :]: v for k, v in sec.items() if str(k).startswith("aside_") and v}
        return "asides=" + ",".join(f"{k}:{v}" for k, v in sorted(words.items()))

    return read


def _dit_aside():
    """Return why DiT attention ran no optimized kernel, if that was by design, else None."""
    sec = _unit_const("odde_accel_v2", "STATS", "apb_state_dit") or {}
    n = sec.get("table_named_stock")
    if n and n == sec["calls"] and not sec["refusals"] and not sec["asides"]:
        return f"table_named_stock={n}"
    return _sampler_aside("apb_state_dit")()


def _u2_admission_aside():
    """Return why opt_core handled none of arm_u23's TriMul calls, or None."""
    m = __import__("sys").modules.get("odde_arm_t")
    if m is None:
        return None
    c = getattr(m, "COUNTS", {}) or {}
    reasons = c.get("trimul_stock_reasons") or {}
    words = tuple(getattr(m, "ADMISSION_TRIMUL_REASONS", ())) + ("no_provider_word",)
    adm = {r: n for r, n in reasons.items() if n and (r in words or str(r).startswith("provider_aside:"))}
    if not adm or reasons.get("exception") or (c.get("trimul_fast_calls") or 0) + (c.get("trimul_bf16_calls") or 0) > 0:
        return None
    return "trimul_route=" + ",".join(f"{k}:{v}" for k, v in sorted(adm.items()))


_SAMPLER_ASIDE_CITE = (
    "unsupported call shapes (local attention, no pair bias, per-sample bias, other bias layouts or shapes) use the "
    "original module, counted per reason"
)


ENGAGEMENT: dict[str, Engagement] = {
    "arm_z": Engagement(min_tokens=_ARM_GATE),
    "trimul_core": Engagement(
        min_tokens=_ARM_GATE, single_gpu=_TRIMUL_TP, stepped_aside=_TRIMUL_ASIDE, stock_knob="trimul_kernel"
    ),
    "trimul_exact": Engagement(
        min_tokens=_ARM_GATE, single_gpu=_TRIMUL_TP, stepped_aside=_TRIMUL_ASIDE, stock_knob="trimul_kernel"
    ),
    "ln_core": Engagement(
        stepped_aside=_LNCORE_ASIDE,
        fused_layernorm=(
            "LAYERNORM_TYPE other than fast_layernorm (set by the caller): the original code uses torch LayerNorm, "
            "so this optimization is never called"
        ),
    ),
    "transition_core": Engagement(min_tokens=_ARM_GATE, single_gpu=_TRANSITION_TP, stepped_aside=_TRANSITION_ASIDE),
    "transition_exact": Engagement(min_tokens=_ARM_GATE, stepped_aside=_TRANSITION_ASIDE),
    "triattn_core": Engagement(
        min_tokens=_ARM_GATE, single_gpu=_TRIATTN_TP, stepped_aside=_TRIATTN_ASIDE, stock_knob="triatt_kernel"
    ),
    "triattn_exact": Engagement(
        min_tokens=_ARM_GATE, single_gpu=_TRIATTN_TP, stepped_aside=_TRIATTN_ASIDE, stock_knob="triatt_kernel"
    ),
    "triattn_conf": Engagement(
        min_tokens=_ARM_GATE, single_gpu=_TRIATTN_TP, stepped_aside=_TRIATTN_CONF_ASIDE, stock_knob="triatt_kernel"
    ),
    "lnstream": Engagement(
        fused_layernorm=(
            "LAYERNORM_TYPE other than fast_layernorm (set by the caller): the original code uses torch LayerNorm, "
            "so this optimization is never called (the default is fast_layernorm)"
        )
    ),
    "arm_u": Engagement(min_tokens=_ARM_GATE),
    "arm_u23": Engagement(
        min_tokens=_ARM_GATE,
        stock_knob="trimul_kernel",
        stepped_aside=(
            _u2_admission_aside,
            (
                "TriMul calls without trimul_core, or that the dispatcher does not handle (original kernel selected, "
                "or not supported), use the original TriMul, counted as trimul_route=<reason>:<n>"
            ),
        ),
    ),
    "fpf_trimul_exact": Engagement(
        stock_knob="trimul_kernel",
        min_tokens=_FPF_GATE,
        stepped_aside=(_fpf_aside, "the opt_core table selects the original op for every call in this pass"),
    ),
    "drop_bond_mask": Engagement(featurising_rank=_RANK0_FEATS),
    "rowpair_tp": Engagement(multi_gpu=True),  # Installs nothing on a single GPU.
    "struct_pair_bf16": Engagement(multi_gpu=True),
    "tp_triatt": Engagement(multi_gpu=True),
    "diffz": Engagement(single_gpu=_DIFFZ_ROWPAIR),
    "bigln_guard": Engagement(
        single_gpu=_DIFFZ_ROWPAIR,
        torch_layernorm=(
            "LAYERNORM_TYPE=fast_layernorm: the original code uses the fused extension fast_layer_norm_cuda_v2, "
            "which never calls torch.nn.functional.layer_norm, the function this guard wraps"
        ),
    ),
    "pair_offload_struct": Engagement(single_gpu=_STRUCT_ROWPAIR),
    "tmpl_dedup": Engagement(
        single_gpu=(
            "replaced_by=rowpair_tp: not used with --n_gpu > 1, where the template pair blocks are sharded across GPUs"
        )
    ),
    "free_templ": Engagement(single_gpu=_STRUCT_ROWPAIR),
    # With `--n_gpu` > 1, row-sharded diffusion bypasses some of the forwards these optimizations replace.
    "dit_attn_apb": Engagement(
        stepped_aside=(
            _dit_aside,
            "the original kernel ran, because the call's shape is unsupported or the input is small",
        ),
        single_gpu=_DIFFZ_ROWPAIR[0].replace(
            "the unit's diffz hook is never called",
            "the forward methods of the token attention modules are never called",
        ),
    ),
    "cond_dedupe": Engagement(
        single_gpu=_DIFFZ_ROWPAIR[0].replace(
            "the unit's diffz hook is never called",
            "DiffusionConditioning.forward is never entered (tp_diffusion._single_cond)",
        )
    ),
    "dit_fused": Engagement(
        stepped_aside=(_sampler_aside("dit_fused"), _SAMPLER_ASIDE_CITE),
        single_gpu=_DIFFZ_ROWPAIR[0].replace(
            "the unit's diffz hook is never called", "DiffusionTransformer.forward is never entered"
        ),
    ),
    "dit_lowp": Engagement(
        stepped_aside=(_sampler_aside("dit_fused", "lowp_calls"), _SAMPLER_ASIDE_CITE),
        single_gpu=_DIFFZ_ROWPAIR[0].replace(
            "the unit's diffz hook is never called", "DiffusionTransformer.forward is never entered"
        ),
    ),
    "atom_attn_apb": Engagement(stepped_aside=(_sampler_aside("apb_state_atom"), _SAMPLER_ASIDE_CITE)),
    "atom_fused": Engagement(stepped_aside=(_sampler_aside("atom_fused"), _SAMPLER_ASIDE_CITE)),
    "dit_attn_exact": Engagement(
        stepped_aside=(
            lambda: (lambda a: f"aside:{a}" if a else None)(
                (_unit_const("odde_apb_bind", "COUNTS", "exact") or {}).get("aside")
            ),
            (
                "opt_core has no verified exact kernel for this GPU and library versions, or the runtime check "
                "failed, so the original fp32 SDPA is used"
            ),
        )
    ),
}


TESTED_ON: dict[str, frozenset[str]] = {
    "1.0.0": frozenset(LEVERS),
    PIN: frozenset(n for n, (st, _why) in PIN_STATUS.items() if st == "tested"),
}
# Optimizations that no mode may enable on the pinned version.
OFF_LINE = frozenset(
    n for n, (st, _why) in PIN_STATUS.items() if st in ("superseded_by_upstream", "retired", "refused")
)
# {name: reason} for optimizations rejected on the pinned version.
REFUSED_ON_PIN = {n: why.split(":", 1)[0] for n, (st, why) in PIN_STATUS.items() if st == "refused"}
# {name: reason} for `modes.LINES` entries rejected on the pinned version.
LINES_ON_HOLD: dict[str, str] = {}


def pin_status(lever: str) -> tuple[str, str]:
    """Return (status, reason) of an optimization on the pinned opendde version."""
    return PIN_STATUS[lever]


def tested_on(lever: str) -> tuple[str, ...]:
    """Return the opendde versions an optimization was tested on, ascending."""
    return tuple(sorted(v for v, names in TESTED_ON.items() if lever in names))


def untested(levers, version: str | None) -> list[str]:
    """Return the optimizations in `levers` not tested on opendde `version`."""
    ok = TESTED_ON.get(version or "", frozenset())
    return [n for n in levers if n not in ok]


def render_status_table(pin: str = PIN) -> str:
    """Render a Markdown table of each optimization's status on the pinned version."""
    assert pin == PIN, f"status table is only available for opendde {PIN}, got {pin}"
    rows = [f"| optimization | status on opendde {pin} | why | tested on |", "|---|---|---|---|"]
    for n in LEVERS:
        st, why = PIN_STATUS[n]
        rows.append(f"| `{n}` | {st} | {_cell(why)} | {', '.join(tested_on(n)) or '—'} |")
    return "\n".join(rows) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def validate() -> list[str]:
    """Return registry consistency errors, or an empty list if there are none."""
    from . import modes

    bad = []
    for n in LEVERS:
        if n not in PIN_STATUS or PIN_STATUS[n][0] not in STATUSES:
            bad.append(f"{n}: missing or invalid status in PIN_STATUS")
    for n in PIN_STATUS:
        if n not in LEVERS:
            bad.append(f"unknown optimization {n} in PIN_STATUS")
    for ln in modes.LINES.values():
        for n in ln.levers:
            if n in OFF_LINE:
                bad.append(
                    f"configuration {ln.name} includes {n}, which has status {PIN_STATUS[n][0]} for the "
                    "required OpenDDE version"
                )
    for n, lv in LEVERS.items():
        if lv.cls not in CLASSES:
            bad.append(f"{n}: unknown class {lv.cls}")
        if lv.tier not in TIERS:
            bad.append(f"{n}: unknown tier {lv.tier}")
        if lv.kit not in modes.KIT_DIRS and lv.kit != HOUSE:
            bad.append(f"{n}: unknown kit {lv.kit}")
    for ln in modes.LINES.values():
        for n in ln.levers:
            if n not in LEVERS:
                bad.append(f"configuration {ln.name}: unknown optimization {n}")
    return bad
