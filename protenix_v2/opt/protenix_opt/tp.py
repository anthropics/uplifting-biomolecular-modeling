"""Tensor-parallel Protenix inference for mode `big` with `--n_gpu` greater than 1.

Launches one process per GPU with torchrun. Each runs upstream's CLI with some `fast` optimizations,
and the processes shard the pair representation by rows.
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from opt_core.mem import ngpu as _ngpu
from opt_core.mem.rowpair import RowpairRefused
from opt_core.mem.rowpair import rankdata as _rankdata

from . import kits
from . import tp_route

LINE_MODE = "big"
BASE_MODE = "fast"
LINE = "tp"
SINGLE_LINE = "single"
ENV_NGPU = "PROTENIX_OPT_N_GPU"
FLAG_NGPU = "--n_gpu"
DEFAULT_NGPU = 1
SCHEME = "rowpair"  # The pair representation is sharded by rows over the ranks.
IMPL = "ptx_tp"
LAUNCHER = "torchrun_loopback"  # torchrun with a c10d rendezvous in a file, avoiding hostname resolution.
DET_GUARDS = "PTX_DET"  # Deterministic runs also check that replicated tensors match across ranks.
STRATEGY = "F7.tensor_parallel"
UNIT = "PTX_TP"
UNIT_PKG_DIR = "PTX_TP_ADDON"
LINE_ARGS: Tuple[str, ...] = ("--lazy-relp", "--lift-guard")
LAUNCHER_MODULE = "ptx_tp.launch"
# Appended by the launcher unless the caller passes --trimul_kernel.
STOCK_ARG_DELTA: Tuple[str, ...] = ("--trimul_kernel", "torch")
PHASE_LOG_DIR = "tp"
# `fast` optimizations that multi-GPU runs do not install.
TP_DROPPED: Tuple[str, ...] = (
    "stackgraph", "sampler_graph", "sampler_graph_cache_policy", "sampler_prep", "sampler_reach", "sampler_admit",
    "cond_dedupe", "dit_fused", "dit_lowp", "atom_fused",
)
# Some `TP_DROPPED` optimizations patch blocks that the sharded diffusion code replaces.
# Turn off the `TP_DROPPED` optimizations in every rank.
TP_PRE: Dict[str, str] = {
    "PTX_BLK_GRAPH": "0",
    "PTX_SAMPLER_GRAPH": "0",
    "PTX_COND_DEDUPE": "0",
    "PTX_DIT_FAST": "0",
    "PTX_DIT_LOWP": "off",
    "PTX_ATOM_FAST": "0",
}
# Size thresholds forced so that every input size runs sharded. Callers that set another value are rejected.
TP_GATES: Dict[str, str] = {
    "PTX_TP_DIFF_REPLICATE_BELOW": "0",
    "PTX_TP_F2_GATHER_BELOW": "0",
    "PTX_TP_DROPOUT_FULL_MAX": "0",
    "PTX_TP_DIFF_ATTN": "rowsplit",
    "PTX_TP_APB_SHARD_ABOVE": "0",
    "PTX_TP_DROP_BOND_MASK": "1",
}
# Size thresholds that are not forced and keep the sharded code's defaults.
NOT_GATES: Tuple[str, ...] = (
    "PTX_TP_HOST_FEATS_ABOVE",
    "PTX_TP_GC_ABOVE_N",
    "PTX_TP_TEMPL_PARK_ABOVE_GB",
    "PTX_TP_ZINIT_RECOMPUTE_ABOVE_GB",
)
# How each single-GPU memory optimization of `big` is handled under tensor parallelism.
P1_LEVERS_UNDER_TP: Dict[str, str] = {
    "drop_bond_mask": "per_rank",
    "cond_chunk": "replaced_by_rowpair:z_cond_rows",
    "apb_bias_chunk": "replaced_by_rowpair:bias_rows",
    "cache_release": "unit_release_points",
    "relp_lazy": "replaced_by_rowpair:relp_rows",
    "msa_zfree": "replaced_by_rowpair:msa_rows",
    "diffcache_free": "replaced_by_rowpair:z_cond_rows",
}
BIND_ENV: Dict[str, str] = {
    # Per-rank cap in GB for the diffusion pair-bias cache, used only when ROWPAIR_DIFF_BIAS_CACHE_POLICY=core.
    "ROWPAIR_DIFF_BIAS_CACHE_GB": "8",
}
RANK_ENV_DEFAULTS: Dict[str, str] = {
    "ROWPAIR_RANK_THREADS": "auto",  # Per-rank CPU thread cap, unless the caller sets one.
}
# Ranks drift slightly without --det, so broadcast rank 0's diffusion state.
NOISE_SYNC_BY_DET: Dict[int, str] = {0: "bcast", 1: "guard"}
NOISE_SYNC_ENV = "ROWPAIR_DIFF_NOISE_SYNC"


def noise_sync(det_level: Optional[int]) -> str:
    return NOISE_SYNC_BY_DET[1 if det_level else 0]


# Even with --det, results can differ across GPU counts because shard size affects kernel selection.
ACROSS_P = "tier2(gemm_m=rows_per_rank)"
INPLACE_CHUNK = 256  # Same as protenix triangle_multiplicative _inplace_chunk_size at inference.
# Which tensors are sharded or replicated, for the status line and report.
CENSUS: Dict[str, Tuple[str, ...]] = {
    "sharded_rows": (
        "z_init",
        "relpos_onehot(lazy rows)",
        "z(trunk, 48 pairformer blocks)",
        "z_template(pair stack)",
        "z_msa(outer product mean rows, pair-weighted averaging rows, pair stack)",
        "m(msa rep: token-sharded)",
        "distogram logits(row blocks, reduced)",
        "z_confidence(4 pairformer blocks)",
        "pae/pde logits(row blocks, reduced on the fly)",
        "z_cond(diffusion pair conditioning rows, once per rollout)",
        "diffusion pair bias(rows-only cache / per block)",
        "atom-encoder pair band(from pair rows)",
    ),
    "replicated_by_design": (
        "input features",
        "s_inputs [N, 449]",
        "s [N, 384] (single rep; attention-pair-bias queries = local rows, s rows gathered per block)",
        "msa raw features (host)",
        "atom features / coordinates [N_atom, ...]",
        "diffusion noise (rank-identical RNG, PTX_TP_RNG_SYNC=1)",
        "token single conditioning",
        "plddt / resolved logits [N, ...]",
    ),
    "gathers_inside_trunk": (
        "triangle-attention starting-node bias [N, N, 4 heads] all-gathered in row blocks (the small bias, never z)",
        "s rows after attention-pair-bias per block",
    ),
}
# Counters that show whether a `fast` optimization actually ran in a rank.
TALLY: Dict[str, Tuple[str, Tuple[Tuple[str, ...], ...]]] = {
    "trimul_core": ("trimul_routes", (("lever_calls",),)),
    "trimul_core_exact": ("trimul_routes", (("lever_calls",),)),
    "k2b_flash_triattention": ("blk_att_served", (("k2b",),)),
    "blk2_block_path": ("blk_calls", ()),
    "blk2_chunked_k2b": ("blk_calls_chunked", ()),
    "mk_pf": ("mkpf", (("f1_start",), ("f1_end",), ("f1_padded",), ("f3",))),
    "glue_v2": ("glue_v2", (("prologue_v4",), ("prologue_v4_padded",), ("epilogue_v3",), ("transition_ws",))),
    "t1_fused_transition": ("t1_fused_calls", ()),
    "deadskip": ("deadskip", (("n",),)),
    "stackgraph": ("stackgraph", (("captures",), ("replays",), ("eager",))),
    "sampler_graph": ("clisampler", (("sampler", "captures"), ("sampler", "replays"))),
    "triattn_native": (
        "protenix_opt",
        (("triattn_native", "counts", "native"), ("triattn_native", "counts", "other_row")),
    ),
    "transition_core_exact": ("fpf", (("transition_core", "served"),)),
    "transition_core": ("fpf", (("transition_core", "served"),)),
    "triatt_prologue_cuda": ("fpf", (("procuda", "cuda"),)),
    "pf_attn": ("protenix_opt", (("apb_levers", "pf_attn", "calls"),)),
    "atom_attn_exact": ("apb_atom_exact", (("calls", "kernel"),)),
    "opm_fused": ("protenix_opt", (("apb_levers", "opm_fused", "calls"),)),
    "pwa_fused": ("protenix_opt", (("apb_levers", "pwa_fused", "calls"),)),
    "dit_attn_exact": ("fpf", (("dit_attn_exact", "calls"),)),
    "triatt_exact": ("fpf", (("triatt_exact", "calls"),)),
    "dit_attn": ("protenix_opt", (("apb_levers", "dit_attn", "calls"),)),
    "dit_attn_fp16": ("protenix_opt", (("apb_levers", "dit_attn", "calls"),)),
    "atom_attn": ("protenix_opt", (("apb_levers", "atom_attn", "calls"),)),
    "sampler_fuse": (
        "protenix_opt",
        tuple(("sampler_fuse", "calls", k) for k in ("ada", "gate", "res", "swiglu"))
        + tuple(("sampler_fuse", "regime_stock_calls", k) for k in ("ada", "gate", "block"))
        + tuple(("sampler_fuse", "offsig_calls", k) for k in ("ada", "gate", "res", "swiglu")),
    ),
}
SEAMS = ("pairformer", "msa", "diffusion", "confidence", "summary", "trimul", "triatt", "rowlocal", "trunk")
APPLIED_RE = re.compile(
    r"\[ptx_tp r(\d+)\] APPLIED P=(\d+) feat=(\S+) relp=(\S+) zinit_recompute=(\S+) extras=(\[[^\]]*\]) seams: ([^\n]*)"
)
# Match `tp` literally, since another rank's output can follow it on the same line.
SEAM_RE = re.compile(r"\b(" + "|".join(SEAMS) + r")=(tp)")
REPLICATED_RE = re.compile(
    r"\[ptx_tp r0\] N_token=(\d+) < P\*B=(\d+) \(or labels given\): replicated regime -> STOCK main loop on every rank"
)
ZERO_ROWS_RE = re.compile(r"\[ptx_tp r0\] WARNING layout B=(\d+): ranks (\[[^\]]*\]) own ZERO rows at N=(\d+), P=(\d+)")
EFFECTIVE_RE = re.compile(
    r"per-rank peak alloc GiB = (\[[^\]]*\]).*?\[N_token=(\d+), P=(\d+), seams: ([^;\]]*?); tiling: ([^\]]*)\]"
)
NOT_APPLIED_RE = re.compile(r"\[ptx_tp r(\d+)\] NOT applied \((.*?)\); stock behaviour")
BACKEND_RULE = "ptx_tp/dist.py init_from_env: backend = 'nccl' if CUDA is available else 'gloo'"
RANK_LOG_DIR = "tp/torchrun"
PG_TIMEOUT_S = 1800  # Copy of `NCCL_TIMEOUT_S` in ptx_tp.launch_core, used only for reporting.
BLOCKS: Tuple[int, ...] = (128, 64, 32, 16)
BLOCKS_SUPPORTED: Tuple[int, ...] = (128, 64, 32)  # Block sizes supported with more than one GPU.
ENV_BLOCK = "PTX_TP_B"


def item_tokens(input_path: str) -> List[int]:
    """Estimate the token count of each item in a Protenix input JSON or folder."""
    if os.path.isdir(input_path):
        return _folder_tokens(input_path)
    with open(input_path, encoding="utf-8") as _fh:
        d = json.load(_fh)
    out = []
    for e in d if isinstance(d, list) else [d]:
        n = 0
        for ent in e.get("sequences", []):
            for v in ent.values():
                if isinstance(v, dict):
                    n += len(v.get("sequence", "")) * int(v.get("count", 1))
        out.append(n)
    return out


def _folder_tokens(folder: str) -> List[int]:
    """Return token counts of readable JSON files below `folder`."""
    out = []
    for path in Path(folder).rglob("*.json"):
        try:
            out += item_tokens(path) if path.is_file() else []
        except (OSError, ValueError, TypeError, AttributeError):  # Protenix reports bad inputs itself.
            pass
    return out


def _layout(n_tokens: int, n: int, block: int):
    if unit_dir() not in sys.path:
        sys.path.insert(0, unit_dir())
    from opt_core.mem.rowpair.dist import Layout

    return Layout.checked(int(n_tokens), int(n), 0, B=int(block), lever="protenix_v2.tp")


def block_for(tokens: List[int], n: int) -> Tuple[Optional[int], str]:
    """Pick the largest block size that shards every item across all ranks.

    Returns (None, reason) if no supported size fits.
    """
    if not tokens:
        return None, "no entries in the input file"
    lo, hi = min(tokens), max(tokens)
    for B in BLOCKS:
        bad = None
        for N in sorted(set(tokens)):
            try:
                _layout(N, n, B)
            except RowpairRefused as e:
                bad = f"{N} tokens on {n} ranks at B={B}: {e}"
                break
        if bad is None:
            if B not in BLOCKS_SUPPORTED:
                return None, (
                    f"n_gpu={n} with inputs of {lo} to {hi} tokens needs block size B={B}, which is not supported "
                    f"(supported: 128, 64, 32). With n_gpu={n}, every input must have at least {n * 32} tokens and "
                    "leave no rank empty at B=32. Use fewer GPUs for this input"
                )
            return B, f"B={B}: all inputs ({lo} to {hi} tokens) are row-sharded across {n} ranks, with no empty rank"
    return None, (
        f"no block size in {'/'.join(map(str, BLOCKS))} can shard every input ({lo} to {hi} tokens) across {n} ranks "
        f"without running the original main loop on every rank or leaving a rank with no rows ({bad}). Use a single "
        "GPU or a different number of GPUs"
    )


def rows_line(tokens: List[int], n: int, block: int) -> str:
    out = []
    for N in sorted({min(tokens), max(tokens)}):
        L = _layout(N, n, block)
        out.append(f"rows[{N}]=" + ",".join(f"{a}-{b}" for a, b in L.bounds))
    return " ".join(out)


def input_path(rest: List[str]) -> Optional[str]:
    p = None
    for i, t in enumerate(rest):
        if t in ("-i", "--input") and i + 1 < len(rest):
            p = rest[i + 1]
        elif t.startswith("--input="):
            p = t.split("=", 1)[1]
    return p


LAUNCH_LOG = "launch.log"
FINAL_PHASE = "confidence_end"
RANK_RE = re.compile(
    r"\[launch_core\] rank (\d+)/(\d+) device=(\S+) name=(.+?) cc=(\S+) mem=(\S+) GiB driver=([^\s\[]+)"
)
WORLD_RE = re.compile(r"\[launch_core\] P=(\d+) torch=(\S+) cuda=(\S+) nccl=(\S+)")
LAYOUT_RE = re.compile(r"\[launch\] layout block B = (\d+) for N~(\d+), P=(\d+)")
TILING_RE = re.compile(r"\[launch\] TRIMUL/TRIATT env: (.+)$")


class TpError(Exception):
    """Raised when the multi-GPU run is rejected."""


def split_n_gpu(argv: List[str]) -> Tuple[Optional[int], List[str]]:
    """Remove `--n_gpu` from argv and return (n_gpu or None, remaining args)."""
    out: List[str] = []
    n: Optional[int] = None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == FLAG_NGPU or a.startswith(FLAG_NGPU + "="):
            if a == FLAG_NGPU:
                if i + 1 >= len(argv):
                    raise TpError(f"{FLAG_NGPU} needs a value")
                raw = argv[i + 1]
                i += 2
            else:
                raw = a.split("=", 1)[1]
                i += 1
            n = _positive_int(raw, FLAG_NGPU)
            continue
        out.append(a)
        i += 1
    return n, out


def n_gpu_from_env(environ=None) -> Optional[int]:
    raw = (environ if environ is not None else os.environ).get(ENV_NGPU)
    return None if raw in (None, "") else _positive_int(raw, ENV_NGPU)


def _positive_int(raw, where: str) -> int:
    try:
        return _ngpu.check_n_gpu(raw)
    except ValueError as e:
        raise TpError(f"{where}: {e}")


def selection(flag: Optional[int], environ=None) -> Tuple[int, str]:
    """Return (n_gpu, source), rejecting a flag that disagrees with the env var."""
    e = n_gpu_from_env(environ)
    if flag is not None and e is not None and flag != e:
        raise TpError(f"{FLAG_NGPU} {flag} disagrees with {ENV_NGPU}={e}. Set only one of them.")
    if flag is not None:
        return _positive_int(flag, FLAG_NGPU), FLAG_NGPU
    return (e, ENV_NGPU) if e is not None else (DEFAULT_NGPU, "default")


def refusal(mode: str, n: int) -> Optional[str]:
    """Return why this mode and GPU count cannot run, or None."""
    try:
        _ngpu.refuse_unless_big(n, mode)
    except _ngpu.NGpuRefused as e:
        return str(e.reason)
    return None


def active_fields(n: int) -> str:
    return _ngpu.active_fields(n, SCHEME)


def line_selected(mode: str, n: Optional[int]) -> bool:
    return mode == LINE_MODE and n is not None and int(n) > 1


def unit_dir() -> str:
    return os.path.join(kits.kit_dir(UNIT), UNIT_PKG_DIR)


def unit_rels() -> List[str]:
    return [kits.kit_rel(UNIT, p) for p in kits.tree_files(kits.kit_dir(UNIT))]


AUTOLOAD_PTH = "protenix_opt_autoload.pth"


def autoload_installed(executable: Optional[str] = None) -> Optional[str]:
    """Return the installed autoload .pth path for `executable`, or None."""
    import site

    dirs = list(site.getsitepackages()) + ([site.getusersitepackages()] if site.ENABLE_USER_SITE else [])
    if executable and executable != sys.executable:
        out = subprocess.run(
            [
                executable,
                "-c",
                (
                    "import site, json; print(json.dumps(site.getsitepackages() + ([site.getusersitepackages()] if "
                    "site.ENABLE_USER_SITE else [])))"
                ),
            ],
            capture_output=True,
            text=True,
        )
        dirs = json.loads(out.stdout) if out.returncode == 0 and out.stdout.strip() else []
    for d in dirs:
        p = os.path.join(d, AUTOLOAD_PTH)
        if os.path.isfile(p):
            return p
    return None


def preflight(n: int) -> dict:
    """Check that the ptx_tp package, autoload .pth, torch, enough GPUs and NCCL are available."""
    rep: Dict[str, object] = {"ok": False, "reason": "", "n_gpu": n, "unit": unit_dir()}
    if not os.path.isdir(unit_dir()):
        rep["reason"] = f"{UNIT} directory not found: {unit_dir()}"
        return rep
    rels = unit_rels()
    problems = kits.missing_kit_files(rels)
    rep["unit_files"] = len(rels)
    if problems:
        rep["reason"] = f"{UNIT} is incomplete: " + "; ".join(problems[:3])
        return rep
    if not os.path.isfile(os.path.join(unit_dir(), "ptx_tp", "launch.py")):
        rep["reason"] = f"{UNIT} is incomplete: ptx_tp/launch.py not found in {unit_dir()}"
        return rep
    rep["autoload_pth"] = autoload_installed()
    if not rep["autoload_pth"]:
        rep["reason"] = (
            f"{AUTOLOAD_PTH} is not installed for {sys.executable} and is required for multi-GPU runs. Install it "
            "with pip install -e <kit_dir>/opt (adding the package to PYTHONPATH is not enough)"
        )
        return rep
    try:
        import torch
    except Exception as e:
        rep["reason"] = f"torch not importable: {e!r}"
        return rep
    rep["torch"] = torch.__version__
    visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
    rep["visible_gpus"] = visible
    try:
        _ngpu.refuse_unless_visible(n, visible)
    except _ngpu.NGpuRefused as e:
        rep["reason"] = str(e.reason)
        rep["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")
        return rep
    try:
        rep["nccl"] = ".".join(map(str, torch.cuda.nccl.version()))
    except Exception as e:
        rep["reason"] = f"NCCL unavailable: {e!r}"
        return rep
    rep["ok"] = True
    return rep


# Ranks initialize CUDA before the mode is activated, so set these before launch.
PRE_CUDA_KEYS: Tuple[str, ...] = ("PYTORCH_CUDA_ALLOC_CONF",)
LEVER_REPORT = "lever_report.jsonl"
HASHSEED_ENV = _rankdata.HASHSEED_ENV  # All ranks share one hash seed so featurization iterates sets in the same order.


def hashseed_token(n: int, environ=None) -> str:
    return _rankdata.hashseed_word(environ, n)


def launch_env(
    n: int,
    records: str,
    exports: Optional[Dict[str, str]] = None,
    base: Optional[dict] = None,
    det_level: Optional[int] = None,
) -> Tuple[Dict[str, str], str, Dict[str, str]]:
    """Return the ranks' environment, plus the hash seed formatted for the log and the report."""
    parent = dict(os.environ if base is None else base)
    env, word = _rankdata.ranks_env(parent, n)
    fields = _rankdata.hashseed_fields(parent)
    env["PROTENIX_OPT"] = BASE_MODE
    env.pop(ENV_NGPU, None)  # Ranks run in `fast` mode, which rejects n_gpu > 1.
    pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = unit_dir() + (":" + pp if pp else "")
    env["PTX_TP_PHASE_LOG"] = os.path.join(records, PHASE_LOG_DIR)
    # torchrun logs each rank's output to its own file.
    env["PET_LOG_DIR"] = os.path.join(records, RANK_LOG_DIR)
    env["PET_REDIRECTS"] = "3"
    env["PET_TEE"] = "3"
    env["PTX_LEVER_REPORT"] = os.path.join(records, PHASE_LOG_DIR, LEVER_REPORT)
    env["PYTHONUNBUFFERED"] = "1"
    env["TORCH_DISABLE_SHARE_RDZV_TCP_STORE"] = "1"
    for k in PRE_CUDA_KEYS:
        if exports and exports.get(k):
            env[k] = exports[k]
    env.update(TP_PRE)
    env[tp_route.ENV] = tp_route.WORD
    env.update(BIND_ENV)
    for k, v in RANK_ENV_DEFAULTS.items():
        if not (env.get(k) or "").strip():
            env[k] = v
    env[NOISE_SYNC_ENV] = noise_sync(det_level if det_level is not None else int(env.get("PTX_DET", "0") == "1"))
    why = gate_refusal(env)  # Reject conflicting caller-set thresholds instead of silently overriding them.
    if why:
        raise TpError(why)
    env.update(TP_GATES)
    return env, word, fields


def rank_env(
    n: int,
    records: str,
    exports: Optional[Dict[str, str]] = None,
    base: Optional[dict] = None,
    det_level: Optional[int] = None,
) -> Dict[str, str]:
    """Return the environment every rank starts with."""
    return launch_env(n, records, exports=exports, base=base, det_level=det_level)[0]


def gate_refusal(environ=None) -> Optional[str]:
    """Return why the caller's environment conflicts with `TP_GATES`, or None."""
    env = os.environ if environ is None else environ
    for k, v in TP_GATES.items():
        have = (env.get(k) or "").strip()
        if have and have != v:
            return f"ERROR: {k}={have} is not supported in {LINE_MODE} mode with {FLAG_NGPU} > 1 (expected {k}={v})"
    return None


def p1_levers_token() -> str:
    return "p1_levers=" + ",".join(f"{k}:{v}" for k, v in P1_LEVERS_UNDER_TP.items())


def gates_token() -> str:
    return "gates=" + ",".join(f"{k}={v}" for k, v in TP_GATES.items())


def census_token() -> str:
    rep = ";".join(x.split(" [")[0].split(" (")[0] for x in CENSUS["replicated_by_design"])
    return f"sharded_rows={len(CENSUS['sharded_rows'])}_pair_tensors replicated_by_design={rep.replace(' ', '_')}"


def command(n: int, rest: List[str], records: str, label: str = LINE) -> List[str]:
    return [
        sys.executable, "-m", LAUNCHER_MODULE, "--nproc", str(n), *LINE_ARGS, "--label", label,
        "--out", os.path.join(records, PHASE_LOG_DIR), "--", "pred", *rest,
    ]


_STATUS_LINE = re.compile(
    r"(\[default\d+\]:)?(\[(ptx_tp( [^\]]*)?|launch\w*|xl_guard|ptx_drop_bond_mask)\] |\[protenix-opt\] (TP-|(ACTIVE|FINAL|LEVER) )"
    r"|\[opt_core\.rowpair\] trimul_rows SERVE|mc-dropout draw: |per-rank peak alloc )"
)
_NEEDS_ATTENTION = re.compile(
    r"WARNING|\bERROR\b|FAIL|NOTE\b|NOT (ACTIVE|applied)|not (applied|installed):|skipped:|Skipping|TEMPLATE|[Ff]ailed\b(?!=)|unavailable|does not match|\w(Error|Exception)\b"
    r"|\brefused |[Cc]annot |not loading|[Ff]alling back|cannot_run|Ignoring|DECLINE|no room|stepped aside"
)


def run(
    n: int, rest: List[str], records: str, label: str = LINE, env: Optional[Dict[str, str]] = None
) -> Tuple[int, str]:
    """Launch the ranks, tee their output to launch.log, and return (rc, log path)."""
    from opt_core.process import sigterm_on_parent_exit

    tp_dir = os.path.join(records, PHASE_LOG_DIR)
    os.makedirs(tp_dir, mode=0o700, exist_ok=True)
    log_path = os.path.join(tp_dir, LAUNCH_LOG)
    cmd = command(n, rest, records, label)
    with open(log_path, "w", encoding="utf-8") as log, contextlib.ExitStack() as after:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            env=env if env is not None else rank_env(n, records),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            preexec_fn=sigterm_on_parent_exit(),
        )
        after.callback(proc.terminate)  # Stop the ranks if this call is interrupted in a script that carries on.
        print(f"[protenix-opt] Full log: {log_path}", file=sys.stderr, flush=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if (
                os.environ.get("MODEL_OPT_VERBOSE") == "1"
                or not _STATUS_LINE.match(line)
                or _NEEDS_ATTENTION.search(line)
                and not re.search(r"\] (ACTIVE|FINAL|LEVER) ", line)
            ):
                with contextlib.suppress(OSError):  # A closed terminal or pipe must not stop the run.
                    sys.stderr.write(line)
                    sys.stderr.flush()
        rc = proc.wait()
    return rc, log_path


def _seams(text: str) -> Dict[str, str]:
    """Return the model components that a log line marks as tensor-parallel."""
    return {k: v for k, v in SEAM_RE.findall(text)}


def rank_log_files(records: str) -> Dict[int, List[str]]:
    """Map each rank to its torchrun log files from the newest attempt."""
    out: Dict[int, List[str]] = {}
    newest: Dict[int, float] = {}
    for p in glob.glob(os.path.join(records, RANK_LOG_DIR, "*", "attempt_*", "*", "std*.log")):
        try:
            r = int(os.path.basename(os.path.dirname(p)))
        except ValueError:
            continue
        attempt_dir = os.path.dirname(os.path.dirname(p))
        t = os.path.getmtime(attempt_dir)
        if r not in out or t > newest[r]:
            out[r] = [p]
            newest[r] = t
        elif t == newest[r]:
            out[r].append(p)
    return {r: sorted(ps) for r, ps in out.items()}


def events(records: str, n: int, block: Optional[int] = None) -> dict:
    """Parse the ranks' logs and check that every rank finished on the sharded path."""
    tp_dir = os.path.join(records, PHASE_LOG_DIR)
    ev: Dict[str, object] = {
        "line": LINE,
        "n_gpu": n,
        "sharding": SCHEME,
        "base_mode": BASE_MODE,
        "line_args": list(LINE_ARGS),
        "stock_arg_delta": list(STOCK_ARG_DELTA),
        "strategy": STRATEGY,
        "impl": IMPL,
        "dropped_levers": list(TP_DROPPED),
        "world_size": None,
        "ranks": {},
        "backend": None,
        "pg_timeout_s": PG_TIMEOUT_S,
        "layout": None,
        "tiling": None,
        "shard_map": None,
        "seams_applied": {},
        "seams_effective": None,
        "parse_failures": {},
        "regime": None,
        "replicated": [],
        "empty_ranks": [],
        "not_applied": {},
        "runmeta": None,
        "phases": {},
        "bound": {},
        "bound_expected": list(tp_route.BIND),
        "routed": {},
        "routed_expected": list(tp_route.ROUTES),
        "launcher": LAUNCHER,
        "ok": False,
        "reason": "",
    }
    log_path = os.path.join(tp_dir, LAUNCH_LOG)
    if os.path.isfile(log_path):
        # Lines from different ranks can interleave in launch.log.
        text = open(log_path, encoding="utf-8", errors="replace").read()
        pipe = text
        rank_files = rank_log_files(records)  # Prefer torchrun's per-rank log files, which do not interleave.
        if rank_files and set(rank_files) == set(range(n)):
            text = "\n".join(
                open(p, encoding="utf-8", errors="replace").read() for _, ps in sorted(rank_files.items()) for p in ps
            )
            ev["ledger_source"] = {
                "form": "per_rank_files",
                "files": {str(r): ps for r, ps in sorted(rank_files.items())},
                "shared_pipe": log_path,
            }
        else:
            ev["ledger_source"] = {
                "form": "shared_pipe",
                "files": {str(r): ps for r, ps in sorted(rank_files.items())},
                "shared_pipe": log_path,
                "note": (
                    f"per-rank log files found for ranks {sorted(rank_files)} of {n}, so rank status was "
                    "read from the shared log"
                ),
            }
        for m in WORLD_RE.finditer(text):
            ev["world_size"] = int(m.group(1))
            ev["backend"] = {
                "collective": "nccl",
                "rule": BACKEND_RULE,
                "nccl": m.group(4),
                "torch": m.group(2),
                "cuda": m.group(3),
            }
        for m in RANK_RE.finditer(text):
            ev["ranks"][int(m.group(1))] = {
                "world": int(m.group(2)),
                "device": m.group(3),
                "name": m.group(4),
                "cc": m.group(5),
                "mem_gib": m.group(6),
            }
        # The launcher's own lines are only in launch.log, not in the per-rank files.
        for m in LAYOUT_RE.finditer(pipe):
            ev["layout"] = {"block": int(m.group(1)), "n_tokens_estimate": int(m.group(2)), "world": int(m.group(3))}
        for m in TILING_RE.finditer(pipe):
            ev["tiling"] = m.group(1).strip()
        for m in REPLICATED_RE.finditer(text):
            ev["replicated"].append({"n_tokens": int(m.group(1)), "p_times_b": int(m.group(2))})
        for m in ZERO_ROWS_RE.finditer(text):
            ev["empty_ranks"].append(
                {
                    "block": int(m.group(1)),
                    "ranks": json.loads(m.group(2)),
                    "n_tokens": int(m.group(3)),
                    "world": int(m.group(4)),
                }
            )
        for m in APPLIED_RE.finditer(text):
            r = int(m.group(1))
            seams = _seams(m.group(7))
            ev["seams_applied"][r] = {
                "P": int(m.group(2)),
                "feat": m.group(3),
                "relp": m.group(4),
                "zinit_recompute": m.group(5),
                "extras": m.group(6),
                "seams": seams,
            }
            for k in SEAMS:
                if k not in seams:
                    ev["parse_failures"][f"rank{r}:{k}"] = (
                        f"failed to read {k}=tp from the APPLIED line of rank {r} (shared stderr "
                        f"pipe: {m.group(7)[:80]!r})"
                    )
        for m in EFFECTIVE_RE.finditer(text):
            ev["seams_effective"] = _seams(m.group(4))
            ev["runmeta"] = dict(ev["runmeta"] or {}, per_rank_peak_alloc_gib_line=m.group(1), n_token=int(m.group(2)))
        for m in NOT_APPLIED_RE.finditer(text):
            ev["not_applied"][int(m.group(1))] = m.group(2)
        if rank_files and set(rank_files) == set(range(n)):
            for r, ps in sorted(rank_files.items()):
                ev["routed"][r] = sorted(
                    set(sum((tp_route.route_lines(open(p, encoding="utf-8", errors="replace").read()) for p in ps), []))
                )
                ev["bound"][r] = sorted(
                    set(sum((tp_route.bind_lines(open(p, encoding="utf-8", errors="replace").read()) for p in ps), []))
                )
        else:
            ev["routed"] = {"pipe": sorted(set(tp_route.route_lines(text)))}
            ev["bound"] = {"pipe": sorted(set(tp_route.bind_lines(text)))}
    for path in sorted(glob.glob(os.path.join(tp_dir, "runmeta_*.json"))):
        try:
            with open(path, encoding="utf-8") as _fh:
                rm = json.load(_fh)
            ev["runmeta"] = dict(
                ev["runmeta"] or {},
                **{
                    k: rm.get(k)
                    for k in (
                        "per_rank_peak_alloc_GiB",
                        "tiling",
                        "wall_model_forward_s",
                        "t_trunk_s",
                        "t_diffusion_s",
                        "t_confidence_s",
                    )
                    if k in rm
                },
            )
        except (OSError, ValueError) as e:
            ev["runmeta"] = dict(ev["runmeta"] or {}, error=repr(e))
    n_eff = (ev["runmeta"] or {}).get("n_token")  # Use the token count ptx_tp reports, not the estimate.
    b_eff = block or (ev["layout"] or {}).get("block")
    if n_eff and b_eff:
        try:
            ev["shard_map"] = shard_map(n_eff, n, b_eff)
        except Exception as e:  # noqa: BLE001
            ev["shard_map"] = {"error": repr(e)}
    for path in sorted(glob.glob(os.path.join(tp_dir, "phases_rank*.jsonl"))):
        r = int(re.search(r"phases_rank(\d+)", path).group(1))
        last = None
        done = 0
        peak = 0.0
        count = 0
        for line in open(path, encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            count += 1
            last = rec.get("phase")
            done += 1 if last == FINAL_PHASE else 0
            peak = max(peak, float((rec.get("cuda") or {}).get("max_alloc_GiB") or 0.0))
        ev["phases"][r] = {"records": count, "last": last, "samples_finished": done, "max_alloc_GiB": round(peak, 3)}
    missing_banner = [r for r in range(n) if r not in ev["ranks"]]
    missing_applied = [r for r in range(n) if r not in ev["seams_applied"]]
    missing_log = [r for r in range(n) if r not in ev["phases"]]
    unfinished = [r for r, p in ev["phases"].items() if p["last"] != FINAL_PHASE]
    if ev["world_size"] != n:
        ev["reason"] = (
            f"reason=n_gpu_mismatch requested={n} "
            f"active={ev['world_size'] if ev['world_size'] is not None else 'unread'} (as reported by the ranks)"
        )
    elif missing_banner:
        ev["reason"] = f"ranks without a startup line in the log: {missing_banner}"
    elif ev["not_applied"]:
        ev["reason"] = "failed to enable tensor parallelism on rank(s) " + ", ".join(
            f"{r}: {why}" for r, why in sorted(ev["not_applied"].items())
        )
    elif missing_applied:
        ev["reason"] = f"ranks without a ptx_tp APPLIED line in the log: {missing_applied}"
    elif ev["shard_map"] is None:
        ev["reason"] = "the ptx_tp N_token line was not found in the log, so no shard map was recorded"
    elif "pipe" not in ev["routed"] and any(set(v) != set(tp_route.ROUTES) for v in ev["routed"].values()):
        ev["reason"] = "ranks where ptx_tp modules were not routed to opt_core: " + "; ".join(
            f"rank{r}: routed {v or 'none'} of {list(tp_route.ROUTES)}"
            for r, v in sorted(ev["routed"].items())
            if set(v) != set(tp_route.ROUTES)
        )
    elif "pipe" in ev["routed"] and set(ev["routed"]["pipe"]) != set(tp_route.ROUTES):
        ev["reason"] = (
            "ptx_tp modules were not routed to opt_core (according to the shared log): routed "
            f"{ev['routed']['pipe'] or 'none'} of {list(tp_route.ROUTES)}"
        )
    elif "pipe" not in ev["bound"] and any(set(v) != set(tp_route.BIND) for v in ev["bound"].values()):
        ev["reason"] = "ranks where ptx_tp modules were not replaced by the kit's implementations: " + "; ".join(
            f"rank{r}: replaced {v or 'none'} of {list(tp_route.BIND)}"
            for r, v in sorted(ev["bound"].items())
            if set(v) != set(tp_route.BIND)
        )
    elif "pipe" in ev["bound"] and set(ev["bound"]["pipe"]) != set(tp_route.BIND):
        ev["reason"] = (
            "ptx_tp modules were not replaced by the kit's implementations (according to the shared log): replaced "
            f"{ev['bound']['pipe'] or 'none'} of {list(tp_route.BIND)}"
        )
    elif ev["parse_failures"]:
        ev["reason"] = "failed to parse rank log lines: " + "; ".join(
            f"{k} {v}" for k, v in sorted(ev["parse_failures"].items())
        )
    elif ev["replicated"]:
        ev["regime"] = "replicated"
        ev["reason"] = "the original main loop ran on every rank, without sharding, for " + ", ".join(
            f"N={x['n_tokens']} < P*B={x['p_times_b']}" for x in ev["replicated"]
        )
    elif ev["empty_ranks"]:
        ev["reason"] = "ranks with no rows (not safe for the diffusion and confidence stages): " + ", ".join(
            f"B={x['block']} N={x['n_tokens']} P={x['world']} ranks {x['ranks']}" for x in ev["empty_ranks"]
        )
    elif missing_log:
        ev["reason"] = f"ranks without a phase log: {missing_log}"
    elif unfinished:
        ev["reason"] = f"ranks that did not reach {FINAL_PHASE}: {sorted(unfinished)}"
    else:
        ev["ok"] = True
    ev["ranks"] = {str(k): v for k, v in ev["ranks"].items()}
    ev["phases"] = {str(k): v for k, v in ev["phases"].items()}
    if ev["regime"] is None:
        ev["regime"] = "tp" if ev["ok"] else None
    ev["seams_applied"] = {str(k): v for k, v in ev["seams_applied"].items()}
    ev["not_applied"] = {str(k): v for k, v in ev["not_applied"].items()}
    return ev


def bound_count(ev: dict) -> int:
    r = ev.get("bound") or {}
    if "pipe" in r:
        return 1 if set(r["pipe"]) == set(tp_route.BIND) else 0
    return sum(1 for v in r.values() if set(v) == set(tp_route.BIND))


def routed_count(ev: dict) -> int:
    r = ev.get("routed") or {}
    if "pipe" in r:
        return 1 if set(r["pipe"]) == set(tp_route.ROUTES) else 0
    return sum(1 for v in r.values() if set(v) == set(tp_route.ROUTES))


def final_line(prefix: str, rep: dict, ev: dict, n: int) -> str:
    """Format the FINAL status line of a multi-GPU run."""
    from . import report as _report

    base = _report.final_line(dict(rep, n_gpu=n, sharding=SCHEME))
    head = f"{prefix} FINAL mode={LINE_MODE} "
    assert base.startswith(head), base
    return (
        f"{head}line={LINE} " + base[len(head) :] + f" world_size={ev['world_size']} ranks={len(ev['ranks'])} "
        f"finished={sum(1 for p in ev['phases'].values() if p['last'] == FINAL_PHASE)} "
        f"backend={(ev['backend'] or {}).get('collective')} "
        f"seams={','.join(f'{k}={v}' for k, v in (ev['seams_effective'] or {}).items()) or 'unread'} "
        f"routed={routed_count(ev)}/{n} bound={bound_count(ev)}/{n} "
        f"diffusion_regime={(rep.get('diffusion_regime') or {}).get('mode', 'unread')},"
        f"{(rep.get('diffusion_regime') or {}).get('precision', 'unread')} "
        f"ledger={(ev.get('ledger_source') or {}).get('form', 'unread')} ok={str(ev['ok']).lower()}"
        + (f" reason={ev['reason']}" if ev["reason"] else "")
    )


def rank_records(path: str) -> Dict[int, dict]:
    """Merge each rank's records in the optimization report, keyed by pid."""
    from . import report as _report

    out: Dict[int, dict] = {}
    if not os.path.isfile(path):
        return out
    pids: List[int] = []
    for raw in open(path, encoding="utf-8", errors="replace"):
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("pid") is not None and int(rec["pid"]) not in pids:
            pids.append(int(rec["pid"]))
    for pid in pids:
        merged = _report.read_lever_report(path, pid)
        if merged:
            out[pid] = merged
    return out


def _count(rec: dict, key: str, paths: Tuple[Tuple[str, ...], ...]) -> Optional[int]:
    v = rec.get(key)
    if v is None:
        return None
    if not paths:
        return int(v) if isinstance(v, (int, float)) else None
    total = 0
    seen = False
    for p in paths:
        x = v
        for k in p:
            x = x.get(k) if isinstance(x, dict) else None
        if isinstance(x, (int, float)):
            total += int(x)
            seen = True
    return total if seen else None


def execution(records: Dict[int, dict], levers: List[str]) -> dict:
    """Classify optimizations by whether the ranks' counters show that they ran."""
    out = {"executed": {}, "inert_under_tp": {}, "env_only": [], "no_record": []}
    for name in levers:
        if name not in TALLY:
            out["env_only"].append(name)
            continue
        key, paths = TALLY[name]
        counts = {str(pid): _count(rec, key, paths) for pid, rec in sorted(records.items())}
        if all(c is None for c in counts.values()):
            out["no_record"].append(name)
            continue
        if all(c for c in counts.values() if c is not None) and any(c for c in counts.values()):
            out["executed"][name] = counts
        else:
            out["inert_under_tp"][name] = counts
    return out


def reconcile_ranks(rep: dict, path: str, n: int) -> dict:
    """Return a copy of the run report updated with the ranks' records."""
    from .registry import NO_BLK2_CELLS

    recs = rank_records(path)
    r = dict(rep)
    r["levers_dropped_by_line"] = [x for x in (rep.get("levers_applied") or []) if x in TP_DROPPED]
    r["dropped_reasons"] = {
        x: f"not used in multi-GPU ({LINE}) runs, which set {TP_PRE} on every rank" for x in r["levers_dropped_by_line"]
    }
    if not recs:
        r.update(
            levers_fallback=list(r.get("levers_fallback") or []) + ["rank_record_missing"],
            partial=True,
            fallback_reasons={
                **(r.get("fallback_reasons") or {}),
                "rank_record_missing": f"no rank wrote its activation record to {path}",
            },
            execution=None,
            reconciled={"records": [], "ranks_reported": 0, "ranks": n, "moves": {}},
        )
        return r
    applied = None
    fallback: Dict[str, str] = {}
    for pid, rec in sorted(recs.items()):
        po = rec.get("protenix_opt")
        if not isinstance(po, dict):
            fallback["rank_record_missing"] = (
                f"rank pid {pid}: no activation record (the rank died before writing its final statistics)"
            )
            continue
        on = set(po.get("levers_applied") or [])
        applied = on if applied is None else applied & on
        for name in po.get("levers_fallback") or []:
            if name in TP_DROPPED:
                continue
            why = str((po.get("fallback_reasons") or {}).get(name) or "no reason recorded")
            # Multi-GPU runs never use the Pairformer block kernels, so ignore this fallback.
            if not why.startswith(NO_BLK2_CELLS):
                fallback[name] = f"rank pid {pid}: {why}"
        if not po.get("active"):
            fallback["rank_not_active"] = f"rank pid {pid}: {po.get('reason') or 'not active'}"
    if len(recs) < n:
        fallback["rank_record_missing"] = f"{len(recs)} of {n} ranks wrote a record to {path}"
    for name in set(r.get("levers_applied") or []) - set(TP_DROPPED) - (applied or set()):
        fallback.setdefault(name, "not applied in every rank")
    r["levers_applied"] = sorted((applied or set()) - set(TP_DROPPED))
    r["levers_fallback"] = sorted(fallback)
    r["fallback_reasons"] = {**(r.get("fallback_reasons") or {}), **fallback}
    r["partial"] = bool(fallback)
    r["ranks_differ"] = (
        len({frozenset((rec.get("protenix_opt") or {}).get("levers_applied") or ()) for rec in recs.values()}) > 1
    )
    ex = execution(recs, r["levers_applied"])
    r["execution"] = ex
    r["levers_executed"] = sorted(ex["executed"])
    r["levers_inert_under_tp"] = sorted(ex["inert_under_tp"])
    r["levers_env_only"] = sorted(ex["env_only"] + ex["no_record"])
    r["diffusion_regime"] = diffusion_regime(recs)
    r["gates"] = dict(TP_GATES)
    r["p1_levers"] = dict(P1_LEVERS_UNDER_TP)
    r["census"] = {k: list(v) for k, v in CENSUS.items()}
    if r["diffusion_regime"]["mode"] in REGIME_FALLBACK_MODES:
        fallback[f"diffusion_regime_{r['diffusion_regime']['mode']}"] = (
            "expected diffusion mode 'tp' on every rank "
            f"(PTX_TP_DIFF_REPLICATE_BELOW={TP_GATES['PTX_TP_DIFF_REPLICATE_BELOW']}), got "
            f"'{r['diffusion_regime']['mode']}': " + json.dumps(r["diffusion_regime"]["ranks"], sort_keys=True)[:200]
        )
        r["levers_fallback"] = sorted(set(r["levers_fallback"]) | {f"diffusion_regime_{r['diffusion_regime']['mode']}"})
        r["fallback_reasons"] = {**r["fallback_reasons"], **fallback}
        r["partial"] = True
    if r["diffusion_regime"].get("precision") == "bf16":
        fallback["diffusion_regime_bf16"] = (
            "the ranks ran the diffusion sampler under bf16 autocast, expected fp32 (skip_amp.sample_diffusion=True): "
            + json.dumps(r["diffusion_regime"]["ranks"], sort_keys=True)[:200]
        )
        r["levers_fallback"] = sorted(set(r["levers_fallback"]) | {"diffusion_regime_bf16"})
        r["fallback_reasons"] = {**r["fallback_reasons"], **fallback}
        r["partial"] = True
    r["reconciled"] = {
        "records": [rank_label(pid, rec) for pid, rec in sorted(recs.items())],
        "ranks_reported": len(recs),
        "ranks": n,
        "moves": {
            **{name: "applied -> fallback" for name in fallback if name in (rep.get("levers_applied") or [])},
            **{name: "applied -> dropped_by_line" for name in r["levers_dropped_by_line"]},
        },
    }
    return r


def rank_label(pid: int, rec: dict) -> str:
    r = (rec.get("ptx_tp") or {}).get("rank") if isinstance(rec.get("ptx_tp"), dict) else None
    return f"rank{r if r not in (None, '') else '?'}:pid{pid}"


REGIME_FALLBACK_MODES: Tuple[str, ...] = ("unread", "disagree", "replicated")


def diffusion_regime(recs: Dict[int, dict]) -> dict:
    """Summarize the diffusion mode and precision that the ranks reported."""
    per: Dict[str, dict] = {}
    for pid, rec in sorted(recs.items()):
        u = rec.get("ptx_tp") if isinstance(rec.get("ptx_tp"), dict) else None
        d = (u or {}).get("diffusion")
        if isinstance(d, dict):
            per[rank_label(pid, rec)] = {k: d.get(k) for k in ("mode", "precision", "N", "P")}
    if not per:
        return {"mode": "unread", "precision": "unread", "N": None, "P": None, "ranks": {}}
    stmts = {json.dumps(v, sort_keys=True) for v in per.values()}
    if len(stmts) == 1:
        one = next(iter(per.values()))
        return {**one, "ranks": per}
    return {"mode": "disagree", "precision": "disagree", "N": None, "P": None, "ranks": per}


def execution_line(prefix: str, rep: dict) -> str:
    ex = rep.get("execution") or {}

    def one(k, v):
        return f"{k}:{list(v.values())[0] if v else 'n/a'}"

    def fmt(d):
        return ",".join(one(k, v) for k, v in sorted(d.items())) or "none"

    return (
        f"{prefix} EXECUTION line={LINE} levers_executed={fmt(ex.get('executed') or {})} "
        f"levers_inert_under_tp={fmt(ex.get('inert_under_tp') or {})} "
        f"env_only={','.join(rep.get('levers_env_only') or []) or 'none'} "
        f"dropped_by_line={','.join(rep.get('levers_dropped_by_line') or []) or 'none'}"
    )


def shard_map(n_tokens: int, n: int, block: int = 128) -> dict:
    """Return the row range each rank owns for `n_tokens` tokens."""
    if unit_dir() not in sys.path:
        sys.path.insert(0, unit_dir())
    from opt_core.mem.rowpair.dist import Layout

    try:
        L = Layout.checked(int(n_tokens), int(n), 0, B=int(block), lever="protenix_v2.tp")
    except RowpairRefused as e:
        return {
            "n_tokens": int(n_tokens),
            "world": int(n),
            "block": int(block),
            "replicated": True,
            "rows_per_rank": [],
            "refused": str(e),
        }
    return {
        "n_tokens": L.N,
        "world": L.P,
        "block": L.B,
        "replicated": bool(L.replicated),
        "rows_per_rank": [[int(a), int(b)] for a, b in L.bounds],
    }


def active_line(
    prefix: str, n: int, base_rep: dict, det_level: Optional[int] = None, hashseed: Optional[str] = None
) -> str:
    """Format the ACTIVE status line printed before the ranks start."""
    installed = [x for x in (base_rep.get("levers_applied") or []) if x not in TP_DROPPED]
    return (
        f"{prefix} ACTIVE mode={LINE_MODE} line={LINE} {active_fields(n)} impl={IMPL} "
        f"routed={','.join(tp_route.ROUTED)}->{tp_route.CORE_PKG} "
        f"bound={','.join(tp_route.BOUND)}->{tp_route.BIND_PKG} across_P={ACROSS_P} inplace_chunk={INPLACE_CHUNK} "
        f"noise_sync={noise_sync(det_level)} launcher={LAUNCHER} "
        f"{hashseed if hashseed is not None else hashseed_token(n)} base={BASE_MODE} "
        f"protenix={base_rep.get('protenix_version')} levers_installed={','.join(installed) or 'none'} "
        f"dropped_by_line={','.join(TP_DROPPED)} line_args={','.join(LINE_ARGS)} strategy={STRATEGY} {gates_token()} "
        f"{p1_levers_token()} {census_token()} (what executed: the EXECUTION line after the run)"
    )
