"""Registry of the kit's runtime optimizations, keyed by command-line flag or name.

A `tier` of 1 means the output is bit-identical to upstream's with deterministic settings, and 2
means it is not. Paths are relative to opt/forward/.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

from .modes import WORKER_DIR, PARSER_DIR

LEVERS: Dict[str, dict] = {
    "--mode": {
        "name": "stream replay",
        "cls": "forward",
        "tier": 1,
        "file": f"{WORKER_DIR}/addon/mpnn_worker2.py",
        "what": "uses the same random numbers as a single run of protein_mpnn_run.py on the whole input",
    },
    "--bb_batch": {
        "name": "cross-backbone batching",
        "cls": "forward",
        "tier": 1,
        "file": f"{WORKER_DIR}/addon/mpnn_worker2.py",
        "what": "designs several backbones at once. Above 1, it needs --chunk_gemm for identical results",
    },
    "--sort_by_length": {
        "name": "length-sorted batches",
        "cls": "forward",
        "tier": 1,
        "file": f"{WORKER_DIR}/addon/mpnn_worker2.py",
        "what": "batches backbones of similar length together",
    },
    "--chunk_gemm": {
        "name": "per-backbone GEMM chunking",
        "cls": "forward",
        "tier": 1,
        "file": f"{WORKER_DIR}/addon/mpnn_worker2.py",
        "what": "runs the decoder's matrix multiplications one backbone at a time, as protein_mpnn_run.py does",
    },
    "fast_parse": {
        "name": "read-once PDB parser",
        "cls": "datapath",
        "tier": 1,
        "file": f"{PARSER_DIR}/kit/fast_parse.py",
        "what": "writes the same parsed.jsonl as parse_multiple_chains.py, but reads each PDB file only once",
    },
    "--graph_rng": {
        "name": "whole-step CUDA graph",
        "cls": "forward",
        "tier": 1,
        "file": f"{WORKER_DIR}/addon/mpnn_worker2.py",
        "what": "runs each decoding step, including sampling, as a CUDA graph",
    },
    "--single_graph": {
        "name": "one graph per decode shape",
        "cls": "forward",
        "tier": 1,
        "file": f"{WORKER_DIR}/addon/mpnn_worker2.py",
        "what": (
            "uses one CUDA graph for all decoding steps of a batch without missing residues, "
            "and CUDA graphs for scoring"
        ),
    },
    "--fused_draw": {
        "name": "fused draw kernel",
        "cls": "forward",
        "tier": 1,
        "file": f"{WORKER_DIR}/addon/mpnn_worker2.py",
        "what": (
            "the decode step's per-backbone torch.multinomial draws in ONE kernel that computes torch's own "
            "sampler bit for bit (Philox4x32-10 exponential draws + argmax, in the probabilities' dtype); probed "
            "against torch.multinomial on the device at start-up — the job is refused by name if it does not "
            "reproduce it; CUDA + Triton"
        ),
    },
    "--cache_enc_ctx": {
        "name": "encoder context cache",
        "cls": "forward",
        "tier": 1,
        "file": f"{WORKER_DIR}/addon/mpnn_worker2.py",
        "what": "reads each position's attention masks by direct indexing",
    },
    "--analytic_offsets": {
        "name": "analytic RNG offsets",
        "cls": "forward",
        "tier": 1,
        "file": f"{WORKER_DIR}/addon/mpnn_worker2.py",
        "what": "calculates each backbone's position in the random number stream instead of repeating the draws",
    },
    "--stock_shape_enc": {
        "name": "stock-shape encoder",
        "cls": "forward",
        "tier": 1,
        "file": f"{WORKER_DIR}/addon/mpnn_worker2.py",
        "what": "encodes and scores each backbone separately, without padding, and reuses the encoder's output",
    },
    "--hybrid_gemm": {
        "name": "batched message GEMMs (probe-gated)",
        "cls": "forward",
        "tier": 1,
        "file": f"{WORKER_DIR}/addon/mpnn_worker2.py",
        "what": (
            "batches the decoder's largest matrix multiplications across backbones, if a test at startup shows that "
            "the results don't change"
        ),
    },
    "--x_all": {
        "name": "the exact set",
        "cls": "forward",
        "tier": 1,
        "file": f"{WORKER_DIR}/addon/mpnn_worker2.py",
        "what": "turns on the flags in modes.X_ALL",
    },
    "lowmem": {
        "name": "low-memory featuriser + decoding-order mask",
        "cls": "forward",
        "tier": 1,
        "file": "../proteinmpnn_opt/lowmem.py",
        "what": (
            "computes features and masks only for each residue's neighbors, so that memory grows linearly with length"
        ),
    },
}


def lever(flag: str) -> dict:
    return LEVERS[flag]


def by_class(cls: str) -> Dict[str, dict]:
    return {k: v for k, v in LEVERS.items() if v["cls"] == cls}


def tier_of(tokens: Iterable[str]) -> Optional[int]:
    """Return the tier of a list of flags, or None if any flag's tier is None.

    `tokens` holds flags and their values, with `--x_all` expanded. `--bb_batch` above 1 without
    `--chunk_gemm` is tier 2.
    """
    toks = list(tokens)
    flags = [t for t in toks if t.startswith("--")]
    tiers = [LEVERS[f]["tier"] for f in flags if f in LEVERS]
    if any(t is None for t in tiers):
        return None
    bb = 1
    for i, t in enumerate(toks):
        if t == "--bb_batch" and i + 1 < len(toks) and not toks[i + 1].startswith("--"):
            bb = int(toks[i + 1])
    if bb > 1 and "--chunk_gemm" not in flags:
        return 2
    return max(tiers, default=1)
