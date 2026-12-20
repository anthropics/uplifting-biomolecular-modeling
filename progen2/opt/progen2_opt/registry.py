"""Registry of ProGen2 optimizations and how each is enabled.

`klass` is `exact` when outputs are bit-identical to upstream for supported shapes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class Optimization:
    name: str
    kit: str
    route: str
    klass: str
    tier: int
    switch: str  # How the optimization is enabled.
    code: str  # Where the optimization is implemented.
    what: str


OPTIMIZATIONS: Dict[str, Optimization] = {
    # Generation kit (sample.py).
    "oneread_mmap": Optimization(
        "oneread_mmap",
        "serving",
        "sample",
        "exact",
        1,
        "progen2_decode.py AUTO_LEVERS (always on)",
        "opt/serving/sampling_pipeline/oneread_loader.py create_model_oneread; progen2_decode.py load",
        "memory-maps the checkpoint and reads it once, giving the same tensors and dtypes as create_model()",
    ),
    "sampler_exact": Optimization(
        "sampler_exact",
        "serving",
        "sample",
        "exact",
        1,
        "progen2_decode.py AUTO_LEVERS (always on)",
        "opt/serving/sampling_pipeline/sampler_exact.py generate_exact; progen2_decode.py _install_sampler",
        "replaces model.generate() with a lighter loop that samples the same tokens",
    ),
    "resident_rotary": Optimization(
        "resident_rotary",
        "serving",
        "sample",
        "exact",
        1,
        "components.json decode_kit (kit_t1 level t3s, installed by progen2_decode.py load)",
        "opt/serving/sampling_pipeline/components/decode_cache/kit_t1.py fixed_pos_embedding_cached / "
        "apply_rotary_pos_emb_cached",
        "computes the rotary embeddings once and keeps them on the GPU",
    ),
    "static_kv": Optimization(
        "static_kv",
        "serving",
        "sample",
        "exact",
        1,
        "components.json decode_kit (kit_t1 level t3s, installed by progen2_decode.py load)",
        "opt/serving/sampling_pipeline/components/decode_cache/kit_t1.py attn_forward_static / allocate / release; "
        "progen2_decode.py Handle.hold / ensure_slots",
        "allocates the key/value cache once for each batch size, and raises an out-of-memory error if it does not fit",
    ),
    # Scoring kit (likelihood.py).
    "rotary_tables": Optimization(
        "rotary_tables",
        "scoring",
        "score",
        "exact",
        1,
        "fast_scoring.apply(model, ...) (always)",
        "opt/forward/progen2_engines/progen2/kits/fast_scoring/__init__.py apply / _fixed_pos_embedding_resident",
        "computes the rotary embeddings once, and checks them against the original's at every length",
    ),
    "one_forward_per_direction": Optimization(
        "one_forward_per_direction",
        "scoring",
        "score",
        "exact",
        1,
        "Scorer.score_T(units)",
        "opt/forward/progen2_engines/progen2/kits/fast_scoring/__init__.py Scorer / post_rows",
        "computes ll_sum and ll_mean from the same logits, so a sequence takes two forward passes instead of four",
    ),
    "host_pipeline": Optimization(
        "host_pipeline",
        "scoring",
        "score",
        "exact",
        1,
        "Scorer(..., n_sets=4)",
        "opt/forward/progen2_engines/progen2/kits/fast_scoring/__init__.py Scorer.run_batches",
        "tokenizes, copies data and collects results on the CPU while the GPU is working",
    ),
    # Fused elementwise kernels, applied before the scoring kit.
    "ew:gelu": Optimization(
        "ew:gelu",
        "ew",
        "score",
        "exact",
        1,
        "fast_scoring.apply(model, ew=True, size=...)",
        "opt/forward/progen2_engines/progen2/kits/fused_ops/patches.py; ext.py; libew_progen2.so",
        "computes the MLP's activation in one kernel",
    ),
    "ew:rotary": Optimization(
        "ew:rotary", "ew", "score", "exact", 1, "same",
        "opt/forward/progen2_engines/progen2/kits/fused_ops/patches.py; libew_progen2.so",
        "applies the rotary embeddings in one kernel",
    ),
    "ew:residual": Optimization(
        "ew:residual", "ew", "score", "exact", 1, "same",
        "opt/forward/progen2_engines/progen2/kits/fused_ops/patches.py; libew_progen2.so", "adds the residuals in one kernel",
    ),
    "ew:glue": Optimization(
        "ew:glue", "ew", "score", "exact", 1, "same",
        "opt/forward/progen2_engines/progen2/kits/fused_ops/patches.py; libew_progen2.so",
        "scales and masks the attention scores in one kernel",
    ),
    "ew:ln": Optimization(
        "ew:ln", "ew", "score", "exact", 1, "same",
        "opt/forward/progen2_engines/progen2/kits/fused_ops/patches.py",
        "converts all layer norm weights to float32 in one call",
    ),
}
