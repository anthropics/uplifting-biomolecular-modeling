"""Registry of optimizations, keyed by name.

In each entry, `probe` says how to check that the optimization was enabled, and `fell_back` says how
to detect a failure or fallback. `serves` names a function that returns why the optimization cannot
run, or None.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

FORM_INPROC, FORM_RUNNER = "inproc", "runner"


@dataclass(frozen=True)
class Lever:
    name: str
    kit: str  # One of the modes.KIT_* values.
    file: str  # File that applies the optimization, relative to the kit directory.
    switch: Optional[str]  # Environment variable that enables the optimization, if any.
    what: str
    klass: str  # Category, such as forward or orchestration.
    tier: str  # Either "exact" (bit-identical to upstream for the same seed, except td_chunk) or "2" (may differ).
    form: str  # FORM_*
    probe: Optional[Tuple[str, str, str]]
    doc: str = ""
    fell_back: Tuple[Tuple[str, str, str], ...] = ()
    serves: Optional[Tuple[str, str]] = None


LEVERS: Dict[str, Lever] = {
    "inproc": Lever(
        "inproc", "forward/fast_inference", "src/bg_inproc.py", None,
        "the GPU steps of a job run in a single process",
        "orchestration", "exact", FORM_RUNNER, None,
        doc="bg_inproc.py l.1-8; xa_run.py l.48-62",
    ),
    "graph_sampler": Lever(
        "graph_sampler", "forward/fast_inference", "src/bg_graph_patch.py", "BG_GRAPH",
        "the design step's diffusion sampler is replayed as a CUDA graph",
        "forward", "exact", FORM_INPROC, ("mode", "bg_graph_patch", "mode"),
        doc="bg_graph_patch.py, bg_hook.py (applied at import when BG_GRAPH != off)",
        fell_back=(("set", "bg_graph_patch", "capture_error"),),
    ),
    "fastinit": Lever(
        "fastinit", "forward/step_runner", "src/xa_fastinit.py", "XA_FAST_INIT",
        "parameters loaded from the checkpoint skip random initialization",
        "serving", "exact", FORM_INPROC, ("stats", "xa_fastinit", "enabled"),
        doc="xa_fastinit.py (speeds up model loading, not the forward pass)",
        fell_back=(("set", "xa_fastinit", "fallback_reason"),),
        serves=("xa_fastinit", "unserved_reason"),
    ),
    "hoist": Lever(
        "hoist",
        "forward/step_runner",
        "src/xa_hoist.py",
        "XA_HOIST",
        "the diffusion transformer's attention masks are built once per structure instead of at every step",
        "forward",
        "exact",
        FORM_INPROC,
        ("stats", "xa_hoist", "enabled"),
        doc="xa_hoist.py",
        fell_back=(("set", "xa_hoist", "disabled_reason"),),
    ),
    "td_chunk": Lever(
        "td_chunk", "forward/size_levers", "src/sz_levers.py", "SZ_TD_CHUNK",
        "TokenDistanceModule features are computed in row chunks to reduce memory use",
        "forward", "exact", FORM_INPROC, ("stats", "sz_levers", "td_enabled"),
        doc="src/sz_levers.py (STATS td_enabled/td_calls/td_rows/td_site)",
    ),
    "cond_dedup": Lever(
        "cond_dedup",
        "forward/fast_levers",
        "src/fl_levers.py",
        "FL_COND_DEDUP",
        "the sampler's conditioning is computed once per step and shared by all designs in a diffusion batch",
        "forward",
        "2",
        FORM_INPROC,
        ("stats", "fl_levers", "dedup_enabled"),
        doc="src/fl_levers.py (STATS dedup_enabled/dedup_sites)",
        fell_back=(("gate", "fl_levers", ""),),
    ),
    "attn_bf16": Lever(
        "attn_bf16",
        "forward/fast_levers",
        "src/fl_levers.py",
        "FL_ATTN_BF16",
        "eligible token and atom attention calls run as fused 16-bit attention, with attn_mask as the bias",
        "forward",
        "2",
        FORM_INPROC,
        ("stats", "fl_levers", "attn_enabled"),
        doc="src/fl_levers.py (STATS attn_enabled/attn_site/attn_calls/attn_eligible/attn_event/passthrough_by)",
        fell_back=(("set", "fl_levers", "attn_disabled_reason"), ("gate", "fl_levers", "attn")),
    ),
    "attn_cudnn": Lever(
        "attn_cudnn", "forward/fast_levers", "src/fl_levers.py", "FL_ATTN_BACKEND",
        "attn_bf16 uses the cuDNN fused attention backend in PyTorch",
        "forward", "2", FORM_INPROC, ("mode", "fl_levers", "attn_backend"),
        doc="src/fl_levers.py (STATS attn_backend)",
        fell_back=(("set", "fl_levers", "attn_disabled_reason"),),
    ),
    "dit_fused": Lever(
        "dit_fused",
        "forward/fast_levers",
        "src/fl_levers.py",
        "FL_DIT_FUSED",
        "elementwise operations in the token DiffusionTransformer layers run as fused Triton kernels",
        "forward",
        "2",
        FORM_INPROC,
        ("stats", "fl_levers", "dit_enabled"),
        doc="src/fl_levers.py (STATS dit_enabled/dit_site/dit_layers_served/dit_eligible/dit_passthrough_by)",
        fell_back=(("set", "fl_levers", "dit_disabled_reason"), ("gate", "fl_levers", "dit")),
    ),
    "async_writer": Lever(
        "async_writer",
        "host/writer_levers",
        "src/hl_levers.py",
        "HL_ASYNC_WRITER",
        "design files are written by background processes while the next batch is computed",
        "orchestration",
        "exact",
        FORM_INPROC,
        ("stats", "hl_levers", "writer_enabled"),
        doc="src/hl_levers.py (STATS writer_enabled/mode/workers/batches/designs)",
        fell_back=(("gate", "hl_levers", ""),),
    ),
}
