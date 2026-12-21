"""Descriptions of the optimizations in the Borzoi pipeline_tf kit.

The kit's entry script applies them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

KIT = "opt/datapath/pipeline_tf/optimized_scripts"


@dataclass(frozen=True)
class Lever:
    name: str
    cls: str  # datapath, forward or observability
    tier: str  # exact or none
    file: str  # Implementing file, relative to KIT.
    lines: str  # file:line references into the bundled kit files.
    what: str
    switch: str  # How the optimization is turned on or off.
    modes: Tuple[str, ...]  # Modes that enable this optimization.
    default_in_kit: str = ""  # Kit behavior when `switch` is unset.
    notes: Tuple[str, ...] = field(default_factory=tuple)


LEVERS: Dict[str, Lever] = {
    "onehot_lut": Lever(
        "onehot_lut",
        "datapath",
        "exact",
        "kitlib/onehot.py",
        "kitlib/onehot.py: dna_1hot, install",
        "One-hot encode sequences with a lookup table. Calls that the table cannot handle use the original "
        "baskerville.dna.dna_1hot.",
        "none (always on)",
        ("exact",),
    ),
    "pipelined_chunked_post": Lever(
        "pipelined_chunked_post",
        "datapath",
        "exact",
        "kitlib/sad_post.py",
        "kitlib/sad_post.py: applies, ChunkedPost, PipelinedChunkedPost",
        "Score each variant on several threads while the next one is predicted. This needs a targets file with a "
        "strand_pair column and per-track statistics. Other options use the original post-processing.",
        "none (always on)",
        ("exact",),
        default_in_kit="one variant is scored in the background at a time",
    ),
    "post_writer": Lever(
        "post_writer",
        "datapath",
        "exact",
        "kitlib/writer.py",
        "kitlib/writer.py: write_snp_len_exact, make_writer",
        "Compute statistics with the original formulas, skipping steps that the requested statistics do not need.",
        "none (always on)",
        ("exact",),
    ),
    "graph_forward": Lever(
        "graph_forward",
        "forward",
        "exact",
        "kitlib/forward.py",
        "kitlib/forward.py: ForwardCall, install",
        "Run the model as a tf.function graph, without XLA, after the first call. This uses more GPU "
        "memory than eager execution.",
        "KIT_FWD=1 (set by exact mode)",
        ("exact",),
        default_in_kit="off (eager execution)",
    ),
    "copy_free_forward": Lever(
        "copy_free_forward",
        "forward",
        "exact",
        "kitlib/forward.py",
        "kitlib/forward.py: ForwardCall, install",
        "Return predictions without a second copy when they already have the requested dtype.",
        "KIT_FWD=1 (set by exact mode)",
        ("exact",),
        default_in_kit="off (two copies)",
    ),
    "kit_stamp": Lever(
        "kit_stamp",
        "observability",
        "none",
        "borzoi_sad.py",
        "borzoi_sad.py: _kit_dump",
        "Record which optimizations ran. If KIT_STAMP_DIR is set, save the record there as kit_stamp.json.",
        "KIT_STAMP_DIR",
        ("exact",),
    ),
}


def by_mode(mode: str) -> Dict[str, Lever]:
    return {n: lv for n, lv in LEVERS.items() if mode in lv.modes}
