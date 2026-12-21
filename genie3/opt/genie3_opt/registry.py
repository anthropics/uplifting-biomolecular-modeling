"""Registry of the optimizations that this kit's modes enable.

Each entry gives how it is enabled, its effect on numerics, and the output that shows it was applied.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

KIT = "fast_inference"  # Kit directory under opt/forward.
G3CAP = "g3cap"
KIT_DIRS = {KIT: "opt/forward/fast_inference", G3CAP: "opt/forward/g3cap"}
DRIVER = "driver/g3fast.py"  # Library for model setup, DDIM steps and CUDA graph capture.
G3CAP_DRIVER = "g3cap.py"  # Module for hoisting and CUDA-graph reuse.
G3LEAN = "g3lean.py"  # Memory optimizations for the pair stack and CUDA graph capture.
PACKAGE = "genie3_opt"  # Used instead of a KIT_DIRS key for drivers in this package.
G3BATCH = "g3batch.py"  # Driver that batches designs and captures CUDA graphs.


@dataclass(frozen=True)
class Lever:
    id: str
    name: str
    cls: str  # Kind of optimization, such as "forward" or "orchestration".
    # 1 = aims for identical output, 2 = differences within the kit's tolerance, 3 = changes
    # numerics, None = no effect on numerics.
    tier: Optional[int]
    switch: Tuple  # ("flag", flag, value) | ("default", None) | ("driver", path)
    evidence: Optional[Tuple] = None  # ("log", regex) | ("timings", key) | ("judged", name in design.JUDGES)
    # How to detect that the optimization was deliberately skipped: ("log+timings", log regex, timings key path).
    declined: Optional[Tuple] = None


LEVERS: Dict[str, Lever] = {
    "L1": Lever(
        "L1",
        "Set up the model once for all designs",
        "orchestration",
        None,
        ("driver", DRIVER),
        ("timings", "model_setup_s"),
    ),
    "L2": Lever(
        "L2", "Sample without waiting for the GPU at each step", "forward", 1, ("default", None), ("timings", "patches")
    ),
    "L4": Lever(
        "L4",
        "Run the denoiser as a CUDA graph",
        "forward",
        1,
        ("flag", "--cuda-graphs", None),
        ("timings", "graph_capture_s"),
    ),
    "L8": Lever(
        "L8",
        "Compute the pair features that don't depend on the timestep once per batch",
        "forward",
        1,
        ("flag", "--hoist", None),
        ("judged", "hoist"),
    ),
    "L9": Lever(
        "L9",
        "Keep CUDA graphs for later batches of the same shape",
        "forward",
        1,
        ("flag", "--reuse-graphs", "16"),
        ("timings", "graph_cache"),
    ),
    "L7": Lever(
        "L7",
        "Use a fused, lower-precision triangle multiplication",
        "forward",
        3,
        ("flag", "--trimul", "fpf"),
        ("log", r"\[genie3-opt\] KERNELS .*\btrimul=(?:engaged|partial):fpf_trimul_v4@\S*\[served=[1-9]"),
        declined=(
            "log+timings",
            r"\[genie3-opt\] KERNELS .*\btrimul=declined:below_min_tokens\b",
            ("trimul", "declined"),
        ),
    ),
    "L11": Lever(
        "L11", "Batch designs as the original does", "forward", 1, ("flag", "--batch-size", "1"), ("judged", "batches")
    ),
    "L12": Lever(
        "L12",
        "Run the pair transition on one design at a time",
        "forward",
        2,
        ("flag", "--pt-chunk", "design"),
        ("timings", "pt_chunk"),
    ),
    "L13": Lever("L13", "Use TF32 matrix multiplications", "forward", 3, ("flag", "--tf32", None), ("judged", "tf32")),
    "L16": Lever(
        "L16",
        "Compile the denoiser with torch.compile",
        "forward",
        3,
        ("flag", "--compile", None),
        ("timings", "compile"),
    ),
    "L17": Lever(
        "L17", "Free pair tensors early", "forward", 1, ("flag", "--lean-pair", None), ("timings", "lean_pair")
    ),
    "L18": Lever(
        "L18",
        "Include the per-step pair features in the CUDA graph",
        "forward",
        1,
        ("flag", "--wide-capture", None),
        ("timings", "wide_capture"),
    ),
    "L19": Lever(
        "L19",
        "Use expandable memory segments, and estimate memory use once per shape",
        "serving",
        None,
        ("flag", "--alloc", "expandable"),
        ("timings", "alloc"),
    ),
}

# Driver output lines that mark a run as failed.
FORBIDDEN_LINES: Tuple[str, ...] = (
    r"^Traceback \(most recent call last\)",
    r"AssertionError",
    r"\(detected before replaying a CUDA graph\)",
)


def flags(ids) -> List[str]:
    """Return the driver flags that enable the given optimizations, in order."""
    out: List[str] = []
    for i in ids:
        sw = LEVERS[i].switch
        if sw[0] == "flag":
            out.append(sw[1])
            if sw[2] is not None:
                out.append(sw[2])
    return out


def evidence(ids) -> Dict[str, Tuple]:
    """Map optimization ids to the check that confirms each was applied, if any."""
    return {i: LEVERS[i].evidence for i in ids if LEVERS[i].evidence is not None}
