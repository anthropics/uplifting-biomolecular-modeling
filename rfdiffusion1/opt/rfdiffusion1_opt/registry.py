"""Registry of RFdiffusion-1 optimizations and how to enable them."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

KIT_BASE, KIT_SE3 = "fast_inference", "se3fast_addon"
PKG = "rfdiffusion1_opt"  # Kit name for optimizations implemented in this package.
KIT_DIRS = {KIT_BASE: "opt/forward/fast_inference", KIT_SE3: "opt/forward/se3fast_addon"}
SE3FAST_ENV, SE3FAST_MODE = "RFD_SE3FAST", "t2"  # Environment variable and value that enable the Triton SE(3) path.
BASE_DRIVER = "drivers/rfd_bench.py"
FORWARD, DATAPATH, ORCHESTRATION = "forward", "datapath", "orchestration"


@dataclass(frozen=True)
class Lever:
    id: str
    kit: str
    kit_file: str
    switch: Tuple[str, ...]  # ("flag", flag, value) | ("driver", relpath) | ("env", NAME, value)
    class_4: str
    # 1 = bit-identical to upstream with deterministic settings, 2 = within tolerance, None = does not change numerics.
    tier: Optional[int]
    what: str
    doc: str
    evidence: Optional[str] = None  # Regex for the line logged when the optimization is applied.
    evidence_doc: str = ""


LEVERS: Dict[str, Lever] = {
    "U1": Lever(
        "U1", KIT_BASE, "drivers/rfd_bench.py", ("driver", BASE_DRIVER), ORCHESTRATION, None,
        "load the model once and make many designs",
        "drivers/rfd_bench.py",
    ),
    "C1": Lever(
        "C1", KIT_BASE, "drivers/rfd_fastpath.py", ("flag", "--fastpath", "chain_breaks,full_graph,rbf,msa_index"),
        FORWARD, 1, "cache values that are constant within a design", "drivers/rfd_bench.py",
        evidence=r"^Optimization C1 \(cached constants\) enabled: ",
        evidence_doc="drivers/rfd_bench.py",
    ),
    "P": Lever(
        "P", KIT_BASE, "drivers/rfd_prep.py", ("flag", "--prep", "1"), FORWARD, 1,
        "skip unused preprocessing and cache its constants", "drivers/rfd_bench.py",
        evidence=r"^Optimization P \(faster preprocessing\) enabled: True",
        evidence_doc="drivers/rfd_bench.py",
    ),
    "E_einsum": Lever(
        "E_einsum",
        KIT_BASE,
        "drivers/rfd_einsum.py",
        ("flag", "--einsum-route", "1"),
        FORWARD,
        1,
        "use torch.einsum for two operations, after checking that the results are identical",
        "drivers/rfd_bench.py",
        evidence=r"^Optimization E_einsum \(faster einsum\) enabled: ",
        evidence_doc="drivers/rfd_bench.py",
    ),
    "W1": Lever(
        "W1", KIT_BASE, "drivers/rfd_fullgraph.py", ("flag", "--fullgraph", "1"), FORWARD, 1,
        "run most of the network as CUDA graphs", "drivers/rfd_bench.py",
        evidence=r"^Optimization W1 \(CUDA graphs\) enabled: True",
        evidence_doc="drivers/rfd_bench.py",
    ),
    "K2": Lever(
        "K2", KIT_BASE, "drivers/rfd_bench.py", ("flag", "--triton-ln", "1"), FORWARD, 2,
        "use a Triton LayerNorm, which rounds differently", "drivers/rfd_bench.py",
        evidence=r"^Optimization K2 \(Triton LayerNorm\) enabled: True",
        evidence_doc="drivers/rfd_bench.py",
    ),
    "TF32": Lever(
        "TF32", KIT_BASE, "drivers/rfd_bench.py", ("flag", "--tf32", "1"), FORWARD, 2,
        "use TF32 for matrix multiplication, except on coordinates",
        "drivers/rfd_bench.py",
        evidence=r'^\s*"tf32": true,?\s*$',
        evidence_doc="drivers/rfd_bench.py",
    ),
    "IO1": Lever(
        "IO1", PKG, "pdbio.py", ("env", "RFD_PDBIO", "1"), DATAPATH, 1,
        "write the same PDB files faster, using NumPy",
        "opt/rfdiffusion1_opt/pdbio.py",
        evidence=r"^Optimization IO1 \(faster PDB writer\) enabled: True",
        evidence_doc="opt/rfdiffusion1_opt/pdbio.py arm()",
    ),
    "T2": Lever(
        "T2",
        KIT_SE3,
        "rfd_se3fast/__init__.py",
        ("env", SE3FAST_ENV, SE3FAST_MODE),
        FORWARD,
        2,
        "run the SE(3) layer on dense tensors with two Triton kernels, which round differently",
        "rfd_se3fast/__init__.py",
        evidence=r"^Optimization T2 \(Triton SE3 layer\) enabled: mode=t2 scope=all se3_fn=se3_dense_forward_triton triton=\d",
        evidence_doc="rfd_se3fast/__init__.py",
    ),
}

# Log lines showing an optimization did not run as configured.
FORBIDDEN_LINES = (r"REFUSED", r"^Traceback \(most recent call last\)", r"AssertionError")


def flags(ids) -> list:
    """Return the driver command-line flags for these optimization ids."""
    out = []
    for i in ids:
        s = LEVERS[i].switch
        if s[0] == "flag":
            out += [s[1], s[2]]
    return out


def env(ids) -> Dict[str, str]:
    """Return the environment variables set by these optimization ids."""
    return {LEVERS[i].switch[1]: LEVERS[i].switch[2] for i in ids if LEVERS[i].switch[0] == "env"}
