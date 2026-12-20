"""Settings that reproduce Flashzoi's documented prediction call.

By default, TF32 flags keep torch's defaults. Other backend flags are set explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from functools import cached_property
from typing import Optional, Tuple

from . import report

HF_REPO_FMT = "johahi/flashzoi-replicate-{k}"
N_REPLICATES = 4
SEQ_LEN = 524288
N_TRACKS = 7611
N_BINS = 6144
ONEHOT_ROWS = ("A", "C", "G", "T")
OUTPUT_SHAPE = (1, N_REPLICATES, N_BINS, N_TRACKS)
OUTPUT_DTYPE = "float32"


@dataclass(frozen=True)
class Settings:
    replicates: Tuple[int, ...] = tuple(range(N_REPLICATES))
    slices: str = "all"
    batch: int = 1
    autocast: str = "cuda"
    device: str = "cuda"
    matmul_allow_tf32: Optional[bool] = None  # None leaves torch's default unchanged.
    cudnn_allow_tf32: Optional[bool] = None
    cudnn_benchmark: bool = False
    cudnn_deterministic: bool = False
    deterministic_algorithms: bool = False
    seed: int = 0

    def repos(self):
        return [HF_REPO_FMT.format(k=k) for k in self.replicates]

    @cached_property
    def tracks(self):
        """Return the parsed track indices, cached because an `@file` may be a pipe or may change."""
        return parse_tracks(self.slices)

    def track_slice(self):
        """Return the `slices` argument for predict_tracks."""
        idx = self.tracks
        if isinstance(idx, slice):
            return idx
        import numpy as np

        return np.asarray(idx, dtype=np.int64)

    def n_tracks(self) -> int:
        idx = self.tracks
        return OUTPUT_SHAPE[3] if isinstance(idx, slice) else len(idx)

    def output_shape(self, n_models: int = N_REPLICATES) -> tuple:
        return (OUTPUT_SHAPE[0], int(n_models), OUTPUT_SHAPE[2], self.n_tracks())

    def as_dict(self) -> dict:
        d = asdict(self)
        d["replicates"] = list(self.replicates)
        d["repos"] = self.repos()
        d["output_shape"] = list(self.output_shape(len(self.replicates)))
        d["output_dtype"] = OUTPUT_DTYPE
        d["n_tracks"] = self.n_tracks()
        return d


def parse_tracks(spec):
    """Parse --tracks: `all`, comma-separated `i` or `lo-hi` entries, or `@file`.

    Accepts the same grammar as stock_pred.parse_tracks, the parser used in mode `off`.
    """
    spec = (spec or "all").strip()
    if spec == "all":
        return slice(None)
    if spec.startswith("@"):
        with open(spec[1:], encoding="utf-8") as fh:
            entries = [ln.strip() for ln in fh if ln.strip() and not ln.strip().startswith("#")]
    else:
        entries = [e.strip() for e in spec.split(",") if e.strip()]
    idx = []
    for e in entries:
        lo, sep, hi = e.partition("-")
        try:
            a, b = (int(lo), int(hi)) if sep else (int(e), int(e))
        except ValueError:
            raise ValueError(f"--tracks: {e!r} is not a track index or a range such as 10-20") from None
        if a > b or a < 0 or b >= N_TRACKS:
            raise ValueError(f"--tracks: {e!r} must be within 0-{N_TRACKS - 1}, with the lower index first")
        idx += range(a, b + 1)
    if not idx:
        raise ValueError("--tracks: no tracks were given")
    if idx != sorted(set(idx)):
        report.emit(
            f"{report.PREFIX} NOTE: tracks are returned in the order given in --tracks, including repeats. Earlier "
            "versions sorted them and dropped repeats."
        )
    return idx


DEFAULT = Settings()


def apply_numerics(settings: Settings = DEFAULT) -> dict:
    """Apply the torch backend flags and return torch's current numerics settings."""
    import torch

    if settings.matmul_allow_tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = settings.matmul_allow_tf32
    if settings.cudnn_allow_tf32 is not None:
        torch.backends.cudnn.allow_tf32 = settings.cudnn_allow_tf32
    torch.backends.cudnn.benchmark = settings.cudnn_benchmark
    torch.backends.cudnn.deterministic = settings.cudnn_deterministic
    torch.use_deterministic_algorithms(settings.deterministic_algorithms)
    return read_back()


def read_back() -> dict:
    import torch

    return {
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
        "autocast_gpu_dtype": str(torch.get_autocast_dtype("cuda"))
        if hasattr(torch, "get_autocast_dtype")
        else str(torch.get_autocast_gpu_dtype()),
    }
