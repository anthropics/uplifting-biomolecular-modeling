"""Triangle multiplicative update (outgoing and incoming) as CUDA cubins launched via the driver API."""

from .face import Refusal, admits, describe, resolve_cell, cells, notices, add_notice_sink, VERSION  # noqa: F401

__all__ = ["Refusal", "admits", "describe", "resolve_cell", "cells", "notices", "add_notice_sink", "VERSION"]
__version__ = VERSION
