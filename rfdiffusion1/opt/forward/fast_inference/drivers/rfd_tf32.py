# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Keep TF32 out of coordinate computations."""

import contextlib

import torch
from rfdiffusion import RoseTTAFoldModel, Track_module
from rfdiffusion.util_module import ComputeAllAtomCoords


@contextlib.contextmanager
def plain_torch():
    matmul = torch.backends.cuda.matmul
    was = matmul.allow_tf32
    matmul.allow_tf32 = False
    try:
        yield
    finally:
        matmul.allow_tf32 = was


def spare_coordinates():
    """Patch coordinate ops to run without TF32.

    Under TF32, the error of torch.cdist grows with protein size.
    """
    for owner, name in (
        (torch, "cdist"),
        (Track_module, "einsum"),
        (RoseTTAFoldModel, "einsum"),
        (ComputeAllAtomCoords, "forward"),
    ):
        setattr(owner, name, plain_torch()(getattr(owner, name)))
