# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Predict symmetric assemblies by folding spatial crops."""

import os

# Crops vary in size, which fragments PyTorch's default allocator.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Use a compile cache in the user's home.
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.expanduser("~/.cache/shell_fold"))
