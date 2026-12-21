# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Predict Enformer's human tracks for a window of chromosome 1."""

from pathlib import Path

import torch
from enformer_pytorch import from_pretrained, str_to_one_hot

sequence = Path(__file__).with_name("chr1.fa").read_text().split()[-1]
model = from_pretrained("EleutherAI/enformer-official-rough").cuda().eval()
with torch.no_grad():
    tracks = model(str_to_one_hot(sequence).cuda())["human"]  # [896, 5313], bins of 128 bases
peak, at = tracks.mean(1).max(0)
print(f"The mean of the tracks peaks at {peak:.1f}, in bin {at} of {len(tracks)}")
