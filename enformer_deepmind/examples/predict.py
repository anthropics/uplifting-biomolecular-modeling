# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Predict Enformer's human tracks for a sequence from hg38 chromosome 1."""

from pathlib import Path

import numpy as np
import tensorflow_hub as hub

sequence = Path(__file__).with_name("hg38_chr1.fa").read_text().splitlines()[1]
sequence = sequence.center(393_216, "N")  # Enformer takes this length and reads only the central half.
x = (np.array(list(sequence))[None, :, None] == np.array(list("ACGT"))).astype(np.float32)

model = hub.load("https://tfhub.dev/deepmind/enformer/1").model
y = model.predict_on_batch(x)["human"].numpy()
print(f"shape {y.shape}, mean {y.mean():.3f}")
