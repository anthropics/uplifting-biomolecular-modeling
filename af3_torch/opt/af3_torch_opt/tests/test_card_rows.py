"""Tests for the A100 config and its listed differences from H100."""

import json
import os
import re

from af3_torch_opt import stack

KERNELS = os.path.join(stack.forward_dir(), "af3t", "kernels")


PER_CARD_HEADER = (
    "# Per-card differences vs configs/h100.env — this list is the whole of them; anything not listed runs "
    "identically to the H100:"
)


def test_a100_lists_its_per_card_differences():
    a = open(os.path.join(stack.home(), "configs", "a100.env"), encoding="utf-8").read().split("\n")
    tail = a[a.index(PER_CARD_HEADER) :]
    assert any(l.startswith("#   modes and lever sets: none") for l in tail) and any(
        l.startswith("#   size / token gates: none beyond the H100's") for l in tail
    )
    assert any("providers' `8.0` cells" in l for l in tail)


def test_a100_config_mirrors_h100():
    h, a = (
        re.sub(r"(?m)(^|\s)#.*", "", open(os.path.join(stack.home(), "configs", name), encoding="utf-8").read())
        for name in ("h100.env", "a100.env")
    )
    assert h.replace("h100", "a100").replace("H100", "A100").split() == a.split()
    assert "export AF3_TORCH_GPU=${AF3_TORCH_GPU:-A100}" in a
