"""Tests for the `warm` command."""

import json
import os
import re

import pytest

from .. import stack, warm


def test_warm_folds_every_bundled_tile_one_per_size_class(tmp_path):
    p = warm.public_input(str(tmp_path))
    items = json.load(open(p))
    tokens = [sum(len(c["seq"]) for c in it["components"]) for it in items]
    assert (
        os.path.basename(p) == warm.WARM_INPUT
        and [it["name"] for it in items] == [f"1brs_barnase_barstar_{k}to{k}" for k in (1, 2, 3, 4)]
        and tokens == [199, 398, 597, 796]
    )
    # Cover token-pair counts both divisible and not divisible by 16.
    assert (
        sorted({0 if t * t < 65536 else (1 if t * t < 400000 else 2) for t in tokens}) == [0, 1, 2]
        and any(t * t % 16 == 0 for t in tokens)
        and any(t * t % 16 for t in tokens)
    )


def test_warm_refuses_off_like_run_sh(tmp_path):
    with pytest.raises(warm.WarmError, match="warm does not support --mode off"):
        warm.run("off", out_dir=str(tmp_path))
    run_sh = open(os.path.join(stack.tree_root(), "run.sh")).read()
    # run.sh allows only `pred` and `check` in mode `off`.
    assert re.search(r'case "\$CMD" in pred\|check\) ;; \*\)', run_sh)
