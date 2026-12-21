"""Check that Boltz-2 tensor parallelism has no size-based fallback to replication."""

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "..", "rowpair.py"), encoding="utf-8").read()

FORBIDDEN = [
    r"REPLICATE_BELOW",
    r"GATHER_BELOW",
    r"MIN_TOKENS",
    r"if\s+N\s*[<>]=?\s*\d",
    r"shape\[1\]\s*[<>]=?\s*\d{3,}",
]


def test_adapter_has_no_size_gated_replicated_path():
    hits = {pat: re.findall(pat, SRC) for pat in FORBIDDEN}
    hits = {k: v for k, v in hits.items() if v}
    assert not hits, (
        f"size gate tokens in boltz2_opt/rowpair.py: {hits} (a speed-gated replicated path may only exist as "
        "a separately named mode)"
    )


def test_boltz2_has_no_size_gated_replication_fallback():
    from boltz2_opt import rowpair

    assert rowpair.SIZE_GATES == (), rowpair.SIZE_GATES


def test_a_degraded_shape_is_two_boltz_predict_options():
    from boltz2_opt import settings, stack

    eff = settings.worker_settings("big", {"recycling_steps": 1, "sampling_steps": 2})
    assert (eff["recycling_steps"], eff["sampling_steps"], eff["diffusion_samples"]) == (
        1,
        2,
        1,
    ) and settings.settings_tokens(eff) == "recycling_steps=1 sampling_steps=2"
    cmd = stack.worker_command("b.json", "big", 8, settings.settings_word({"recycling_steps": 1, "sampling_steps": 2}))
    assert (
        cmd[cmd.index("--kernels-settings") + 1] == "flags"
        and "--attach" in cmd
        and "settings" not in cmd[cmd.index("--attach") + 1].split(",")
    ), "no settings attachment: the batch carries the values"
    env = stack.child_env("big", base={}, n_gpu=8)
    assert env["BOLTZ_TP"] == "8"


def test_unbound_head_is_refused_by_name():
    from boltz2_opt import rowpair

    saved = dict(rowpair.HEADS)
    try:
        rowpair.HEADS["confidence_rows"] = None
        import pytest

        with pytest.raises(rowpair.Refused, match="head confidence_rows is not available"):
            rowpair._head("confidence_rows")
    finally:
        rowpair.HEADS.update(saved)
