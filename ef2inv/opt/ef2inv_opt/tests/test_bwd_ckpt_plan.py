"""Tests for the backward-pass activation checkpointing plan."""

import importlib.util
import os
import sys
import types

import pytest

from ._paths import KDIR

GIB = float(2**30)


@pytest.fixture(scope="module")
def bc():
    pytest.importorskip("torch")
    saved, dont = sys.modules.get("ef2_autograd_kernels"), sys.dont_write_bytecode
    # Stub out ef2_autograd_kernels, which `kernels_of`, `kernel_set` and `plan` never call.
    sys.modules["ef2_autograd_kernels"] = types.ModuleType("ef2_autograd_kernels")
    sys.dont_write_bytecode = True  # Don't write bytecode into the kit directory.
    try:
        spec = importlib.util.spec_from_file_location("ef2_bwd_ckpt_under_test", os.path.join(KDIR, "ef2_bwd_ckpt.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        yield m
    finally:
        sys.dont_write_bytecode = dont
        if saved is None:
            sys.modules.pop("ef2_autograd_kernels", None)
        else:
            sys.modules["ef2_autograd_kernels"] = saved


def test_the_kernel_set_is_the_one_that_serves(bc):
    cfg = lambda trimul, transition: types.SimpleNamespace(trimul=trimul, transition=transition)
    fused = types.SimpleNamespace(variant="fused")
    assert bc.kernel_set(cfg(None, "refround_lean"), fused) == "fused3"
    assert bc.kernel_set(cfg("bmm2", "refround_lean")) == "agk3"
    assert bc.kernel_set(cfg(None, None), None, cueq=True) == "stock"
    assert bc.kernel_set(cfg(None, "refround_lean"), None, cueq=True) == "stock"
    assert bc.kernel_set(cfg(None, None), fused) == "stock"
    assert bc.kernel_set(cfg("bmm2", None)) == "stock"
    assert bc.kernel_set(cfg(None, "refround_lean")) == "ref3"
    assert bc.kernel_set(cfg(None, None)) == "refstock"
    k = bc.KEPT_BYTES_PER_POS
    assert k["ref3"] > k["refstock"] > k["stock"] > k["agk3"] > k["fused3"] and k["ref3"] >= 3 * k["fused3"]


def test_trimul_ablated_at_431_tokens_checkpoints_more_and_stays_inside_the_budget(bc):
    kw = dict(budget_bytes=71.26 * GIB, base_bytes=20.4 * GIB, total_bytes=79.6 * GIB)
    shipped, was, now = (bc.plan(431, 2, k, **kw) for k in ("fused3", "agk3", "ref3"))
    assert shipped["policy"] == "none" and shipped["kept_per_pass"] == 24
    assert (
        now["kept_per_pass"] < was["kept_per_pass"] <= 24
        and now["policy"].startswith("ckpt:")
        and now["kept_per_pass"] <= 8
    )
    assert now["est_peak_bytes"] <= kw["budget_bytes"] and now["kernels"] == "ref3"
    assert (bc.KEPT_BYTES_PER_POS["ref3"] - bc.KEPT_BYTES_PER_POS["agk3"]) * 431**2 * was[
        "kept_per_pass"
    ] * 2 > 30 * GIB


def test_the_floor_rule_is_planned_all_checkpoint_with_its_reason(bc):
    kw = dict(budget_bytes=71.26 * GIB, base_bytes=20.4 * GIB, total_bytes=79.6 * GIB)
    for toks in (195, 431, 800, 1200):
        fill, floor = bc.plan(toks, 2, "fused3", **kw), bc.plan(toks, 2, "fused3", floor=True, **kw)
        assert (floor["policy"], floor["kept_per_pass"], floor["rule"], floor["floor"], floor["reason"]) == (
            "block",
            0,
            "floor",
            True,
            "memory_floor",
        ) and "forced" not in floor, toks
        assert (
            floor["budget_bytes"] == fill["budget_bytes"] == kw["budget_bytes"]
            and floor["est_peak_bytes"]
            == bc.estimate_peak_bytes(toks, 0, 2, "fused3", 24, kw["base_bytes"], 1)
            <= fill["est_peak_bytes"]
        ), toks
        assert (
            (fill["rule"], fill["floor"]) == ("budget", False)
            and "reason" not in fill
            and bc.FLOOR_REASON == "memory_floor"
        ), toks
    assert (
        bc.plan(195, 2, "fused3", **kw)["policy"] == "none"
        and bc.plan(195, 2, "fused3", floor=True, **kw)["policy"] == "block"
    )
