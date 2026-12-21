"""CPU tests for tensor-parallel process launch and setup."""

import sys

import pytest

from opt_core.mem import rowpair as RP
from opt_core.mem.rowpair import launch as L

from protenix_v1_opt import ngpu, rowpair, tp
from protenix_v1_opt import report as R


@pytest.fixture(autouse=True)
def no_rank_env(monkeypatch):
    for k in list(__import__("os").environ):
        if k.startswith("ROWPAIR_") or k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(rowpair, "STATE", dict(rowpair.STATE, P=1, rank=0, installed=False, items=0, sites=[]))
    yield


def test_nothing_is_installed_at_n_gpu_1():
    assert rowpair.is_rank_process() is False and rowpair.world_size() == 1 and rowpair.is_output_rank() is True
    with pytest.raises(RP.RowpairRefused) as ei:
        rowpair.install()
    assert "requires n_gpu > 1" in str(getattr(ei.value, "reason", ei.value))
    with pytest.raises(tp.TPRefused) as ei:
        tp.install(1, 0)
    assert "n_gpu > 1" in str(ei.value) and tp.STATE["installed"] is False
    pm = sys.modules.get("protenix.model.protenix")
    if pm is not None:
        assert pm.Protenix.get_pairformer_output is not tp.get_pairformer_output_tp


def test_replicate_inputs_is_identity_at_n_gpu_1():
    triple = ({"input_feature_dict": {"x": 1}, "sample_name": "s"}, None, "")
    assert rowpair.replicate_inputs(lambda: triple, "s", 0) is triple and rowpair.STATE["items"] == 0


def test_rank_environment_decides_parent_vs_rank(monkeypatch):
    monkeypatch.setenv(L.ENV_WORLD, "2")
    monkeypatch.setenv(L.ENV_RANK, "1")
    assert (
        rowpair.is_rank_process() is True
        and rowpair.world_size() == 2
        and rowpair.rank() == 1
        and rowpair.is_output_rank() is False
    )
    monkeypatch.setenv(L.ENV_RANK, "0")
    assert rowpair.is_output_rank() is True


def test_rank_argv_is_this_packages_pred_with_the_parents_arguments():
    argv = rowpair.rank_argv(["--mode", "big", "--n_gpu", "2", "--input", "x.json", "--out_dir", "o"])
    assert argv[:4] == [sys.executable, "-m", "protenix_v1_opt", "pred"] and argv[4:] == [
        "--mode", "big", "--n_gpu", "2", "--input", "x.json", "--out_dir", "o",
    ]


def test_in_launch_admission_names_the_launch_P(monkeypatch):
    monkeypatch.setenv(L.ENV_WORLD, "2")
    monkeypatch.setenv(L.ENV_RANK, "0")
    assert ngpu.admit(2, "big") == 2
    with pytest.raises(ngpu.NG.NGpuRefused) as ei:
        ngpu.admit(4, "big")
    assert str(ei.value.reason) == "n_gpu=4 does not match the launch world size 2"


def test_lever_line_at_n_gpu_1_is_off_by_name():
    line = rowpair.lever_line()
    assert (
        line.startswith(f"{R.PREFIX} LEVER name=rowpair state=off reason=n_gpu_1 ") and " n_gpu=1 sharding=none" in line
    )
    assert f"strategy={RP.LEVER}" in line and "origin=core" in line


def test_layout_alignment_rule():
    """Alignment halves from chunk size down to 4."""
    assert tp.choose_align(2956, 8, 128) == 128 and tp.choose_align(1000, 8, 128) == 64
    assert tp.choose_align(300, 8, 128) == 32 and tp.choose_align(40, 8, 128) == 4
    with pytest.raises(tp.TPRefused):
        tp.choose_align(30, 8, 128)


def test_no_size_gate_in_the_sharded_path():
    """Check that tp.py has no inline token-count thresholds besides upstream's at 2000."""
    import re

    src = open(tp.__file__).read()
    hits = [
        l.strip()
        for l in src.splitlines()
        if re.search(r"\bN\s*[<>]=?\s*\d{3,}|n_token\w*\s*[<>]=?\s*\d{3,}", l) and "2000" not in l
    ]
    assert hits == [], hits
