"""Tests for tp.HostSampler per-rank host memory reporting under `pss` and `rss_own`."""

from openfold3_ob0_opt import tp


def _sampler(method, kib_by_pid, tree):
    hs = tp.HostSampler({0: tree[0]}, period_s=1.0)
    hs.method, hs.tree = method, "children"
    hs._tree = lambda pid, children=None: list(tree)
    hs._kib = lambda pid: kib_by_pid[pid]
    hs._used_kib = lambda: 120 * 1024 * 1024
    return hs


def test_rss_own_reports_the_rank_process_not_the_forked_tree_sum():
    gib = 1024 * 1024  # KiB per GiB.
    kib = {100: 30 * gib, 101: 30 * gib, 102: 30 * gib, 103: 5 * gib}
    hs = _sampler("rss_own", kib, [100, 101, 102, 103])
    hs.round()
    rep = hs.report()
    assert rep["method"] == "rss_own" and rep["samples"] == 1 and rep["nproc_peak"] == {"0": 4}
    assert rep["host_rss_peak_mib"] == {"0": 30 * 1024}
    assert rep["host_tree_peak_mib"] == {"0": 95 * 1024}
    assert rep["host_used_peak_mib"] == 120 * 1024


def test_pss_reports_the_tree_sum_as_the_figure_of_record():
    gib = 1024 * 1024
    hs = _sampler("pss", {100: 30 * gib, 101: 2 * gib, 102: 2 * gib}, [100, 101, 102])
    hs.round()
    hs.round()
    rep = hs.report()
    assert rep["method"] == "pss" and rep["samples"] == 2
    assert rep["host_rss_peak_mib"] == {"0": 34 * 1024} == rep["host_tree_peak_mib"]


def test_the_platform_decides_the_method_word():
    import os

    hs = tp.HostSampler({0: os.getpid()})
    assert hs.method in ("pss", "rss_own") and hs.tree in ("children", "ppid_scan")
    hs.round()
    rep = hs.report()
    assert rep["host_rss_peak_mib"]["0"] > 0 and rep["host_tree_peak_mib"]["0"] >= rep["host_rss_peak_mib"]["0"]
