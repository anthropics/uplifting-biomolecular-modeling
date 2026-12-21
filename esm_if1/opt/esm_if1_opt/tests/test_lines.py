"""Tests for timing log lines, their JSONL copy, and the source hash."""

import json

import pytest

from esm_if1_opt import lines


@pytest.mark.parametrize("route,unit", [("stock", "batch")])
def test_clock_sequence_prints_lines(route, unit, capsys, tmp_path, monkeypatch):
    sink = tmp_path / "timing.jsonl"
    monkeypatch.setenv(lines.TIMING_ENV, str(sink))
    c = lines.Clocks(route)
    c.prepass_begin()
    c.prepass_done(3)
    c.load_begin()
    c.load_done("cpu")
    c.begin_unit("b 1", 100)
    c.model_begin()
    c.model_end()
    c.model_begin()
    c.model_end()
    c.item_done(unit, 1, 8)
    c.outputs_written(1, 2)
    c.finish(batch=4, inference_mode=True)
    err = capsys.readouterr().err.splitlines()
    recs = [json.loads(l) for l in sink.read_text().splitlines()]
    assert (
        [l.split()[1] for l in err]
        == [r["kind"] for r in recs]
        == ["PREPASS", "STARTUP", "CALL", "CALL", "ITEM", "OUTPUTS_WRITTEN", "PEAK", "KERNELS"]
    )
    assert all("=" in tok for l in err for tok in l.split()[2:])  # Values contain no spaces.
    assert " name=b_1 n_backbones=1 n_seq=8 length=100 " in err[4]
    pp, _, c1, c2, f, ow, pk, kf = recs
    assert (
        f["route"] == route
        and f["unit"] == unit
        and f["name"] == "b_1"
        and f["n_backbones"] == 1
        and f["n_seq"] == 8
        and f["length"] == 100
    )
    assert f["t_end"] >= f["t_start"] and f["wall_s"] >= 0 and f["model_s"] >= 0 and f["alloc_gib"] == 0.0
    assert len(f["call_s"]) == 2 and abs(sum(f["call_s"]) - f["model_s"]) < 2e-3
    assert (
        kf["batch"] == 4
        and kf["esm"] == lines.esm_facts()["esm"]
        and kf["upstream"] == lines.UPSTREAM_COMMIT[:8]
        and kf["inference_mode"] is True
    )
    assert (kf["esm_tree"] == "none") == (kf["esm_tree_sha256"] == "none") == (kf["esm"] == "none")
    assert kf["torch_scatter"] == "absent" or kf["torch_scatter"].startswith("importable@")
    assert pp["n"] == 3 and pp["t_end"] >= pp["t_start"]
    assert (ow["n_files"], ow["n_records"]) == (1, 2) and ow["t"] >= f["t_end"]
    assert pk["item"] == "pass" and pk["device"] == "none"
    assert (
        (c1["i"], c2["i"], c1["name"]) == (1, 2, "b_1")
        and c1["t_start"] <= c1["t_end"] <= c2["t_start"] <= c2["t_end"] <= f["t_end"]
        and c1["t_start"] == f["t_start"]
    )


def test_bad_route_and_unit_refused():
    with pytest.raises(ValueError):
        lines.Clocks("fast")
    with pytest.raises(ValueError):
        lines.Clocks("stock").item_done("row", 1, 1)


def test_tree_digest_is_stable_and_content_sensitive(tmp_path):
    d = tmp_path / "pkg"
    (d / "sub").mkdir(parents=True)
    (d / "__init__.py").write_text("a = 1\n")
    (d / "sub" / "m.py").write_text("b = 2\n")
    (d / "sub" / "data.txt").write_text("ignored\n")
    h1, n1 = lines.tree_digest(str(d))
    assert n1 == 2 and len(h1) == 64
    (d / "__pycache__").mkdir()
    (d / "__pycache__" / "x.py").write_text("c\n")
    assert lines.tree_digest(str(d)) == (h1, n1)
    (d / "sub" / "m.py").write_text("b = 3\n")
    assert lines.tree_digest(str(d))[0] != h1
