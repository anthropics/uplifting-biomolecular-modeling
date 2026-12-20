"""Test that unpinned weights run with a notice and missing weights are rejected."""

import os

import pytest

from e1_opt import cli, stack
from e1_opt.tests import _stubs


def _score(capsys, box, tmp_path):
    items = _stubs.write_items(str(tmp_path / "in"), names=("x",))
    out = str(tmp_path / "out")
    rc = cli.main(
        [
            "score", "--variant", box["variant"], "--mode", "off",
            "--parent-path", os.path.join(items, "x", "parent.fasta"),
            "--mutants-path", os.path.join(items, "x", "mutants.fasta"),
            "--output-path", os.path.join(out, "x", "scores.csv"),
        ]
    )
    cap = capsys.readouterr()
    return rc, cap.out.splitlines(), cap.err.splitlines(), stack.status()


def test_unknown_digest_runs_with_the_notice(monkeypatch, tmp_path, capsys):
    box = _stubs.setup_box(monkeypatch, tmp_path)
    pins, v = box["pins"], box["variant"]
    monkeypatch.setitem(pins.KERNEL, "layer_norm_py_sha256", box["caches"]["kernel_sha256"])
    rec = pins.assert_weights(v)
    assert rec["word"] == pins.WEIGHTS_WORDS[1] == "not-pinned"
    assert (rec["sha256"], rec["bytes"]) == (box["caches"]["weights_sha256"], box["caches"]["weights_bytes"]) and rec[
        "pinned_sha256"
    ] == pins.WEIGHTS[v]["sha256"] != rec["sha256"]
    line = pins.weights_words(rec)
    assert line == (
        f"WARNING: The weights (sha256={rec['sha256'][:12]}) don't match the original checkpoint, so the kit's "
        f"benchmarks may not apply ({v}: found {rec['sha256']} with {rec['bytes']} bytes, expected "
        f"{rec['pinned_sha256']} with {rec['pinned_bytes']} bytes)"
    )
    rc, out, err, rep = _score(capsys, box, tmp_path)
    assert rc == 0, (out, err)
    assert [ln for ln in err if pins.WEIGHTS_NOTICE in ln] == [f"[e1-opt] {line}"]
    assert rep["pins"]["refusals"] == [] and rep["pins"]["checks"]["weights"]["detail"]["word"] == "not-pinned"
    assert rep["pins"]["checks"]["weights"]["detail"]["sha256"] == rec["sha256"]


def test_pinned_digest_says_pinned(monkeypatch, tmp_path, capsys):
    box = _stubs.setup_box(monkeypatch, tmp_path)
    _stubs.patch_pins_for_stub(monkeypatch, box["pins"], box["variant"], box["caches"])
    pins, v = box["pins"], box["variant"]
    rec = pins.assert_weights(v)
    assert rec["word"] == pins.WEIGHTS_WORDS[0] == "pinned" and rec["sha256"] == rec["pinned_sha256"]
    assert (
        pins.weights_words(rec)
        == f"Verified the {pins.WEIGHTS[v]['repo']}@{pins.WEIGHTS[v]['rev'][:12]} weights (sha256={rec['sha256'][:12]})"
    )
    rc, out, err, rep = _score(capsys, box, tmp_path)
    assert rc == 0, (out, err)
    assert err[0] == f"[e1-opt] {pins.weights_words(rec)}" and not any(pins.WEIGHTS_NOTICE in ln for ln in err)
    assert rep["pins"]["checks"]["weights"]["detail"]["word"] == "pinned"


def test_missing_checkpoint_is_refused_by_name(monkeypatch, tmp_path, capsys):
    box = _stubs.setup_box(monkeypatch, tmp_path)
    _stubs.patch_pins_for_stub(monkeypatch, box["pins"], box["variant"], box["caches"])
    pins, v = box["pins"], box["variant"]
    empty = tmp_path / "empty_snapshot"
    empty.mkdir()
    with pytest.raises(pins.PinDrift) as ei:
        pins.assert_weights(v, str(empty))
    assert (
        str(ei.value)
        == f"{v}: no model.safetensors at {empty}. Run 'run.sh install --weights DIR', then set HF_HOME=DIR"
    )
    monkeypatch.setattr(pins, "weights_snapshot", lambda size, hf_home=None: str(empty))
    monkeypatch.setattr(stack.registry, "snapshot_dir", lambda variant, p: str(empty), raising=False)
    rc, out, err, rep = _score(capsys, box, tmp_path)
    assert (
        rc == 3
        and out[0].startswith("[e1-opt] NOT ACTIVE: weights: ")
        and f"{v}: no model.safetensors at {empty}" in out[0]
    ), (out, err)
    assert rep["pins"]["checks"]["weights"]["ok"] is False and not any("weights" in ln for ln in err)
