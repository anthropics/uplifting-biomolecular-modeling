"""Test that device classes match by compute capability, not memory size."""

import json

from flashzoi_engines.flashzoi.kits.v1_25 import _class_records as R
from flashzoi_engines.flashzoi.kits.v1_25 import _wrap as W

H100_ROW = {"class": "h100_sxm", "sm": [9, 0], "memory_mib": 81559}
A100_REC = {"class": "a100_80gb", "sm": [8, 0], "memory_mib": 81920, "device_names": ["NVIDIA A100-SXM4-80GB"]}


def test_class_serves_is_capability_only():
    assert (
        R.class_serves(H100_ROW, "9.0", 81559)
        and R.class_serves(H100_ROW, (9, 0), 95830)
        and R.class_serves(H100_ROW, "9.0", None)
    )
    assert (
        not R.class_serves(H100_ROW, "8.0", 81559)
        and not R.class_serves(H100_ROW, None, 81559)
        and not R.class_serves({}, "9.0", 1)
    )


def test_memory_note_words_the_difference_only_beyond_tolerance():
    assert (
        R.memory_note(H100_ROW, 81559) is None
        and R.memory_note(H100_ROW, 81559 + R.MEMORY_TOL_MIB) is None
        and R.memory_note(H100_ROW, None) is None
    )
    assert (
        R.memory_note(H100_ROW, 95830)
        == "this GPU has 95830 MiB, and the tested h100_sxm has 81559 MiB (the same optimizations apply)"
    )
    assert R.memory_note({"sm": [8, 0]}, 40536) is None


def test_record_serves_a_same_capability_part_of_any_memory():
    assert R.record_serves(A100_REC, "NVIDIA A100-SXM4-40GB", "8.0", 40536)
    assert R.record_serves(A100_REC, "NVIDIA A100 80GB PCIe", (8, 0), 81920)
    assert not R.record_serves(A100_REC, "NVIDIA H100 80GB HBM3", "9.0", 81559)
    # Without CUDA there is no compute capability, so records match by device name.
    assert R.record_serves(A100_REC, "NVIDIA A100-SXM4-80GB", None, None)


def test_assert_device_class_pinned_row_with_another_memory_size_is_served_with_a_note(monkeypatch):
    PINS = {"device_names": ["NVIDIA H100 80GB HBM3"], "device_classes": [H100_ROW]}
    dc = W.assert_device_class(PINS, "NVIDIA H100 80GB HBM3", "9.0", 81559)
    assert dc == {"device_name": "NVIDIA H100 80GB HBM3", "pinned": True, "record": None}
    dc = W.assert_device_class(PINS, "NVIDIA H100 NVL", "9.0", 95830)
    assert dc["pinned"] is True and dc["memory_note"].startswith(
        "this GPU has 95830 MiB, and the tested h100_sxm has 81559 MiB"
    )


def test_assert_device_class_record_of_the_capability_serves_the_40gb_part(monkeypatch, tmp_path):
    PINS = {"device_names": ["NVIDIA H100 80GB HBM3"], "device_classes": [H100_ROW]}
    rec = tmp_path / "a100_80gb.json"
    rec.write_text(json.dumps(A100_REC))
    monkeypatch.setattr(W.glob, "glob", lambda pattern: [str(rec)])
    dc = W.assert_device_class(PINS, "NVIDIA A100-SXM4-40GB", "8.0", 40536)
    assert dc["record"] == str(rec) and dc["pinned"] is False
    assert (
        dc["memory_note"]
        == "this GPU has 40536 MiB, and the tested a100_80gb has 81920 MiB (the same optimizations apply)"
    )
    dc = W.assert_device_class(PINS, "NVIDIA A100-SXM4-80GB", "8.0", 81920)
    assert "memory_note" not in dc and dc["record"] == str(rec)
    # A GPU with an unknown compute capability is not rejected.
    dc = W.assert_device_class(PINS, "NVIDIA L40S", "8.9", 46068)
    assert (
        dc["pinned"] is False
        and dc["record"] is None
        and "NVIDIA L40S (compute capability 8.9, 46068 MiB)" in dc["unpinned"]
        and "not confirmed to be identical" in dc["unpinned"]
    )


def test_class_row_words_the_measured_row_of_the_capability():
    rows = [{"class": "h100", "sm": [9, 0], "memory_mib": 81559}, {"class": "h200", "sm": [9, 0], "memory_mib": 143771}]
    assert R.class_row(rows, "9.0", 81559)["class"] == "h100" and R.class_row(rows, (9, 0), 143771)["class"] == "h200"
    assert R.class_row(rows, "9.0", 95830)["class"] == "h100"
    assert R.memory_note(R.class_row(rows, "9.0", 95830), 95830).startswith("this GPU has 95830 MiB")
    assert (
        R.class_row(rows, "8.0", 81920) is None
        and R.class_row([], "9.0", 1) is None
        and R.class_row(rows, None, None) is None
    )
    from flashzoi_engines.flashzoi.kits import v1_25 as v25

    assert R.class_row(v25.PINS["device_classes"], (9, 0), 95830)["class"] == "h100"
