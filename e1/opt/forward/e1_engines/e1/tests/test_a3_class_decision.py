"""Test the per-GPU choice of flex attention options and the fallback for unlisted sm_90 GPUs."""

import importlib


def _dec():
    return importlib.import_module("e1_engines.e1.kits.v1_2").a3_decision


def test_tested_classes_keep_their_record(monkeypatch):
    monkeypatch.delenv("MODEL_OPT_TARGET_GPU", raising=False)
    d = _dec()
    assert d("NVIDIA H100 80GB HBM3") == {
        "gpu_class": "h100",
        "A3": True,
        "cite": d("NVIDIA H100 80GB HBM3")["cite"],
        "untested": False,
    }
    assert d("NVIDIA H200")["A3"] is True and d("NVIDIA H200")["untested"] is False
    for name in ("NVIDIA A100-SXM4-80GB", "NVIDIA A100-SXM4-40GB", "NVIDIA A100 80GB PCIe"):
        r = d(name)
        assert (r["gpu_class"], r["A3"], r["untested"]) == ("a100", False, False), r
    # MODEL_OPT_TARGET_GPU does not override the entry for a known GPU.
    monkeypatch.setenv("MODEL_OPT_TARGET_GPU", "h100")
    assert d("NVIDIA A100-SXM4-80GB")["A3"] is False


def test_an_untested_class_takes_the_configs_lever_set_and_is_named(monkeypatch):
    d = _dec()
    monkeypatch.delenv("MODEL_OPT_TARGET_GPU", raising=False)
    monkeypatch.setattr("e1_engines.e1.kits.pins._cc_now", lambda: "9.0")
    r = d("NVIDIA L4")
    # Unset `MODEL_OPT_TARGET_GPU` defaults to h100.
    assert (
        r["untested"] is True
        and r["A3"] is True
        and r["cite"].startswith("untested GPU type ")
        and "the h100 settings" in r["cite"]
    ), r
    monkeypatch.setenv("MODEL_OPT_TARGET_GPU", "a100")
    r = d("NVIDIA L4")
    assert r["untested"] is True and r["A3"] is False and "the a100 settings" in r["cite"], r
    monkeypatch.setenv("MODEL_OPT_TARGET_GPU", "H200")
    assert d("Some Future GPU")["A3"] is True
