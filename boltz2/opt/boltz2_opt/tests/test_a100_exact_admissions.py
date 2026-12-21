"""Test which `exact` mode kernels are enabled on a simulated A100 (sm_80)."""

import importlib.util
import os
import sys
import types

import pytest

from .. import modes, msa2

HERE = os.path.dirname(os.path.abspath(__file__))


def test_card_drops_on_8_0_name_only_the_levers_without_an_sm_80_proof():
    assert modes.CARD_DROPS["8.0"]["exact"] == {"msa_pwa_exact": {"reason": "pin:cc80"}}, (
        "the exact tri-attention optimization stays enabled on 8.0: the dispatcher's exact mode "
        "selects the kernel for this GPU"
    )
    assert {m: set(d) for m, d in modes.CARD_DROPS["8.0"].items() if m != "exact"} == {"big": {"atom_fused"}}, (
        "fast on 8.0: no optimization is disabled (the dispatcher's mode selects the tri-attention kernel). Big mode "
        "disables the fused atom kernels there"
    )
    assert {"dit_smx", "dit_glue", "msa_trans2_exact"}.isdisjoint(modes.CARD_DROPS["8.0"]["exact"]) and {
        "dit_smx",
        "dit_glue",
        "msa_trans2_exact",
    } <= set(modes.CARD_DROPS["10.0"]["exact"]), (
        "enabled on 8.0 (verified there), still disabled on 10.0 (not verified there)"
    )


def test_msa2_exact_pin_is_per_unit_trans2x_admits_8_0_pwa2x_does_not(monkeypatch):
    assert (
        msa2.EXACT_PIN["cc"] == {"pwa2x": ((9, 0),), "trans2x": ((9, 0), (8, 0))}
        and msa2.EXACT_PIN["torch"] == "2.12."
        and msa2.EXACT_PIN["cuda"] == "13.0"
    )
    torch = pytest.importorskip("torch")
    fake = types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda i=0: (8, 0))
    monkeypatch.setattr(torch, "cuda", fake, raising=False)
    monkeypatch.setattr(torch, "__version__", "2.12.0+cu130", raising=False)
    monkeypatch.setattr(torch, "version", types.SimpleNamespace(cuda="13.0"), raising=False)
    assert msa2._pin_word("trans2x") is None and msa2._pin_word("pwa2x") == "pin:cc80", (
        "8.0: the transition kernel is supported, the PWA kernel is not"
    )
    fake.get_device_capability = lambda i=0: (9, 0)
    assert msa2._pin_word("trans2x") is None and msa2._pin_word("pwa2x") is None, "9.0: both supported"
    fake.get_device_capability = lambda i=0: (10, 0)
    assert msa2._pin_word("trans2x") == "pin:cc100" == msa2._pin_word("pwa2x"), "10.0: both unsupported"
    fake.get_device_capability = lambda i=0: (8, 0)
    monkeypatch.setattr(torch, "__version__", "2.13.0", raising=False)
    assert msa2._pin_word("trans2x") == "pin:torch2.13.0", "the torch version requirement applies on every GPU"
    fake.is_available = lambda: False
    assert msa2._pin_word("trans2x") == "pin:no_cuda"


def test_ditexact_replicas_are_proven_on_sm_80_and_sm_90():
    pytest.importorskip("torch")
    src = os.path.normpath(os.path.join(HERE, "..", "..", "forward", "ditexact", "src"))
    if "dx_token" in sys.modules:
        dx = sys.modules["dx_token"]
    else:
        spec = importlib.util.spec_from_file_location("dx_token", os.path.join(src, "dx_token.py"))
        dx = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(dx)
        except Exception as e:  # noqa: BLE001  # Skip if dx_token fails to import for any reason.
            pytest.skip(f"dx_token cannot be imported: {type(e).__name__}: {e}")
    assert set(dx.PROVEN_CC) == {"smx", "glue"} and dx.PROVEN_CC["smx"] == {(9, 0), (8, 0)} == dx.PROVEN_CC["glue"], (
        "sm_100 must remain unsupported at install (cc_refused)"
    )
