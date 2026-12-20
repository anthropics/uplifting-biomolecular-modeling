"""Tests for out-of-memory handling during generation."""

import importlib.util
import os
import sys

import pytest

from .conftest import OPT

SERVING = os.path.join(OPT, "serving", "sampling_pipeline")
OOM_FILE = os.path.join(SERVING, "_oom.py")


def _load_oom():
    spec = importlib.util.spec_from_file_location("kit_oom_under_test", OOM_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_is_oom_recognises_the_out_of_memory_forms_without_torch():
    is_oom = _load_oom().is_oom

    class OutOfMemoryError(RuntimeError):  # Matches torch's class name.
        pass

    class XlaRuntimeError(RuntimeError):
        pass

    assert is_oom(OutOfMemoryError("CUDA out of memory. Tried to allocate 2147483648 bytes"))
    assert is_oom(RuntimeError("CUDA error: out of memory"))
    assert is_oom(MemoryError())
    assert is_oom(XlaRuntimeError("RESOURCE_EXHAUSTED: Out of memory while trying to allocate"))
    assert not is_oom(RuntimeError("CUDA error: operation not permitted when stream is capturing"))
    assert not is_oom(RuntimeError("INTERNAL ASSERT FAILED"))
    assert not is_oom(ValueError("out of memory"))
    assert not is_oom(KeyError("x"))
    try:
        try:
            raise OutOfMemoryError("CUDA out of memory")
        except OutOfMemoryError as inner:
            raise KeyError("wrapped") from inner
    except KeyError as outer:
        assert is_oom(outer)
    try:
        try:
            raise OutOfMemoryError("CUDA out of memory")
        except OutOfMemoryError:
            raise RuntimeError("raised while handling")
    except RuntimeError as outer:
        assert is_oom(outer)


def test_is_oom_recognises_torch_classes_by_isinstance_when_torch_is_present():
    torch = pytest.importorskip("torch")
    is_oom = _load_oom().is_oom
    assert is_oom(torch.cuda.OutOfMemoryError("CUDA out of memory"))
    if hasattr(torch, "OutOfMemoryError"):
        assert is_oom(torch.OutOfMemoryError("CUDA out of memory"))
    if hasattr(torch.jit, "Error"):
        assert not is_oom(torch.jit.Error("x"))


@pytest.fixture
def decode_mod():
    if SERVING not in sys.path:
        sys.path.insert(0, SERVING)
    spec = importlib.util.spec_from_file_location(
        "progen2_decode_under_test", os.path.join(SERVING, "progen2_decode.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _OutOfMemoryError(RuntimeError):
    pass


_OutOfMemoryError.__name__ = "OutOfMemoryError"  # Match torch's class name without importing torch.


def test_the_sample_units_one_call_fails_by_name_on_out_of_memory_and_is_never_retried(decode_mod):
    calls = []

    def call():
        calls.append(1)
        raise _OutOfMemoryError("CUDA out of memory. Tried to allocate 2147483648 bytes")

    result, row = decode_mod.unit_call(
        call, "num_samples=8 and max_length=256", torch=None, cuda=False, mem_policy={"fit_info": {}}
    )
    assert result is None and len(calls) == 1
    assert row["oom"] is True and row["error"].startswith("OUT OF MEMORY with num_samples=8 and max_length=256: ")
    assert "use fewer samples" in row["error"] and "block" not in row
    assert row["mem_policy"] == {"fit_info": {}}
    assert decode_mod.OOM_POLICY and "retried once" in decode_mod.OOM_POLICY


def test_a_cuda_runtime_error_saying_out_of_memory_is_the_same_named_row(decode_mod):
    result, row = decode_mod.unit_call(
        lambda: (_ for _ in ()).throw(RuntimeError("CUDA error: out of memory")), "ll (len 12)"
    )
    assert result is None and row["oom"] is True and row["error"].startswith("OUT OF MEMORY with ll (len 12)")


def test_every_other_exception_propagates_out_of_the_units_call(decode_mod):
    def call():
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    with pytest.raises(RuntimeError, match="illegal memory access"):
        decode_mod.unit_call(call, "sample N=1 L=64")
    with pytest.raises(KeyError):
        decode_mod.unit_call(lambda: {}["missing"], "sample N=1 L=64")


def test_a_result_passes_through_untouched(decode_mod):
    result, row = decode_mod.unit_call(lambda: (["MK"], {"ledger": 1}), "sample N=1 L=64")
    assert result == (["MK"], {"ledger": 1}) and row is None


def test_torch_out_of_memory_classes_take_the_named_row_when_torch_is_present(decode_mod):
    torch = pytest.importorskip("torch")

    def call():
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    result, row = decode_mod.unit_call(call, "sample N=2 L=128", torch=torch, cuda=False)
    assert result is None and row["oom"] is True


def test_every_allocation_and_call_goes_through_the_one_test():
    src = open(os.path.join(SERVING, "progen2_decode.py"), encoding="utf-8").read()
    assert src.count("from _oom import is_oom") == 1
    assert "except torch.OutOfMemoryError" not in src and "OutOfMemoryError" not in src
    assert src.count("unit_call(") == 3
    for where in ("while allocating the key/value cache", 'f"num_samples={B} and max_length={L}"'):
        assert where in src, where
    assert src.count("raise OutOfMemory(") == 1 and "except RuntimeError" not in src
