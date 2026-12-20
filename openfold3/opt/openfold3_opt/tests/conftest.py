"""Import openfold3 first if installed, and use PyTorch triangle attention without CUDA."""

import os

import pytest

try:
    import openfold3.core.model.primitives.attention  # noqa: F401
    import openfold3.projects.of3_all_atom.model  # noqa: F401
except Exception:  # noqa: BLE001
    pass

try:
    import torch as _torch

    if not _torch.cuda.is_available():
        os.environ.setdefault("ROWPAIR_TRIATT_CORE", "torch")
except Exception:  # noqa: BLE001
    pass


@pytest.fixture(autouse=True, scope="module")
def no_gpu_in_sharded_cpu_tests(request):
    """Hide the GPU from sharded CPU tests so they use PyTorch kernels."""
    with pytest.MonkeyPatch.context() as patch:
        if request.path.match("test_tp_*_cpu.py") and "_torch" in globals():
            patch.setenv("ROWPAIR_TRIATT_CORE", "torch")
            patch.setenv("CUDA_VISIBLE_DEVICES", "")
            patch.setattr(_torch.cuda, "is_available", lambda: False)
        yield


os.environ["MODEL_OPT_VERBOSE"] = "1"  # Tests check the verbose status output.
