"""Enable deterministic PyTorch and cuDNN when OF3_DETERMINISTIC=1.

Runs at start-up, before OpenFold3 is imported.
"""

import os as _os
import os
import sys as _sys

if _os.environ.get("OF3_DETERMINISTIC") == "1":
    import torch as _torch
    from opt_core.precision.recipe import apply_torch as _apply_torch

    DET_RECORD = _apply_torch(1, torch=_torch)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _sys.stderr.write(
            "[openfold3_ob0-opt] det site: deterministic_algorithms=%s cudnn_deterministic=%s "
            "cudnn_benchmark=%s cublas_workspace=%s\n"
            % (
                DET_RECORD["deterministic_algorithms"],
                DET_RECORD["cudnn_deterministic"],
                DET_RECORD["cudnn_benchmark"],
                DET_RECORD["cublas_workspace"],
            )
        )
