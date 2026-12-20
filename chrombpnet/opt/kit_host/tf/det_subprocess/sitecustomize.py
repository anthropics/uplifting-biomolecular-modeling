"""Set TensorFlow seed and determinism at startup in Python subprocesses.

Enabled by CHROMBPNET_DET_SUBPROCESS=1.
"""

import os
import sys as _sys

if not getattr(_sys, "_chrombpnet_det_hook", False):  # Guard against a chained sitecustomize running this hook twice.
    _sys._chrombpnet_det_hook = True
    if os.environ.get("CHROMBPNET_DET_SUBPROCESS") == "1":
        try:
            import tensorflow as tf

            _seed = int(os.environ.get("CHROMBPNET_DET_SEED", "0"))
            tf.random.set_seed(_seed)
            _opdet = False
            if hasattr(tf.config.experimental, "enable_op_determinism"):
                tf.config.experimental.enable_op_determinism()
                _opdet = True
            # Disable TF32.
            _tf32 = None
            if hasattr(tf.config.experimental, "enable_tensor_float_32_execution"):
                tf.config.experimental.enable_tensor_float_32_execution(False); _tf32 = False
            _stamp = f"seed={_seed};op_determinism={int(_opdet)};tf32={_tf32};tf={tf.__version__}"
            os.environ["CHROMBPNET_DET_SUBPROCESS_APPLIED"] = _stamp
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(
                    f"[chrombpnet-opt] Applied TensorFlow's determinism settings ({_stamp}) in process {os.getpid()}.",
                    file=_sys.stderr,
                    flush=True,
                )
        except Exception as _e:  # noqa: BLE001  # Skip subprocesses that lack TensorFlow.
            os.environ["CHROMBPNET_DET_SUBPROCESS_APPLIED"] = f"skipped:{type(_e).__name__}"
    # Run the next sitecustomize.py on sys.path, which this module shadows.
    try:
        _here = os.path.dirname(os.path.abspath(__file__))
        for _p in _sys.path:
            _c = os.path.join(_p or os.getcwd(), "sitecustomize.py")
            if os.path.isfile(_c) and os.path.dirname(os.path.abspath(_c)) != _here:
                with open(_c, "rb") as _fh:
                    _src = _fh.read()
                _ns = {"__name__": "sitecustomize", "__file__": _c, "__builtins__": __builtins__}
                exec(compile(_src, _c, "exec"), _ns)  # noqa: S102
                break
    except Exception:  # noqa: BLE001
        pass
