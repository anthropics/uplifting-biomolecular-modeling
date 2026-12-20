"""Optimizations and internal environment variables of the kit, as static data."""

from typing import Dict

FASTDEFAULT = "tf/chrombpnet_fastkit/fastdefault.py"
PRED_BW_FAST = "tf/pred_bw_fast.py"
ARCH_TILES = "torch/chrombpnet_k1/arch_tiles.json"


class Lever(object):
    __slots__ = ("name", "what", "kit_file")

    def __init__(self, name, what, kit_file):
        self.name, self.what, self.kit_file = name, what, kit_file

    def as_dict(self):
        return {"name": self.name, "what": self.what, "kit_file": self.kit_file}


LEVERS = {
    "forward_route": Lever(
        "forward_route",
        "Runs the model with custom kernels (k1), in a tf.function, or with Keras predict(), "
        "depending on the GPU and mode",
        ARCH_TILES + "; " + FASTDEFAULT + "; " + PRED_BW_FAST,
    ),
    "native_dilation": Lever(
        "native_dilation",
        "Uses cuDNN's dilated convolution in TensorFlow on some GPUs, except in deterministic runs",
        FASTDEFAULT + "; " + PRED_BW_FAST,
    ),
    "tail": Lever("tail", "Pads the last batch to the full batch size on some GPUs", FASTDEFAULT + "; " + PRED_BW_FAST),
    "warmup": Lever("warmup", "Warms up the model at the batch sizes it will use", FASTDEFAULT),
    "bigwig_writer": Lever(
        "bigwig_writer",
        "Writes the bigWig in a separate process while the model runs",
        "tf/chrombpnet_fastkit/bigwig_numpy.py; tf/chrombpnet_fastkit/__init__.py predict_pipelined",
    ),
    "metrics_stage": Lever(
        "metrics_stage",
        "Computes the metrics while the model runs",
        "tf/chrombpnet_fastkit/metrics_overlap.py, bigwig_reader.py, h5_fast.py; " + PRED_BW_FAST + " (the -bw stage)",
    ),
    "h5_writer": Lever(
        "h5_writer", "Compresses predictions.h5 in parallel", "tf/chrombpnet_fastkit/h5_fast.py; " + PRED_BW_FAST
    ),
    "prefetch": Lever("prefetch", "Reads the next inputs while the model runs", PRED_BW_FAST),
    "preimport": Lever(
        "preimport",
        "Imports the modules needed for the metrics in the background",
        "torch/chrombpnet_k1/_preimport.py; " + PRED_BW_FAST,
    ),
    "exit_fast": Lever(
        "exit_fast",
        "Checks the output files, then exits without Python's cleanup",
        "torch/chrombpnet_k1/_exit.py; " + PRED_BW_FAST,
    ),
    "k1_batch": Lever(
        "k1_batch",
        "Batches the input for the custom kernels and uses precompiled kernels",
        "torch/chrombpnet_k1/ apply()/predict(); torch/triton_cache_of_record.json; " + PRED_BW_FAST,
    ),
    "malloc_env": Lever(
        "malloc_env",
        "Tunes the memory allocator before NumPy and TensorFlow load",
        "tf/chrombpnet_fastkit/malloc_env.py (called by " + PRED_BW_FAST + ")",
    ),
}  # type: Dict[str, Lever]

# Forward pass implementations, plus `stock_cli` for upstream's CLI.
ROUTES = ("k1", "tf_function", "keras_predict_fileorder", "stock_cli")

# Internal environment variables, removed from the user's environment for the run. Keep in sync with
# the list in stock_pred_bw.py.
KIT_SWITCH_NAMES = (
    'CHROMBPNET_DET_SEED',
    'CHROMBPNET_DET_SUBPROCESS',
    'CHROMBPNET_DET_SUBPROCESS_APPLIED',
    'CHROMBPNET_FASTKIT_GPU_CLASS_OVERRIDE',
    'CHROMBPNET_FASTKIT_RECORD',
    'CHROMBPNET_FASTKIT_TAIL',
    'CHROMBPNET_FASTKIT_TAIL_SOURCE',
    'CHROMBPNET_K1_DIR',
    'CHROMBPNET_K1_STREAMS',
    'K1_BLOCK_K',
    'K1_BLOCK_M',
    'K1_BLOCK_N',
    'K1_EXIT_TEARDOWN',
    'K1_NUM_STAGES',
    'K1_NUM_WARPS',
    'K1_PREIMPORT',
)
# Set in deterministic runs.
KIT_SWITCH_DET_NAMES = ("CHROMBPNET_DET_SUBPROCESS", "CHROMBPNET_DET_SEED", "CHROMBPNET_DET_SUBPROCESS_APPLIED")
KIT_RECORD_NAME = "CHROMBPNET_FASTKIT_RECORD"  # Set by cli.run_fast to the path of the run record.
