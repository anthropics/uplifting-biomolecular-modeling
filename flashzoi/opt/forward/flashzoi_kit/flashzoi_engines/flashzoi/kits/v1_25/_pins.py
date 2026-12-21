"""Constants and exceptions for the Flashzoi kit."""

SEQ_LEN = 524288
OUTPUT_SHAPE = (7611, 6144)
AUTOCAST_DTYPE = "float16"
STEM_CHANNELS = 512
TOWER1_CHANNELS = 608
# Upstream's maximum batch size at SEQ_LEN. Larger batches fail in torch.max_pool1d with 'integer out of range'.
STOCK_MAX_BATCH = 15


class PinDrift(RuntimeError):
    """Raised when a precondition of the kit does not hold."""


class KitPathRefused(PinDrift):
    """Raised by check_effective() when an enabled optimization is not in effect."""


def canonical(out):
    import numpy as np

    return np.ascontiguousarray(out.detach().to("cpu", copy=True).numpy(), dtype=np.float32)
