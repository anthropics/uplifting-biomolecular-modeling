# Triton BLOCK_E sizes per CUDA compute capability. Unknown capabilities use DEFAULT.
DEFAULT = "9.0"
NUM_WARPS = 4
TRUNK_BLOCK_E = {"9.0": 64, "8.0": 128}
CONV_BLOCK_E = {"9.0": ((128, 64), (256, 32), (None, 16)), "8.0": ((128, 128), (None, 32))}


def capability_key(capability) -> str:
    """Return the table key for a (major, minor) capability, e.g. "8.0"."""
    return f"{int(capability[0])}.{int(capability[1])}"


def trunk_block_e(cc: str) -> int:
    return TRUNK_BLOCK_E.get(cc, TRUNK_BLOCK_E[DEFAULT])


def conv_block_e(cc: str, jp_kp: int) -> int:
    for limit, block_e in CONV_BLOCK_E.get(cc, CONV_BLOCK_E[DEFAULT]):
        if limit is None or jp_kp <= limit:
            return block_e
    raise ValueError(f"CONV_BLOCK_E[{cc!r}] has no row holding JP*KP={jp_kp} (its last limit must be None)")
