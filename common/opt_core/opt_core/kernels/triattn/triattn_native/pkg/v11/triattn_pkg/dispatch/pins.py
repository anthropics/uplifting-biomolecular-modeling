"""Map each kernel implementation to its (directory, commit).

"HEAD" is the local checkout.
"""

PINS = {
    "tri": ("triton", "HEAD"),
    "k13": ("dispatch/kernels", "HEAD"),
    "cuda_b": ("cuda_b", "HEAD"),
    "cuda_c": ("cuda_c", "HEAD"),
    "cuda": ("cuda", "HEAD"),
    "cuda_80": ("cuda_80", "HEAD"),
}
