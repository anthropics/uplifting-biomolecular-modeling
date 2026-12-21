# NOTICE — protenix_fpf_trimul_tx

SPDX-License-Identifier: Apache-2.0

`csrc/tx_ptx.h` is a set of thin inline-`asm` wrappers over documented PTX instructions (mbarrier, cp.async.bulk.tensor, ldmatrix/stmatrix,
wgmma, setmaxnreg, cluster barriers) and the CUDA driver's `cuTensorMapEncodeTiled` entry point; `csrc/trimul_tx.cu` holds the two kernels
and their host launchers; `csrc/exact_math.cuh` holds the exact tier's LayerNorm arithmetic and both tiers' sigmoid.
The triangle contraction between the two kernels is one `torch.bmm` / `torch.einsum` call, i.e. cuBLAS used as the installed library.  The exact-tier
LayerNorm returns results bitwise identical to those of the installed cuEquivariance LayerNorm for the supported shapes,
and, for calls through `trimul_exact.py`, a per-process self-check against the installed
function guards the equality at run time.

The operator's arithmetic (the order LayerNorm-then-gated-projection, sigmoid gating, residual add) follows the public
definition of the TriangleMultiplication module in Protenix (Apache-2.0) so that this provider is a drop-in for that module's forward.

Binary: `prebuilt/<abi tag>/protenix_trimul_tx_sm90.so` is compiled from exactly the `csrc/` files shipped here (digests in
`prebuilt/manifest.json`, build record in `prebuilt/<abi tag>/PROVENANCE.json`); it links against the CUDA driver/runtime and libtorch of the
stack.
