# SPDX-License-Identifier: Apache-2.0
"""Protenix v2 TriangleMultiplication for sm_90, built on one cuBLAS batched matmul.

Supports c_z = c_hidden = 256, bf16 autocast.

Two entry points take the same arguments as the upstream module:
    opt_core.kernels.trimul.tx_sm90a.trimul:fn        FAST tier (numerics class TOLERANCE: the cuEquivariance rounding points, LayerNorm statistics fp32 in the kernels' own summation order, padded planes)
    opt_core.kernels.trimul.tx_sm90a.trimul_exact:fn  EXACT tier (bitwise class: both LayerNorms inside K1 / K3 with a summation order chosen so results are bitwise identical to the stock op for supported shapes, projection / gating / residual arithmetic in the stock order, unpadded planes + the stock contraction expression; output == the stock module's, bit for bit)
"""

__version__ = "1.2"
