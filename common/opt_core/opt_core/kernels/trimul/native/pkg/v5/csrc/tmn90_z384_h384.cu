// SPDX-License-Identifier: Apache-2.0
// build: archs=sm_90a
// Instantiate the sm_90a trimul_native kernels for c_z = 384, c_hidden = 384.
#define TMN_CZ 384
#define TMN_CH 384
#include "tmn_sm90_unit.cuh"
