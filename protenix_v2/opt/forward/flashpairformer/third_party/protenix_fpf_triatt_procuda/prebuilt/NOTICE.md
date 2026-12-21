# libtriatt_procuda_sm90a.so — provenance

* **Origin:** compiled from `../csrc/triatt_procuda_sm90.cu`, which was written in this repository for this kit. For credits, see
  the kit's THIRD_PARTY_NOTICES.md. The kernel uses the CUDA toolkit headers (`cuda.h`, `cuda_runtime.h`, `cuda_bf16.h`) and inline PTX
  (mbarrier, cp.async, cp.async.bulk.tensor, wgmma, ldmatrix/stmatrix).
  The LayerNorm is adapted from Protenix's `fast_layernorm` extension (`layer_norm_cuda_kernel.cu`, Apache-2.0).
  The projection arithmetic is the hardware bf16 tensor-core product with fp32
  accumulation in ascending-k order, as in the kit's own F1 prologue cell (opt_core `fpf_mkpf`).
* **Build:** `python build.py --nvcc /usr/local/cuda/bin/nvcc` in the package directory, in the `nvidia/cuda:13.0.2-devel-ubuntu24.04` image:
  `nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a --shared -Xcompiler -fPIC -Xcompiler -ffile-prefix-map=<csrc>=. -o prebuilt/libtriatt_procuda_sm90a.so triatt_procuda_sm90.cu`
  (run with the source directory as working directory so only the relative file name is recorded; no `-lineinfo`, no fast-math).
  Toolchain of this binary: `Build cuda_13.0.r13.0/compiler.36424714_0`; CUDA runtime linked statically (nvcc default); loads through `ctypes`.
* **Identity:** `manifest.json` records `so_sha256` and `src_sha256`; `binding.load()` refuses to load a binary that doesn't match `so_sha256`.
  This binary: so_sha256 `0aa2de1867dee0e0b52897821f32d95e1bae8cb7905fb05c23e39a6a0ae43c2c`, src_sha256
  `d20b5b6776baef4081a1f7da862efa36753670a3bd46b4f4d8ed3635bfac84bf`, built 2026-12-12.
* **Rebuilds:** nvcc output is not byte-reproducible across toolchains; a rebuilt binary gets a new manifest and must reproduce the F1 cell's outputs
  bitwise (the package compares the first call of every new shape against that cell in-process and refuses by name on any difference).
* **Target:** sm_90a only (Hopper); other architectures cannot load it and the lever refuses by name at install.
