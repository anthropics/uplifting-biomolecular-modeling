# AtlasFold: versions and variables

## Pin

`stock/src/` contains an unmodified copy of [AtlasFold](https://github.com/SeonghwanSeo/atlasfold) 1.0.0 (commit `992067e6`), without its `docs/atlasfold.pdf` and `docs/images/`. Its code and weights are under the MIT license.

The weights come from three Hugging Face repositories:

- [`SeonghwanSeo/atlaslm-3b-base`](https://huggingface.co/SeonghwanSeo/atlaslm-3b-base), the language model
- [`SeonghwanSeo/atlasfold-260703`](https://huggingface.co/SeonghwanSeo/atlasfold-260703), for single chains
- [`SeonghwanSeo/atlasfold-m-260725`](https://huggingface.co/SeonghwanSeo/atlasfold-m-260725), for complexes

`run.sh install --weights` reports whether they match the checksums in `stock/PINS.json`.

## Stack

The [install steps](README.md#setup) are in the README. The kit uses Python 3.11, PyTorch 2.7.1 and CUDA 12.8, and `environment/requirements.lock` lists the other versions for reference.

The `nvidia-cublas-cu12` line replaces PyTorch's cuBLAS with a newer version. If you later add packages of your own, repeat that line, since pip can bring the old version back.

## Variables

- `ATLASFOLD_WEIGHTS_DIR` is the folder where `run.sh` looks for the three repositories (`/weights/atlasfold` by default).
- `ATLASFOLD_OPT` is the mode for [your own scripts](README.md#your-own-scripts).
- `MODEL_OPT_JIT_ROOT` is the folder where `run.sh` keeps its [compile cache](../INSTALL.md#compile-cache) (`~/.cache/atlasfold_opt/jit` by default).
- The `AFO_*` variables tune individual optimizations, and are defined in `opt/atlasfold_opt/hooks/`.
