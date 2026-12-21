# ChromBPNet

This kit speeds up the `pred_bw` command of [ChromBPNet](https://github.com/kundajelab/chrombpnet) 1.0.1, the Kundaje Lab's model of chromatin accessibility. It doesn't speed up training or anything else. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 2.1× faster than the original, not counting startup and most data handling. With other settings or libraries, the original can be faster than this kit.

Only the full model (`-cm`) gets this speedup. The bias-corrected (`-cmb`) and bias-only (`-bm`) models just get faster data handling.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 550 or newer. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f chrombpnet/environment/Dockerfile -t chrombpnet-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -e CUDA_CACHE_PATH=/cache/cuda -e CUDA_CACHE_MAXSIZE=4294967296 \
  -v "$PWD/inputs":/kit/chrombpnet/inputs -v "$PWD/out":/kit/chrombpnet/out \
  chrombpnet-kit:dev bash
```

## Run

For the example, download ENCODE's GM12878 ATAC-seq model.

```bash
mkdir -p inputs/example && cd inputs/example
mkdir -p encode GM12878_ATAC/fold_0
curl -L https://www.encodeproject.org/files/ENCFF142IOR/@@download/ENCFF142IOR.tar.gz | tar xz -C encode
cp encode/fold_0/model.bias_scaled.fold_0.ENCSR637XSC.h5 GM12878_ATAC/fold_0/bias_scaled.h5
cp encode/fold_0/model.chrombpnet_nobias.fold_0.ENCSR637XSC.h5 GM12878_ATAC/fold_0/nobias.h5
cd ../..
TF_CPP_MIN_LOG_LEVEL=3 bash run.sh install --weights inputs/example
```

Then predict accessibility for two human sequences:

```bash
DIR=inputs/example
bash run.sh pred_bw -cm "$DIR/GM12878_ATAC/fold_0/chrombpnet_recompiled.h5" \
  -g examples/example.fa -c examples/example.sizes \
  -r examples/example.bed -op out/example
```

This writes the bigWig file `out/example_chrombpnet.bw`. For a bias-corrected track, pass `nobias.h5` with `-cmb` instead of `-cm`. For other options, see `chrombpnet pred_bw --help`. As in the original, `-d` doesn't work.

On an H100 or newer, the first run with `-cmb`, `-bm` or `--mode off` compiles for 20 to 30 minutes.

### Your own inputs

Put your narrowPeak file, chromosome sizes and uncompressed genome in `inputs/`, along with a model of your cell type from a source that you trust.

- If you trained the model, pass its `chrombpnet.h5` with `-cm`. A custom architecture or size can lose the speedup, or need `--mode off`.
- If it is from ENCODE, pass a fold's combined `.h5` file with `-cm`. That file doesn't load with `--mode off` or on [some GPUs](STOCK.md#weights), but `-cmb` still works with the `nobias` file.

For designed sequences, use their FASTA as the genome. The default mode can change their `-cm` counts by a few percent, so use `exact` or `off`.

### Variables

To speed up a shell script that runs `chrombpnet pred_bw`, set `CHROMBPNET_OPT`:

```bash
CHROMBPNET_OPT=fast bash ./inputs/your_script.sh
```

The kit detects your GPU, so `--config` (`h100`, `h200` or `a100`) is optional. If you pass it, set `CHROMBPNET_OPT_WEIGHTS` and `CHROMBPNET_OPT_DATA` to your weights and data folders.

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences |
| `exact` | Is slower than `fast`, but should [match](../INSTALL.md#reproducing-the-original) the original's deterministic run (`--mode off --det 1`). On some GPUs, such as the A100, B200 and T4, it runs the original. |
| `off` | Runs the original code |

`exact` can round slightly differently from the original, which on some GPUs uses lower precision (TF32) by default. Even a `--det 1` run can differ from `exact`, for example when the last batch has only one region. For the original's own values, use `--mode off`.

## Notes

- Your narrowPeak file must have exactly ten columns, and the last must give the summit's offset, not -1. Summits within 1,057 bases of a sequence's end are skipped.
- If other jobs share your H100 or H200, set `TF_CUDNN_USE_AUTOTUNE=0` for `off`. Otherwise, this version of TensorFlow can give results that are several percent wrong, with no error.
- We have tested `-cm` only with ENCODE's models.
- The speedup can be much smaller on L4, L40, RTX 40 and B200 [GPUs](../INSTALL.md#gpus).

## License

Our code is under the Apache 2.0 license, and ChromBPNet is under the MIT license (see the [third-party notices](THIRD_PARTY_NOTICES.md)). The example's model comes under [ENCODE's terms](STOCK.md#weights).
