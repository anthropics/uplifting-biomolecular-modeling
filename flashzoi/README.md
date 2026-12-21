# Flashzoi

This kit speeds up Flashzoi, a version of Borzoi that predicts RNA-seq coverage and other genomic tracks from DNA. It uses [`borzoi-pytorch`](https://github.com/johahi/borzoi-pytorch) 0.5.1 and the original weights. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 1.8× faster than the original, not counting startup and most data handling.

To score the variants in a VCF file, use the [Borzoi kit](../borzoi/README.md).

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 550 or newer. Blackwell GPUs (B200, RTX 50) and GPUs older than the A100 won't work. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it, with the kit's [variables](STOCK.md#variables) set:

```bash
docker build -f flashzoi/environment/Dockerfile -t flashzoi-kit:dev .
mkdir -p ~/weights/flashzoi in out
docker run --rm -it --gpus all -e HF_HUB_OFFLINE=1 \
  -v "$HOME/weights/flashzoi":/weights/flashzoi -e FLASHZOI_WEIGHTS=/weights/flashzoi \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/in":/kit/flashzoi/in -v "$PWD/out":/kit/flashzoi/out \
  flashzoi-kit:dev bash
```

In that shell, download the weights (3.2 GB). After this, the kit runs offline.

```bash
HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 bash run.sh install --weights /weights/flashzoi
```

## Run

Set `--config` to [your GPU](../INSTALL.md#gpus): `h100`, `h200` or `a100`.

Unpack the example, a region of human chromosome 1, and predict its tracks:

```bash
python -c "import numpy as np; np.save('in/example.npy', np.load('opt/forward/flashzoi_kit/canary_window_0.npz')['x'])"
bash run.sh pred --config h100 --input in --out out/run1
```

This writes `out/run1/example.npy` (748 MB). Its shape is `(1, 4, 6144, 7611)`: one sequence, four models, 6,144 bins and 7,611 [human tracks](stock/src/borzoi_pytorch/precomputed/targets.txt). Each bin is 32 bases. The output leaves out the first and last 163,840 bases, so center your gene.

Flashzoi scales down large values. Before you compare them, undo that and average the four models:

```bash
python -c "
import numpy as np, pandas as pd
tracks = list(range(7611))
t = pd.read_table('stock/src/borzoi_pytorch/precomputed/targets.txt', index_col=0).loc[tracks]
scale, clip, power = np.array([t.scale, t.clip_soft, np.where(t.sum_stat == 'sum_sqrt', 4 / 3, 1)], np.float32)
y = np.load('out/run1/example.npy').reshape(4, 6144, len(tracks)) / scale
y = np.where(y > clip, clip + (y - clip) ** 2, y) ** power
np.save('out/run1/example_coverage.npy', y.mean(0))"
```

To save only some tracks, give `run.sh pred` their numbers, as in `--tracks 7563,7564`. Then set `tracks` above to the same list.

### Your own sequences

Save a single sequence of exactly 524,288 bases as `in/region.fa`. To cut one from [the human genome](https://storage.googleapis.com/seqnn-share/helper/dependencies/hg38.ml.fa.gz), unzip it and use samtools outside the container, as in `samtools faidx hg38.ml.fa chr1:143315786-143840073 > in/region.fa`.

In the container, convert it to a one-hot array of shape `(4, 524288)`, and predict:

```bash
python -c "
import numpy as np
sequence = ''.join(line.strip() for line in open('in/region.fa') if line[0] != '>').upper()
np.save('in/region.npy', np.array([[base == letter for base in sequence] for letter in 'ACGT'], np.uint8))"
bash run.sh pred --config h100 --input in --out out/run2
```

Every `.npy` file in the `in/` folder gets its own result in `out/run2/`. Undo each result's scaling as above.

### Your own scripts

If you already have a Flashzoi script, copy it to `in/`. Save results in `out/`, or they are deleted when you exit. If the script downloads another model, put `HF_HUB_OFFLINE=0` before `python`.

```bash
source configs/h100.env && FLASHZOI_OPT=exact python in/your_script.py
```

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `exact` (default) | Runs faster than the original, and should [give the same output](STOCK.md#reproducing-the-original) |
| `off` | Runs the original code |

## Notes

- In scripts, even with `off`, use `remove_squashed_scale=True` only for GTEx tracks, and `predict_gene_count` only for genes on the input's forward strand. If you load Borzoi's weights instead of Flashzoi's, use one window length for each loaded model, or results can be wrong.
- Edit weights before a model's first call, or use `model.load_state_dict`. The kit can miss later edits, or round small ones away, without a warning.
- Predict many sequences per run. With only a few, startup can make the kit slower than the original.

## License

Our code and `borzoi-pytorch` are under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)). The weights are under the MIT license.
