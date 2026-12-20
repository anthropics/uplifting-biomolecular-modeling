# Borzoi

This kit speeds up the TensorFlow version of [Borzoi](https://github.com/calico/borzoi), Calico's model for predicting RNA-seq coverage and other genomic tracks from DNA. It scores variants with the original weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 1.8× faster than the original, not counting startup and most data handling. Calico's newer PyTorch version can be faster than this kit.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 535 or newer. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and download the human genome (3 GB):

```bash
docker build -f borzoi/environment/Dockerfile -t borzoi-kit:dev .
mkdir -p ~/weights/borzoi inputs out
curl -L https://storage.googleapis.com/seqnn-share/helper/dependencies/hg38.ml.fa.gz | gunzip -c > ~/weights/borzoi/hg38.ml.fa
```

Open a shell in the image, which sets Borzoi's [variables](STOCK.md#variables). Save results in `out/`, or they are deleted when you exit.

```bash
docker run --rm -it --gpus all \
  -v "$HOME/weights/borzoi":/weights -v borzoi-nv:/root/.nv \
  -v "$PWD/inputs":/kit/borzoi/inputs -v "$PWD/out":/kit/borzoi/out \
  borzoi-kit:dev bash
```

In that shell, download the human model (0.7 GB). After this, the kit runs offline.

```bash
bash run.sh install --weights /weights
```

## Run

Score five variants from Borzoi's tutorial. Set `--config` to [your GPU](../INSTALL.md#gpus): `h100`, `h200` or `a100`.

```bash
bash run.sh sad --config h100 --mode exact -o out/example \
  --rc -u --stats SAD,logSAD,D2,logD2 \
  -f /weights/hg38.ml.fa -t $BORZOI_DIR/examples/targets_human.txt \
  $BORZOI_DIR/examples/params_pred.json /weights/f0/model0_best.h5 \
  $BORZOI_DIR/tutorials/legacy/score_variants/snps_expr.vcf
```

This writes `out/example/sad.h5`, with scores for each variant in each track, such as `RNA:liver`. `SAD` is the total change in predicted coverage (ALT minus REF). `D2` measures how much the coverage profile changes, up or down. With `params_pred.json`, scores cover 262 kb on each side of the variant (98 kb with `params.json`).

To save one score as a CSV file:

```bash
python -c "
import h5py, pandas as pd
f = h5py.File('out/example/sad.h5')
tracks = [' '.join([name.rstrip('+'), label]) for name, label in zip(f['target_ids'][:].astype(str), f['target_labels'][:].astype(str))]
table = pd.DataFrame(f['logD2'][:], index=f['snp'][:].astype(str), columns=tracks)
table.to_csv('out/example/logD2.csv')"
```

### Your own inputs

Save your variants in `inputs/` as a VCF file. Use hg38 positions on chr1 to chr22 or chrX. Each line needs a unique ID, the genome's REF allele and one ALT allele. Then score that file as above. In both commands, replace `out/example` with a new folder (such as `out/mine`), or your earlier scores are overwritten.

Apart from `--config` and `--mode`, the options are those of Borzoi's own `borzoi_sad.py`. Keep `-u` and `-t`, or the scores will be wrong. The `-t` file lists the tracks, so to score fewer, delete rows from a copy. IDs ending in `+` and `-` are the two strands of one track. Keep or delete both, and don't reorder them.

### Your own scripts

To speed up an existing script, such as `borzoi_sed.py`, run it in the kit's container or environment, with `BORZOI_OPT=exact` before its command. If the script changes the model or TensorFlow, [check a few results](../INSTALL.md#checking-your-results), since the kit can miss some changes. Scripts that take gradients, call Keras's `predict` or add layers get little or no speedup.

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `exact` (default) | Runs faster than the original, and should [give the same output](STOCK.md#reproducing-the-original) |
| `off` | Runs the original code |

## Notes

- Scores for insertions and deletions aren't comparable with those for substitutions.
- Runs can't be resumed, so split large VCF files. A run that stops early leaves zeros for the remaining variants, or an unreadable file if it is killed.
- In a Slurm job, put `srun` before the command. At the time limit, `exact` can then save its scores so far as `sad.h5.stopped-<time>` (or `sed.h5.stopped-<time>` for `borzoi_sed.py`).

## License

Our code and Borzoi's code are under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)). Calico sets the terms for [the weights](https://github.com/calico/borzoi).
