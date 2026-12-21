# GPN-Star

This kit speeds up [GPN-Star](https://github.com/songlab-cal/gpn) (`gpn` 0.9.0), the Song Lab's model for predicting variant effects from a whole-genome alignment (MSA). In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 3.5× faster than the original, not counting startup and most data handling. Short jobs, like the example below, can be slower with the kit.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 580 or newer. You can also [install without Docker](STOCK.md#stack).

From the top of this repository, build the image and open a shell in it. To score your own variants, you will need 130 GB free in the folder that you share as `/data/msa`.

```bash
docker build -f gpnstar/environment/Dockerfile -t gpnstar-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus device=0 --shm-size=8g \
  -v /weights/gpnstar:/weights/gpnstar -e HF_HOME=/weights/gpnstar -e HF_HUB_OFFLINE=1 \
  -v /data/msa:/data/msa \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/gpnstar/out \
  gpnstar-kit:dev bash
```

In that shell, download the human model's weights (0.8 GB). They are saved to `/weights/gpnstar` on your machine, so you only do this once.

```bash
bash run.sh install --weights /weights/gpnstar
```

## Run

Score the example's eight variants, which come with their own small MSA:

```bash
MODEL=$HF_HOME/hub/models--songlab--gpn-star-hg38-v100-200m/snapshots/0c949f132d35619a3eb188b402848c998a3313ae
OUT=out/scores
GPNSTAR_OPT=exact gpn star vep --model-path "$MODEL" --window-size 128 \
  --input-path examples/variants.parquet --msa-path examples/msa/100 \
  --per-device-eval-batch-size 64 --tf32 --output-path "$OUT.parquet" &&
  python -I -c "import pandas; pandas.read_parquet('$OUT.parquet').to_csv('$OUT.csv', index=False)"
```

This runs offline, and writes `out/scores.parquet` and a CSV copy. Their one column has each variant's uncalibrated log-likelihood ratio, in the input's order. Lower scores suggest a more harmful change.

### Your own inputs

First download the full MSA, a 42 GB zip of about six million files. If unzipping stops early, run it again, since a partial MSA can silently give wrong scores. Once it finishes, you can delete the zip.

```bash
env -u HF_TOKEN_PATH HF_HOME=$(mktemp -d -p /tmp) HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 \
  hf download songlab/multiz100way 99.zarr.zip --repo-type dataset --local-dir /data/msa
python -I -m zipfile -e /data/msa/99.zarr.zip /data/msa/100/all.zarr/
```

Save an hg38 (GRCh38) VCF as `my.vcf` in the `inputs/` folder that you made. A wrong reference base stops the run. An unsupported row does too, so keep only the rows with one single-base change on chromosomes 1 to 22, X or Y:

```bash
sed 's/^chr//' /inputs/my.vcf |
  awk '/^#/ || ($1 ~ /^([1-9]|1[0-9]|2[0-2]|X|Y)$/ && $4 ~ /^[ACGT]$/ && $5 ~ /^[ACGT]$/)' > /inputs/my.snvs.vcf
```

Then rerun the example with a new `OUT` and `--input-path /inputs/my.snvs.vcf --msa-path /data/msa/100`. The scores follow the rows of that filtered file. For the full speedup on an 80 GB GPU, raise the batch size to 512.

### If you already use GPN-Star

Set `GPNSTAR_OPT=exact` to speed up `gpn star vep`, `logits` or `embedding`. This setup runs offline, so `--model-path` must be a folder. To use a Hugging Face dataset ID as `--input-path`, put `env -u HF_HOME HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 HF_UPDATE_DOWNLOAD_COUNTS=0` before the command.

If your script loads the model itself, add these lines, and run the model under `torch.no_grad()`:

```python
import gpnstar_opt
gpnstar_opt.apply(model.cuda().eval())
```

Training steps and calls with hooks or replaced modules run the original code.

## Modes

Choose one with `GPNSTAR_OPT`. If your script calls `apply`, remove that line for `off`.

| Mode | What it does |
|---|---|
| `exact` | Runs faster, and should [match `off`](../INSTALL.md#reproducing-the-original) with the same options (except `--torch-compile`) |
| `off` (default) | Runs the original code |

With `--torch-compile`, the modes can round differently. In both, `--tf32` trades a little precision for speed.

## Notes

- To keep the speedup when several GPUs are visible, replace `gpn` with `PYTHONSAFEPATH=1 torchrun --standalone --nproc-per-node=NUM_GPUS --module gpn.cli`.
- In Python, give `GenomeMSA` windows of one length in each batch, or it can silently replace the other species with gaps.
- On an A100, the kit skips one optimization, and its warning about that is harmless.
- We haven't tested [the other GPN-Star models](STOCK.md#pin) on real data with this release.

## License

Our code is under the Apache 2.0 license, and GPN-Star's code and weights are under the MIT license (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
