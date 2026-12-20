# Mosaic

This kit speeds up Boltz-2 in [Mosaic](https://github.com/escalante-bio/mosaic), Escalante Bio's library for writing your own binder design scripts. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, each design step ran about 3.1× faster than the original, not counting startup and most data handling. Small targets gain less.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an [NVIDIA GPU](../INSTALL.md#gpus) with driver 570 or newer (580 for full speed). You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f mosaic/environment/Dockerfile -t mosaic-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all \
  -v /weights/mosaic:/weights/mosaic -e MOSAIC_CACHE_DIR=/weights/mosaic \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/mosaic/out \
  mosaic-kit:dev bash
```

In that shell, download the weights (6 GB):

```bash
bash run.sh install --weights /weights/mosaic
```

## Run

`run.sh design` is only a demo. It is based on [Mosaic's tutorial](stock/src/mosaic/examples/boltz_notebook.py). For real designs, use [your own script](#your-own-script).

Set `--config` to `h100`, `h200` or `a100`, to match your GPU. It also turns on the compile cache (see [Variables](STOCK.md#variables)).

The demo runs offline, and its first run can take 10 minutes. Design one binder to the example target, barstar:

```bash
bash run.sh design --config h100 --binder-length 80 --seed 0 --out out
```

This writes `out/fast_L80_c1_s0/results.json`, but no PDB file. The field `run.seq_stage2_x` is the designed binder's sequence. `run.refold_iptm` is the model's confidence in how it binds, from 0 to 1. That score varies between runs, even with the same seed.

### The demo on your own target

Put its sequence and a multiple sequence alignment (MSA) in `inputs/` on your machine. You can make the MSA with [ColabFold](https://github.com/sokrypton/ColabFold), which by default sends your sequence to a public server.

```bash
bash run.sh design --config h100 --target-fasta /inputs/target.fasta \
  --msa /inputs/target.a3m --epitope 12,15,40-48 --seed 0 --out out/target
```

`--msa` is required here, and `--msa empty` runs without an MSA. The optional `--epitope` says where to bind, counting your sequence's letters from 1. Each run's results go to a subfolder of `out/target/`.

### Your own script

Use an existing script, or start from [Mosaic's case studies](https://github.com/escalante-bio/mosaic#applications--case-studies). In Docker, save your results under `out/` to keep them.

Set `use_msa` on every `TargetChain`. `True` sends that sequence to the public ColabFold server, and `False` keeps it private. For your own MSA file, see [this example](STOCK.md#using-an-msa-file-in-a-script).

To use that server with models other than Boltz, also set `MODEL_OPT_SERVERS=api.colabfold.com`. While it is set, every protein chain without `use_msa=False` is sent, even a binder.

To speed up your script, run it like this:

```bash
source configs/h100.env
MOSAIC_OPT=fast python /inputs/your_script.py
```

Templates are aligned without gaps, so avoid those with missing loops.

## Modes

Choose one with `--mode`. Python scripts use `MOSAIC_OPT` instead, and default to `off`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest. Its gradients are less precise, so its designs differ from the original's. |
| `exact` | Keeps the original's precision, and only saves startup time. For the demo, [run `warm` first](STOCK.md#repeating-a-design). |
| `big` | Like `fast`, with less GPU memory. |
| `off` | Runs the original code. |

## Notes

- By default, the demo designs 80 residues without an MSA, while Mosaic's tutorial designs 75 with one. To follow the tutorial, pass `--binder-length 75`, with your own `--target-fasta` and `--msa`.
- Results for very large targets may be unreliable.
- Mosaic's ipSAE can differ from the standard score.
- ProteinMPNN is included, but most of Mosaic's other models don't run in the kit's environment.

## License

Our code is under the Apache 2.0 license. Mosaic, Boltz-2 and ProteinMPNN are under the MIT license, and the [third-party notices](THIRD_PARTY_NOTICES.md) cover other components.
