# ColabFold

This kit speeds up [ColabFold](https://github.com/sokrypton/ColabFold) 1.6.1, which predicts the structures of proteins and their complexes with AlphaFold2. It uses the original weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the Multimer model ran about 4.2× faster than ColabFold 1.6.1, not counting startup and most data handling. Newer versions of ColabFold close much or all of that gap.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 550 or newer (580 recommended). You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f colabfold/environment/Dockerfile -t colabfold-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all --shm-size 32g \
  -v /weights/af2_params:/weights/af2_params -e COLABFOLD_OPT_DATA_DIR=/weights/af2_params \
  -v "$PWD/cache":/root/.cache/jax \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/colabfold/out \
  colabfold-kit:dev bash
```

In that shell, download the multimer weights (a few GB). They are saved to `/weights/af2_params` on your machine. The monomer weights download on first use. To reuse your existing weights, see [Variables](STOCK.md#variables).

```bash
bash run.sh install --weights /weights/af2_params
```

## Run

To check the install, fold a leucine zipper. Set `--config` to `h100`, `h200` or `a100` for [your GPU](../INSTALL.md#gpus).

```bash
bash run.sh pred --config h100 examples/2ZTA.a3m out/example
```

After about 2 minutes of compiling, this writes five structures to `out/example/`, each with a JSON file of [confidence scores](https://www.ebi.ac.uk/training/online/courses/alphafold/inputs-and-outputs/evaluating-alphafolds-predicted-structures-using-confidence-scores/). The best one has `rank_001` in its name, and should reach a pLDDT of about 95.

### Your own inputs

Put `sequences.fasta` in the `inputs/` folder that you made, with one entry per complex and `:` between its chains. This command sends your sequences to the public ColabFold server for multiple sequence alignments (MSAs):

```bash
bash run.sh pred --config h100 /inputs/sequences.fasta out/mine --host-url https://api.colabfold.com
```

To keep your sequences private, make the MSAs yourself, for example with ColabFold's `colabfold_search`. Don't set `--host-url`, `MODEL_OPT_SERVERS` or an `--msa-mode` that starts with `mmseqs2`. If you do, `pred` can contact the server, and `--templates` then sends your sequences, even from `.a3m` files. Put only your `.a3m` files in `inputs/msas/`, and run:

```bash
bash run.sh pred --config h100 /inputs/msas out/private
```

A rerun skips finished inputs by name. For changed inputs or options, use a new folder under `out/`, which stays on your machine when you exit.

### If you already use ColabFold

`pred` takes the options of `colabfold_batch`, but doesn't send your sequences by default, even in `off` mode.

Inside the kit's container or environment, `COLABFOLD_OPT=fast` also speeds up `colabfold_batch` itself and scripts that call `colabfold.batch.run`. They then send your sequences only if you name a server or an MSA mode. If `COLABFOLD_OPT` is unset or `off`, they use the public server by default.

```bash
source configs/h100.env
COLABFOLD_OPT=fast colabfold_batch --data "$COLABFOLD_OPT_DATA_DIR" examples/2ZTA.a3m out/direct
```

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences |
| `exact` | Gives a small speedup. It matches the original if you [set two variables](STOCK.md#reproducing-the-original). |
| `big` | Splits one input across GPUs, but very large inputs can come out wrong |
| `off` | Runs the original code. As in every mode, ColabFold's unified memory is turned off, so inputs must fit in GPU memory. |

With `big`, add `--n_gpu 2`, `4` or `8`. On one GPU, it is the same as `fast`.

## Notes

- Give custom templates their own folder, because ColabFold deletes any `pdb70*` files there.
- Don't edit `.a3m` files in the results folder, because a rerun can overwrite them.
- `--amber` needs OpenMM and PDBFixer, which the kit doesn't install.

## License

Our code and the AlphaFold2 code are under the Apache 2.0 license, ColabFold is under MIT, and DeepMind's Multimer v3 weights are under CC BY 4.0 (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
