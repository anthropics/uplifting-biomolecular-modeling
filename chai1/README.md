# Chai-1

This kit speeds up [Chai-1](https://github.com/chaidiscovery/chai-lab) 0.6.1, Chai Discovery's model for predicting the structures of proteins, nucleic acids and ligands. It uses the original weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model (with ESM-2 embeddings off) ran about 6.4× faster than the original, not counting startup and most data handling.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 580 or newer. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it. The `-e` options set the kit's [variables](STOCK.md#variables).

```bash
docker build -f chai1/environment/Dockerfile -t chai1-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all \
  -v /weights/chai1:/weights/chai1 -e CHAI_DOWNLOADS_DIR=/weights/chai1 \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/chai1/out \
  chai1-kit:dev bash
```

In that shell, download the weights (7 GB). They are saved to `/weights/chai1` on your machine, so you only do this once.

```bash
bash run.sh install --weights /weights/chai1
```

## Run

Fold the example, barnase bound to barstar. Set `--config` to `h100`, `h200` or `a100` for [your GPU](../INSTALL.md#gpus).

```bash
bash run.sh pred --config h100 --seed 42 --out_dir out/example \
  --input opt/forward/fast_inference/tests/public_inputs/1BRS_1to1.fasta
```

This writes five `.cif` structures to `out/example/fast/1BRS_1to1/seed_42/`. Their confidence scores are printed, and saved as `aggregate_score` in the `.npz` files. Higher is better. Scores go up to 1 if your FASTA file has two or more entries, but only up to 0.2 if it has one.

Give each run a new folder under `out/`, which stays on your machine when you exit. You can ignore the `ResourceWarning` messages.

### Your own inputs

Put one FASTA file per complex in the `inputs/` folder that you made. Docker sees it as `/inputs`, so pass `--input /inputs/your_complex.fasta`. Each header gives a unique name and a type, such as `protein`, `rna`, `dna` or `ligand`:

```text
>protein|name=A
KKAVINGEQIRSISDLHQTLKKELALPEYYGENLDALWDALTGWVEYPLVLEWRQFEQSKQLTENGAESVLQVFREAKAEGADITIILS
>ligand|name=B
CC(=O)Oc1ccccc1C(=O)O
```

Because of startup time, one small fold can be slower than the original. To fold several files at once with the same settings, save a list like this in their folder, and pass `--input /inputs/your_list.json`:

```json
{"items": [{"fasta": "first.fasta"}, {"fasta": "second.fasta"}]}
```

Predictions are usually more accurate with a multiple sequence alignment (MSA), which is off by default:

- `--msa-directory FOLDER` uses [your own `.aligned.pqt` files](STOCK.md#your-own-msas), and uploads nothing.
- `--use-msa-server` uploads your sequences to the public ColabFold server.

Skip both options for inputs with no protein. As in the original, MSAs can make RNA and DNA chains misfold.

### If you already use Chai-1

Your usual settings work with `pred`. If you use [templates](STOCK.md#templates), they are downloaded from the RCSB. Allow that with `MODEL_OPT_SERVERS=rcsb.org` (not needed with the public MSA server).

To keep using `chai-lab fold` or your own script, put `CHAI1_OPT=fast` in front:

```bash
source configs/h100.env
CHAI1_OPT=fast chai-lab fold /inputs/your_complex.fasta out/your_complex
CHAI1_OPT=fast python /inputs/your_script.py
```

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences |
| `exact` | Gives a smaller speedup. On an H100, it [matches `off`](../INSTALL.md#reproducing-the-original) if both runs use `--det 1` and the same `--seed`. |
| `big` | Uses less GPU memory than `fast`, for large inputs |
| `off` | Runs the original code, but on a newer PyTorch than it asks for |

## Notes

- Run `bash run.sh warm --config h100` once (about 10 minutes). Otherwise, `fast` and `big` can recompile in every run.
- Write RNA with only `ACGU`, and DNA with only `ACGT`. The original reads any other letter as an unrelated residue, while `fast` and `big` read it as a nucleotide.
- Chai-1 limits inputs to 2,048 tokens (residues plus ligand atoms).

## License

Our code, and Chai-1's code and weights, are under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
