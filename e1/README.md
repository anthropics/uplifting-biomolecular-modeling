# Profluent-E1

This kit speeds up [Profluent-E1](https://github.com/Profluent-AI/E1) 1.0.0, a protein language model that scores mutants and computes embeddings, with or without homologs. It uses the original weights and file formats, and runs offline. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the 600M model ran large batches about 1.6× faster than the original, not counting startup and most data handling.

Built with Profluent-E1. This project builds upon Profluent-E1 under the terms of the Profluent-E1 Clickthrough License Agreement. Read [that agreement](stock/src/LICENSE) and its [Attribution Guidelines](stock/src/ATTRIBUTION) before you install.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 570 or newer. You can also [install without Docker](STOCK.md#stack).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f e1/environment/Dockerfile -t e1-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all \
  -v /weights/e1:/weights/e1 -e HF_HOME=/weights/e1/hf_home \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/e1/out \
  e1-kit:dev bash
```

In that shell, download all three model sizes (2.1 GB). They are saved to `/weights/e1` on your machine, so you only do this once.

```bash
bash run.sh install --weights /weights/e1/hf_home
```

## Run

This example scores eight mutants of a parent protein, ubiquitin. Set `--config` to `h100`, `h200` or `a100` for [your GPU](../INSTALL.md#gpus). The model size (`--variant`) can be `150m`, `300m` or `600m`.

```bash
bash run.sh score --config h100 --variant 600m --output-path out/scores.csv \
  --parent-path examples/ubiquitin.fasta --mutants-path examples/ubiquitin_mutants.fasta
```

This writes one score per mutant to `out/scores.csv`. Higher is better, and the parent would score 0. Keep your results under `out/`, or they are lost when you exit Docker.

To score your own mutants, put your two FASTA files in your machine's `inputs/` folder, which the container sees as `/inputs`. Each mutant is a whole sequence of the parent's length, with a unique header.

The [original's options](stock/src/E1/tools/score.py) work too. For example, `--context-path` takes a file of homologs. Write them in capitals, remove any `-`, and separate them with commas:

```text
>homologs
SEQUENCE1,SEQUENCE2,SEQUENCE3
```

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `exact` (default) | Runs faster, and matches the original up to rounding. To [compare scores](../INSTALL.md#reproducing-the-original), run `exact` and `off` with `--det 1` (deterministic). |
| `off` | Runs the original code |

## From Python

To speed up a script that uses `E1Scorer`, or `E1Predictor` for embeddings, set the mode and the model size, and run it in the kit's environment:

```bash
source configs/h100.env
E1_OPT=exact E1_VARIANT=600m python /inputs/your_script.py
```

Load the model in float32, and move it to the GPU before you create the `E1Scorer` or `E1Predictor`. Downloads are off, so only the three installed models load by name. Load any others from a folder.

As in the original, `E1Predictor.predict` can reorder your sequences, so match its results by `id` and `context_id`.

## Notes

- If you use homologs that total under about 400 residues (counting your sequence), the original can score large batches incorrectly. `run.sh score` avoids this by lowering `--max-batch-tokens`. In Python, `E1_OPT=exact` corrects those scores. With piped input, or in Python without `exact`, set `max_batch_tokens` to at most 168 times that total.

## License

Our code is under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)). You receive Profluent-E1 under [its own agreement](stock/src/LICENSE).
