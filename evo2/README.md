# Evo 2

This kit speeds up [Evo 2](https://github.com/arcinstitute/evo2) 0.6.0, the Arc Institute's language model for scoring and generating DNA. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the 7B model scored DNA about 1.6× faster than the original, not counting startup and most data handling. Short jobs can be slower with the kit.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an [NVIDIA GPU](../INSTALL.md#gpus), such as an 80 GB H100 or A100, with driver 570 or newer. You can also [install without Docker](STOCK.md#stack).

From the top of this repository, build the image and open a shell in it. On an A100, or any GPU other than an H100 or H200, add `--build-arg STACK=img_a100` to `docker build`.

```bash
docker build -f evo2/environment/Dockerfile -t evo2-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus device=0 \
  -v /weights/evo2:/weights/evo2 -e EVO2_OPT_WEIGHTS=/weights/evo2 \
  -v "$PWD/cache":/cache -e TRITON_CACHE_DIR=/cache/triton \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/evo2/out \
  evo2-kit:dev bash
```

In that shell, download the 7B model (14 GB). It is saved to `/weights/evo2` on your machine.

```bash
bash run.sh install --weights /weights/evo2 --model_name evo2_7b
```

## Run

Score human and woolly mammoth mitochondrial DNA from Evo 2's test data. The first run can take a few minutes.

```bash
bash run.sh score --model_name evo2_7b --input examples/mitochondria.fa --out_dir out/example
```

This writes each sequence's mean log-likelihood per base to `out/example/scores.jsonl`. Expect about -0.560 and -0.535. Closer to 0 means more like natural DNA. Keep your results under `out/`, or they are lost when you exit Docker.

### Your own inputs

Put `my.fasta` in the `inputs/` folder that you made, and pass `--input /inputs/my.fasta --out_dir out/my`.

### From Python

To speed up a script that [scores or generates with Evo 2](stock/src/evo2-0.6.0/README.md#usage), set `EVO2_OPT` to a mode:

```bash
HF_HUB_DISABLE_TELEMETRY=1 EVO2_OPT=exact python /inputs/your_script.py
```

To use the downloaded weights, pass `local_path='/weights/evo2/evo2_7b.pt'` to `Evo2()`. Write bases as capital A, C, G and T. Keep `batch_size=1` if your sequences differ in length. When generating, use prompts of at least six bases. Prompts under 127 bases get little or no speedup.

## Modes

Choose one with `--mode`. Python scripts use `EVO2_OPT` instead, and default to `off`.

| Mode | What it does |
|---|---|
| `exact` (default) | Runs faster than the original, and should [match its output](../INSTALL.md#reproducing-the-original) |
| `fast` | Can speed up generation further on an H100 or H200, but draws different samples than `exact` |
| `off` | Runs the original code |

To generate with `fast`, first repeat the download with `--model_name evo2_1b_base` (2.7 GB). This mode often runs one prompt at a time, so use `exact` for batches.

Unlike the original, `run.sh score` leaves padding out of its scores, in every mode. It also reads lowercase bases as uppercase and U as T. With a single GPU, it turns on the original's optional `use_kernels`. Each of these can change the scores. For the original's defaults, [use Python](#from-python).

## Notes

- Use the same kind of GPU and environment for a whole experiment, since each can shift scores and embeddings.
- Use `local_path` only for the downloaded weights. If you saved weights yourself, load them with `load_state_dict` inside `torch.inference_mode()`, or results can be wrong without warning. If your script patches PyTorch or Evo 2's code, use `off`, since the kit can ignore some patches.
- Embeddings generally aren't sped up, and short sequences of many different lengths can run slower than in the original.
- Give the 7B model exactly one GPU. [The other sizes](STOCK.md#pin) need H100s or H200s, and we haven't tested the 40B weights with this update.

## License

Our code and Evo 2's code are both under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
