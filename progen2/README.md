# ProGen2

This kit speeds up [ProGen2](https://github.com/salesforce/progen), Salesforce's language model for generating and scoring protein sequences. It uses the original weights and runs offline. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, each scoring pass of the xlarge model ran about 2.0× faster than the original, not counting startup and most data handling.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an [NVIDIA GPU](../INSTALL.md#gpus) with driver 570 or newer. To score at full speed, use a GPU no older than the A100. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f progen2/environment/Dockerfile -t progen2-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all \
  -v /weights/progen2:/weights/progen2 -e PROGEN2_WEIGHTS=/weights/progen2 \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/progen2/out \
  progen2-kit:dev bash
```

In that shell, download `progen2-large` (5 GB). It is saved to `/weights/progen2` on your machine, so you only do this once per model.

```bash
bash run.sh install --weights /weights/progen2 --model progen2-large
```

`--model` can be any of the [seven models](stock/src/progen2/README.md#models), from `progen2-small` (0.6 GB) to `progen2-xlarge` (12 GB). Unpacking needs about twice that space.

## Run

The two commands below take the same options as the original's [`sample.py` and `likelihood.py`](stock/src/progen2/README.md), plus `--input` and `--out_dir` for lists. Your existing Python scripts aren't sped up.

Keep your results under `out/`, or they are lost when you exit Docker.

### Generate sequences

```bash
mkdir -p out
bash run.sh sample --model progen2-large --context 1 --t 0.8 --p 0.9 \
  --max-length 1024 --num-samples 2 | tee out/samples.txt
```

This writes the prompt (`--context`) and two numbered sequences to `out/samples.txt`. ProGen2 starts a protein with `1` and ends it with `2`, so a sequence with no `2` was cut off at `--max-length`.

To continue your own sequence, use a prompt like `--context 1MQIFVK`. To get new samples, change `--rng-seed`.

### Score sequences

```bash
cat > example.jsonl <<'EOF'
{"item_id": "ubiquitin", "context": "1MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG2"}
{"item_id": "I44A", "context": "1MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLAFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG2"}
EOF
OUT=out/example
bash run.sh score --model progen2-large --input "$PWD/example.jsonl" --out_dir "$OUT"
grep -r ll_sum= "$OUT/items" | sed 's|.*/items/||; s|/block.txt:ll_sum=|,|' > "$OUT/scores.csv"
```

This writes each log-likelihood to `out/example/scores.csv`. It is summed over residues, and higher is better. For the average per residue, replace each `ll_sum` with `ll_mean`.

To score your own sequences, put a file like this in your machine's `inputs/` folder. Then rerun the last three lines with `OUT=out/your_run` and `--input /inputs/your_file.jsonl`.

- Use a new `OUT` for each run, or `scores.csv` will include old results.
- Use unique IDs that contain no `/` or comma.
- Start each sequence with `1` and end it with `2`, or its score silently changes.

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `exact` (default) | Runs faster than `--mode off`, with [the same results](../INSTALL.md#reproducing-the-original) |
| `off` | Runs the original code |

Both modes run on [newer versions](STOCK.md#stock-exceptions-differences-from-the-original) of PyTorch and `transformers` than the original, so scores can differ slightly from the original's, and a seed can give different samples.

## Notes

- Scoring a single sequence can be slower than in the original, because of startup time.
- Sequences longer than 1,022 residues (2,046 for `progen2-base`) can't be scored, so `scores.csv` leaves them out.
- To reuse an earlier download or load your own weights, see [Variables](STOCK.md#variables).

## License

Our code is under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)). ProGen2's code and weights are under the BSD 3-Clause license.
