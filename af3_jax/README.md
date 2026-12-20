# AlphaFold 3 (JAX) with OpenFold3 weights

This kit speeds up [a fork of AlphaFold 3](https://github.com/sokrypton/alphafold3), which predicts the structures of proteins, nucleic acids and ligands. It uses the open [OpenFold3](https://github.com/aqlaboratory/openfold-3) weights, not Google DeepMind's. Below, "the original" means that fork. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 2.5× faster than the original, not counting startup and most data handling. Newer versions of the original can be as fast as this kit.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), 24 GB of RAM, and an NVIDIA GPU (driver 560 or newer, ideally 580). You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f af3_jax/environment/Dockerfile -t af3_jax-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all --shm-size 32g \
  -v /weights/af3:/weights/af3 -e AF3_JAX_PARAMS_ROOT=/weights/af3 \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/af3_jax/out \
  af3_jax-kit:dev bash
```

In that shell, download the weights (2.3 GB):

```bash
bash run.sh install --weights /weights/af3
```

## Run

To check the install, fold the example. Set `--config` to `h100`, `h200` or `a100` for [your GPU](../INSTALL.md#gpus).

```bash
bash run.sh pred --config h100 --variant p2 --output_dir out/example --input_dir examples
```

This writes structures and [scores](stock/src/docs/output.md) to `out/example/2zta/`. The best structure is `2zta_model.cif`. Expect an ipTM of about 0.76. Give each run a new folder under `out/`, which stays on your machine when you exit.

The messages `Failed to parse autotuning cache file`, `Tokamax autotune unavailable` and `os.fork() was called` are harmless.

### Inputs

Put your [AlphaFold 3 JSON files](stock/src/docs/input.md) and any multiple sequence alignments (MSAs) in the `inputs/` folder that you made.

Use `run.sh pred` in place of `run_alphafold.py`. Most options work, but leave out `--model_dir`. Unlike the original, the kit searches for MSAs only if you ask.

**If you have MSAs,** use `*_data.json` files from earlier runs, or give each protein these fields:

```json
"unpairedMsaPath": "chain_A.a3m", "pairedMsa": "", "templates": []
```

RNA needs only `unpairedMsaPath`. Then run:

```bash
bash run.sh pred --config h100 --variant p2 --output_dir out/mine --input_dir /inputs
```

**If you only have sequences,** put them in a copy of [this two-chain input](opt/forward/fast_inference/tests/inputs/1brs_barnase_barstar.json), and delete its `unpairedMsa` and `pairedMsa` lines. This search **sends your sequences to the public ColabFold server**, and uses only its unpaired MSAs:

```bash
bash run.sh pred --config h100 --variant p2 --output_dir out/mine --input_dir /inputs --use_msa_server
```

If any of your sequences are confidential, leave out `--use_msa_server` and search locally.

**To search locally instead,** also set `templates` to `null`, and replace `--use_msa_server` with `--run_data_pipeline --db_dir /path/to/databases`. You need [more RAM](stock/src/docs/performance.md#data-pipeline), HMMER and the databases from [`fetch_databases.sh`](stock/src/fetch_databases.sh) (630 GB). In Docker, install HMMER with `apt`, and mount the databases with `-v`.

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences |
| `exact` | Gives a smaller speedup. It [matches `off`](../INSTALL.md#reproducing-the-original) if both runs use the same `--cache_dir /path/to/folder`. |
| `big` | Uses less GPU memory, for large inputs |
| `off` | Runs without our optimizations. Unlike the original, it recompiles for each output folder, unless you pass `--cache_dir`. |

`big` can split one input across GPUs with `--n_gpu 2`, `4` or `8`.

## Notes

- Predictions can differ from the original's, because every mode fills unused template slots with gaps, as the OpenFold3 weights expect, and pads inputs differently. For the original's padding, pass [its default `--buckets`](stock/src/run_alphafold.py).
- In score files, chains are sorted by ID, not by input order.
- Check covalent ligands, glycans and very large complexes, which can come out wrong in any mode.

## Variables

`AF3_JAX_PARAMS_ROOT` sets the weights folder. `MODEL_OPT_JIT_ROOT` replaces the usual compile cache, `/tmp/model_opt_jit-uid<uid>`.

## License

Our code, the AlphaFold 3 code and the OpenFold3 weights are under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)). The original code adds a notice to each prediction. That notice points to AlphaFold 3's terms of use for [model parameters](stock/src/WEIGHTS_TERMS_OF_USE.md) (with their [prohibited use policy](stock/src/WEIGHTS_PROHIBITED_USE_POLICY.md)) and for [outputs](stock/src/OUTPUT_TERMS_OF_USE.md).
