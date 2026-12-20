# AlphaFold 3 (PyTorch) with OpenFold3 weights

This kit speeds up [xfold](https://github.com/Shenggan/xfold), a PyTorch version of AlphaFold 3 for predicting the structures of proteins, nucleic acids and ligands. It uses the open [OpenFold3](https://github.com/aqlaboratory/openfold-3) weights, and can't load Google DeepMind's. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 3.0× faster than a JAX fork of AlphaFold 3, not counting startup and most data handling. Newer versions of that fork close most of the gap.

You need your own multiple sequence alignments (MSAs), or AlphaFold 3's databases (630 GB). The [JAX kit](../af3_jax/README.md) can also get MSAs by sending your sequences to a public server.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), 16 GB of RAM, and an NVIDIA GPU with driver 580 or newer. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image (15 GB) and open a shell in it:

```bash
docker build -f af3_torch/environment/Dockerfile -t af3_torch-kit:dev .
mkdir -p my_inputs
docker run --rm -it --gpus all --shm-size 32g \
  -v /weights/af3_torch:/weights/af3_torch -e AF3_TORCH_PARAMS_DIR=/weights/af3_torch \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/my_inputs":/my_inputs -v "$PWD/out":/kit/af3_torch/out \
  af3_torch-kit:dev bash
```

In that shell, download the weights (2.3 GB):

```bash
bash run.sh install --weights /weights/af3_torch --fetch
```

## Run

To check the install, fold the example, a leucine zipper. Set `--config` to `h100`, `h200` or `a100` for [your GPU](../INSTALL.md#gpus).

```bash
bash run.sh pred --config h100 --json_path inputs/2ZTA.json --output_dir out/example
```

This writes five structures and their [scores](../af3_jax/stock/src/docs/output.md#confidence-metrics) to `out/example/2ZTA/`. The best one is `2ZTA_model.cif`. Expect a pLDDT of about 88. You can use xfold's usual options.

Reruns overwrite results, so give each run a new folder under `out/`, which stays on your machine when you exit. Failed runs leave logs and temporary files in a `.af3_torch_opt_work*` subfolder.

### Inputs

Put your [AlphaFold 3 JSON files](https://github.com/google-deepmind/alphafold3/blob/main/docs/input.md) and any MSAs in the new `my_inputs/` folder. The results for `NAME.json` go in `out/mine/NAME/`.

**If you have MSAs,** use `*_data.json` files from earlier AlphaFold 3 runs, or give each protein these fields:

```json
"unpairedMsaPath": "chain_A.a3m", "pairedMsa": "", "templates": []
```

RNA needs only `unpairedMsaPath`. Then run:

```bash
bash run.sh pred --config h100 --input_dir /my_inputs --output_dir out/mine
```

If you paired rows by hand in the unpaired MSAs, add `--resolve_msa_overlaps=false`.

**If you only have sequences,** leave out those fields. The kit then searches for MSAs, which can take [much more RAM](../af3_jax/stock/src/docs/performance.md#data-pipeline). Your sequences stay on your machine. To download the databases, exit the container and run this at the top of this repository:

```bash
bash af3_jax/stock/src/fetch_databases.sh "$HOME/af3_db"
```

Repeat the `docker run` command, with `-v "$HOME/af3_db":/db` before the image name. Then run this in the container:

```bash
apt update && apt install -y hmmer
bash run.sh pred --config h100 --input_dir /my_inputs --output_dir out/mine --db_dir /db
```

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences |
| `exact` | Gives a smaller speedup, and [matches `off`](../INSTALL.md#reproducing-the-original) |
| `big` | Uses less GPU memory, for large inputs |
| `off` | Runs without our optimizations |

`big` can split one input across GPUs with `--n_gpu 2`, `4` or `8`.

## Notes

- In score files, chains are sorted by ID, not by input order.
- Check covalent ligands, glycans and very large complexes, which can come out wrong in any mode.

### Known upstream issues

We [changed xfold](STOCK.md#stock-exceptions) to follow AlphaFold 3 more closely, for example by running one more recycle. This affects the results in every mode, including `off`.

## Variables

Outside a container, set [these variables](STOCK.md#variables) in each shell.

## License

Our code, xfold and the OpenFold3 weights are under the Apache 2.0 license. Some xfold files still have older CC BY-NC-SA headers, which the [third-party notices](THIRD_PARTY_NOTICES.md) explain.
