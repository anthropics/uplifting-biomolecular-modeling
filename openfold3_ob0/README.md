# OpenBind-0

OpenBind-0, the model in [OpenFold3](https://github.com/aqlaboratory/openfold-3) 0.5.0, predicts the structures of proteins, nucleic acids and ligands. This kit speeds it up, using the same weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 4.9× faster than the original, not counting startup and most data handling.

There is also a kit for the older [OpenFold3 0.4.1](../openfold3/README.md).

## Setup

You need Linux, [Docker with GPU support](../INSTALL.md#docker), and NVIDIA driver 580 or newer (this kit can crash on older ones). You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f openfold3_ob0/environment/Dockerfile -t openfold3_ob0-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all --shm-size 32g \
  -v /weights/openfold3_ob0:/weights/openfold3_ob0 \
  -e OPENFOLD3_OB0_CKPT=/weights/openfold3_ob0/of3-ob-2025-06-30-174k.pt \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/openfold3_ob0/out \
  openfold3_ob0-kit:dev bash
```

In that shell, download the weights (2.3 GB). You only do this once.

```bash
bash run.sh install --weights /weights/openfold3_ob0
```

## Run

Fold the example, ubiquitin. Set `--config` to `h100`, `h200`, `a100`, `b200` or `b300` for [your GPU](../INSTALL.md#gpus).

```bash
bash run.sh pred --config h100 --use-msa-server false \
  --query-json stock/src/examples/example_inference_inputs/query_ubiquitin.json \
  --output-dir out/openbind0
```

This writes five predicted structures (`.cif` files) and [their scores](stock/src/docs/source/inference.md#4-model-outputs) to `out/openbind0/ubiquitin/seed_42/`. The best one has the highest `sample_ranking_score` in its `*_confidences_aggregated.json` file.

Keep your results under `out/`, which stays on your machine when you exit.

### Your own inputs

Outside the container, save a `query.json` like [these examples](stock/src/examples/example_inference_inputs) in `inputs/`. In the container, pass `--query-json /inputs/query.json`.

Most proteins fold poorly without a multiple sequence alignment (MSA), and the example has none. Always pass one of these:

- `--use-msa-server true` gets MSAs and templates. It sends your protein sequences (even those with your own MSAs) to the public ColabFold server, and template names to the RCSB.
- `--use-msa-server false` [keeps your sequences on your machine](../SECURITY.md#network), and uses only MSAs that you supply.

### Your own MSAs

Put each chain's MSA in [a uniquely named folder](stock/src/docs/source/precomputed_msa_how_to.md), and add `"main_msa_file_paths": "/inputs/FOLDER"` to that chain. Make the MSA with [a local search](stock/src/docs/source/precomputed_msa_generation_how_to.md), or rename your own single-chain `.a3m` file to `colabfold_main.a3m`. Its first sequence must match the chain exactly. For paired MSAs, use `colabfold_paired.a3m` and `paired_msa_file_paths`.

### Existing scripts

Replace `run_openfold predict` with `bash /path/to/openfold3_ob0/run.sh pred --config h100`, and pass `--output-dir` and `--use-msa-server`. The [usual options](stock/src/docs/source/inference.md) still work.

If you set a private MSA server in `~/.openfold3/runner.yml`, add `-v ~/.openfold3:/root/.openfold3` to `docker run`, or searches will go to the public server.

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences and [bug fixes](STOCK.md#differences-from-the-original) |
| `exact` | Runs faster than `off`, and [matches its output](../INSTALL.md#reproducing-the-original) if both use `--det 1`. Unlike `off`, it avoids a PyTorch bug on very large inputs. |
| `big` | Saves GPU memory above 1,400 residues, and can use several GPUs (`--n_gpu 2`) |
| `off` | Runs the original code, in 16-bit |

The kit can need more GPU memory than the original.

Very large predictions can be wrong, and may need [more recycles](STOCK.md#settings).

## Notes

- All modes use 16-bit numbers, while the original defaults to 32-bit. This can lower accuracy and scores, especially in `fast` and `big` without an MSA. Check important results with [`exact` set to 32-bit](STOCK.md#settings).
- If you supply templates for a chain and none can be used, the run ends with an error, unless you add `--allow-template-drop`.

### Known upstream issues

- The MSA server skips RNA, so [give each RNA chain an MSA](#your-own-msas). A one-sequence file is enough.
- **Data loss:** With the MSA server, use `run.sh`, since plain `run_openfold` can delete your template folders or their parents.

## License

Our code and OpenFold3's code are under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
