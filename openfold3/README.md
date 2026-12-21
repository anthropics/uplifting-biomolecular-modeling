# OpenFold3

This kit speeds up [OpenFold3](https://github.com/aqlaboratory/openfold-3) 0.4.1, which predicts the structures of proteins, nucleic acids and ligands. It uses the same weights (OpenFold3-preview2) and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 5.1× faster than the original, not counting startup and most data handling.

New users should choose [OpenBind-0 (OpenFold3 0.5.0)](../openfold3_ob0/README.md).

## Setup

You need Linux, [Docker with GPU support](../INSTALL.md#docker), and NVIDIA driver 580 or newer (this kit can crash on older ones). You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f openfold3/environment/Dockerfile --build-arg DS4SCI_ARCHS="8.0;9.0" -t openfold3-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all --shm-size 32g \
  -v /weights/openfold3:/weights/openfold3 -e OPENFOLD3_CKPT=/weights/openfold3/of3-p2-155k.pt \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/openfold3/out \
  openfold3-kit:dev bash
```

In that shell, download the weights (2.3 GB). You only do this once.

```bash
bash run.sh install --weights /weights/openfold3
```

## Run

Fold the example, ubiquitin. Set `--config` to `h100`, `h200`, `a100`, [`b200` or `b300`](STOCK.md#stack) for [your GPU](../INSTALL.md#gpus).

```bash
bash run.sh pred --config h100 --use-msa-server false --use-templates false \
  --query-json stock/src/examples/example_inference_inputs/query_ubiquitin.json \
  --output-dir out/openfold3
```

This writes five predicted structures (`.cif` files) and [their scores](stock/src/docs/source/inference.md#4-model-outputs) to `out/openfold3/ubiquitin/seed_42/`. The best one has the highest `sample_ranking_score` in its `*_confidences_aggregated.json` file.

Keep your results under `out/`, which stays on your machine when you exit.

### Your own inputs

Outside the container, save a `query.json` like [these examples](stock/src/examples/example_inference_inputs) in `inputs/`. In the container, pass `--query-json /inputs/query.json`. The example turns off templates, which take extra time and RAM.

Most proteins fold poorly without a multiple sequence alignment (MSA), and the example has none. Always pass one of these:

- `--use-msa-server true` gets MSAs by sending your protein sequences to the public ColabFold server, even those with your own MSAs. With templates on, it also sends template names to the RCSB.
- `--use-msa-server false` [keeps your sequences on your machine](../SECURITY.md#network). You can supply your own MSAs [as for OpenBind-0](../openfold3_ob0/README.md#your-own-msas).

### Existing scripts

Replace `run_openfold predict` with `bash /path/to/openfold3/run.sh pred --config h100`, and pass `--output-dir` and `--use-msa-server`. The [main options](stock/src/docs/source/inference.md) still work, but [results can change](#notes).

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences and [bug fixes](STOCK.md#differences-from-the-original) |
| `exact` | Runs faster than `off`, and [matches its output](../INSTALL.md#reproducing-the-original) if both use `--det 1`. Unlike `off`, it avoids a PyTorch bug that can make the original's results wrong on very large inputs. |
| `big` | Saves GPU memory above 1,400 residues, but is less precise than `fast`. It can use several GPUs (`--n_gpu 2`). |
| `off` | Runs the original code, in 16-bit |

The kit can need more GPU memory than the original.

Very large predictions can be wrong, and may need [more recycles](STOCK.md#settings).

## Notes

- All modes use 16-bit numbers, while the original defaults to 32-bit. This can lower accuracy and scores, especially in `fast` and `big` without an MSA. Check important results with [`exact` set to 32-bit](STOCK.md#settings).

### Known upstream issues

- Like the original 0.4.1, `exact` and `off` don't use paired MSA files or templates, even from the server. They also miss clashes, and ignore the chirality of `ccd_codes` ligands. `fast` and `big` [fix these issues](STOCK.md#differences-from-the-original), so you can't check affected runs against `exact` or `off`. The fixes occasionally worsen predictions.
- If you supply templates, `exact` and `off` end with an error. Add `--upstream-fix OF3-001` to use templates, or `--allow-template-drop` to ignore them.
- In `off`, a query with a dot in its name, such as `NP_000537.3`, fails and gets no structure. Rename it, or use another mode.
- **Data loss:** With the MSA server, use `run.sh`, since plain `run_openfold` can delete your template folders or their parents. If you set `msa_output_directory`, keep nothing else there.

## License

Our code and OpenFold3's code are under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
