# Protenix v1

This kit speeds up [Protenix](https://github.com/bytedance/Protenix) 1.1.0, ByteDance's model for predicting the structures of proteins, nucleic acids and ligands. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 3.2× faster than the original, not counting startup and most data handling.

Only the default model, `protenix_base_default_v1.0.0`, is supported and tested.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 580 or newer. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f protenix_v1/environment/Dockerfile -t protenix_v1-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all --shm-size 32g \
  -v /weights/protenix_v1:/weights/protenix_v1 -e PROTENIX_ROOT_DIR=/weights/protenix_v1 \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/protenix_v1/out \
  protenix_v1-kit:dev bash
```

In that shell, download the weights (2.1 GB):

```bash
bash run.sh install --weights /weights/protenix_v1
```

## Run

Fold the example without multiple sequence alignments (MSAs). Set `--config` to `h100`, `h200` or `a100`, [depending on your GPU](../INSTALL.md#gpus).

```bash
bash run.sh pred --config h100 --input examples/leucine_zipper.json --out_dir out/example --use_msa false
```

This writes five structures to `out/example/leucine_zipper/seed_101/predictions/`. The best one ends in `sample_0.cif`, and the file with its confidence scores ends in `sample_0.json`. `plddt` rates the fold, and `iptm` rates the interface. Expect a `plddt` of about 94.

Keep results under `out/`, because the container is deleted when you exit.

### Your own inputs

On your machine, save your sequences as `./inputs/job.json`, in [Protenix's format](https://github.com/bytedance/Protenix/blob/main/docs/infer_json_format.md):

```json
[{"name": "my_complex", "sequences": [
  {"proteinChain": {"count": 1, "sequence": "AQVINTFDGVADYLQTYHKLPDNYITKSEAQALGWVASKGNLADVAPGKSIGGDIFSNREGKLPGKSGRTWREADINYTSGFRNSDRILYSSDWLIYKTTDHYQTFTKIR"}},
  {"proteinChain": {"count": 1, "sequence": "KKAVINGEQIRSISDLHQTLKKELALPEYYGENLDALWDALTGWVEYPLVLEWRQFEQSKQLTENGAESVLQVFREAKAEGADITIILS"}}
]}]
```

To get MSAs before folding, this command **sends every protein chain to Protenix's public server**:

```bash
PROTENIX_REMOTE_MSA=1 bash run.sh pred --config h100 --input /inputs/job.json --out_dir out/job
```

The MSAs are saved with the results. To reuse them, fold `/inputs/job-update-msa.json`. The search hangs [without internet](STOCK.md#offline-gpu-nodes). See [what a search can send](../SECURITY.md#network).

For confidential sequences, leave out `PROTENIX_REMOTE_MSA=1` and use your own MSAs (see below). You can also fold without MSAs, but many proteins fold poorly that way, including this pair:

```bash
bash run.sh pred --config h100 --input /inputs/job.json --out_dir out/private --use_msa false
```

To use your own MSAs, remove `--use_msa false`, and set each protein chain's `unpairedMsaPath` and (optionally) `pairedMsaPath` to `.a3m` files in `/inputs`.

### If you already use Protenix

`run.sh pred` takes the options of `protenix pred`, such as `--seeds 1,2,3`. If you make inputs with `protenix json`, check them for missing residues. As in the original, `--msa_server_mode colabfold` folds complexes without paired MSAs, which can be less accurate.

To speed up an existing script, run it in the kit's environment:

```bash
PROTENIX_V1_OPT=fast bash /inputs/your_script.sh
```

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences |
| `exact` | Should [match the original](../INSTALL.md#reproducing-the-original) (`off`) if both runs use `--det 1`. It is slower than `fast`. |
| `big` | Uses less GPU memory. With `--n_gpu`, it splits one input across 2, 4 or 8 GPUs. |
| `off` | Runs the original code on a newer PyTorch, with [three safeguards](STOCK.md#stock-exceptions) |

On GPUs that Protenix's LayerNorm kernel doesn't support, such as the RTX 50, the kit uses PyTorch's instead.

## Notes

- Write ions as ligands (such as `CCD_MG`), give each input its own `name`, and give each MSA search a new `--out_dir`. Otherwise, `exact` and `off` can give a chain the wrong MSA.
- Inspect very large complexes, since they can come out wrong. For inputs of 16 residues or fewer, add `--triatt_kernel torch` in `exact` and `off`.
- `fast` and `exact` can need more GPU memory than the original.
- `fast` and `big` move stray atoms back onto their bonds (which occasionally causes clashes), and encode duplicate ions or tiny molecules slightly differently. Both modes also count clashes more precisely, which can change the ranking.

## License

Our code and Protenix's code are under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
