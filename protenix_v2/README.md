# Protenix v2

This kit speeds up [Protenix](https://github.com/bytedance/Protenix) 2.0.0, ByteDance's model for predicting the structures of proteins, nucleic acids and ligands. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 4.1× faster than the original, not counting startup and most data handling.

## Setup

ByteDance doesn't currently offer the Protenix v2 weights for download.

The README for Protenix 2.0.0 stated that the code and model parameters were licensed under Apache-2.0. [The current README](https://github.com/bytedance/Protenix) also states that the v2 weights "are proprietary and confidential information of the rights holder, are not released under any open-source license, and may not be reproduced, distributed, sublicensed, disclosed, or otherwise transferred to any third party in any form without the express prior written consent of the rights holder".

If you have the weights and may use them, save them as `~/weights/protenix/checkpoint/protenix-v2.pt`. Otherwise, use [Protenix v1](../protenix_v1/README.md).

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 580 or newer. Expect no speedup and smaller memory savings on an L40S, RTX or similar GPU. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f protenix_v2/environment/Dockerfile -t protenix_v2-kit:dev .
mkdir -p inputs ~/weights/protenix/checkpoint
docker run --rm -it --gpus all --shm-size 32g \
  -v "$HOME/weights/protenix":/weights/protenix -e PROTENIX_ROOT_DIR=/weights/protenix \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/protenix_v2/out \
  protenix_v2-kit:dev bash
```

In that shell, verify your weights and download the reference data (0.7 GB):

```bash
bash run.sh install --weights /weights/protenix
```

## Run

Fold the example without multiple sequence alignments (MSAs). Set `--config` to `h100`, `h200`, `a100`, `b200` or `b300`, [depending on your GPU](../INSTALL.md#gpus).

```bash
mkdir -p out
cat > out/leucine_zipper.json <<'EOF'
[{"name": "leucine_zipper", "sequences": [
  {"proteinChain": {"count": 2, "sequence": "RMKQLEDKVEELLSKNYHLENEVARLKKLVGER"}}
]}]
EOF
bash run.sh pred --config h100 --model_name protenix-v2 --input out/leucine_zipper.json --out_dir out/example_v2 --use_msa false
```

This writes five structures to `out/example_v2/leucine_zipper/seed_101/predictions/`. The best one ends in `sample_0.cif`.

**Always pass `--model_name protenix-v2`**, or Protenix runs v1. Keep results under `out/`, because the container is deleted when you exit.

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
PROTENIX_REMOTE_MSA=1 bash run.sh pred --config h100 --model_name protenix-v2 --input /inputs/job.json --out_dir out/job_v2
```

The search hangs [without internet](STOCK.md#offline-gpu-nodes). See [what a search can send](../SECURITY.md#network).

For confidential sequences, leave out `PROTENIX_REMOTE_MSA=1` and use your own MSAs (see below). You can also fold without MSAs, but many proteins fold poorly that way, including this pair:

```bash
bash run.sh pred --config h100 --model_name protenix-v2 --input /inputs/job.json --out_dir out/private_v2 --use_msa false
```

To use your own MSAs, remove `--use_msa false`, and set each protein chain's `unpairedMsaPath` and (optionally) `pairedMsaPath` to `.a3m` files in `/inputs`.

### If you already use Protenix

`run.sh pred` takes the options of `protenix pred`. If you make inputs with `protenix json`, check them for missing residues. To speed up an existing script, run it in the kit's environment:

```bash
source configs/h100.env
PROTENIX_OPT=fast bash /inputs/your_script.sh
```

In Python, the kit frees each result of `runner.predict()` at the next call, so write it to disk first.

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences |
| `exact` | Should [match the original](../INSTALL.md#reproducing-the-original) (`off`) if both runs use `--det 1` |
| `big` | Uses less GPU memory. With `--n_gpu`, it splits one input across several GPUs. |
| `off` | Runs the original code on a newer PyTorch, with [two safeguards](STOCK.md#safeguards) |

Every mode except `off` skips parts of the network whose weights are almost zero. On some GPUs, such as the RTX 50, every mode uses PyTorch's LayerNorm.

## Notes

- Write ions as ligands (such as `CCD_MG`), and give each MSA search a new `--out_dir`. Otherwise, `exact` and `off` can give a chain the wrong MSA.
- Very large inputs can come out wrong.
- `fast` and `big` move stray atoms back onto their bonds (which occasionally causes clashes), encode duplicate ions or tiny molecules slightly differently, and make [other changes](STOCK.md#notes).
- `fast` and `exact` can need more GPU memory than the original.

## License

Our code and Protenix's code are under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)). For the weights, see [Setup](#setup).
