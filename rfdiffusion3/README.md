# RFdiffusion3

This kit speeds up [RFdiffusion3](https://github.com/RosettaCommons/foundry), the Institute for Protein Design's all-atom model for designing binders and other proteins. It uses the original weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the structure generation step (without a target) ran about 2.1× faster than the original, not counting startup and most data handling.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 580 or newer. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it. The build can take half an hour. If your machine has 32 GB of memory or less, add `--build-arg BUILD_JOBS=4`.

```bash
docker build -f rfdiffusion3/environment/Dockerfile -t rfdiffusion3-kit:dev .
mkdir -p inputs out
docker run --rm -it --gpus all \
  -v /weights/rfd3:/weights/rfd3 -e RFD3_CKPT=/weights/rfd3/rfd3_latest.ckpt \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/rfdiffusion3/out \
  rfdiffusion3-kit:dev bash
```

In that shell, download the weights (2.7 GB). They stay in `/weights/rfd3` on your machine.

```bash
bash run.sh install --weights /weights/rfd3
```

## Run

Unpack RFdiffusion3's examples, and run the one for protein binders. Set `--config` to `h100`, `h200` or `a100` to match [your GPU](../INSTALL.md#gpus).

```bash
tar -xzf stock/foundry-*.tar.gz -C out foundry-4010e3e2/models/rfd3/docs
bash run.sh design --config h100 n_batches=1 out_dir=out/binders \
  inputs=out/foundry-4010e3e2/models/rfd3/docs/examples/protein_binder_design.json
```

This designs eight binders for each of two targets, and writes their structures (`.cif.gz`) and metrics (`.json`) to `out/binders/`. The designs aren't ranked.

The first two batches spend about a minute each compiling, so this example can be slower than the original. Later batches are much faster. For more designs, raise `n_batches`. Give each run a new `out_dir`. Otherwise, finished batches are usually skipped, but can be overwritten.

### Your own inputs

Outside the container, put your target in `inputs/`. Use a PDB file. With mmCIF, the model may read different residue numbers from the ones that your viewer shows. If a residue number has a letter, such as 12A, renumber the chain first.

In the same folder, save a [JSON file](https://github.com/RosettaCommons/foundry/tree/4010e3e2e7350edada3e25a45c908c6bf407df4d/models/rfd3/docs) like this as `binder.json`:

```json
{"binder": {
  "input": "target.pdb",
  "contig": "80,/0,A18-132",
  "select_hotspots": "A56,A115,A123",
  "infer_ori_strategy": "hotspots"
}}
```

This asks for an 80-residue binder to residues 18-132 of chain A. The hotspots are the residues that it should touch. With `--mode off`, avoid dotted names like `binder_v1.2` (including the file's name), or a rerun can overwrite your designs. In the container, run:

```bash
bash run.sh design --config h100 inputs=/inputs/binder.json out_dir=out/my_binders
```

In the output, the binder is chain A. The target is chain B, renumbered from 1.

### If you already use RFdiffusion3

Add your usual options to `run.sh design`. Symmetry, classifier-free guidance, `low_memory_mode` and `compile_model` disable our optimizations. In Python scripts or Hydra configs, `compile_model` needs `off`. Don't combine guidance with `low_memory_mode`.

To speed up `rfd3 design` or a Python script, run it in the container like this:

```bash
source configs/h100.env
RFDIFFUSION3_OPT=fast rfd3 design ckpt_path=$RFD3_CKPT \
  inputs=/inputs/binder.json out_dir=out/from_rfd3
```

## Modes

Choose one with `--mode`. For short jobs, `exact` is quicker, since `fast` compiles in every run.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences |
| `exact` | Has a smaller speedup, but [can reproduce the original's designs](STOCK.md#reproducing-the-original), except on large inputs |
| `off` | Runs the original code |

The kit adds NVIDIA's apex library. This can change the designs, even in `exact` and `off`.

## Notes

- If you set `seed=`, use a different one for each run and GPU, or designs can repeat.
- If you edit RFdiffusion3's code, run `rfd3` or `python` without `RFDIFFUSION3_OPT`. The kit can miss such changes.
- As in the original, `select_exposed` cancels `select_buried` on the same ligand or residue.
- Results on very large inputs or batches may be unreliable.

## License

Our code is under the Apache 2.0 license, and RFdiffusion3's code is under the BSD 3-Clause license (see the [third-party notices](THIRD_PARTY_NOTICES.md)). [Its authors](https://github.com/RosettaCommons/foundry) set the weights' terms.
