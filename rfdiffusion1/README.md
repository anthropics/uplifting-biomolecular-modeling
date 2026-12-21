# RFdiffusion

This kit speeds up [RFdiffusion](https://github.com/RosettaCommons/RFdiffusion) 1.1.0, the Institute for Protein Design's model for generating protein backbones. It uses the original weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the structure generation step ran about 1.8× faster than the original, not counting startup and most data handling.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 550 or newer. Blackwell GPUs, like the B200, aren't supported. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f rfdiffusion1/environment/Dockerfile -t rfdiffusion1-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all \
  -v /weights/rfdiffusion:/weights/rfdiffusion -e WEIGHTS=/weights/rfdiffusion \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/rfdiffusion1/out \
  rfdiffusion1-kit:dev bash
```

In that shell, download the weights (1 GB). They are saved to `/weights/rfdiffusion` on your machine, so you only do this once.

```bash
bash run.sh install --weights /weights/rfdiffusion
```

## Run

Design four binders to the insulin receptor. Set `--config` to `h100`, `h200` or `a100` for [your GPU](../INSTALL.md#gpus).

```bash
bash run.sh design --config h100 \
  inference.input_pdb=opt/forward/fast_inference/inputs_public/insulin_target.pdb \
  'contigmap.contigs=[A1-115/0 80-80]' 'ppi.hotspot_res=[A59,A83,A91]' \
  inference.num_designs=4 inference.output_prefix=out/insulin/design
```

This writes `design_0.pdb` to `design_3.pdb` in `out/insulin/`, and logs its progress in `run.log` there. If you repeat the command, it skips finished designs.

As in recent versions of RFdiffusion, the target keeps its chain ID, and the binder gets the first letter that `contigs` doesn't use (here B). The binder has no sequence yet, so its residues appear as glycine. Design a sequence for that chain only, for example with [ProteinMPNN](../proteinmpnn/README.md).

### Your own target

Put its PDB file in `inputs/`. If it has insertion codes (such as 12A), renumber it first.

Then pass `inference.input_pdb=/inputs/target.pdb`, and change these [options](https://github.com/RosettaCommons/RFdiffusion):

- `contigs` says what to build, using your file's numbering. `A1-115/0 80-80` keeps residues 1 to 115 of chain A, and adds a chain of 80 residues.
- `hotspot_res` lists the target residues that the binder should touch.
- `output_prefix` should be a new path under `out/`, which is kept when the container exits.

### If you already use RFdiffusion

In your scripts, replace `./scripts/run_inference.py` with `bash /path/to/run.sh design --config h100`. Check any step that assumes that the binder is chain A.

Motif scaffolding and partial diffusion work in every mode.

## Modes

Choose one with `--mode`. Every mode uses random seeds, unless you add `--det 1` to make runs repeatable.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences |
| `exact` | Gives a smaller speedup, and [the same results](../INSTALL.md#reproducing-the-original) as `--mode off` if both runs use `--det 1` on the same machine |
| `off` | Runs the original code on a newer PyTorch, and logs to `stock.log` |

## Notes

- Symmetry, cyclic peptides and some other options, such as `diffuser.T`, always run as `off`, so they get no speedup.
- Fold conditioning, `inpaint_seq`, `inpaint_str` and `provide_seq` also run as `off`, and need [extra checkpoints](STOCK.md#pin). With fold conditioning, the binder is chain A and the target is chain B.
- `fast` and `exact` can need more GPU memory than the original.

## License

Our code is under the Apache 2.0 license. RFdiffusion's code and weights are under the BSD 3-Clause license (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
