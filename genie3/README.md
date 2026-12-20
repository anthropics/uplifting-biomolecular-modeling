# Genie 3

This kit speeds up [Genie 3](https://github.com/aqlaboratory/genie3), a diffusion model for designing protein backbones, motif scaffolds and binders. It uses the original weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the structure generation step (in batches of 8, without a target) ran about 7.5× faster than the original, not counting startup and most data handling.

## Setup

You need Linux and an [NVIDIA GPU](../INSTALL.md#gpus) with driver 525.60 or newer (560 for Docker). Blackwell GPUs, like the B200, aren't supported.

On its own, the kit makes backbones without sequences. **To get sequences and scores too, [add it to your own conda install of Genie 3](STOCK.md#install-with-conda).** For backbones alone, use [Docker](../INSTALL.md#docker) as below, or [a virtual environment or Apptainer](STOCK.md#stack).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f genie3/environment/Dockerfile -t genie3-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all \
  -v /weights/genie3:/weights/genie3 -e GENIE3_WEIGHTS=/weights/genie3/pretrained/v1 \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/genie3/out \
  genie3-kit:dev bash
```

In that shell, download the weights (0.5 GB) to `/weights/genie3` on your machine.

```bash
bash run.sh install --weights /weights/genie3
```

## Run

Design eight binders for the example target, BHRF1:

```bash
bash run.sh design --n 8 --batch_size 8 --out_dir out/example \
  --input "$GENIE3_ROOT/examples/binder_design/experiment.yaml"
```

This writes eight PDB files to `out/example/01_bhrf1/pdbs/`. Each has the target and a binder's backbone (chain A, C-alpha atoms only). Anything saved outside `out/` is lost when you exit Docker.

`--input` takes Genie 3's usual [experiment files](stock/src/README.md). Use absolute paths in your own. `--config` optionally names your GPU (`h100`, `h200` or `a100`).

### Your own target

With conda, follow [Genie 3's steps](stock/src/README.md#construction-of-binder-design-problem-set). **They send your target's sequence to the public ColabFold server.** The kit tries to block that unless you put `MODEL_OPT_SERVERS=api.colabfold.com` in front of their `prepare.py` command. Some setups, such as notebooks, send the sequence even without that setting.

For backbones alone, you can set up a target without that server. Put its PDB file in `inputs/`. Without Docker or Apptainer, replace `/inputs` below with that folder's full path. The file must contain only the target, without insertion codes or alternate locations. Save this in `inputs/problems/` as `my_target.json`:

```json
{"target_pdb_filepath": "/inputs/my_target.pdb",
 "target_interface_residues": {"hotspot": ["A65", "A74"], "extended": ["A64", "A65", "A66", "A71", "A74", "A75"]},
 "binder_min_length": 80, "binder_max_length": 120}
```

Hotspots are residues that the binder should touch, and `A65` is residue 65 of chain A. Under `extended`, list the hotspots and the exposed residues near them (Genie 3 uses 6 Å). Residues that aren't in your PDB file are silently ignored.

Save this in `inputs/` as `experiment.yaml`, then run as above with `--input /inputs/experiment.yaml` and a new `--out_dir`:

```yaml
paths:
  dataset: /inputs
generation:
  dataset:
    source: target
    selections: my_target
  sampler:
    sampler:
      direction_scale: 0.0
```

### If you already use Genie 3

[Add the kit](STOCK.md#install-with-conda) to your environment, then put `GENIE3_OPT=exact` (or [`fast`](#modes), for large jobs) in front of `genie3 generate` or `genie3 run`. Only generation gets faster.

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences that can change the designs |
| `exact` | Gives a smaller speedup, and [matches the original's output](../INSTALL.md#reproducing-the-original) given the same `--seed`, unless you set `generation.compile` |
| `off` | Runs the original code |

`fast` compiles for about two minutes at each new design length, so at first it can be slower than `off`. For up to a few hundred designs, use `exact`.

## Notes

- Give each job its own output folder, since a rerun overwrites designs. Keep no other files in it.
- `fast` and `exact` use one GPU. If you ask for more, they run as `off` or tell you to use it. To avoid that, run one [shard](stock/src/README.md#multi-node-sharding) on each, with its own `CUDA_VISIBLE_DEVICES` and no seed. GPUs that share a seed can make the same designs.
- Side-chain prediction and beam search always run as `off`. Beam search needs conda and uses ColabFold, so [keep it offline for confidential sequences](../SECURITY.md#network).
- In any mode, a design occasionally contains a mirror image of the target. Results on very large inputs may be unreliable.

## License

Our code, Genie 3 and its weights are under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
