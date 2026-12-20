# BindCraft and ColabDesign

This kit speeds up [BindCraft](https://github.com/martinpacesa/BindCraft), a pipeline for designing protein binders with AlphaFold2, and [ColabDesign](https://github.com/sokrypton/ColabDesign), the library behind it. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, each design step ran about 4.9× faster than the original, not counting startup and most data handling. Small targets gain less.

## Setup

These steps install only BindCraft's first stage, which makes draft binders ("trajectories"). For binders to test in a lab, you need its whole pipeline, which we haven't tested with this kit. That pipeline uses PyRosetta, which needs a license for commercial use.

You need Linux, [Docker](../INSTALL.md#docker), and an [NVIDIA GPU](../INSTALL.md#gpus) whose driver supports CUDA 12 (580 or newer is best). You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f colabdesign/environment/Dockerfile -t colabdesign-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all \
  -v /weights/af2:/weights/af2 -e COLABDESIGN_PARAMS_DIR=/weights/af2 \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit -e XDG_CACHE_HOME=/cache \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/colabdesign/out \
  colabdesign-kit:dev bash
```

In that shell, download the AlphaFold-Multimer weights (5 GB). They are saved to `/weights/af2` on your machine, so you only do this once.

```bash
bash run.sh install --weights /weights/af2
```

## Run

The kit runs offline. It detects your GPU, so `--config h100` (or `h200` or `a100`) is optional. The first design of each size spends about three minutes compiling. Design one binder to the example target, PD-L1:

```bash
bash run.sh design --starting-pdb stock/src/bindcraft/example/PDL1.pdb --chains A \
  --target-hotspot-residues 56 --binder-len 65 --seed 2 --out out/pdl1_2
```

The results go to `out/pdl1_2/`, even if the design fails BindCraft's checks.

- `design.fasta` has the binder's sequence.
- `design.pdb` has the target (chain A, renumbered) and the binder (chain B).
- `run.log` says "Trajectory successful" if the design passed. It also has the confidence scores `design_plddt` and `design_i_ptm` (0 to 1, higher is better).

### Your own target

Put its PDB file in `inputs/` on your machine. Hotspots are the residues that the binder should touch, numbered as in your file. For a target with two chains:

```bash
bash run.sh design --starting-pdb /inputs/target.pdb --chains A,B \
  --target-hotspot-residues A31,B33 --binder-len 65 --seed 0 --out out/target_0
```

Give each design a new `--seed` and a new folder under `out/`. Without `--seed`, the kit picks a random one. To change other settings, pass an edited copy of [the defaults](stock/src/bindcraft/settings_advanced/default_4stage_multimer.json) with `--advanced`.

### If you have a ColabDesign script

In Docker, set `data_dir="/weights/af2"`, and save your results under `out/` to keep them. Without `use_multimer=True`, also unpack [AlphaFold2's other weights](https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar) into `/weights/af2/params`.

```bash
COLABDESIGN_OPT=fast python /inputs/your_script.py
```

## Modes

Choose one with `--mode`. Python scripts use `COLABDESIGN_OPT` instead, and default to `off`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest. Small numerical differences make its designs differ from the original's. |
| `exact` | Mainly saves startup time, after its first run at each size. With the same seed, it [matches the original](../INSTALL.md#reproducing-the-original). |
| `off` | Runs the original code. |

In your scripts, import ColabDesign before you call any JAX function, and don't replace `XLA_FLAGS`. Otherwise, the original can give wrong results. `exact` avoids this problem, so the two can differ.

If your `--advanced` file turns on `random_helicity`, every mode draws the helicity from `--seed`.

## Notes

- Designs from `fast` may score slightly lower than the original's. With the same seed, a design can pass BindCraft's filters in one mode and fail in another.
- BindCraft ignores residues with insertion codes (such as 12A), so renumber them first.
- Results for very large complexes may be unreliable.

## License

Our code is under the Apache 2.0 license. BindCraft, ColabDesign and AlphaFold2 have [their own licenses](STOCK.md#licences).
