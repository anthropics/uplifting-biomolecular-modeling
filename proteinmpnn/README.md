# ProteinMPNN

This kit speeds up [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) and SolubleMPNN, which design amino acid sequences for a protein backbone. It uses the original weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, a large design job ran about 2.1× faster than eight copies of the original sharing the GPU.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an [NVIDIA GPU](../INSTALL.md#gpus) with driver 550 or newer. Blackwell GPUs (B200, B300 and RTX 50) aren't supported. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f proteinmpnn/environment/Dockerfile -t proteinmpnn-kit:dev .
mkdir -p inputs out
docker run --rm -it --gpus all \
  -v "$PWD/mpnn_weights":/opt/ProteinMPNN \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/proteinmpnn/out \
  proteinmpnn-kit:dev bash
```

In that shell, download the original code and weights (0.2 GB) to `$MPNN_DIR`, which is already set (see [Variables](STOCK.md#variables)). They stay in `mpnn_weights/` on your machine, so you only do this once.

```bash
bash run.sh install --weights "$MPNN_DIR"
```

## Run

Design eight sequences for each of two example proteins. `--config` (`h100`, `h200` or `a100`) is optional, and doesn't affect speed or results.

```bash
bash run.sh design --config h100 --mode exact \
  --input "$MPNN_DIR/inputs/PDB_monomers/pdbs" --out out/example \
  --num_seq_per_target 8 --batch_size 8 --seed 37
```

This writes one FASTA file per structure to `out/example/seqs/` on your machine. The first record is the input's own sequence, and the rest are designs. A lower `score` in the header means a better predicted fit to the backbone.

For your own structures, put `.pdb` files in `inputs/` on your machine, and pass `--input /inputs`. Give each run a new folder under `out/`. In Docker, results saved elsewhere can be lost.

Every chain is designed by default. With `.pdb` inputs, add `--pdb_path_chains A` to design only chain A of each file. Keep `--num_seq_per_target` a multiple of `--batch_size`.

Most of [the original's options](https://github.com/dauparas/ProteinMPNN) work, such as `--use_soluble_model`. In existing design commands, replace `python protein_mpnn_run.py` with `bash run.sh design --mode exact`. In Docker, also change their paths to `/inputs` and `out/`. Python code that imports ProteinMPNN isn't sped up.

## Modes

Choose one with `--mode`. There is no default.

| Mode | What it does |
|---|---|
| `exact` | Runs faster, and [matches the original's output](../INSTALL.md#reproducing-the-original) for the same nonzero `--seed` |
| `off` | Runs the original code |

`exact` runs as `off`, with no speedup, if you pass `--ca_only`, `--tied_positions_jsonl` or a nonzero `--backbone_noise`, or ask for scores or probabilities without designs.

## Notes

- If your file has insertion codes (such as 12A), renumber it first. Where a chain has a gap, skip a number for each missing residue.
- Give tied positions the same settings, and fix all of them or none. Before tying identical chains with the original's helper script, trim them to the same first and last residues.
- `exact` can need much more GPU memory than the original. If you run out, add `--bb_batch 1`.
- For one small structure, `exact` can be slower than the original.

## License

Our code is under the Apache 2.0 license, and ProteinMPNN is under the MIT license. See the [third-party notices](THIRD_PARTY_NOTICES.md).
