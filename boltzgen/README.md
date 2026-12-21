# BoltzGen

This kit speeds up [BoltzGen](https://github.com/HannesStark/boltzgen) 0.3.2, a model that designs protein and peptide binders. It uses the original weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the structure generation step (without a target) ran about 1.5× faster than the original, not counting startup and most data handling. Whole runs gain much less, since refolding often takes most of their time.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 580 or newer. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f boltzgen/environment/Dockerfile -t boltzgen-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all --shm-size 32g \
  -v /weights/boltzgen:/weights/boltzgen -e BOLTZGEN_CACHE=/weights/boltzgen \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/runs":/kit/boltzgen/runs \
  boltzgen-kit:dev bash
```

In that shell, download the weights (8.4 GB) once, to `/weights/boltzgen` on your machine:

```bash
bash run.sh install --weights /weights/boltzgen
```

## Run

As a test, design and rank 16 binders to PD-L1, which takes up to ten minutes. Set `--config` to `h100`, `h200` or `a100` for [your GPU](../INSTALL.md#gpus).

```bash
bash run.sh design opt/forward/fast_inference/tests/specs/pdl1_ref.yaml \
  --config h100 --output runs/pdl1 --num_designs 16 --seed 0 --diffusion_batch_size 16
```

The results are in `runs/pdl1/final_ranked_designs/`:

- `final_30_designs/` has the selected structures (up to 30). Chains are renamed in input order, so the binder is A and PD-L1 is B.
- `final_designs_metrics_30.csv` has their sequences and scores. Check its `pass_filters` column, since it can include designs that failed BoltzGen's quality filters.

Give each run a new folder under `runs/`, which stays on your machine when you exit.

Change `--seed` to get new designs. A larger `--diffusion_batch_size` is faster, but tries fewer binder lengths.

### Your own target

Adapt [the example's YAML spec](opt/forward/fast_inference/tests/specs/pdl1_ref.yaml), following [BoltzGen's docs](https://github.com/HannesStark/boltzgen). Put it in `inputs/` with your structure, and pass `/inputs/your_spec.yaml`. Unresolved residues at either end of an input chain are left out of the results. Most of BoltzGen's options work, such as `--protocol`.

Under `binding`, list the residues that the binder should touch. Count from 1 along the chain, instead of using the PDB file's numbers. If the file lists the full sequence (SEQRES lines), count along that, including residues missing from the structure. If the chain has gaps, use a file with those lines. For mmCIF, use `label_asym_id` and `label_seq_id`.

Each ligand or ion is a separate chain, so list it under `include` to keep it. In a PDB file, put ligands and ions after their chain's `TER` line, or they can be read as residues.

### Variables and existing scripts

`BOLTZGEN_CACHE` names the weights folder. To speed up `boltzgen run` itself, set `BOLTZGEN_OPT` to a mode:

```bash
source configs/h100.env
BOLTZGEN_OPT=fast boltzgen run /inputs/your_spec.yaml \
  --output runs/mine --num_designs 100 --devices 1 --cache "$BOLTZGEN_CACHE"
```

If you pass two specs with the same file name, one's designs can overwrite the other's.

### Long runs

To resume a run, repeat its command with `--reuse`. Even `exact` can then [differ from the original](STOCK.md#differences-from-the-original).

By default, a run uses every visible GPU. You can instead start one run on each, with its own `CUDA_VISIBLE_DEVICES`, `--output` and (for `run.sh`) `--seed`. Combine them with `boltzgen merge`. On Slurm, always do this for `boltzgen run`, or it can skip designs.

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Designs fastest, with small numerical differences |
| `exact` | Speeds up the design step less, but [matches `off`](../INSTALL.md#reproducing-the-original) for a given `--seed`, on the same GPUs |
| `big` | Uses less GPU memory, for large inputs |
| `off` | Runs the original code |

## Notes

- `fast` and `big` include [a few fixes](STOCK.md#differences-from-the-original) that change the designs.
- If your spec has `bond` constraints, such as disulfides, `fast` and `big` probably give fewer designs with those bonds than the original. Check the bonds, or use `exact`.
- As in the original, refolding scores differ from Boltz-2's own, and the ranking can miscount hydrogen bonds to a SMILES ligand.
- Results for very large targets may be unreliable.

## License

Our code is under the Apache 2.0 license. BoltzGen's code and weights are under the MIT license (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
