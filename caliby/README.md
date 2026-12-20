# Caliby

This kit speeds up [Caliby](https://github.com/ProteinDesignLab/caliby) and SolubleCaliby, which design protein sequences for a given structure. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, a large job on single structures ran about 2.3× faster than the original. Short jobs can be slower with the kit.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 550 or newer. You can also [install without Docker](STOCK.md#install-without-docker). Blackwell GPUs aren't supported.

From the top of this repository, build the image and open a shell in it, with the kit's [variables](STOCK.md#variables) set:

```bash
docker build -f caliby/environment/Dockerfile -t caliby-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all --shm-size=8g \
  -v /weights/caliby:/weights/caliby -e MODEL_PARAMS_DIR=/weights/caliby \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/caliby/out \
  caliby-kit:dev bash
```

In that shell, download the weights (0.5 GB) to `/weights/caliby` on your machine. After that, Caliby runs offline.

```bash
bash run.sh install --weights /weights/caliby
```

## Run

Design eight sequences for PDB entry 7XHZ. Set `--config` to `h100`, `h200` or `a100` for [your GPU](../INSTALL.md#gpus).

```bash
bash run.sh design --config h100 --num_seqs_per_pdb 8 --seed 0 --out_dir out/7xhz \
  --input opt/forward/model_overlay/tests/public_inputs/7xhz.cif
```

The designs are in `out/7xhz/seq_des_outputs.csv`:

- `seq` is the new sequence, with `:` between chains.
- `input_seq` is the sequence that it replaces.
- `U` is Caliby's energy, which is lower for more likely sequences.

For SolubleCaliby, set `--model_name` to `soluble_caliby` or `soluble_caliby_v1`. To generate an ensemble of similar structures and design on it, add `--variant ensemble32`. For more, see `bash run.sh design --help` and [Caliby's documentation](https://github.com/ProteinDesignLab/caliby).

### Your own structures

Put PDB or mmCIF files in `inputs/` on your machine. Then pass `--input /inputs`, and a new `--out_dir` inside `out/`.

Every residue is redesigned by default. To keep some unchanged, add `--pos_constraint_csv /inputs/fixed.csv`, with one row per structure. This row keeps chain B of `complex.pdb`, and residues 10 to 25 of chain A:

```text
pdb_key,fixed_pos_seq
complex,"B,A10-25"
```

Use your input file's chain letters and residue numbers. In mmCIF, these are `label_asym_id` and `label_seq_id`, which can differ from PyMOL's.

Chain letters sometimes change, and modified residues can be left out without a warning. If `input_seq` is incomplete or a fixed residue changed, see [how to prepare your files](STOCK.md#preparing-your-files).

### If you already use Caliby

Run your script in the kit's container or environment. If it generates ensembles, or you use `exact`, also set `CALIBY_VARIANT=ensemble32`.

```bash
source configs/h100.env
CALIBY_OPT=fast python /inputs/your_script.py
```

To run Caliby's own Python scripts, `cd` to the top of your Caliby checkout between those two commands. The scripts import the kit's copy of Caliby, not yours.

## Modes

Choose one with `--mode`. For a script or notebook, set `CALIBY_OPT` before importing Caliby. Scripts default to `off`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences and [a change for unknown residues](STOCK.md#differences-from-the-original) |
| `exact` | [Matches the original's output](../INSTALL.md#reproducing-the-original). It only speeds up ensemble design, and otherwise runs as `off`. |
| `off` | Runs the original code |

`run.sh design` first cleans its inputs, as Caliby's documentation recommends. In doing so, it can drop short fragments and rename chains. It also handles seeds differently from Caliby's own scripts. Run those for the original's defaults.

## Notes

The install leaves out Caliby's distilled models, side-chain packing and AlphaFold2 refolding.

## License

Our code, Caliby and its weights are under the Apache 2.0 license. Generating ensembles uses Protpardelle-1c's weights, which are under CC BY 4.0 (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
