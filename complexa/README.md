# Proteina-Complexa

This kit speeds up [Proteina-Complexa](https://github.com/NVIDIA-BioNeMo/Proteina-Complexa) 1.1.0, NVIDIA's model for designing protein binders. It uses the original weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the structure generation step ran about 2.7× faster than the original, not counting startup and most data handling.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 560 or newer. You can also [install without Docker](STOCK.md#install-without-docker) or [use your existing install](#if-you-already-use-proteina-complexa). Blackwell GPUs aren't supported.

From the top of this repository, build the image and open a shell in it, with the kit's [variables](STOCK.md#variables) set:

```bash
docker build -f complexa/environment/Dockerfile -t complexa-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all -v /weights/complexa:/weights/complexa \
  -e CKPT_PATH=/weights/complexa -e AF2_DIR=/weights/complexa/af2 \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/complexa/out \
  complexa-kit:dev bash
```

In that shell, download the weights (7 GB) once, to `/weights/complexa` on your machine:

```bash
bash run.sh install --weights /weights/complexa
```

Ignore messages about other missing models.

## Run

`run.sh design` runs only the original's generation step, without its later filtering, evaluation and analysis.

Design 32 binders to PD-L1, without scores. Set `--config` to `h100`, `h200` or `a100` for [your GPU](../INSTALL.md#gpus).

```bash
mkdir -p out
cat > out/pdl1.json <<EOF
{"02_PDL1": {
  "target_path": "$LOCAL_CODE_PATH/assets/target_data/bindcraft_targets/PD-L1.pdb",
  "target_input": "A1-115",
  "hotspot_residues": ["A37", "A39", "A49", "A98"],
  "binder_length": [80, 80],
  "source": "custom", "target_filename": "unused", "pdb_id": null}}
EOF
bash run.sh design --config h100 --input "$PWD/out/pdl1.json" --out out/pdl1 -- \
  ++generation.search.algorithm=single-pass ++generation.reward_model=null \
  ++generation.dataloader.dataset.nres.nsamples=32 ++seed=5
```

Each design is a PDB file under `out/pdl1/inference/`, with the target first and the binder last. Chains are renamed from A, and residues are renumbered from 1.

Give each run a new folder under `out/`, which stays on your machine when you exit. Reusing a folder can overwrite its designs. Change `++seed` for different designs.

### Your own target

Put your PDB file and a copy of that JSON in `inputs/`, and pass `--input /inputs/your_target.json`. Replace `02_PDL1` with your target's name (dots become underscores), and change only these fields:

- `target_path` is your PDB file, relative to the JSON file.
- `target_input` lists the chains and residue ranges to use. Leave out missing residues, as in `A1-40,A46-115`.
- `hotspot_residues` are the residues that the binder should touch.
- `binder_length` gives the shortest and longest lengths. Equal lengths get the most speedup.

Use your PDB file's chain letters and numbering, and separate ranges with commas, without spaces (`A1-115,B3-90`). Otherwise, you can end up designing against the wrong residues.

### Designing with scores

Scoring runs AlphaFold2 locally, with no speedup. Download its weights (5.6 GB) once:

```bash
mkdir -p "$AF2_DIR"
wget -O - https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar | tar -xf - --no-same-owner -C "$AF2_DIR"
```

Then leave out the `single-pass` line. This makes and scores 64 new designs (twice `nsamples`):

```bash
bash run.sh design --config h100 --input "$PWD/out/pdl1.json" --out out/pdl1_scored -- \
  ++generation.dataloader.dataset.nres.nsamples=32 ++seed=5
```

Scores are in `out/pdl1_scored/inference/*/rewards_*.csv`. Skip rows where `total_reward` is 0, because their scoring failed. For the rest, a higher `total_reward` is better (−0.2 beats −0.8). For pLDDT, use `af2folding_plddt_log`.

Take sequences from the PDB files, not the CSV. Its `pdb_path` column names each file.

<details>
<summary>Saving the sequences as FASTA</summary>

```bash
python3 > out/pdl1_scored/binders.fasta <<EOF
import glob
names = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL"
letters = dict(zip(names.split(), "ARNDCQEGHILKMFPSTWYV"))
for path in sorted(glob.glob("out/pdl1_scored/inference/*/job_*/*.pdb")):
    atoms = [line for line in open(path) if line[:4] == "ATOM" and line[12:16] == " CA "]
    print(">" + path)
    print("".join(letters[line[17:20]] for line in atoms if line[21] == atoms[-1][21]))
EOF
```

</details>

### If you already use Proteina-Complexa

[Add this kit](STOCK.md#add-to-an-existing-install) to your install, and put `COMPLEXA_OPT=fast` before your `complexa design` command.

## Modes

Choose one with `--mode`, right after `run.sh design`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences |
| `exact` | Gives a smaller speedup, but [matches `off`](../INSTALL.md#reproducing-the-original) |
| `big` | Uses less GPU memory, for large inputs |
| `off` | Runs the original code |

## Notes

Don't use `off` if your target and binder together exceed 1,024 residues, because a PyTorch bug makes its results wrong. Turning on beam search, or raising the batch size above 16, can lower that limit. In any mode, results on very large inputs may be unreliable.

## License

Our code and most of Proteina-Complexa's code are under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)). Its weights are under the [NVIDIA Open Model License](stock/src/licenses/license_weights.txt), and AlphaFold2's are under [CC BY 4.0](https://github.com/google-deepmind/alphafold#model-parameters-license).
