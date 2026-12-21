# RoseTTAFold3

This kit speeds up [RoseTTAFold3](https://github.com/RosettaCommons/foundry) (RF3), the Institute for Protein Design's model for predicting the structures of proteins, nucleic acids and ligands. It uses the original weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 3.4× faster than the original, not counting startup and most data handling.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 580 or newer. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f rosettafold3/environment/Dockerfile -t rosettafold3-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all --shm-size 32g \
  -v /weights/rosettafold3:/weights/rosettafold3 \
  -e ROSETTAFOLD3_OPT_CKPT=/weights/rosettafold3/rf3_foundry_01_24_latest_remapped.ckpt \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/rosettafold3/out \
  rosettafold3-kit:dev bash
```

In that shell, download the weights (3 GB). They stay in `/weights/rosettafold3` on your machine.

```bash
bash run.sh install --weights /weights/rosettafold3
```

## Run

Fold a leucine zipper (PDB entry 2ZTA) to check the install. Expect an ipTM of about 0.8.

```bash
bash run.sh pred --config h100 --input examples/leucine_zipper.json --out_dir out/example
```

On [another GPU](../INSTALL.md#gpus), replace `h100` with `h200` or `a100`.

Each complex gets five structures, and the best is `out/example/NAME/NAME_model.cif`. Its scores (`overall_plddt`, `ptm` and `iptm`, from 0 to 1) are in `NAME_summary_confidences.json`. As in the original, `chain_ptm` there is each chain's mean pLDDT, and just a few overlapping atoms can rank a structure last. The log is `out/example/pred.log`. Save results under `out/` to keep them after you exit. Reusing a folder or an input's name can overwrite them.

To fold your own complexes, list their chains and any ligands in `jobs.json`, in your machine's `inputs/` folder. In the container, pass `--input /inputs/jobs.json`.

```json
[{"name": "my_complex", "components": [
  {"seq": "AQVINTFDGV...", "msa_path": "/inputs/a.a3m"},
  {"seq": "KKAVINGEQI...", "msa_path": "/inputs/b.a3m"},
  {"smiles": "CC(=O)O"},
  {"ccd_code": "MG"}
]}]
```

For good results, give each protein a multiple sequence alignment (MSA) made from its exact sequence. You can make them with [ColabFold](https://github.com/sokrypton/ColabFold). Its `colabfold_batch --msa-only` sends your sequences to a public server, while its `colabfold_search` runs locally. RF3 won't pair these MSAs across chains.

You can end the `pred` command with [RF3's own options](https://github.com/RosettaCommons/foundry/blob/4010e3e2e7350edada3e25a45c908c6bf407df4d/models/rf3/README.md), such as `seed=1`. RF3 can give up on low-confidence predictions unless you add `early_stopping_plddt_threshold=0`.

## Existing scripts

Plain `rf3` and `python` run the original code. Replace them like this, and set `ckpt_path`:

```bash
source configs/h100.env
ROSETTAFOLD3_OPT=fast opt/venv/bin/python -m rf3.cli fold \
  inputs=/inputs/jobs.json out_dir=out/mine ckpt_path="$ROSETTAFOLD3_OPT_CKPT"
```

To run `rf3.cli` outside `rosettafold3/`, use absolute paths and set `PYTHONSAFEPATH=1`.

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences |
| `exact` | Runs the original's calculations faster. As in the original, results vary slightly, even with the same seed. |
| `big` | Uses less GPU memory, for large inputs. Add `--n_gpu 2`, `4` or `8` to split one prediction across GPUs. |
| `off` | Runs the original code |

Every mode except `off` avoids a PyTorch bug that can make the original's results wrong above 4,096 tokens (residues plus ligand atoms).

## Notes

- Check that every residue and ligand is in the output, especially with PDB or CIF inputs. There, a ligand's name can be read as a `ccd_code`, giving the wrong molecule. Very short peptides and some ligands, such as `PO4`, are left out.
- Check ligand stereochemistry, and inspect very large complexes. In a CIF template, select only resolved residues, or the chain can break.
- `fast` and `big` [read some inputs differently](STOCK.md#changes-to-rf3) from the original. On one GPU, they also keep atom positions at higher precision.
- Short jobs and [first runs](../INSTALL.md#compile-cache) can be slower than `off`.

## License

Our code is under the Apache 2.0 license. RF3's code, including the files that we modify, is under BSD 3-Clause (see the [third-party notices](THIRD_PARTY_NOTICES.md)). [Its repository](https://github.com/RosettaCommons/foundry) stated no separate license for the weights, but check its current terms.
