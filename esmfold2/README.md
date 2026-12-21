# ESMFold2

This kit speeds up [ESMFold2](https://github.com/Biohub/esm) (`esm` 3.3.0), Biohub's model for predicting the structures of proteins, nucleic acids and ligands. It uses the original weights. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 4.4× faster than the original, not counting startup and most data handling. Biohub's newer code closes much of that gap.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an [H100, H200 or 80 GB A100](../INSTALL.md#gpus) with driver 580 or newer. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it. Building can take over an hour. On an H100 or H200, you can save time by removing `--build-arg STACK=img_esmfold2_a100`.

```bash
docker build -f esmfold2/environment/Dockerfile --build-arg STACK=img_esmfold2_a100 -t esmfold2-kit:dev .
mkdir -p my_inputs
docker run --rm -it --gpus all --shm-size 32g \
  -v /weights/esmfold2:/weights/esmfold2 -e HF_HOME=/weights/esmfold2 -e HF_HUB_OFFLINE=1 \
  -v "$PWD/jit":/jit -e MODEL_OPT_JIT_ROOT=/jit \
  -v "$PWD/my_inputs":/my_inputs -v "$PWD/out":/kit/esmfold2/out \
  esmfold2-kit:dev bash
```

In that shell, download the weights (28 GB). You only do this once.

```bash
bash run.sh install --weights /weights/esmfold2
```

You can ignore warnings that say `No checkpoint found for ESMC`.

## Run

Fold the example, barnase bound to barstar. Set `--config` to your GPU: `h100`, `h200` or `a100`.

```bash
bash run.sh pred --config h100 --variant full_msa --out_dir out/example \
  --input inputs/barnase_barstar.json
```

The results are in `out/example/`:

- `cif_all/` has the structures, and `.npz` files with their pLDDT and PAE.
- `pred_rows.jsonl` has their confidence scores, `ptm` and `iptm`. Higher is better, up to 1. For the example, expect an `iptm` of about 0.96.

Give each run a new folder under `out/`, which is saved outside the container.

`--variant full_msa` is the full model, which works with or without MSAs. `--variant fast` is the smaller ESMFold2-Fast, for which `run.sh` ignores MSAs. `bash run.sh pred --help` lists the other options, such as `--num_loops`.

### Your own inputs

Outside the container, save an input like this, or a list of them, as `my_inputs/mine.json`. Then pass `--input /my_inputs/mine.json --out_dir out/mine`.

```json
{"id": "insulin_zinc_phenol", "seeds": [0, 1], "sequences": [
  {"type": "protein", "id": "A", "sequence": "GIVEQCCTSICSLYQLENYCN"},
  {"type": "protein", "id": "B", "sequence": "FVNQHLCGSHLVEALYLVCGERGFFYTPKT"},
  {"type": "ligand", "id": "C", "ccd": ["ZN"]},
  {"type": "ligand", "id": "D", "smiles": "Oc1ccccc1"}]}
```

- `type` can also be `dna` or `rna`. `ccd` is a molecule's code in the PDB.
- To modify a residue, add `"modifications": [{"position": 4, "ccd": "SEP"}]` to its chain. Positions count from 0.
- To use an MSA, add `"msa": "/my_inputs/A.a3m"` to a protein. The file's first sequence should match that protein. The kit never sends your sequences to a server.

### Your own folding scripts

If your `esm` 3.3.0 script calls `ESMFold2InputBuilder().fold`, set `ESMFOLD2_OPT` to a [mode](#modes), and name your model's variant:

```bash
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
source configs/h100.env
ESMFOLD2_OPT=fast ESMFOLD2_VARIANT=full_msa python /my_inputs/your_script.py
```

## Modes

Choose one with `--mode`. This is separate from `--variant`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences and [bug fixes that change some results](STOCK.md#differences-from-the-original) |
| `exact` | Runs slower than `fast`, but [can match the original's output](STOCK.md#how-stock-is-run) |
| `big` | Uses less GPU memory, for large inputs. If one still doesn't fit, `--n_gpu 2`, `4` or `8` splits it across your machine's GPUs. |
| `off` | Runs the original code, with the optional flash-attn and Transformer Engine libraries |

## Notes

- Inspect very large predictions, since they can be wrong. With `--variant fast`, `iptm` can be too low above 1,024 residues, as in the original.
- In `exact` and `off`, check `ccd` ligands, since some lose an atom.
- `exact` uses the original's optional fused kernels, so it rounds differently from `off`.
- `fast` and `exact` can need more GPU memory than the original.

## License

Our code is under the Apache 2.0 license, and ESMFold2's code is under [MIT and Apache 2.0](THIRD_PARTY_NOTICES.md). For the weights' terms, see [ESMFold2](https://huggingface.co/biohub/ESMFold2), [ESMFold2-Fast](https://huggingface.co/biohub/ESMFold2-Fast) and [ESMC-6B](https://huggingface.co/biohub/ESMC-6B).
