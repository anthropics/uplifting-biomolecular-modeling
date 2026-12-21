# OpenDDE

This kit speeds up [OpenDDE](https://github.com/aurekaresearch/OpenDDE) 1.1.1, Aureka's model for predicting the structures of proteins, nucleic acids and ligands. It uses the original weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 2.3× faster than the original, not counting startup and most data handling.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 560 or newer (580 for full speed). Blackwell GPUs (B200, RTX 50) aren't supported. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f opendde/environment/Dockerfile -t opendde-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all --shm-size 32g \
  -v /weights/opendde:/weights/opendde -e OPENDDE_ROOT_DIR=/weights/opendde \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/opendde/out \
  opendde-kit:dev bash
```

In that shell, download the weights (3.3 GB) to your machine. The kit finds them through `OPENDDE_ROOT_DIR` (see [Variables](STOCK.md#variables)).

```bash
bash run.sh install --weights /weights/opendde
```

## Run

Fold the example, a protein-DNA complex. Set `--config` to `h100`, `h200` or `a100` for [your GPU](../INSTALL.md#gpus).

```bash
bash run.sh pred --config h100 --seeds 101 --use_msa false \
  -i stock/src/examples/example_without_msa.json -o out/example
```

This writes five structures and their scores to `out/example/7pzb_need_search_msa/seed_101/predictions/`. The best is `*_sample_0.cif`. Expect an ipTM of about 0.8 and a pLDDT of about 66, since the example has no MSA. To avoid losing files, give each run a new folder under `out/`.

Most of [the original's options](stock/src/docs/inference_instructions.md#common-flags) work too. If one isn't recognized, put it last, after `--`, as in `-- --load_checkpoint_path FILE`.

### Your own inputs

Save your complexes as [one JSON file](stock/src/docs/infer_json_format.md) in your machine's `inputs/` folder, which the container sees as `/inputs`. If you make inputs with `opendde json`, check them for missing residues.

Provide or search for each protein's multiple sequence alignment (MSA), or the run stops. You can skip MSAs with `--use_msa false`, but results can be much worse without them.

To use your own, set each protein's `unpairedMsaPath` and (optionally) `pairedMsaPath` to `.a3m` files in `/inputs`. If a protein has no MSA, set `unpairedMsaPath` to a FASTA file of just its sequence.

```bash
bash run.sh pred --config h100 -i /inputs/job.json -o out/mine
```

To search for MSAs, run this instead. It sends your protein sequences to the public ColabFold server, so don't use it on a file with confidential sequences. It can also override your own MSAs. Check that it succeeded, since a failed search writes empty MSAs.

```bash
OPENDDE_REMOTE_MSA=1 opendde msa -i /inputs/job.json -o /inputs/msas
bash run.sh pred --config h100 -i /inputs/job-update-msa.json -o out/mine
```

`OPENDDE_REMOTE_MSA=1` also lets `run.sh pred` do this search itself, which sends the same sequences.

### Existing scripts

In the kit's environment, this gives `opendde pred` most of our optimizations, and turns on [fast LayerNorm](#modes):

```bash
OPENDDE_OPT=fast opendde pred --dtype bf16 -i /inputs/job.json -o out/job
```

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, but rounds differently |
| `exact` | Runs faster than `--mode off`, with [the same result](../INSTALL.md#reproducing-the-original) when both use `--det 1` (deterministic) |
| `big` | Uses less GPU memory but more RAM, for large inputs. Add `--n_gpu N` to split one prediction across N GPUs on one machine. |
| `off` | Runs the original code |

Every mode of `run.sh`, even `off`, turns on the original's optional 16-bit precision and fast LayerNorm, which can change predictions. The rounding sometimes shifts ipTM a lot, so confirm important results with the original's slower defaults: set `LAYERNORM_TYPE=torch` and add `--mode exact --dtype fp32`. With those defaults, a PyTorch bug can make the original's results wrong above about 1,730 residues. Every mode except `off` avoids it.

## Notes

- Check ligand stereochemistry and bonds. Inspect very large complexes, which can come out wrong.
- `fast` and `big` repair some misplaced atoms (which occasionally causes clashes), and adjust the input to help the model distinguish duplicate ions or tiny molecules.
- `run.sh` doesn't search for [templates](STOCK.md#templates).

## License

Our code and OpenDDE's code are under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)). The weights' terms are on [Hugging Face](https://huggingface.co/aurekaresearch/OpenDDE).
