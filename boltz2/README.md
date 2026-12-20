# Boltz-2

This kit speeds up [Boltz-2](https://github.com/jwohlwend/boltz) (`boltz` 2.2.1), which predicts the structures of biomolecular complexes and the binding affinities of small molecules. It uses the original weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 5.6× faster than the original, not counting startup and most data handling. The affinity step isn't sped up.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and [a recent NVIDIA GPU](STOCK.md#gpu-cards) with driver 580 or newer. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f boltz2/environment/Dockerfile -t boltz2-kit:dev .
mkdir -p data
docker run --rm -it --gpus all --ipc=host \
  -v /weights/boltz2:/weights/boltz2 -e BOLTZ_CACHE=/weights/boltz2 \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/data":/data -v "$PWD/out":/kit/boltz2/out \
  boltz2-kit:dev bash
```

In that shell, download the weights (about 7 GB) once, to `/weights/boltz2` on your machine:

```bash
bash run.sh install --weights /weights/boltz2
```

## Run

Fold the example, a leucine zipper. Set `--config` to `h100`, `h200` or `a100` for [your GPU](../INSTALL.md#gpus).

```bash
bash run.sh pred --config h100 --seed 0 --input inputs/leucine_zipper.yaml --out_dir out/example
```

This writes a `.cif` structure and its scores to `out/example/by_seed/leucine_zipper/s0/`. Expect a `complex_plddt` of about 0.92.

Keep your results under `out/`, which stays on your machine when you exit. A rerun [skips finished inputs](STOCK.md#reruns).

The default seed is random, as in the original. For replicates, use `--seeds 1,2,3` in place of `--seed`.

### Your own inputs

Write YAML files as in [Boltz's guide](https://github.com/jwohlwend/boltz/blob/v2.2.1/docs/prediction.md), which also explains the scores and affinities. Put them in the `data/` folder that you made, and pass `--input /data/*.yaml`.

Templates are aligned without gaps, so avoid those with insertions or deletions. If a template has several copies of a complex, set `chain_id` and `template_id`.

Most proteins fold much better with a multiple sequence alignment (MSA). You can either:

- Use [your own MSA files](STOCK.md#your-own-msas), and upload nothing.
- Leave `msa:` out of the YAML and pass `--use_msa_server`, which uploads your sequences to the public ColabFold server.

### If you already use Boltz

In the container, replace `boltz predict INPUT` with `bash /kit/boltz2/run.sh pred --config h100 --input INPUT --out_dir /kit/boltz2/out/RUN`. Most options work as before, but `--devices` is ignored, and results go to `by_seed/`.

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences |
| `exact` | Gives a smaller speedup, but [matches the original's output](STOCK.md#comparing-with-the-original-how-stock-is-run) on an H100 |
| `big` | Uses less GPU memory, for large inputs. `--n_gpu` splits one input across 2, 4 or 8 GPUs. |
| `off` | Runs the original code, [one seed at a time](STOCK.md#comparing-with-the-original-how-stock-is-run) |

`fast` and `exact` can need more GPU memory than the original.

## Notes

- Inspect very large complexes, since they can come out wrong. For those, `exact` also differs from the original.
- As in the original, affinity can be scored on the wrong stereoisomer, and `--use_potentials` can stretch or break bonds.
- `fast` and `big` include a few fixes that change the results for some ligands, declared bonds, constraints and templates. This occasionally makes a prediction worse, so compare such inputs with `off`.
- If you set a seed, `exact` restarts from that seed for each input, as if you ran the original on one file at a time. To match `boltz predict FOLDER`, use `--mode off`.

## License

Our code is under the Apache 2.0 license, and Boltz-2's code and weights are under the MIT license (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
