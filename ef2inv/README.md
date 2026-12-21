# ESMFold2 binder design

This kit speeds up the binder design script in Biohub's [esm](https://github.com/Biohub/esm) 3.4.0. From a target protein's sequence, it uses ESMFold2 to design a new protein to bind that target. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, each design step ran about 3.0× faster than the original, not counting startup and most data handling.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an [H100, H200 or A100](../INSTALL.md#gpus) with driver 570 or newer (full speed can need 580). You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image. This can take 30 minutes or more. For an A100, add `--build-arg STACK=img_ef2inv_a100`.

```bash
docker build -f ef2inv/environment/Dockerfile -t ef2inv-kit:dev .
```

Then open a shell in the image:

```bash
mkdir -p out
docker run --rm -it --gpus all \
  -v /weights/ef2inv/hf:/weights/ef2inv/hf -e HF_HOME=/weights/ef2inv/hf \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit -e XDG_CACHE_HOME=/cache \
  -v "$PWD/out":/kit/ef2inv/out \
  ef2inv-kit:dev bash
```

### Weights

In that shell, download the weights (30 GB). They stay in `/weights/ef2inv/hf` on your machine.

```bash
bash run.sh install --weights /weights/ef2inv/hf
```

You can ignore warnings that say `No checkpoint found for ESMC`.

### Variables

The `docker run` command already sets `HF_HOME` (the weights folder) and `MODEL_OPT_JIT_ROOT` (the [compile cache](../INSTALL.md#compile-cache)).

## Run

Design one 80-residue binder for PD-L1, a built-in target. This takes a few minutes. Set `--config` to your GPU: `h100`, `h200` or `a100`.

```bash
bash run.sh design --config h100 --target-name pd-l1 --binder-len 80 --seed 0 --out out/pdl1
```

The results are in `out/pdl1/`:

- `design.fasta`: the target and binder sequences (the binder is listed twice)
- `design.pdb`: their structure, with the binder as chain B
- `critics.json`: scores from four ESMFold2 models, including `iptm` (confidence in the interface, from 0 to 1)

Give each run its own folder under `out/`. Anything saved elsewhere is lost when you exit Docker.

### Your own target

This designs ten binders, one per seed. Replace the sequence and hotspots with your own. Nothing is sent to a server.

```bash
TARGET=AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNA
for seed in {0..9}; do
  bash run.sh design --config h100 --target-name my_target --target-sequence "$TARGET" \
    --target-hotspot-ids Y39 M98 --binder-len 80 --seed $seed --out out/my_target/seed_$seed
done
```

The target must be one chain. Hotspots are optional, and name residues that the binder should touch. `Y39` means the 39th letter of your sequence, a Y.

For other options, see `bash run.sh design --help`.

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences and [a fix](#known-upstream-issues) that changes the designs |
| `exact` | Runs more slowly than `fast`, but [can match the original's output](STOCK.md#how-stock-is-run) |
| `big` | Works like `fast`, but is slower and uses less GPU memory, for large targets or long binders |
| `off` | Runs the original code, with one crash fixed |

Every mode skips the original's [extra scoring models](STOCK.md#weights). Apart from that, `off` uses the original's defaults. `exact` turns on two of the original's optional speedups, which round differently and can change a seed's design.

### Known upstream issues

`fast` and `big` fix an incomplete gradient in the ESMC language model, unless you pass `--upstream-fix none`. To use this fix in the other modes, pass `--upstream-fix EF2INV-0003`.

## Notes

- As in the original, rounding inside the model can affect designs if the target and binder total more than 256 residues. Results for much larger complexes may be unreliable.
- The same seed gives the same design only if you add `--det 1` every time.
- `fast` and `exact` use more GPU memory than the original, so run one job per GPU.
- You can't change the number of steps or the loss weights.
- With `--batch-size` above 1, the kit runs without our optimizations. `fast` and `big` keep their gradient fix, and `exact` keeps the original's two optional speedups.

## License

Our code is under the Apache 2.0 license, and the original script is under the MIT license (see the [third-party notices](THIRD_PARTY_NOTICES.md)). The weights have [their own terms](https://huggingface.co/biohub), including an [acceptable use policy](https://biohub.org/acceptable-use-policy/).
