# ESM C

This kit speeds up inference with [ESM C](https://github.com/Biohub/esm), Biohub's protein language model. It uses the original weights and the `esm` 3.4.0 Python package. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the 6B model ran large batches about 1.2× faster than the original, not counting startup and most data handling. Short jobs can be slower with the kit.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an [NVIDIA GPU](../INSTALL.md#gpus) with driver 580 or newer. The steps are the same on an A100, H100 or H200. Blackwell GPUs, such as the B200, aren't supported. You can also [install without Docker](STOCK.md#stack).

From the top of this repository, build the image and open a shell in it. The shell starts in your `work/` folder, so keep your scripts and data there.

```bash
docker build -f esmc/environment/Dockerfile -t esmc-kit:dev .
mkdir -p work
docker run --rm -it --gpus all \
  -v /weights/esmc:/weights/esmc -e HF_HOME=/weights/esmc/hf \
  -v "$PWD/work":/work -w /work \
  esmc-kit:dev bash
```

In that shell, download the 600M model (2.3 GB). It is saved to `/weights/esmc` on your machine, so you only do this once.

```bash
bash /kit/esmc/run.sh install --weights /weights/esmc --variant 600m
```

To use `esmc_300m` (1.3 GB) or `esmc_6b` (25 GB), repeat this with `--variant 300m` or `--variant 6b`. Then change the model's name in your script, or in a copy of the example.

## Run

This example embeds a small protein, ubiquitin:

```bash
ESMC_OPT=exact python /kit/esmc/examples/embed.py /kit/esmc/examples/ubiquitin.fasta embeddings.pt
```

Open `embeddings.pt` with `torch.load`. It has one vector per protein, in the order of the FASTA file. To get one per residue, remove `.mean(0)` from a copy of the script.

To embed your own proteins, pass your FASTA file in place of `ubiquitin.fasta`.

To speed up a script that uses `ESMC.from_pretrained`, run it as `ESMC_OPT=exact python your_script.py`. In a notebook, first run `import esmc_opt; esmc_opt.enable("exact")`. The kit also speeds up `EsmcForMaskedLM` if you load it in bfloat16 (its default is float32), but makes it slower to load.

There is no speedup with `transformers`, in float32, or in calls that track gradients. You also lose the speedup if your script copies the loaded model, changes its precision, or adds adapters or layers. Hooks cost some or all of the speedup.

## Modes

Choose one with `ESMC_OPT`.

| Mode | What it does |
|---|---|
| `exact` | Runs faster, and [matches the original's output](../INSTALL.md#reproducing-the-original) |
| `off` (default) | Runs the original code, with only its own optional speedups (`accel`) turned on |

## Notes

- The kit runs offline, but `esm`'s hosted clients, such as `esmc_client`, send your sequences to Biohub (`biohub.ai`).
- In your own scripts, write residues in capitals and masks as `<mask>`. ESM C silently reads lowercase letters, `_` and `*` as unknown residues.
- For correct gradients, set `ESMC_OPT=exact`, not `off`. The `exact` mode includes a fix, so its gradients differ from the original's and can take longer to compute. Its outputs still match. With another version of `esm`, it warns and may run without the fix.
- Results on very large inputs or batches may be unreliable.

## License

Our code is under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)). ESM C's code and [weights](STOCK.md#weights) are under the MIT license, and Biohub asks you to follow its [Acceptable Use Policy](https://biohub.org/acceptable-use-policy/).
