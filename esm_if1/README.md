# ESM-IF1

This kit speeds up [ESM-IF1](https://github.com/facebookresearch/esm), Meta's model for designing amino acid sequences for a protein backbone. It uses the original weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, a large design job ran about 10× faster than six copies of the original sharing the GPU, largely by batching.

Scoring isn't sped up, and neither is Python code that imports `esm`.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an [NVIDIA GPU](../INSTALL.md#gpus) with driver 530 or newer. Blackwell GPUs (B200, B300 and RTX 50) aren't supported. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f esm_if1/environment/Dockerfile -t esm_if1-kit:dev .
mkdir -p inputs out
docker run --rm -it --gpus all \
  -v /weights/esm_if1:/weights/esm_if1 \
  -e ESM_IF1_WEIGHTS=/weights/esm_if1/esm_if1_gvp4_t16_142M_UR50.pt \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/esm_if1/out \
  esm_if1-kit:dev bash
```

In that shell, download the weights (1.7 GB). They are saved to `/weights/esm_if1` on your machine, so you only do this once. After that, the kit runs offline.

```bash
bash run.sh install --weights /weights/esm_if1
```

## Run

Unpack the example structure, and design eight sequences for its chain C. `--config` (`h100`, `h200` or `a100`) is optional, and doesn't affect speed or results.

```bash
mkdir -p out
tar -xzf stock/fair-esm-2b369911.tar.gz -C out --strip-components=3 examples/inverse_folding/data/5YH2.pdb
bash run.sh design --config h100 --input out/5YH2.pdb --chain C --num-samples 8 --out out/example
```

This writes `out/example/seqs/5YH2.fasta` on your machine. You can ignore the warning about regression weights. To score the designs, use [the original's script](STOCK.md#scoring).

For your own structures, put `.pdb` or `.cif` files in `inputs/` on your machine, and pass `--input /inputs`. Give each run a new folder under `out/`. In Docker, results saved elsewhere can be lost.

`--chain` is the letter of the protein chain to design in every file (the author chain ID, in `.cif` files). Add `--multichain-backbone` to let the model see the other chains. Without `--chain`, all chains are joined into one.

`bash run.sh design` also takes [the same arguments](stock/src/examples/inverse_folding/README.md#sample-sequence-designs-for-a-given-structure) as Meta's `sample_sequences.py`, such as `--temperature`. The seed is random by default. If you set `--seed`, use a different one for each run.

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Samples many sequences of the same length at once, with small numerical differences |
| `off` | Runs the original code |

## Notes

- Designs may be unreliable past the 500th residue of the designed chain.
- Residues that are missing from the input are skipped. Residues with nonstandard names may also be skipped, so give them standard names first (for example, change `HIE` to `HIS`).

## Known upstream issues

To run `off` on a CPU, add `--upstream-fix ESMIF1-001` as well as `--nogpu`.

## License

Our code is under the Apache 2.0 license, and ESM-IF1's repository is under the MIT license. See the [third-party notices](THIRD_PARTY_NOTICES.md).
