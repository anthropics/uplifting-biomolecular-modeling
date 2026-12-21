# PXDesign

This kit speeds up [PXDesign](https://github.com/bytedance/PXDesign) 0.1.0, ByteDance's model for designing protein binders. It uses the original weights and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the structure generation step ran about 3.0× faster than the original, not counting startup and most data handling.

The kit only generates backbones. It doesn't install the sequence design and scoring tools that `pxdesign pipeline` needs.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 530 or newer. Blackwell GPUs (B200, RTX 50) aren't supported. You can also [install without Docker](STOCK.md#install-without-docker).

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f pxdesign/environment/Dockerfile -t pxdesign-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all --shm-size 32g \
  -v /weights/pxdesign:/weights/pxdesign \
  -e PXDESIGN_CKPT_DIR=/weights/pxdesign/checkpoint \
  -e PROTENIX_DATA_ROOT_DIR=/weights/pxdesign/ccd_cache \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/pxdesign/out \
  pxdesign-kit:dev bash
```

### Weights and variables

In that shell, download the weights (3.7 GB). They are saved to `/weights/pxdesign` on your machine, so you only do this once. The kit finds them through the two [variables](STOCK.md#variables) set above.

```bash
bash run.sh install --weights /weights/pxdesign
```

## Run

Design five binder backbones for each of three example targets. Set `--config` to `h100`, `h200` or `a100` for [your GPU](../INSTALL.md#gpus).

```bash
bash run.sh design --config h100 --N_sample 5 --seeds 101 \
  -i opt/forward/hoist/inputs/tasks_3targets.json -o out/example
```

This writes one CIF file per design, in folders like `out/example/pdl1/seed_101/predictions/`. Each file contains the target and one binder's backbone. Chains are renamed `A0`, `B0` and so on, with the binder last.

The binder's amino acids aren't chosen yet (`xpb` is a placeholder). To design them with [ProteinMPNN](../proteinmpnn/README.md), first convert the files to PDB format, with one-letter chain IDs and `GLY` in place of `xpb`. Then pass the binder's chain to `--pdb_path_chains`.

### Your own target

Put its CIF file in `inputs/` on your machine. Use an unchanged file from rcsb.org if you can, since edited or converted files can be silently misread.

Then write `task.yaml` next to it, in [PXDesign's format](stock/src/PXDesign/README.md#1-preparing-customized-inputs). `crop` lists the residues to keep, and `hotspots` lists those to bind.

```yaml
binder_length: 80
target:
  file: /inputs/target.cif
  chains:
    A:
      crop: ["1-116"]
      hotspots: [40, 99, 107]
```

Chain IDs and residue numbers come from the CIF file's `label_asym_id` and `label_seq_id` columns. These often differ from what PyMOL shows, so [check yours](stock/src/PXDesign/README.md#about-residue-indexing). Inspect edited CIF files, and those from other sources, with [`pxdesign parse-target`](stock/src/PXDesign/README.md#2-visual-verification-recommended-for-crop-and-hotspots). For a PDB file, its preview can highlight the wrong residues.

Without `--seeds`, you get new designs each time. Give each run a new folder under `out/`, which is kept when the container exits:

```bash
bash run.sh design --config h100 --N_sample 100 -i /inputs/task.yaml -o out/my_target
```

### If you already use PXDesign

`run.sh design` takes the options of `pxdesign infer`. In the kit's container or environment, you can also speed up that command directly:

```bash
source configs/h100.env
PXDESIGN_OPT=fast pxdesign infer -i /inputs/task.yaml -o out/infer \
  --load_checkpoint_dir "$PXDESIGN_CKPT_DIR"
```

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with small numerical differences |
| `exact` | Gives a smaller speedup, and [the same results](../INSTALL.md#reproducing-the-original) as `--mode off` if both runs use `--det 1` (deterministic) |
| `big` | Uses less GPU memory, for large inputs |
| `off` | Runs the original code |

Every mode turns on PXDesign's fast LayerNorm, which rounds differently and can change a seed's designs, even in `off`. To run as the original does by default, add `--mode exact --use_fast_ln false` to `run.sh design`. Very large designs still differ, because `exact` avoids a PyTorch bug.

## Notes

- The speedup is small at PXDesign's default batch size of 10. For many designs, raise `--sample_diffusion_chunk_size` as far as your GPU's memory allows.
- As in the original, a design occasionally contains a mirror image of the target. Results on very large inputs may be unreliable.
- `run.sh design` needs no MSA, and never uploads your target. PXDesign's online MSA search sends your target's sequence to `protenix-server.com`. The kit blocks that unless you set `MODEL_OPT_SERVERS=protenix-server.com`.

## License

Our code and PXDesign's code are both under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
