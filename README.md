# Uplifting biomolecular modeling

Faster versions of more than 30 open models for structure prediction, protein design, genomics and protein language modeling. They run the original weights. Claude wrote the optimizations, and [our paper](https://doi.org/10.64898/2026.11.29.770035) has the speed and accuracy benchmarks. This repository has most of the paper's first round of optimizations. We haven't released its second round.

On an H100, the structure prediction models average about 4× faster than the original code that we started from (September 2026). This figure leaves out startup and most data preparation, so a whole job can gain much less. The speedup is also smaller against newer or tuned originals.

**Reference implementation. Not maintained and not accepting contributions.**
The code is provided as is. Forks are welcome under its [license](#license).

## What to use

| If you want to | Use |
|---|---|
| Speed up a model on an NVIDIA GPU | Its [**kit**](#models), which is the original code plus our optimizations |
| Fold a whole capsid, cage, ring or filament | [ShellFold](shell_fold/README.md), or our separate methods for [AAV capsids](capsid_fold/README.md) and [vaults](vault_fold/README.md) |

We tested this update only on the H100 SXM. [INSTALL.md](INSTALL.md) covers other GPUs, clusters and troubleshooting. If you used our September release, read [what changed](CHANGELOG.md).

## Quick start

First, clone the repository:

```bash
git clone https://github.com/anthropics/uplifting-biomolecular-modeling.git
cd uplifting-biomolecular-modeling
```

Then continue on [your model's page](#models), or fold an example protein complex with Chai-1. For that, you need x86-64 Linux, [Docker](INSTALL.md#docker), and an NVIDIA GPU with driver 580 or newer (`nvidia-smi` shows your version). Build the image and open a shell in it:

```bash
docker build -f chai1/environment/Dockerfile -t chai1-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all \
  -v /weights/chai1:/weights/chai1 -e CHAI_DOWNLOADS_DIR=/weights/chai1 \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/chai1/out \
  chai1-kit:dev bash
```

In that shell, download the weights (7 GB) to `/weights/chai1`, and fold the example. A kit's first run can spend minutes compiling, and Chai-1 can compile in every run until you [warm it up](chai1/README.md#notes). If your GPU isn't an H100, first [look up its `--config`](INSTALL.md#gpus).

```bash
bash run.sh install --weights /weights/chai1
bash run.sh pred --config h100 --seed 42 --out_dir out/example \
  --input opt/forward/fast_inference/tests/public_inputs/1BRS_1to1.fasta
```

This writes five `.cif` structures and their scores to `out/example/fast/1BRS_1to1/seed_42/`, which stays on your machine when you exit. The example uses no multiple sequence alignment (MSA). To add one, or to fold your own sequences, see [the Chai-1 kit](chai1/README.md#your-own-inputs).

## Models

| Task | Kit | Speedup | Original's main code license |
|---|---|---|---|
| Structure prediction | [AF2 initial guess](af2ig/README.md) | 5.0× | MIT, Apache-2.0 |
|  | [AlphaFold 3 code (JAX), on OpenFold3 weights](af3_jax/README.md) | 2.5×\* | Apache-2.0 |
|  | [AlphaFold 3 code (PyTorch), on OpenFold3 weights](af3_torch/README.md) | 3.0× (vs. the JAX fork) | Apache-2.0 ([note](af3_torch/THIRD_PARTY_NOTICES.md)) |
|  | [AtlasFold](atlasfold/README.md) | 2.8× | MIT |
|  | [Boltz-2](boltz2/README.md) | 5.6× | MIT |
|  | [Chai-1](chai1/README.md) | 6.4× | Apache-2.0 |
|  | [ColabFold](colabfold/README.md) | 4.2×\* | MIT, Apache-2.0, [one LGPL-3.0 file](colabfold/THIRD_PARTY_NOTICES.md) |
|  | [ESMFold2](esmfold2/README.md) | 4.4× | MIT, Apache-2.0 |
|  | [OpenBind-0](openfold3_ob0/README.md) | 4.9× | Apache-2.0 |
|  | [OpenDDE](opendde/README.md) | 2.3× | Apache-2.0 |
|  | [OpenFold3](openfold3/README.md) | 5.1× | Apache-2.0 |
|  | [Protenix v1](protenix_v1/README.md) | 3.2× | Apache-2.0 |
|  | [Protenix v2](protenix_v2/README.md) | 4.1× | Apache-2.0 |
|  | [RoseTTAFold3](rosettafold3/README.md) | 3.4× | BSD-3-Clause |
| Binder hallucination | [BindCraft](colabdesign/README.md) | 4.9× | MIT, Beerware |
|  | [ESMFold2 binder design](ef2inv/README.md) | 3.0× | MIT, Apache-2.0 |
|  | [Mosaic](mosaic/README.md) | 3.1× | MIT |
| Structure generation | [BoltzGen](boltzgen/README.md) | 1.5× | MIT |
|  | [Genie 3](genie3/README.md) | 7.5× | Apache-2.0 |
|  | [Proteina-Complexa](complexa/README.md) | 2.7× | Apache-2.0 |
|  | [PXDesign](pxdesign/README.md) | 3.0× | Apache-2.0 |
|  | [RFdiffusion](rfdiffusion1/README.md) | 1.8× | BSD-3-Clause |
|  | [RFdiffusion3](rfdiffusion3/README.md) | 2.1× | BSD-3-Clause |
| Sequence design | [Caliby](caliby/README.md) | 2.3× | Apache-2.0, BSD-3-Clause, MIT |
|  | [ESM-IF1](esm_if1/README.md) | 10× | MIT |
|  | [ProteinMPNN](proteinmpnn/README.md) | 2.1× | MIT |
| Genomics | [Borzoi](borzoi/README.md) | 1.8×\* | Apache-2.0 |
|  | [ChromBPNet](chrombpnet/README.md) | 2.1×\* | MIT |
|  | [Enformer (PyTorch)](enformer/README.md) | 1.4×\* | MIT |
|  | [Enformer (TensorFlow)](enformer_deepmind/README.md) | 5.0×\* | Apache-2.0 |
|  | [Evo 2](evo2/README.md) | 1.6× | Apache-2.0 |
|  | [Flashzoi](flashzoi/README.md) | 1.8× | Apache-2.0 |
|  | [GPN-Star](gpnstar/README.md) | 3.5× | MIT |
| Protein language models | [ESM C](esmc/README.md) | 1.2× | MIT |
|  | [Profluent-E1](e1/README.md) | 1.6× | [Clickthrough agreement](e1/stock/src/LICENSE) |
|  | [ProGen2](progen2/README.md) | 2.0× | BSD-3-Clause |

\* With a newer version or other settings, the original can be as fast, or faster. We didn't check this for every kit.

These speedups are from September 2026, before this update's bug fixes. They compare each kit's `fast` mode (or `exact`, for Evo 2 and kits without `fast`) with the original code that we started from, at the fastest settings that we knew then, on one H100. Most count only the model's own running time. The kit and the original often ran with larger batches or more recycles than the defaults. Our paper also compares the kits with originals that we patched, some of which are faster.

## Modes

Each kit has up to four modes, and its page shows how to choose one. The default is usually `fast`.

| Mode | What it does |
|---|---|
| `fast` | Usually runs fastest, with small numerical differences. In some kits it also fixes bugs in the original. |
| `exact` | Usually runs faster than the original, and is designed to [match its output](INSTALL.md#reproducing-the-original). On some GPUs, several kits, including ChromBPNet's, run the original instead. |
| `big` | Uses less GPU memory than `fast`, for large inputs, and also has small numerical differences. Very large predictions can be wrong, so inspect them. |
| `off` | Runs without our optimizations |

With an [untested GPU](INSTALL.md#gpus), your own weights or edited model code, [check a few results](INSTALL.md#checking-your-results) first.

## Security considerations

Everything in this repository is research code for trusted users and inputs. See [SECURITY.md](SECURITY.md).

- If you ask for an MSA search, your sequences can go to a public server. Some of the originals' own commands search by default, such as `colabfold_batch` with our kit off.
- Only load weights that you trust, since they can run code.
- On a shared machine, make sure that no other user can write to any file or folder that you use.
- Some runs can open network ports, so use a network that you trust.
- Most kits install a hook that runs whenever Python starts, so give each kit its own environment.

## License

Our code is under the [Apache 2.0 license](LICENSE), except where [NOTICE](NOTICE) says otherwise. Each model's code and weights keep their own licenses, and some restrict how you can use them. This repository includes Profluent-E1, which you receive under its [Clickthrough License Agreement](e1/stock/src/LICENSE) and [Attribution Guidelines](e1/stock/src/ATTRIBUTION).

## Citation

Please cite the models that you use, along with:

> Richard Shuai, Rohil Badkundri, Vincent Fan, Kilian Fatras, Lukas Jarosch and Amir Shanehsazzadeh. [Accelerating open-source biomolecular models with Claude](https://doi.org/10.64898/2026.11.29.770035). bioRxiv, 2026.

## HO HO HO! MERRY CHRISTMASS!
<!-- advisory-L2 -->
