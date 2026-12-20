# Third-party notices: `capsid_fold/`

This directory lays itself over the models' code in memory, at run time. It carries no weights.
The files in `src/third_party/` are adapted from these projects. Each names its upstream files, keeps those files' copyright lines, and says what we changed.

| Project | Licence | Copyright | Text |
|---|---|---|---|
| OpenFold3 0.4.1 and 0.5.0, https://github.com/aqlaboratory/openfold-3, as `../openfold3/STOCK.md` and `../openfold3_ob0/STOCK.md` pin them | Apache-2.0 | Copyright 2026 AlQuraishi Laboratory; Copyright 2026 Advanced Micro Devices, Inc.; Copyright 2025 NVIDIA Corporation; Copyright 2021 DeepMind Technologies Limited | `src/third_party/openfold3/LICENSE` |
| Biohub's fork of `transformers` 4.57.6, as `../esmfold2/STOCK.md` pins it | Apache-2.0 | Copyright 2026 Biohub; Copyright 2018- The Hugging Face team | `src/third_party/transformers/LICENSE` |

| File | What it restates |
|---|---|
| `src/third_party/openfold3/window_steps.py` | the denoiser call and the step of OpenFold3's `SampleDiffusion.forward` (`openfold3/core/model/structure/diffusion_module.py`) |
| `src/third_party/openfold3/template_table.py`, `template_features.py` | the atoms, residue order, distance bins and masks of OpenFold3's template features (`featurization/template.py` under `openfold3/core/data/primitives/` and `pipelines/`) |
| `src/third_party/transformers/window_steps.py` | parts of the fork's `DiffusionStructureHead.sample` (`models/esmfold2/modeling_esmfold2_common.py`) |
| `src/third_party/openfold3/trunk.py` | OpenFold3's input pipeline, trunk pass and template embedder |
| `src/third_party/openfold3/fast_steps.py`, `shell_steps.py` | the noise schedule and the step of OpenFold3's sampler |
| `src/third_party/openfold3/denoiser.py` | the loading of OpenFold3, and the forward pass of its diffusion module, with its conditioning, atom encoder and relative positions |
| `src/third_party/openfold3/partner_template.py` | OpenFold3's template features and template embedder |
| `src/third_party/openfold3/clashes.py` | the thresholds of OpenFold3's `compute_has_clash` |

The samplers start chains at preset positions, following the idea of the "big bang" initialization (Schweke et al., Cell 187, 999, 2024).
`score/score_shell.py` computes DockQ (Basu and Wallner, PLoS ONE 11, e0161879, 2016), the TM-score (Zhang and Skolnick, Proteins 57, 702, 2004)
and AlphaFold 3's rule for clashing chains (Abramson et al., Nature 630, 493, 2024).

## Data

- `score/1LP3_minimal.cif` is an excerpt of wwPDB entry 1LP3 (Xie et al., Proc. Natl. Acad. Sci. USA 99, 10405, 2002), and the
  sequences in `data/capsids.tsv` and `shells/targets/*.json` are from the wwPDB entries named there. wwPDB data are under CC0 1.0.
- `shells/targets/*.a3m` hold sequences of UniProtKB and UniParc release 2026_03, which we selected, cut and aligned. Copyright The
  UniProt Consortium (doi:10.1093/nar/gkae1010), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- `src/capsid_template/thread.py` holds the BLOSUM62 matrix (Henikoff and Henikoff, Proc. Natl. Acad. Sci. USA 89, 10915, 1992).
- All other structures, templates and sites are predictions made for this work, or derive from them. The use of ESMFold2
  and of its outputs is subject to its provider's [Acceptable Use Policy](https://biohub.org/acceptable-use-policy/).

## Installed by the user

Folding uses the environment and the weights of the model's kit, whose notices apply. Scoring installs these packages from PyPI, at
the versions in `score/requirements.lock`:

| Packages | Licence |
|---|---|
| numpy, scipy | BSD-3-Clause |
| biopython | Biopython License Agreement |
| gemmi | MPL-2.0 |
