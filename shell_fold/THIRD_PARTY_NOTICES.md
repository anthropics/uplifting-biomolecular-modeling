# Third-party notices: `shell_fold/`

This directory runs the models through the kits in `../openfold3/` and `../esmfold2/`, whose notices apply. It carries no weights.
The files in `third_party/` are adapted from these projects. Each names its upstream files, keeps those files' copyright lines, and says what we changed.

| Project | Licence | Copyright | Text |
|---|---|---|---|
| OpenFold3 0.4.1, https://github.com/aqlaboratory/openfold-3 | Apache-2.0 | Copyright 2026 AlQuraishi Laboratory; Copyright 2026 Advanced Micro Devices, Inc.; Copyright 2025 NVIDIA Corporation; Copyright 2021 DeepMind Technologies Limited | `third_party/openfold3/LICENSE` |
| Biohub's fork of `transformers` 4.57.6, as `../esmfold2/STOCK.md` pins it | Apache-2.0 | Copyright 2026 Biohub; Copyright 2018- The Hugging Face team | `third_party/transformers/LICENSE` |
| `esm` 3.3.0, https://github.com/Biohub/esm | MIT | Copyright 2026 Chan Zuckerberg Biohub, Inc. | `third_party/esm/LICENSE.md` |

| File | What it restates |
|---|---|
| `third_party/openfold3/model.py` | for a crop, that model's input, MSA and template features, the forward passes of its trunk, diffusion module and heads, and the bins of its pLDDT and distogram |
| `third_party/transformers/model.py`, `third_party/esm/features.py` | the same, of ESMFold2 in the fork and `esm`, without templates |
| `third_party/transformers/shared.py` | from all three projects, the numbering of a crop's chains, the draw of alignment rows and their profile, and the bins of the models' aligned errors |
| `third_party/openfold3/steps.py` | from OpenFold3 and the fork, the noise schedule and the step of these models' sampler, which is AlphaFold 3's (Abramson et al., Nature 630, 493, 2024) |
| `third_party/openfold3/clashes.py` | the thresholds of OpenFold3's `compute_has_clash` |

`groups.py` and `nets.py` use the lattices of Caspar and Klug (Cold Spring Harb. Symp. Quant. Biol. 27, 1, 1962).
`arms.py` and `extras.py` hold known atoms in place during diffusion, as in inpainting (Song et al., ICLR 2021, arXiv:2011.13456), and `extras.py` varies the
depth of the alignments (del Alamo et al., eLife 11, e75751, 2022).
`joints.py` uses the average product correction of Dunn, Wahl and Gloor (Bioinformatics 24, 333, 2008).
`axes.py` reads a symmetry off predicted oligomers, as SymProFold does (Buhlheller et al., Nat. Commun. 15, 8152, 2024).
`score.py` computes DockQ (Basu and Wallner, PLoS ONE 11, e0161879, 2016), the TM-score (Zhang and Skolnick, Proteins 57, 702, 2004)
and AlphaFold 3's rule for clashing chains.
`align.py` follows the published scheme of TM-align (Zhang and Skolnick, Nucleic Acids Res. 33, 2302, 2005), with the sequence weights of
Henikoff and Henikoff (1994). Templates span chains as in AF_unmasked (Mirabello et al., 2024).

## Data

- The sequences in `example/` are from wwPDB entry 8B0Y (Ni et al., Nat. Commun. 14, 5512, 2023), and `test_set.tsv` describes the wwPDB
  entries named there. `library.tsv` names further entries, which `build.py` downloads. wwPDB data are under CC0 1.0.
- The sequences in `vaults/` are adapted from wwPDB entries 11JB and 40LL, and from UniProt entry A0A085WQF1 (UniProt Consortium,
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). `L05_plus_2` is a construct from [Athukoralage et al.](https://doi.org/10.64898/2026.11.04.764334)
- The use of ESMFold2 and of its outputs is subject to its provider's [Acceptable Use Policy](https://biohub.org/acceptable-use-policy/).

## Installed by the user

`environment/Dockerfile` adds the OpenFold3 kit and these dependencies to the ESMFold2 kit's image:

| Packages | Licence |
|---|---|
| absl-py, awscrt, ml_collections, pdbeccdutils | Apache-2.0 |
| click, memory-profiler | BSD |
| func_timeout | LGPL |
| lmdb | OLDAP-2.8 |
| libXext, libXrender | MIT-style |
