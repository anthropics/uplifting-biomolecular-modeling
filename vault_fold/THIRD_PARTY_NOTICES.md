# Third-party notices: `vault_fold/`

This directory carries no weights. `fold.py` calls the model's kit, whose notices apply.
The files in `src/third_party/` are adapted from these projects. Each names its upstream files, keeps the project's notice, and says what we changed.

| Project | Licence | Copyright | Text |
|---|---|---|---|
| cctbx, https://github.com/cctbx/cctbx_project | BSD-3-Clause-LBNL | Copyright (c) 2006, The Regents of the University of California, through Lawrence Berkeley National Laboratory | `src/third_party/cctbx/LICENSE_2_0.txt`, `COPYRIGHT_2_0.txt` (from `mmtbx/` in version 2025.11) |
| TM-align | its own permission notice | none stated | `src/third_party/tmalign/LICENSE` (from version 20190822) |

| File | What it restates |
|---|---|
| `src/third_party/cctbx/validation.py` | MolProbity's ideal CB geometry (Lovell et al., Proteins 50, 437, 2003), and its Ramachandran classes and cutoffs (Williams et al., 2018) |
| `src/third_party/tmalign/align.py` | TM-align's score, distance cutoffs and search from fragments (Zhang and Skolnick, 2005) |

`src/vault_shell/hand.py` uses TM-align's published helix distances (Zhang and Skolnick, Nucleic Acids Res. 33, 2302, 2005).
`src/vault_shell/relax_geometry.py` holds the ideal geometry of Engh and Huber (International Tables for Crystallography F, 382, 2001)
and MolProbity's other cutoffs for outliers (Williams et al., Protein Sci. 27, 293, 2018).

## Data

- `data/11JB_ca.cif` is an excerpt of wwPDB entry 11JB (Osinski et al., bioRxiv, 2026, https://doi.org/10.64898/2026.05.01.722283), and
  `data/human.fasta` is that entry's sequence. wwPDB data are under CC0 1.0.
- `data/prokaryotic.fasta` has the sequences of wwPDB entry 40LL and UniProt entry A0A085WQF1 (UniProt Consortium,
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- `tests/human_pairs.cif.gz` holds predictions made for this work with OpenBind-0.

## Installed by the user

| Packages | Licence |
|---|---|
| numpy, scipy | BSD-3-Clause |
| gemmi | MPL-2.0 |
| OpenMM, for `relax.py` | MIT; its GPU platforms are LGPL |
| the CUDA libraries that OpenMM installs | NVIDIA's terms |
| the Top8000 Ramachandran grids (https://github.com/rlabduke/reference_data), for `relax.py` | CC BY 4.0 |
