# Third-party notices — `e1/`

Built with Profluent-E1. Profluent-E1 is licensed under the Profluent-E1 Clickthrough License Agreement (copy: `e1/stock/src/LICENSE`);
recipients of this kit receive Profluent-E1 under that Agreement.

This kit installs and drives Profluent-E1 and adapts code of the third-party components below.
The kit's own code is licensed under the Apache License 2.0 (LICENSE in this directory and at the top of the tree); this file concerns the third-party portions only. Licence texts that
must travel with the adaptations are reproduced verbatim under `third_party_licenses/` or `stock/src/`; the vendored upstream sources under `stock/`
are unmodified and keep their own licence and notice files.

## Profluent-E1 (the model code and, when fetched, the model weights)

- Upstream: https://github.com/Profluent-AI/E1, version 1.0.0, at commit `bfd2620a602248499f3d2583d85a7ecddf0b6e02` (the pin in
  `stock/PINS.json`; carried unmodified as `stock/E1-bfd2620a.tar.gz` and the reading copy `stock/src/`), installed unmodified by every
  route of this kit.
- Licence: Profluent-E1 Clickthrough License Agreement, with the Profluent-E1 Attribution Guidelines. Copies in this tree, exactly as
  released upstream: the Agreement `stock/src/LICENSE`, the notice file `stock/src/NOTICE`, the Attribution Guidelines `stock/src/ATTRIBUTION`
  (the same three files are members of `stock/E1-bfd2620a.tar.gz`). Agreement §4 states that use of the Profluent-E1 Model Code separate
  and apart from Profluent-E1 and the Profluent-E1 Model Weights is subject to the Apache License, Version 2.0
  (https://www.apache.org/licenses/LICENSE-2.0).
- Copyright line, exactly as printed in the upstream `NOTICE`: `Copyright 2025 Profluent Bio Inc.`
- Model weights: not part of this tree or of the images built from it. `./run.sh install --weights DIR` downloads the `E1-150m`, `E1-300m`
  and `E1-600m` weights from https://huggingface.co/Profluent-Bio at the revisions pinned in `stock/PINS.json`; their model cards name the
  same Agreement (`license_name: profluent-e1-clickthrough-license`). Downloading or using Profluent-E1 is acceptance of the Agreement
  (Agreement, preamble).
- Kit files concerned: the kit's modes run the installed upstream package (`E1.tools.score`, `E1Predictor`, `E1Scorer`) with functions of
  `opt/e1_opt/` and `opt/forward/e1_engines/e1/` bound over it at run time; `opt/forward/e1_engines/e1/kits/attn/adapter.py` imports upstream's
  `E1.model.flash_attention_utils` at run time and restates its `_unpad_input`. No upstream file is modified on disk.
- `opt/forward/e1_engines/e1/kits/v0/__init__.py` also restates `_unpad_input`.
- `opt/forward/e1_engines/e1/kits/ew1/patches.py` restates the forward of `E1/modeling.py` and of the layers in `E1/model/`.
- `opt/forward/e1_engines/e1/kits/ew1/kernels.py`, `opt/forward/e1_engines/e1/kits/ew1_i64/kernels.py` and `opt/forward/e1_engines/e1/kits/ew1/tests/test_ew_contract.py` restate element-wise steps of `E1/modeling.py` and `E1/model/`.
- `opt/forward/e1_engines/e1/kits/multiseq/__init__.py` and `opt/forward/e1_engines/e1/tests/test_ra_components_cpu.py` restate parts of `E1/model/flex_attention.py`.
- `opt/forward/e1_engines/e1/kits/tokenmemo/__init__.py` restates part of `prepare_multiseq` in `E1/batch_preparer.py`.
- `opt/forward/e1_engines/e1/kits/kvcache/__init__.py` restates two loops of `E1/dynamic_cache.py`.
- `opt/e1_opt/tests/_stubs.py` mirrors parts of `E1/tools/` and `E1/model/`, for the tests.
- The restated Profluent-E1 code in these files was changed for this kit.
- `opt/forward/e1_engines/e1/kits/boundaries.py` follows the last statements of `_get_unpad_data` in `E1/model/flash_attention_utils.py`, changed for this kit.

## FlashAttention (BSD 3-Clause License) — origin of two adapted pieces

- Upstream: https://github.com/Dao-AILab/flash-attention · Licence: BSD 3-Clause License · Copyright line, exactly as printed in the upstream
  `LICENSE`: `Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.`
- Licence text in this tree: `third_party_licenses/Dao-AILab-flash-attention.LICENSE.txt` (the upstream `LICENSE`, verbatim).
- Upstream Profluent-E1's `E1/model/flash_attention_utils.py` (archive member and `stock/src/E1/model/flash_attention_utils.py`) states in its
  header that it is adapted from `flash_attn/bert_padding.py` of that project and is licensed under the BSD-3-Clause licence; the archive
  carries no copy of that licence text, which is therefore supplied here. The kit imports that module at run time and restates parts of it (above).
- The Triton layer-norm kernel published as `kernels-community/triton-layer-norm` (revision pinned in `stock/PINS.json`, card licence
  `bsd-3-clause`), carried unmodified under `stock/hub_kernel/triton_layer_norm/` with the licence text `stock/hub_kernel/LICENSE`, is that
  project's `layer_norm.py` (file header: `# Copyright (c) 2024, Tri Dao.`). The kit's `add_rmsnorm` Triton kernels in
  `opt/forward/e1_engines/e1/kits/ew1/kernels.py` and `opt/forward/e1_engines/e1/kits/ew1_i64/kernels.py` adapt that kernel's reduction code
  (`_layer_norm_fwd_1pass_kernel` with `IS_RMS_NORM`, `HAS_RESIDUAL`), which `opt/forward/e1_engines/e1/kits/ew1/tests/test_ew_contract.py` quotes; this notice and the licence text above carry the BSD conditions for them.

## PyTorch (BSD 3-Clause License)

- Upstream: https://github.com/pytorch/pytorch · Licence text, with its copyright lines: `third_party_licenses/PyTorch.BSD-3-Clause.txt`.
- `opt/forward/e1_engines/e1/kits/ew1/kernels.py` and `opt/forward/e1_engines/e1/kits/ew1_i64/kernels.py` follow the arithmetic of PyTorch's SiLU, GELU and clamp kernels.

## Example input

`examples/ubiquitin.fasta` holds the sequence of human ubiquitin (PDB entry 1UBQ; wwPDB archive data, CC0 1.0).
`examples/ubiquitin_mutants.fasta` holds point mutants of it.
