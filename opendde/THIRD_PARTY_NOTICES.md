# Third-party notices — `opendde` kit

The kit's own code is licensed under the Apache License 2.0 (LICENSE in this directory and at the top of the tree); this file concerns the
third-party portions only.

This kit carries OpenDDE 1.1.1 unmodified under `stock/` (the upstream wheel, sdist and source snapshot; upstream's `LICENSE` travels inside it as
`stock/src/LICENSE`) and adds an optimisation add-on under `opt/`. The add-on files listed below restate or adapt third-party code, and one
third-party extension is shipped in binary form together with its modified source file. The kit ships no model weights (`./run.sh install --weights DIR` fetches them through upstream's own
downloader). Verbatim licence texts are under `third_party_licenses/`.

## OpenDDE

- Component: OpenDDE 1.1.1 — https://github.com/aurekaresearch/OpenDDE (tag `v1.1.1`, commit `ddfa1df8aff1babf1fddac4247b7d2351bd0ce9f`; PyPI `opendde` 1.1.1).
- Licence: Apache License, Version 2.0 (`stock/src/pyproject.toml`: `license = "Apache-2.0"`). The upstream `LICENSE` file carries no filled-in copyright
  line; the upstream source headers read "Copyright (c) 2026 Aureka AI Research" and, in files OpenDDE itself derives from other Apache-2.0 projects,
  "Copyright 2024 ByteDance and/or its affiliates." (Protenix), "Copyright 2021 AlQuraishi Laboratory" and "Copyright 2021- HPC-AI Technology Inc.",
  exactly as printed there. Two of its tests (`stock/src/tests/test_installation.py`, `test_triton_compatibility.py`) read
  "Copyright 2025 Shad Nygren, Virtual Hipster Corporation".
- Verbatim licence text: `third_party_licenses/OpenDDE.Apache-2.0.txt` (the same bytes as `stock/src/LICENSE`).
- Kit files that restate or adapt OpenDDE code (each says so in its own text, naming the upstream function or file; OpenDDE's files themselves are not edited):
  - `opt/forward/fast_inference/levers/OFFLOAD/odde_offload_trunk.py` — the Pairformer / MSA-module block, trunk, template-embedder, confidence-head and distogram bodies of the 1.1.1 wheel with tensor
    residency changed; `opt/forward/fast_inference/levers/OFFLOAD/odde_offload.py` — the triangle-multiplication inference forward and
    `OpenDDE.expand_to_structural_tokens`, host-resident, with the further bodies that its text names.
  - `opt/opendde_opt/tp_struct.py` — the statements of `OpenDDE.expand_to_structural_tokens` before and after the expander call, for the row-sharded line;
    `opt/opendde_opt/tests/test_tp_struct_cpu.py` restates the same statements as the test's reference.
  - `opt/opendde_opt/tp.py`, `tp_diffusion.py`, `tp_kernels.py` and `tp_feats.py` — statements of the trunk, the heads, the diffusion module
    (`opendde/model/`) and the template features (`opendde/data/template/`), for the same line; `opt/opendde_opt/tests/_tp_stub_engine.py` and
    `test_tp_diffusion_cpu.py` restate the model's statements as the tests' reference.
  - `opt/opendde_opt/chunklift.py` — `_get_dynamic_chunk_size`'s threshold table and `_bound_pairformer_chunk_size`;
    `opt/opendde_opt/tests/test_chunklift.py` restates the same two functions as the test's reference.
  - `opt/forward/fast_inference/levers/XL/odde_xl.py` — keeps the stock chunk-layer body in the un-chunked regime and restates the prologue (mask-bias)
    statements of `TriangleAttention.forward` (`opendde/model/triangular/triangular.py`, whose header also reads "Copyright 2021 AlQuraishi Laboratory"); `opt/forward/fast_inference/levers/PAIR_KERNELS/odde_arm_t/__init__.py`
    (`make_castonce_ta_forward`) restates the body of the same `TriangleAttention.forward` with the LayerNorm output cast to bf16 once, and
    (`make_zt_block_forward`) the inference branch of `PairformerBlock` (`opendde/model/modules/pairformer.py`).
  - `opt/forward/fast_inference/levers/SAMPLER/third_party/opendde_fpf_ditfast/dit_fast.py` and `opt/forward/fast_inference/levers/DITFAST/tools/odde_addon.py`
    — a few statements of `AttentionPairBias.standard_multihead_attention` (pair-bias construction) from `opendde/model/modules/transformer.py`.
  - `opt/opendde_opt/templates.py` — one regular expression from `opendde/data/template/template_featurizer.py`.
  - `opt/forward/fast_inference/levers/SAMPLER/odde_apb_bind.py` — the projections around `Attention`'s kernel call (`opendde/model/modules/primitives.py`).
  - `opt/opendde_opt/structoksync.py` — the role-pair loop of `StructuralTokenExpander` (`opendde/model/modules/structural_tokens.py`).
  - `opt/opendde_opt/tmpldedup.py` and `opt/opendde_opt/tests/test_tmpldedup.py` — the body of `TemplateEmbedder.forward`
    (`opendde/model/modules/pairformer.py`).
  - `opt/opendde_opt/writer_overlap.py` and `opt/opendde_opt/tests/test_writer_overlap.py` — `save_json` (`opendde/utils/file_io.py`).
  - `opt/opendde_opt/tests/test_zprephoist.py` and `test_precision_words.py` — `permute_final_dims` (`opendde/model/utils.py`) and
    `update_inference_configs` (`runner/inference.py`).
  - `opt/opendde_opt/prefetch.py` — the rules of `runner/inference.py` for seeds, and of `opendde/data/inference/json_parser.py` for ligands, in two counters.
  - `opt/opendde_opt/frozen.py` — the rule by which `runner/msa_search.py` finds a chain's MSA files.
  - `opt/opendde_opt/warm.py` — the example input of upstream's `README.md`.
  - `opt/opendde_opt/endoxygen.py` — the search for chain ends in `_repair_terminal_oxt_coordinates` (`opendde/data/utils.py`).
  These files are modified works of the OpenDDE statements they name, distributed under the Apache License, Version 2.0.
- Further files that restate OpenDDE code, under the same licence:
  - `opt/opendde_opt/search.py` — how `runner/batch_inference.py` checks the seeds and the input.
  - `opt/opendde_opt/tp.py` — how `InferenceRunner.init_basics` names its folders (`runner/inference.py`).
  - `opt/opendde_opt/bondmask.py`, with `lazymask.py` — how `get_mask_features` builds `bond_mask` (`opendde/data/core/featurizer.py`).

## Prebuilt binary and its modified source — OpenDDE fused LayerNorm extension

- Files: `opt/forward/fast_inference/levers/LNSTREAM/prebuilt/torch2.7.1-cu126-cp311-cxx11abi1/fast_layer_norm_cuda_v2_cs.so` (compiled for sm_80 and sm_90;
  `manifest.json` and `SHA256SUMS` beside it describe and pin it) and `opt/forward/fast_inference/levers/LNSTREAM/src/layer_norm_cuda_kernel.cu` (the one
  modified source file, as compiled but for its change note and two blank lines). `opt/forward/fast_inference/levers/LNSTREAM/NOTICE` repeats this section beside them.
- Built from OpenDDE's own extension sources `opendde/model/layer_norm/kernel/` (in this tree: `stock/src/opendde/model/layer_norm/kernel/`) against
  PyTorch's C++ extension headers and the CUDA toolkit: `layer_norm_cuda.cpp`, `compat.h` and `type_shim.h` are compiled unmodified;
  `layer_norm_cuda_kernel.cu` is compiled with one change made by this kit — each of its 25 kernel-launch statements that name no CUDA stream is given
  the current stream (`<<<grid, block>>>` becomes `<<<grid, block, 0, at::cuda::getCurrentCUDAStream().stream()>>>`); device code, every other
  statement and the file's own notices are unchanged. `opt/opendde_opt/lnstream.py` (`to_current_stream`) makes the change,
  `python -m opendde_opt.lnstream prebuild` rebuilds the binary, and `opt/forward/fast_inference/levers/LNSTREAM/README.md` says when the binary is used.
- Licence of the four source files: Apache License, Version 2.0 (text: `third_party_licenses/OpenDDE.Apache-2.0.txt`). Their notices read, exactly as
  printed there: "Copyright 2024 ByteDance and/or its affiliates.", "Copyright 2020 The OneFlow Authors." and "Copyright 2021- HPC-AI Technology Inc."
  (`layer_norm_cuda_kernel.cu`); "Copyright 2021- HPC-AI Technology Inc." (`layer_norm_cuda.cpp`); "modified from
  https://github.com/NVIDIA/apex/blob/master/csrc/compat.h" and "modified from https://github.com/NVIDIA/apex", each followed by "Copyright 2021- HPC-AI
  Technology Inc." (`compat.h`, `type_shim.h`).
- NVIDIA apex portions: `compat.h` and `type_shim.h` are modified copies of NVIDIA apex files (https://github.com/NVIDIA/apex), as their headers state,
  and are compiled into the binary; the apex revision they were taken from is not recorded upstream. apex is distributed under the BSD 3-Clause
  licence — text: `third_party_licenses/NVIDIA-apex.BSD-3-Clause.txt`, and a second copy beside the binary,
  `opt/forward/fast_inference/levers/LNSTREAM/NVIDIA-apex.BSD-3-Clause.txt`; the upstream `LICENSE` prints no copyright line at its top (it opens
  "All rights reserved."). Its conditions and disclaimer apply to those portions of the source and of the binary.
- The binary also holds code compiled from the headers of PyTorch (https://github.com/pytorch/pytorch; "Copyright (c) 2016- Facebook, Inc (Adam Paszke)" and others)
  and pybind11 (https://github.com/pybind/pybind11; "Copyright (c) 2016 Wenzel Jakob"). Both are under the BSD 3-Clause licence — texts:
  `third_party_licenses/PyTorch.BSD-3-Clause.txt` and `third_party_licenses/pybind11.BSD-3-Clause.txt`.

## Licence and notice files inside the add-on directories

- `opt/forward/fast_inference/levers/ACCEL/NOTICE`, `levers/PAIR_KERNELS/NOTICE`, `levers/SAMPLER/NOTICE`, `levers/XL/NOTICE` and `levers/LNSTREAM/NOTICE` describe
  their directory's own files: the original code (Apache-2.0, the holder named in this kit's `LICENSE`), the portions derived from Protenix
  (Apache-2.0, ByteDance) through OpenDDE where a directory has any — `levers/PAIR_KERNELS` (the `TriangleAttention.forward` body restated by `odde_arm_t`; the pair
  `Transition` arithmetic followed by `third_party/fpf_transition_odde`), `levers/SAMPLER` (the `AttentionPairBias` statements and the
  DiffusionTransformer / AtomTransformer / DiffusionConditioning arithmetic re-implemented by `third_party/opendde_fpf_ditfast`), `levers/XL` (the
  `TriangleAttention.forward` prologue); `levers/ACCEL` restates a few lines of `_attention` — and the third-party software each calls.
- `opt/forward/fast_inference/levers/ACCEL/LICENSE`, `levers/PAIR_KERNELS/LICENSE`, `levers/SAMPLER/LICENSE`, `levers/XL/LICENSE` reproduce the Apache License,
  Version 2.0 text as distributed with Protenix (appendix line "Copyright 2024 ByteDance and/or its affiliates."), the project OpenDDE derives from: the
  licence of the derived portions named above and of the OpenDDE and Protenix functions these add-ons wrap at run time. They are not a separate grant
  over the original code, whose licence is this kit's `LICENSE`.
- `opt/forward/fast_inference/levers/SAMPLER/third_party/opendde_fpf_ditfast/NOTICE` is the notice of the shared core's fused row-kernel package
  (`opt_core.kernels.apb.ditfast` in `../common/opt_core`; part of this release, Apache License 2.0), carried byte-identical with the core's
  copy; it names no kit. For this directory the facts are the `levers/SAMPLER/NOTICE` entry and the OpenDDE list above:
  `dit_fast.py` restates the few OpenDDE statements it names, the fused schedules re-implement the arithmetic of OpenDDE's diffusion-transformer
  blocks on the model's own weights, and the row kernels it launches live in the shared core.

## Example inputs carried with upstream

- `stock/src/examples/` is OpenDDE's own `examples/` directory at the pin, less its subfolders, the files unmodified: `2lwu.cif` and `7pzb.pdb` are the wwPDB entries 2LWU and 7PZB
  (wwPDB archive data, CC0 1.0; upstream ships them as template / input examples); `prot.fasta`, `dimer.fasta`, `example.json`,
  `example_without_msa.json`, `input.json`, `protein_200.json` and `foldcp_demo_placeholder.json` are upstream's example sequences and job files
  (distributed with the repository under its Apache-2.0 licence; `protein_200.json` names itself synthetic).
  The wheel and sdist under `stock/` carry no example or data files besides `opendde/config/model_manifest.json` (upstream's model catalogue).
  The kit adds no structure, sequence or alignment files of its own.

## Called at run time

PyTorch (BSD-3-Clause), Triton (MIT), NVIDIA cuEquivariance and the CUDA runtime (NVIDIA licences, as installed), RDKit and Biotite (as installed by
`environment/`), under their own licences as installed.
