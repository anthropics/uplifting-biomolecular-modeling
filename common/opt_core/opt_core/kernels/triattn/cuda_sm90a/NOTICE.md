fpf_triattn_cuda — sm_90a CUDA triangle-attention forward for the Protenix v2 kit.

PROVENANCE. csrc/triattn_mw.cu and csrc/mw_ptx.h: written in this repository by the fpf_triattn_cuda authors (kernel lineage: the
repository's sm_90 triangle-attention kernel), then adapted for this kit (S cap removed —
per-row mask tables in global memory —, kit-shaped Python op, prebuilt loader with a load-time bitwise check). __init__.py, build_prebuilt.py:
written by the same authors for this kit. prebuilt/<stack key>/*: built by build_prebuilt.py from exactly the csrc/ files whose sha256 the
manifest records.

NOTICE. The op follows the cuEquivariance `triangle_attention`
calling convention so it can stand in for it; cuEquivariance is not linked.
Licence: the package licence (common/opt_core/LICENSE); third-party components of the package and their licence texts are listed in
common/opt_core/THIRD_PARTY_NOTICES.md.
