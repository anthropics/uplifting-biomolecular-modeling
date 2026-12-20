"""OpenFold3 optimizations that use opt_core kernels and scheduling.

Each mode enables its own set of them. The set for mode `exact` includes `transition_exact` — the
pair-stack SwiGLU transitions after their own LayerNorm as one kernel with upstream's arithmetic
(opt_core's transition kernel `v1`), over `openfold3_opt.of3_transition`.
"""


def bind_rollout_memo():
    """Configure the shared per-rollout sampler cache for OpenFold3 and return it.

    Optimizations that use the cache should call this rather than `configure`, since the cache
    rejects a second, different configuration.
    """
    from opt_core.of3_sampler import rollout_memo

    rollout_memo.configure(
        M_DIFFUSION="openfold3.core.model.structure.diffusion_module",
        SAMPLER_CLASS="SampleDiffusion",
        M_MODEL="openfold3.projects.of3_all_atom.model",
        MODEL_CLASS="OpenFold3",
        PREFIX="[openfold3-opt/rollout_memo]",
    )
    return rollout_memo
