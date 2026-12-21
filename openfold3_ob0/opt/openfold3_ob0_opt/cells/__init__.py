"""OpenFold3 optimizations, mostly built on opt_core."""


def bind_rollout_memo():
    """Configure the shared `rollout_memo` module for OpenFold3's diffusion sampler and model.

    Use this instead of `rollout_memo.configure`, which raises if called again with different values.
    """
    from opt_core.of3_sampler import rollout_memo

    rollout_memo.configure(
        M_DIFFUSION="openfold3.core.model.structure.diffusion_module",
        SAMPLER_CLASS="SampleDiffusion",
        M_MODEL="openfold3.projects.of3_all_atom.model",
        MODEL_CLASS="OpenFold3",
        PREFIX="[openfold3_ob0-opt/rollout_memo]",
    )
    return rollout_memo
