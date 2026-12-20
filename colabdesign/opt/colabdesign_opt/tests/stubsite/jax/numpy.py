"""Stub jax.numpy so that BindCraft's colabdesign_utils can be imported."""


def __getattr__(name):
    raise NotImplementedError(
        f"stand-in jax.numpy has no {name}: the loss closures are not evaluated on the stand-in stack"
    )
