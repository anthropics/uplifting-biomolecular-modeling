"""Save and load featurized Boltz-2 inputs as npz to keep `ref_pos` fixed across processes."""

import hashlib, numpy as np


def save_features(features: dict, path: str) -> str:
    np.savez(path, **{k: np.asarray(v) for k, v in features.items()})
    return hashlib.sha256(open(path if path.endswith(".npz") else path + ".npz", "rb").read()).hexdigest()


def load_features(path: str, expected_sha256: str | None = None):
    import jax.numpy as jnp

    if expected_sha256 is not None:
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
        assert got == expected_sha256, f"frozen feature sha256 mismatch: {got} != {expected_sha256}"
    z = np.load(path)
    return {k: jnp.array(z[k]) for k in z.files}
