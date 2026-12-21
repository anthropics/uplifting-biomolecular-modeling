"""Weight and bias names expected by the fused triangle multiplication kernels."""

__all__ = ["WEIGHT_KEYS", "BIAS_KEYS"]

WEIGHT_KEYS = ("ln_in_w", "ln_in_b", "w_ag", "w_ap", "w_bg", "w_bp", "ln_out_w", "ln_out_b", "w_o", "w_og")
BIAS_KEYS = ("b_ag", "b_ap", "b_bg", "b_bp", "b_o", "b_og")


def random_weights(weights, device):
    """Return random weights of the same shapes for a self-test, since some real layers output only zeros."""
    import torch

    random = torch.Generator(device).manual_seed(1)
    return {
        k: torch.randn(v.shape, generator=random, device=device) / 16 + k.endswith("_w")
        for k, v in weights.items()
        if v is not None
    }
