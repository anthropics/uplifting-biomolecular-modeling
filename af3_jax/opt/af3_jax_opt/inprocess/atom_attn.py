"""Replace AlphaFold 3's atom cross-attention core with a fused windowed Pallas kernel.

Follows alphafold3/model/network/diffusion_transformer.py `cross_attention`. Outputs are close to
upstream's but not bitwise identical. Fully padded query subsets are written as zeros, which are
masked out downstream. `adaptive_layernorm` and `adaptive_zero_init` are looked up at call time so
that other rebindings still apply.

In the replacement, the adaptive layer norms of x_q / x_k, the q/k/v/gate projections (names and
shapes, hence the parameters read), the sigmoid gate and the adaptive-zero output are
upstream's code.
"""

import importlib.util
import os
import sys

ENV_SWITCH = "AF3_JAX_ATOM_ATTN"
REBINDS = ("alphafold3.model.network.diffusion_transformer:cross_attention",)
KERNEL_FILE = "af3_jax_atom_attn_pallas.py"
_STATE = {"installed": False, "traced": 0, "sites": {}, "fallback": {}, "stock": None, "kernel": None}


def wanted(environ=os.environ) -> bool:
    return environ.get(ENV_SWITCH, "") == "1"


def _load_kernel():
    if _STATE["kernel"] is None:
        name = "af3_jax_opt.inprocess.af3_jax_atom_attn_pallas"
        mod = sys.modules.get(name)
        if mod is None:
            spec = importlib.util.spec_from_file_location(
                name, os.path.join(os.path.dirname(os.path.abspath(__file__)), KERNEL_FILE)
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        _STATE["kernel"] = mod
    return _STATE["kernel"]


def _site(name) -> str:
    n = str(name)
    if "encoder" in n:
        return "evoformer_encoder" if n.startswith("evoformer") else "diffusion_encoder"
    if "decoder" in n:
        return "diffusion_decoder"
    return "other"


def _make_cross_attention(DT, kmod):
    """Build the replacement `cross_attention`.

    It is upstream's `cross_attention` with its einsum/softmax core replaced by the fused kernel;
    every other line is upstream's.
    """
    import jax
    import jax.numpy as jnp

    hm = DT.hm
    stock = DT.cross_attention

    def cross_attention(
        x_q,
        x_k,
        mask_q,
        mask_k,
        config,
        global_config,
        pair_logits=None,
        single_cond_q=None,
        single_cond_k=None,
        name="",
    ):
        assert len(mask_q.shape) == len(x_q.shape) - 1, f"{mask_q.shape}, {x_q.shape}"
        assert len(mask_k.shape) == len(x_k.shape) - 1, f"{mask_k.shape}, {x_k.shape}"
        assert config.key_dim % config.num_head == 0
        assert config.value_dim % config.num_head == 0
        key_dim = config.key_dim // config.num_head
        value_dim = config.value_dim // config.num_head
        H = config.num_head
        q_shape = tuple(x_q.shape[:-1]) + (H, key_dim)
        k_shape = tuple(x_k.shape[:-1]) + (H, key_dim)
        v_shape = tuple(x_k.shape[:-1]) + (H, value_dim)
        why = kmod.eligible(q_shape, k_shape, v_shape, None if pair_logits is None else tuple(pair_logits.shape))
        if why:  # Fall back to upstream for shapes the kernel can't tile.
            _STATE["fallback"][why] = _STATE["fallback"].get(why, 0) + 1
            return stock(
                x_q,
                x_k,
                mask_q,
                mask_k,
                config,
                global_config,
                pair_logits=pair_logits,
                single_cond_q=single_cond_q,
                single_cond_k=single_cond_k,
                name=name,
            )
        _STATE["traced"] += 1
        site = _site(name)
        _STATE["sites"][site] = _STATE["sites"].get(site, 0) + 1

        x_q = DT.adaptive_layernorm(x_q, single_cond_q, name=f"{name}q")
        x_k = DT.adaptive_layernorm(x_k, single_cond_k, name=f"{name}k")

        q = hm.Linear((H, key_dim), use_bias=True, name=f"{name}q_projection")(x_q)
        k = hm.Linear((H, key_dim), use_bias=False, name=f"{name}k_projection")(x_k)
        v = hm.Linear((H, value_dim), use_bias=False, name=f"{name}v_projection")(x_k)

        # q is [num_subsets, num_queries, H, dim].
        # k and v are [num_subsets, num_keys, H, dim].
        weighted_avg = kmod.atom_attn(
            q, k, v.astype(q.dtype), mask_q, mask_k, pair_logits, scale=float(key_dim) ** -0.5
        )
        weighted_avg = jnp.asarray(weighted_avg, dtype=x_q.dtype)  # [num_subsets, num_queries, H * value_dim]

        gate_logits = hm.Linear(H * value_dim, bias_init=1.0, initializer="zeros", name=f"{name}gating_query")(x_q)
        weighted_avg *= jax.nn.sigmoid(gate_logits)

        return DT.adaptive_zero_init(weighted_avg, x_q.shape[-1], single_cond_q, global_config, name)

    return cross_attention


def install() -> bool:
    """Rebind `cross_attention` to the kernel version. Idempotent."""
    if _STATE["installed"]:
        return True
    from alphafold3.model.network import diffusion_transformer as DT

    kmod = _load_kernel()
    _STATE["stock"] = DT.cross_attention
    DT.cross_attention = _make_cross_attention(DT, kmod)
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if _STATE["installed"]:
        from alphafold3.model.network import diffusion_transformer as DT

        DT.cross_attention = _STATE["stock"]
        _STATE["installed"] = False


def report() -> dict:
    k = _STATE["kernel"]
    return {
        "installed": _STATE["installed"],
        "traced": _STATE["traced"],
        "sites": dict(_STATE["sites"]),
        "fallback": dict(_STATE["fallback"]),
        "cfg": dict(k.DEFAULT_CFG) if k else {},
    }
