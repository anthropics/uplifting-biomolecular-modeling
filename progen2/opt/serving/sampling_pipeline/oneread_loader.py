"""Load a ProGen2 model with one memory-mapped read of its checkpoint.

This is upstream's create_model() with the redundant work removed. The loaded tensors are unchanged.
"""

import torch
from progen2_opt import stock_compat


def create_model_oneread(ckpt: str, fp16: bool = True):
    from models.progen.modeling_progen import ProGenForCausalLM
    from models.progen.configuration_progen import ProGenConfig

    config = ProGenConfig.from_pretrained(ckpt)
    default_dtype = torch.float16 if fp16 else torch.float32
    prev = torch.get_default_dtype()
    torch.set_default_dtype(default_dtype)
    try:
        with torch.device("meta"):
            model = ProGenForCausalLM(config)
    finally:
        torch.set_default_dtype(prev)
    sd = stock_compat.read_weights(ckpt)
    # scale_attn is not in the checkpoint, so recompute it as in modeling_progen.py L83. To match
    # upstream, its dtype follows the `fp16` flag, not the stored weights.
    torch.set_default_dtype(default_dtype)
    try:
        for block in model.transformer.h:
            block.attn.scale_attn = torch.sqrt(torch.tensor(block.attn.head_dim, dtype=torch.float32)).to(
                torch.get_default_dtype()
            )
    finally:
        torch.set_default_dtype(prev)
    missing, unexpected = [], []
    names = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    for k, v in sd.items():
        if k not in names:
            unexpected.append(k)
            continue
        mod_name, _, leaf = k.rpartition(".")
        sub = model.get_submodule(mod_name)
        if v.shape != getattr(sub, leaf).shape:
            raise RuntimeError(
                f"size mismatch for {k}: the checkpoint has {list(v.shape)}, but config.json implies "
                f"{list(getattr(sub, leaf).shape)}"
            )
        if leaf in sub._parameters:
            # Like upstream, keep the stored dtype if `fp16` is set, else cast to fp32.
            sub._parameters[leaf] = torch.nn.Parameter(v if fp16 else v.to(sub._parameters[leaf].dtype))
        else:
            sub._buffers[leaf] = v if fp16 else v.to(sub._buffers[leaf].dtype)
    for n in names:
        if n not in sd:
            missing.append(n)
    if unexpected and not all(n in sd for n, _ in model.named_parameters()):
        raise RuntimeError(
            f"the checkpoint's tensors do not match the model: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    if missing or unexpected:
        return None  # Upstream's loader handles this checkpoint instead.
    vars(model.generation_config).update(stock_compat.saved_settings(ckpt)[0])
    model.eval()
    return model
