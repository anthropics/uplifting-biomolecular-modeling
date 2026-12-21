"""Version of transformers 4.57.6 generate(do_sample=True) with cheaper bookkeeping.

Float ops and multinomial calls match GenerationMixin._sample +
ProGenForCausalLM.prepare_inputs_for_generation + _update_model_kwargs_for_generation, so tokens
should be bit-identical for the same seed.
"""

import torch

# Generation settings that generate_exact() supports.
SUPPORTED_SETTINGS = {
    "do_sample", "temperature", "top_p", "max_length", "num_return_sequences", "pad_token_id", "top_k", "eos_token_id",
    "bos_token_id", "transformers_version", "_from_model_config",
}


def unsupported(model, context_ids: list, pad_token_id: int):
    """Return why generate_exact() would differ from generate(), or None."""
    import transformers
    from progen2_opt.watch import is_stock
    from transformers.generation import utils

    classes = (
        utils.TemperatureLogitsWarper,
        utils.TopKLogitsWarper,
        utils.TopPLogitsWarper,
        utils.LogitsProcessorList,
        utils.StoppingCriteriaList,
        utils.EosTokenCriteria,
        utils.MaxLengthCriteria,
    )
    methods = ["_sample", "_get_logits_processor"]
    # Check all GenerationMixin methods only on 4.57.6, since other versions may decorate some.
    if transformers.__version__ == "4.57.6":
        methods = [
            name for name in vars(utils.GenerationMixin) if not name.startswith("__") and callable(getattr(model, name))
        ]
    parts = [(utils.GenerationMixin, "_get_logits_processor"), *((model, name) for name in methods)]
    if not all(is_stock(*part) for part in parts) or not all(is_stock(cls, "__call__") for cls in classes):
        return "part of transformers' generate() was replaced"
    settings = model._prepare_generation_config(None, do_sample=True)[0].to_diff_dict()
    if settings.keys() - SUPPORTED_SETTINGS:
        return (
            "these generation settings are not at their defaults: "
            f"{', '.join(sorted(settings.keys() - SUPPORTED_SETTINGS))}"
        )
    if not isinstance(settings.get("eos_token_id"), int):
        return "eos_token_id is not a single number"
    if pad_token_id in context_ids:
        return "the context contains the padding token"
    return None


def warpers_of(model, *, temperature, top_p, top_k=None):
    """Build the warper chain that generate(do_sample=True) uses with num_beams=1.

    Follows transformers 4.57.6 generation/utils.py, the do_sample section of _get_logits_processor.
    """
    from progen2_opt.stock_compat import original_top_p
    from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

    top_k = model.generation_config.top_k if top_k is None else top_k
    chain = []
    if temperature is not None and temperature != 1.0:
        chain.append(TemperatureLogitsWarper(temperature))
    if top_k is not None and top_k != 0:
        chain.append(TopKLogitsWarper(top_k=top_k, min_tokens_to_keep=1))
    if top_p is not None and top_p < 1.0:
        warper = TopPLogitsWarper(top_p=top_p, min_tokens_to_keep=1)
        # Older transformers builds top-p in another method, so generate() keeps the library's filter.
        chain.append(warper if hasattr(model, "_get_logits_warper") else original_top_p(warper))
    return chain


def _skip_topk(warper, vocab):
    """Return True if `warper` is a top-k warper that keeps every token."""
    from transformers import TopKLogitsWarper

    return isinstance(warper, TopKLogitsWarper) and min(warper.top_k, vocab) == vocab


@torch.no_grad()
def generate_exact(
    model,
    input_ids,
    *,
    max_length,
    temperature,
    top_p,
    num_return_sequences,
    pad_token_id,
    eos_token_id=None,
    top_k=None,
):
    """Sample token ids as model.generate(do_sample=True) would."""
    device = input_ids.device
    eos = eos_token_id if eos_token_id is not None else model.generation_config.eos_token_id
    B0, T0 = input_ids.shape
    if T0 >= max_length:
        raise ValueError(
            f"the context has {T0} tokens and max_length is {max_length}; increase max_length, "
            "which includes the context"
        )
    # The attention mask is assumed to be all ones. Expand as in transformers 4.16.2's _expand_inputs_for_generation.
    assert not bool((input_ids == pad_token_id).any()), (
        "the optimized sampler does not support a padding token in the context"
    )
    idx = torch.arange(B0, device=device).view(-1, 1).repeat(1, num_return_sequences).view(-1)
    input_ids = input_ids.index_select(0, idx)
    B = input_ids.shape[0]
    vocab = model.config.vocab_size
    warpers = [
        w for w in warpers_of(model, temperature=temperature, top_p=top_p, top_k=top_k) if not _skip_topk(w, vocab)
    ]
    out = torch.full((B, max_length), pad_token_id, dtype=input_ids.dtype, device=device)
    out[:, :T0] = input_ids
    ones = torch.ones((B, max_length), dtype=torch.long, device=device)
    pos_all = torch.arange(max_length, device=device).unsqueeze(0).expand(B, max_length)
    unfinished = torch.ones(B, dtype=torch.bool, device=device)
    pad_vec = torch.full((B,), pad_token_id, dtype=input_ids.dtype, device=device)
    past = None
    cur = T0
    while True:
        if past is None:
            ids_in = out[:, :cur]
            pos = pos_all[:, :cur]
        else:
            ids_in = out[:, cur - 1 : cur]
            pos = pos_all[:, cur - 1 : cur]
        outputs = model(
            input_ids=ids_in,
            past_key_values=past,
            attention_mask=ones[:, :cur],
            position_ids=pos,
            use_cache=True,
            return_dict=True,
        )
        past = outputs.past_key_values
        scores = outputs.logits[:, -1, :]
        for w in warpers:
            scores = w(None, scores)
        probs = torch.nn.functional.softmax(scores, dim=-1)
        next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        next_tokens = torch.where(unfinished, next_tokens, pad_vec)
        out[:, cur] = next_tokens
        cur += 1
        unfinished &= next_tokens != eos
        # Check for EOS at every step so the output length matches upstream's.
        if cur >= max_length or not bool(unfinished.any()):
            break
    return out[:, :cur]
