# Proteina-Complexa: what the kit changes

In `exact`, `fast` and `big`, the kit replaces these parts of Proteina-Complexa at run time, and edits none of its files. The [third-party notices](THIRD_PARTY_NOTICES.md) say which of our functions follow which original code.

| Original code | What our version does |
|---|---|
| `bin_and_one_hot` | Builds one-hot features directly in float32 |
| `ConcatPairFeaturesFactory.forward` | Computes a protein target's pair features once per sampling loop, and assembles the pair tensor by copying blocks if all binders in the batch have the same length |
| `full_simulation`, `simulation_step`, `vf_to_score` and `score_to_vf` | Reads the time step on the CPU instead of waiting for the GPU |
| `PairBiasAttention.forward` | Computes the pair biases for all layers at once (`fast`), or in blocks of rows (`big`) |
| `PairBiasAttention._attn` | Uses PyTorch's scaled dot product attention (`fast`) |

These modes also print a warning if a reward model fails.
