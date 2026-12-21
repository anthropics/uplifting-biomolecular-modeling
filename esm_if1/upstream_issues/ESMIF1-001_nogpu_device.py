"""Make single-chain sampling in `sample_sequences.py --nogpu` run on the CPU.

WHAT UPSTREAM DOES. `sample_seq_singlechain` keeps the model on the CPU under `--nogpu` but passes a
hard-wired `cuda` device to `model.sample`.

EVIDENCE. With `--nogpu`, single-chain sampling raises an error before producing any sequence.

WHAT THE FIX CHANGES. `GVPTransformerModel.sample` is wrapped to use the device of the model's
parameters, whatever the caller passes. The wrapper follows upstream's multichain idiom, l.95 of
`multichain_util.py`.

EXPECTED EFFECT ON OUTPUTS. None for GPU runs without `--nogpu`. With `--nogpu`, single-chain
sampling runs on the CPU instead of raising.
"""

ID = "ESMIF1-001"
WORDS = "model.sample() now uses the same device as the model, so it also works on a CPU"


def apply():
    """Patch `GVPTransformerModel.sample` to sample on the model's own device. Idempotent."""
    from esm.inverse_folding.gvp_transformer import GVPTransformerModel

    if getattr(GVPTransformerModel.sample, "_esmif1_001", False):
        return {"id": ID, "target": "esm.inverse_folding.gvp_transformer.GVPTransformerModel.sample", "applied": True}
    original = GVPTransformerModel.sample

    def sample(self, coords, partial_seq=None, temperature=1.0, confidence=None, device=None):
        return original(
            self,
            coords,
            partial_seq=partial_seq,
            temperature=temperature,
            confidence=confidence,
            device=next(self.parameters()).device,
        )

    sample._esmif1_001 = True
    sample.__wrapped__ = original
    GVPTransformerModel.sample = sample
    return {"id": ID, "target": "esm.inverse_folding.gvp_transformer.GVPTransformerModel.sample", "applied": True}
