# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fill OpenFold3's first template slot from a thread.py table, including inter-chain pairs."""

import numpy as np

from third_party.openfold3.template_features import features

FIRST_SLOT = {}


def install(path):
    """Patch the template embedder to use the table saved at `path`."""
    from openfold3.core.model.latent.template_module import TemplateEmbedderAllAtom

    stock_forward = TemplateEmbedderAllAtom.forward

    def forward(self, batch, **others):
        if not FIRST_SLOT:
            FIRST_SLOT.update({name: x.to(batch[name]) for name, x in features(np.load(path)).items()})
        # The embedder masks inter-chain pairs, so mark all tokens as one chain.
        filled = dict(batch, asym_id=batch["asym_id"].clone().fill_(1))
        for name, x in FIRST_SLOT.items():
            filled[name] = batch[name].clone()
            filled[name].select(-1 - x.dim(), 0).copy_(x)
        return stock_forward(self, batch=filled, **others)

    TemplateEmbedderAllAtom.forward = forward
