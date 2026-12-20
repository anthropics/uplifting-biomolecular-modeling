# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Slower forward for models whose activations may exceed fp32 range."""

import numpy as np
import torch

from .kernels import K1BPNetV3, conv_dot, exact_counts, head_serial, logsumexp_tf

LIMIT = 1e33  # Activation bound below fp32 max, leaving headroom for the counts head's sum.


@np.errstate(all="ignore")
def is_possible(net):
    def largest(layer, inputs):
        weights, bias = (np.abs(part.detach().cpu().numpy()) for part in (layer.weight, layer.bias))
        return (np.atleast_3d(weights).sum(2) * np.maximum(inputs, 1)).sum(1) + bias

    bound = largest(net.iconv, 1)
    for conv in net.rconvs:
        bound += largest(conv, bound)
    return not (np.append(bound, largest(net.linear, bound)) < LIMIT).all()


class SubModel(K1BPNetV3):
    """Model that uses torch ReLU and residual adds, so NaNs propagate as in upstream."""

    def forward(self, x):
        h = conv_dot(x, self.iwt, self.ib, self.iK, relu=False).relu_()
        for weights, bias, dilation in zip(self.rwt, self.rb, self.dils):
            h = conv_dot(h, weights, bias, 3, dil=dilation, relu=False).relu_().add_(h[:, :, dilation:-dilation])
        profile = head_serial(h, self.fw_flat, self.fb1, self.fK)
        margin = (profile.shape[1] - self.out_len) // 2
        return profile[:, margin : margin + self.out_len], exact_counts(h, self.linear, self.counts_form)


def logsumexp(a, b):
    """Compute the logsumexp of `a` and `b`, handling infinite inputs as upstream does."""
    larger = torch.maximum(a, b)
    return torch.where(larger.isinf(), larger, logsumexp_tf(a, b))
