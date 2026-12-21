# Pair-bias buffer [L, H, N, Np] for L layers, with the last dimension padded to Np.
#
# Torch is imported inside functions so that importing the package needs only the standard library.

TILE = 64
SKEW_MOD = 512
SKEW = 64


class PairBiasLayoutTooLarge(ValueError):
    """Raised when one layer holds H * N * Np >= 2^31 elements."""


class PairBiasLayoutError(ValueError):
    """Raised for an invalid argument or a source tensor of the wrong shape."""


def padded_np(N, skew=True):
    """Round N up to a multiple of 64. With `skew`, add 64 to multiples of 512."""
    N = int(N)
    if N < 1:
        raise PairBiasLayoutError("padded_np: N must be >= 1 (got %d)" % N)
    np_ = -(-N // TILE) * TILE
    if skew and np_ % SKEW_MOD == 0:
        np_ += SKEW
    return np_


class PairBiasLayout:
    def __init__(self, L, H, N, dtype=None, device=None, skew=True):
        import torch

        self.L, self.H, self.N = int(L), int(H), int(N)
        if self.L < 1 or self.H < 1:
            raise PairBiasLayoutError("PairBiasLayout: L and H must be >= 1 (got L=%d H=%d)" % (self.L, self.H))
        self.Np = padded_np(self.N, skew=skew)
        self.dtype = dtype if dtype is not None else torch.bfloat16
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        per_layer = self.H * self.N * self.Np
        if per_layer >= 2**31:
            raise PairBiasLayoutTooLarge(
                "PairBiasLayout: H * N * Np = %d * %d * %d = %d >= 2^31 elements in one layer is not supported. "
                "Split the heads or shard the rows" % (self.H, self.N, self.Np, per_layer)
            )
        self.buf = torch.zeros((self.L, self.H, self.N, self.Np), dtype=self.dtype, device=self.device)

    def layer_elems(self):
        return self.H * self.N * self.Np

    def nbytes(self):
        return self.L * self.layer_elems() * self.buf.element_size()

    def layer_base_offset(self, l):
        return int(l) * self.layer_elems()

    def _l(self, l):
        l = int(l)
        if not 0 <= l < self.L:
            raise PairBiasLayoutError("PairBiasLayout: layer %d outside [0, %d)" % (l, self.L))
        return l

    def layer(self, l):
        """Return the [H, N, Np] view of layer l.

        Pass per-layer views to kernels so that offsets stay below 2^31.
        """
        return self.buf[self._l(l)]

    def valid(self, l):
        return self.buf[self._l(l)][:, :, : self.N]

    def layers(self, ls):
        l0, l1 = ls
        return self.buf[self._l(l0) : self._l(l1 - 1) + 1]

    def fill_from(self, l, src, heads_last=True):
        """Copy a pair bias into layer l, leaving pad columns untouched."""
        N, H = self.N, self.H
        if heads_last:
            if src.dim() == 4 and src.shape[0] == 1:
                src = src[0]
            if tuple(src.shape) != (N, N, H):
                raise PairBiasLayoutError(
                    "PairBiasLayout.fill_from: heads-last source must be [N, N, H] = %s (got %s)"
                    % ((N, N, H), tuple(src.shape))
                )
            src = src.permute(2, 0, 1)
        elif tuple(src.shape) != (H, N, N):
            raise PairBiasLayoutError(
                "PairBiasLayout.fill_from: source must be [H, N, N] = %s (got %s)" % ((H, N, N), tuple(src.shape))
            )
        self.valid(l).copy_(src)
        return self

    def fill_all_from(self, srcs, heads_last=True):
        n = len(srcs)
        if n != self.L:
            raise PairBiasLayoutError("PairBiasLayout.fill_all_from: got %d sources for %d layers" % (n, self.L))
        for l in range(self.L):
            self.fill_from(l, srcs[l], heads_last=heads_last)
        return self

    def pads_clean(self):
        if self.Np == self.N:
            return True
        return not bool(self.buf[..., self.N :].any())

    def check_finite(self, l=None):
        import torch

        for i in range(self.L) if l is None else [self._l(l)]:
            n_bad = int((~torch.isfinite(self.valid(i))).sum())
            if n_bad:
                raise FloatingPointError("PairBiasLayout: layer %d contains %d non-finite bias values" % (i, n_bad))
        return self

    def __repr__(self):
        return "PairBiasLayout(L=%d, H=%d, N=%d, Np=%d, dtype=%s, device=%s, %.3f GB)" % (
            self.L,
            self.H,
            self.N,
            self.Np,
            str(self.dtype).replace("torch.", ""),
            self.device,
            self.nbytes() / 1e9,
        )
