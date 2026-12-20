"""Run the Chai-1 MSA module without its trailing fully masked MSA rows.

Row counts are rounded up to the module's chunk sizes. With `selftest`, the first call for each
shape is compared with a run on all rows. If the outputs aren't identical, that shape falls back to
using all rows.
"""

import os
import sys
import torch

__all__ = ["MsaPad", "new_ledger", "NAME", "STRATEGY"]
__version__ = "1"
NAME = "msa_pad"
STRATEGY = "LOCAL.chai1.msa_pad"
TAG = "[chai1-opt]"


def _round_up(n: int, block: int) -> int:
    return ((int(n) + block - 1) // block) * block


def new_ledger(expected=("no_tail",)):
    """Create call and fallback counters for this optimization."""
    from opt_core.counters import Ledger

    class MsaPadLedger(Ledger):
        def gate(self, name=None, *, require_served=False):
            return Ledger.gate(self, name, require_served=require_served)

    return MsaPadLedger(STRATEGY, impl=f"chai1_eager.msa_kernels@{__version__}", origin="kit", expected=tuple(expected))


class MsaPad:
    """Hook for `trunk.CFG['msa_impl']` that skips trailing MSA padding rows."""

    def __init__(self, TR, ledger, selftest: bool = True):
        self.TR, self.ledger, self.selftest = TR, ledger, bool(selftest)
        self.block_opm = int(TR.OuterProductMean.CH)
        self.block_mod = int(TR.MSAPairWeightedAveraging.CH)
        assert self.block_mod % self.block_opm == 0, (self.block_mod, self.block_opm)
        self.classes = {}  # Self-test status for each shape and dtype.
        self._mask_ref = None  # Most recent mask and its unpadded row count.
        self.calls = {"served": 0, "no_tail": 0, "not_bitwise": 0, "selftests": 0}

    chai1_opt_lever = NAME

    def describe(self) -> dict:
        return {
            "impl": f"chai1_eager.msa_kernels@{__version__}",
            "block_opm": self.block_opm,
            "block_mod": self.block_mod,
            "selftest": self.selftest,
            "classes": {f"S{k[0]}->{k[1]}/{k[2]}@N{k[3]}": v for k, v in self.classes.items()},
        }

    def _s_eff(self, mask) -> int:
        ref = self._mask_ref
        if ref is not None and ref[0] is mask:
            return ref[1]
        rows = mask.any(-1)
        if rows.dim() > 1:
            rows = rows.any(0)
        idx = rows.nonzero()
        s_eff = int(idx.max().item()) + 1 if idx.numel() else 0
        self._mask_ref = (mask, s_eff)
        return s_eff

    def __call__(self, mod, s, z, msa_input_feats, msa_mask, pair_mask):
        if (
            msa_input_feats is None
            or msa_mask is None
            or msa_input_feats.dim() != 4
            or msa_mask.dim() != 3
            or tuple(msa_input_feats.shape[:3]) != tuple(msa_mask.shape)
        ):
            self.ledger.fallback("no_tail")
            self.calls["no_tail"] += 1
            return NotImplemented
        S, N = int(msa_input_feats.shape[1]), int(pair_mask.shape[1])
        s_eff = self._s_eff(msa_mask)
        # With `as_traced`, keep at least one masked row, since a matmul's last rows can round differently.
        s_mod = min(S, max(self.block_mod, _round_up(s_eff + self.TR.CFG["as_traced"], self.block_mod)))
        s_opm = min(S, max(self.block_opm, _round_up(s_eff, self.block_opm)))
        if s_mod >= S and s_opm >= S:
            self.ledger.fallback("no_tail")
            self.calls["no_tail"] += 1
            return NotImplemented
        key = (S, s_mod, s_opm, N, str(msa_input_feats.dtype))
        state = self.classes.get(key)
        if state == "differs":
            self.ledger.fallback("not_bitwise")
            self.calls["not_bitwise"] += 1
            return NotImplemented
        cut = lambda: mod.forward_rows(
            s, z, msa_input_feats[:, :s_mod], msa_mask[:, :s_mod], pair_mask, s_opm=(s_opm if s_opm < s_mod else None)
        )
        shape = f"S{S}->{s_mod}/{s_opm}@N{N}"
        if state is None and self.selftest:
            self.calls["selftests"] += 1
            # Move the reference to the host so the self-test needs no more GPU memory than the full module.
            z_ref = mod.forward_rows(s, z, msa_input_feats, msa_mask, pair_mask)
            ref_host = z_ref.to("cpu")
            dev = z_ref.device
            del z_ref
            z_new = cut()
            ok = bool(torch.equal(z_new.to("cpu"), ref_host))
            if not ok and ref_host.isnan().any():  # NaN never compares equal, so test again on a later call.
                return z_new.copy_(ref_host)
            self.classes[key] = "pass" if ok else "differs"
            if not ok or os.environ.get("MODEL_OPT_VERBOSE") == "1":
                sys.stderr.write(
                    f"{TAG} MSA_PAD class S={S} s_eff={s_eff} rows_module={s_mod} rows_opm={s_opm} N={N} "
                    f"selftest={'pass' if ok else 'DIFFERS'} (full vs row-trimmed MSA module output, "
                    "compared with torch.equal)\n"
                )
            sys.stderr.flush()
            if not ok:
                self.ledger.fallback("not_bitwise")
                self.calls["not_bitwise"] += 1
                del z_new
                return ref_host.to(dev)
            del ref_host
            self.ledger.serve(shape)
            self.calls["served"] += 1
            return z_new
        z_new = cut()
        if state is None:
            self.classes[key] = "unchecked"
        self.ledger.serve(shape)
        self.calls["served"] += 1
        return z_new
