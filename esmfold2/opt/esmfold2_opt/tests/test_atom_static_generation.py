"""Test that `_fused_fold_state` registers its static buffers again after a mid-fold reset."""

import os, sys, unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.normpath(os.path.join(HERE, "..", "..", "forward", "fast_inference", "driver"))
A = None


def setUpModule():
    global A
    import importlib.util

    spec = importlib.util.spec_from_file_location("ef2_atom", os.path.join(DRIVER, "ef2_atom.py"))
    A = importlib.util.module_from_spec(spec)
    sys.modules["ef2_atom"] = A
    spec.loader.exec_module(A)


def tearDownModule():
    sys.modules.pop("ef2_atom", None)


class _Enc:
    """Stub encoder for `_fused_fold_state`, which keys its registry by id(enc)."""


def _fold_inputs(Bp=1, L=5, atoms_per_tok=3, pad=2, hd=8):
    n_valid = L * atoms_per_tok
    N = n_valid + pad
    mask = torch.zeros(Bp, N, dtype=torch.bool)
    mask[:, :n_valid] = True
    tok = torch.zeros(Bp, N, dtype=torch.long)
    tok[:, :n_valid] = torch.arange(L).repeat_interleave(atoms_per_tok)[None, :]
    cos = torch.randn(Bp, N, hd)
    sin = torch.randn(Bp, N, hd)
    return mask, (cos, sin), tok, L


def _graph_read(fs):
    return {k: fs[k] for k in ("seqlen", "tstart", "tok", "cos", "sin")}


class TestFusedFoldStateAcrossMidFoldReset(unittest.TestCase):
    def setUp(self):
        A.clear_static()
        A.STATE.pop("fold", None)
        A.STATS.clear()
        self.enc = _Enc()

    def _step0(self, inputs):
        mask, ap, tok, L = inputs
        A._FOLD["n"] += 1
        A.STATE.setdefault("fold", {}).clear()
        return A._fused_fold_state(self.enc, None, ap, mask, tok, L, True)

    def _later_step(self, inputs):
        mask, ap, tok, L = inputs
        return A._fused_fold_state(self.enc, None, ap, mask, tok, L, False)

    def assertAllRegistered(self, fs):
        reg = {id(t) for t in A._STATIC.values()}
        for k, t in _graph_read(fs).items():
            self.assertIn(
                id(t),
                reg,
                f"{k!r} handed to a kernel is not a registry (_STATIC) entry — a graph capturing it reads a buffer "
                "nothing refreshes / keeps",
            )

    def test_values(self):
        inp = _fold_inputs()
        fs = self._step0(inp)
        mask, (cos, sin), tok, L = inp
        self.assertTrue(fs["row_prefix"])
        self.assertTrue(fs["tok_sorted"])
        self.assertEqual((fs["Bp"], fs["N"], fs["M"], fs["L"]), (1, mask.shape[1], mask.shape[1], L))
        self.assertTrue(torch.equal(fs["seqlen"], mask.sum(-1).to(torch.int32)))
        self.assertEqual(tuple(fs["tstart"].shape), (1, L + 1))
        self.assertEqual(int(fs["tstart"][0, -1]), int(mask.sum()))
        self.assertTrue(torch.equal(fs["tok"], tok.reshape(-1)))
        self.assertTrue(torch.equal(fs["cos"], cos.reshape(mask.shape[1], -1)))
        self.assertNotIn("_src", fs)
        self.assertAllRegistered(fs)

    def test_same_fold_later_steps_hit(self):
        inp = _fold_inputs()
        fs0 = self._step0(inp)
        h0 = A.STATS["static_hits"]
        fs1 = self._later_step(inp)
        for k in _graph_read(fs0):
            self.assertEqual(fs1[k].data_ptr(), fs0[k].data_ptr(), k)
        self.assertEqual(A.STATS["static_hits"] - h0, 5)
        self.assertEqual(A.STATS["a5_static_reregistered"], 0)

    def test_mid_fold_reset_then_warmup_reregisters(self):
        inp = _fold_inputs()
        fs0 = self._step0(inp)
        pre = {k: t.data_ptr() for k, t in _graph_read(fs0).items()}
        A.clear_static()
        self.assertEqual(len(A._STATIC), 0)
        fs_w = self._later_step(inp)
        self.assertAllRegistered(fs_w)
        self.assertEqual(A.STATS["a5_static_reregistered"], 1)
        for k, t in _graph_read(fs_w).items():
            self.assertTrue(torch.equal(t, fs0[k]), k)
        del fs0
        fs_c = self._later_step(inp)
        for k, t in _graph_read(fs_c).items():
            self.assertEqual(t.data_ptr(), fs_w[k].data_ptr(), k)
        _ = pre

    def test_next_fold_refreshes_reregistered_buffers_in_place(self):
        inp = _fold_inputs()
        self._step0(inp)
        A.clear_static()
        fs_cap = self._later_step(inp)
        cap_ptrs = {k: t.data_ptr() for k, t in _graph_read(fs_cap).items()}
        inp2 = _fold_inputs()
        r0 = A.STATS["static_refresh"]
        a0 = A.STATS["static_allocs"]
        fs_next = self._step0(inp2)
        self.assertAllRegistered(fs_next)
        for k, t in _graph_read(fs_next).items():
            self.assertEqual(
                t.data_ptr(), cap_ptrs[k], f"{k!r}: fold k+1 must refresh the captured buffer in place, not re-allocate"
            )
        self.assertEqual(A.STATS["static_allocs"] - a0, 0)
        self.assertEqual(A.STATS["static_refresh"] - r0, 5)
        mask2, (cos2, _sin2), tok2, L2 = inp2
        self.assertTrue(torch.equal(fs_next["cos"], cos2.reshape(mask2.shape[1], -1)))

    def test_reset_before_step0_is_the_ordinary_path(self):
        inp = _fold_inputs()
        self._step0(inp)
        A.clear_static()
        fs = self._step0(_fold_inputs())
        self.assertAllRegistered(fs)
        self.assertEqual(A.STATS["a5_static_reregistered"], 0)

    def test_two_signatures_share_shape_equal_tables(self):
        a = _fold_inputs(atoms_per_tok=3, pad=2)
        b = _fold_inputs(atoms_per_tok=3, pad=5)
        fa = self._step0(a)
        fb = self._step0(b)
        self.assertEqual(fa["seqlen"].data_ptr(), fb["seqlen"].data_ptr())
        self.assertEqual(fa["tstart"].data_ptr(), fb["tstart"].data_ptr())
        self.assertNotEqual(fa["tok"].data_ptr(), fb["tok"].data_ptr())
        fa2 = self._step0(a)
        self.assertEqual(fa2["tok"].data_ptr(), fa["tok"].data_ptr())
        self.assertAllRegistered(fa2)


if __name__ == "__main__":
    unittest.main()
