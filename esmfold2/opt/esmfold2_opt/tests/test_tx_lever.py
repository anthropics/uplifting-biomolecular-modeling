"""Tests for the `tx` optimization, which runs the pair TriMul through opt_core's dispatcher."""

import os, sys, unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
DRV = os.path.normpath(os.path.join(HERE, "..", "..", "forward", "fast_inference", "driver"))
if DRV not in sys.path:
    sys.path.insert(0, DRV)
from esmfold2_opt import registry, modes  # noqa: E402
import ef2_server as srv  # noqa: E402

KIT = os.path.normpath(os.path.join(HERE, "..", "..", "forward", "fast_inference"))


def _ef2_w4(tc):
    """Import ef2_w4, or skip if the kit's dependencies are missing."""
    try:
        import ef2_w4
    except ModuleNotFoundError as e:  # noqa: PERF203
        tc.skipTest(f"ef2_w4 needs the kit stack ({e.name})")
    return ef2_w4


class TestTxLever(unittest.TestCase):
    def test_registry_row_and_strategy(self):
        lv = registry.LEVERS["tx"]
        self.assertEqual(
            (lv.field, lv.kit_file, lv.probe, lv.classes, lv.tier_vs_kit_line),
            (registry.FIELD_TRIMUL, "ef2_w4.py", ("w4", "tx"), None, "T2"),
        )
        self.assertEqual(registry.STRATEGY["tx"], "F2.fpf_trimul_fast")
        self.assertIsNone(registry.class_excludes(lv, "8.0"))
        self.assertIsNone(registry.class_excludes(lv, "9.0"))
        for gone in ("sigmoid", "incnt", "formtab", "k3cute", "lnfold"):
            self.assertNotIn(gone, registry.LEVERS)
            self.assertNotIn(gone, registry.STRATEGY)
        for gone in (
            "ef2_trimul_v5.py",
            "ef2_trimul_v6.py",
            "ef2_w4_fpf_trimul_v4_cells.json",
            os.path.join("prebuilt", "sm_90a", "ef2_trimul_v6_k3.cubin"),
        ):
            self.assertFalse(os.path.exists(os.path.join(DRV, gone)), gone)

    def test_modes_carry_tx_on_every_line_and_class(self):
        self.assertEqual([g for g in srv.MODES["opt14_msa"][3].split(";") if g.startswith("trimul:")], ["trimul:tx"])
        self.assertNotIn("trimul:", srv.MODES["opt7x"][3])
        for mode in ("fast", "big"):
            for cc in ("9.0", "8.0", "10.0", None):
                res = modes.resolve(mode, "full_msa", KIT, cc=cc)
                self.assertIn("tx", res.levers_for_variant, (mode, cc))
                self.assertNotIn("tx", res.not_for_class, (mode, cc))
        self.assertNotIn("tx", modes.resolve("exact", "full_msa", KIT, cc="9.0").levers)
        ab = modes.resolve("fast", "fast", KIT, cc="9.0", ablate="tx")
        self.assertNotIn("tx", ab.levers_for_variant)
        self.assertEqual(srv.check_composition("opt14_msa", off=set(ab.levers_off))["trimul"], [])

    def test_composition_and_word_rules(self):
        with mock.patch.dict(srv.MODES, {"x_tx_only": ("fused", "tg", "", "trimul:tx")}):
            self.assertEqual(srv.check_composition("x_tx_only")["trimul"], ["tx"])
        with mock.patch.dict(srv.MODES, {"x_unknown": ("fused", "tg", "t3", "trimul:k3cute")}):
            with self.assertRaises(ValueError) as cm:
                srv.check_composition("x_unknown")
            self.assertIn("unknown optimizations", str(cm.exception))
        env = dict(os.environ)
        try:
            os.environ.pop(srv.TRIMUL_TIER_ENV, None)
            os.environ.pop(srv.PACKAGE_MODE_ENV, None)
            self.assertEqual([srv.trimul_tier(k) for k in ("opt7x", "opt14_msa", "other")], ["exact", "fast", "fast"])
            os.environ[srv.PACKAGE_MODE_ENV] = "big"
            self.assertEqual(srv.trimul_tier("opt14_msa"), "big")
            os.environ[srv.TRIMUL_TIER_ENV] = "exact"
            self.assertEqual(srv.trimul_tier("opt14_msa"), "exact")
        finally:
            os.environ.clear()
            os.environ.update(env)

    def test_selection_and_refusal_by_name(self):
        import torch

        W = _ef2_w4(self)

        class _Refusal(Exception):
            def __init__(self, kind, row, fallback):
                super().__init__(f"{kind} [row {row}] -> fallback row {fallback}")
                self.kind, self.row, self.fallback = kind, row, fallback

        class _Sel:
            def __init__(self, row, cell, word):
                self.row, self.cell, self.word = row, cell, word

        class _StubProvider:  # Stub of the opt_core TriMul dispatcher interface that ef2_w4 uses.
            Refusal = _Refusal
            STOCK_ROWS = ("cueq", "torch_math")
            EXACT_ROWS = ("cueq", "torch_math", "native_exact")
            TIER_WORDS = ("fast", "exact", "big")
            ROW_NAMES = ("native", "torch_math")
            calls = 0
            words = []
            prefers = []

            @staticmethod
            def call_precision(z):
                return ("bf16", z.dtype)

            @staticmethod
            def select(cc, dtype, c_z, c_hidden, n_tokens, direction, *, word, prefer=None, **kw):
                row = (
                    "torch_math"
                    if (word == "exact" or n_tokens < 101)
                    else ("native" if n_tokens >= 300 else "tx_sm90a")
                )
                return _Sel(row, f"{cc}|bf16|C256|H256|N<={n_tokens}|{direction[:3]}|fwd", word)

            @staticmethod
            def describe(sel):
                return f"trimul row={sel.row} word={sel.word} cell={sel.cell}"

            @classmethod
            def triangle_multiplication(cls, z, mask, direction, weights, word, residual, cache, prefer=None):
                cls.calls += 1
                cls.words.append(word)
                cls.prefers.append(prefer)
                if mask is not None and not bool(mask.all()):
                    raise _Refusal("stub_mask", "native", "torch_math")
                n = int(z.shape[1])
                cache["_last"] = _Sel("native" if n >= 300 else "tx_sm90a", "cell", word)
                return z + 1.0

        C, D = 256, 256
        mk = lambda: dict(
            norm_in_weight=torch.ones(C),
            norm_in_bias=torch.zeros(C),
            p_in_weight=torch.zeros(2 * D, C),
            g_in_weight=torch.zeros(2 * D, C),  # noqa: E731
            norm_out_weight=torch.ones(C),
            norm_out_bias=torch.zeros(C),
            p_out_weight=torch.zeros(C, D),
            g_out_weight=torch.zeros(C, C),
        )
        saved = dict(W._TX), dict(W.STATS), dict(W._STATE)
        try:
            W._STATE["tx"] = True
            for word in ("fast", "big"):
                _StubProvider.words = []
                _StubProvider.prefers = []
                W.STATS["tx_class_stock"] = 0
                W._TX.clear()
                W._TX.update(saved[0])
                W._TX.update(
                    on=True,
                    bound=True,
                    mod=_StubProvider,
                    word=word,
                    cc="9.0",
                    stack="H100:stub",
                    abi="stub-abi",
                    has_cueq=False,
                    classes={},
                    rows={},
                    refused={},
                    printed=set(),
                    stock_classes=0,
                )
                w = W._tx_pack(**mk())
                self.assertEqual(tuple(w["tx_w"]["w_ag"].shape), (D, C))
                self.assertEqual(tuple(w["tx_w"]["w_bp"].shape), (D, C))
                self.assertEqual(w["tx_w"]["ln_in_w"].dtype, torch.float32)
                self.assertEqual(w["tx_w"]["w_o"].dtype, torch.bfloat16)
                self.assertEqual((w["C"], w["CH"]), (C, D))
                small = torch.zeros(1, 20, 20, C)
                big = torch.zeros(1, 128, 128, C)
                huge = torch.zeros(1, 300, 300, C)
                holed = torch.ones(128, 128, dtype=torch.bool)
                holed[0, 1] = False
                # None means the upstream module handles this call.
                self.assertIsNone(W._tx_forward(small, "outgoing", torch.ones(20, 20, dtype=torch.bool), w))
                self.assertIsNone(W._tx_forward(small, "incoming", None, w))
                o3 = W._tx_forward(big, "outgoing", None, w)
                o4 = W._tx_forward(huge, "incoming", None, w)
                self.assertIsNone(W._tx_forward(big, "outgoing", holed, w))
                self.assertIsNone(W._tx_forward(big, "outgoing", holed, w))
                for o, z in ((o3, big), (o4, huge)):
                    self.assertTrue(torch.equal(o, z + 1.0))
                    self.assertEqual(o.shape, z.shape)
                self.assertEqual(_StubProvider.words, [word] * 4, word)
                self.assertEqual(
                    _StubProvider.prefers,
                    ([("tx_sm90a",), None, ("tx_sm90a",), ("tx_sm90a",)] if word == "big" else [None] * 4),
                    word,
                )
                st = W.tx_state()
                self.assertEqual(st["word"], word)
                self.assertEqual(st["rows"], {"tx_sm90a": 1, "native": 1})
                self.assertEqual(st["prefer_rule"], "tx_sm90a:eager:N<=512" if word == "big" else None)
                self.assertEqual(
                    {(c["N"], c["prefer"], c["prefer_asked"]) for c in st["classes"]},
                    (
                        {(20, None, "tx_sm90a"), (128, "tx_sm90a", "tx_sm90a"), (300, None, "tx_sm90a")}
                        if word == "big"
                        else {(20, None, None), (128, None, None), (300, None, None)}
                    ),
                    word,
                )
                self.assertEqual(st["refused"], {"stub_mask": 2})
                self.assertEqual(W._TX["printed"], {"stub_mask"})
                self.assertEqual(
                    [(c["N"], c["direction"], c["row"], c["cell_row"]) for c in st["classes"]],
                    [
                        (20, "incoming", None, "torch_math"),
                        (20, "outgoing", None, "torch_math"),
                        (128, "outgoing", "tx_sm90a", "tx_sm90a"),
                        (300, "incoming", "native", "native"),
                    ],
                )
                self.assertEqual(st["stock_classes"], 2)
                self.assertEqual(st["class_stock_calls"], 2)
                self.assertIn("_last", w["tx_cache"])
                self.assertTrue(W.describe()["tx"])
                self.assertEqual(W.describe()["tx_state"]["word"], word)
                self.assertEqual(W.describe()["tx_state"]["stack"], "H100:stub")
            _StubProvider.words = []
            W._TX.update(word="exact", classes={}, rows={}, refused={}, printed=set(), stock_classes=0)
            w = W._tx_pack(**mk())
            for z in (torch.zeros(1, 128, 128, C), torch.zeros(1, 300, 300, C)):
                self.assertIsNone(W._tx_forward(z, "outgoing", None, w))
                self.assertIsNone(W._tx_forward(z, "incoming", None, w))
            self.assertEqual(_StubProvider.words, [])
            self.assertEqual(W.tx_state()["stock_classes"], 4)
            self.assertTrue(all(c["row"] is None and c["cell_row"] == "torch_math" for c in W.tx_state()["classes"]))
        finally:
            W._TX.clear()
            W._TX.update(saved[0])
            W._STATE.clear()
            W._STATE.update(saved[2])

    def test_enable_tx_without_cuda_binds_and_defers(self):
        import torch

        W = _ef2_w4(self)
        if torch.cuda.is_available():
            self.skipTest("CPU path only")
        saved = dict(W._STATE)
        try:
            st = W.enable_tx("fast")
            self.assertFalse(st["on"])
            self.assertTrue(st["bound"])
            self.assertTrue(st["installed"])
            self.assertTrue(st["why"].startswith("no_cuda_device"))
            self.assertTrue(W.describe()["tx"])
            self.assertEqual(st["word"], "fast")
            self.assertTrue(W._STATE["enabled"])
            self.assertTrue(W._STATE["tx"])
            st = W.enable_tx("no_such_word")
            self.assertFalse(st["on"])
            self.assertFalse(W.describe()["tx"])
            self.assertIn("unknown value", st["why"])
            self.assertEqual(W.enable_tx("big")["word"], "big")
            self.assertEqual(W.enable_tx("exact")["word"], "exact")
        finally:
            W.disable()
            W._STATE.clear()
            W._STATE.update(saved)
            W._TX.update(on=False, bound=False, why=None)

    def test_provider_face_resolves_the_tier_words_at_this_kits_cells(self):
        """Check that each mode resolves to some valid kernel at this kit's shapes."""
        from opt_core.kernels import trimul as TRI

        for n in (
            "TIER_WORDS", "ROW_NAMES", "STOCK_ROWS", "EXACT_ROWS", "select", "describe", "call_precision", "stack_word",
            "tx_abi_tag", "cueq_present", "triangle_multiplication", "Refusal",
        ):
            self.assertTrue(hasattr(TRI, n), n)
        for word in ("exact", "fast", "big"):
            self.assertIn(word, TRI.TIER_WORDS)
        for cc, stack in (("9.0", "H100:2.13.0+cu130/3.7.1/nocueq"), ("8.0", "A100:2.13.0+cu130/3.7.1/nocueq")):
            for word in ("exact", "fast", "big"):
                for N in (20, 128, 400, 800, 1200, 1536):
                    for d in ("outgoing", "incoming"):
                        sel = TRI.select(cc, "bf16", 256, 256, N, d, word=word, stack=stack, has_cueq=False)
                        self.assertIn(sel.row, TRI.ROW_NAMES, (cc, word, N, d))
                        self.assertTrue(sel.cell, (cc, word, N, d))
                        self.assertIn("word=" + word, TRI.describe(sel))
                        if word == "exact":
                            self.assertIn(
                                sel.row, tuple(TRI.EXACT_ROWS) + tuple(TRI.STOCK_ROWS), (cc, N, d, TRI.describe(sel))
                            )
                        if cc == "8.0":
                            self.assertNotIn(sel.row, ("tx_sm90a", "tx_sm90a_exact"), TRI.describe(sel))
        with self.assertRaises(TRI.Refusal):
            TRI.select("8.0", "bf16", 256, 256, 800, "outgoing", word="tx_sm90a")


if __name__ == "__main__":
    unittest.main()
