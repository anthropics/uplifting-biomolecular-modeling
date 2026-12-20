"""Test that `big` mode prefers `tx_sm90a` TriMul for eager calls with N <= 512 on SM 9.x."""

import os, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
DRV = os.path.normpath(os.path.join(HERE, "..", "..", "forward", "fast_inference", "driver"))
if DRV not in sys.path:
    sys.path.insert(0, DRV)

SIZES = (20, 128, 200, 256, 257, 400, 448, 512, 513, 600, 800, 1200)


def _ef2_w4(tc):
    try:
        import ef2_w4
    except ModuleNotFoundError as e:
        tc.skipTest(f"ef2_w4 needs the kit stack ({e.name})")
    return ef2_w4


class TestTxEagerPrefer(unittest.TestCase):
    def test_constants(self):
        W = _ef2_w4(self)
        self.assertEqual(W.TX_EAGER_PREFER, ("tx_sm90a",))
        self.assertEqual(W.TX_EAGER_PREFER_MAX_N, 512)
        self.assertEqual(W.TX_EAGER_PREFER_WORDS, ("big",))
        self.assertEqual(W.TX_EAGER_PREFER_CC, ("9.",))

    def test_rule_per_word_size_class_and_capture(self):
        W = _ef2_w4(self)
        saved = dict(W._TX)
        try:
            for word in ("fast", "big", "exact", "tx_sm90a", "native"):
                for cc in ("9.0", "8.0", "10.0", None):
                    W._TX.update(word=word, cc=cc)
                    self.assertEqual(
                        W.prefer_word(),
                        "tx_sm90a:eager:N<=512" if (word == "big" and cc == "9.0") else None,
                        (word, cc),
                    )
                    for N in SIZES:
                        for capturing in (False, True):
                            want = (
                                ("tx_sm90a",)
                                if (word == "big" and cc == "9.0" and N <= 512 and not capturing)
                                else None
                            )
                            self.assertEqual(W._tx_prefer(N, capturing), want, (word, cc, N, capturing))
        finally:
            W._TX.clear()
            W._TX.update(saved)

    def test_resolution_against_the_real_provider_face(self):
        import torch

        W = _ef2_w4(self)
        from opt_core.kernels import trimul as TRI

        z = torch.zeros(1, 8, 8, 256, dtype=torch.bfloat16)
        saved = dict(W._TX)
        try:
            for stack in (
                "H100:2.13.0+cu130/3.7.1/nocueq",
                "H100:2.13.0+cu130/3.7.1/cueq0.11.1",
                "H100:2.11.0+cu128/3.6.0/cueq0.10.0",
            ):
                for word in ("big", "fast"):
                    W._TX.clear()
                    W._TX.update(saved)
                    W._TX.update(
                        on=True,
                        bound=True,
                        mod=TRI,
                        word=word,
                        cc="9.0",
                        stack=stack,
                        abi=None,
                        has_cueq=False,
                        classes={},
                        rows={},
                        refused={},
                        printed=set(),
                        stock_classes=0,
                    )
                    for N in SIZES:
                        for d in ("outgoing", "incoming"):
                            pref = W._tx_prefer(N, False)
                            self.assertEqual(pref, ("tx_sm90a",) if (word == "big" and N <= 512) else None)
                            rec = W._tx_select(z, N, d, 256, pref)
                            alone = TRI.select("9.0", "bf16", 256, 256, N, d, word=word, stack=stack, has_cueq=False)
                            self.assertEqual(rec["prefer_asked"], pref, (stack, word, N, d))
                            if pref is None:
                                self.assertEqual(rec["cell_row"], alone.row, (stack, word, N, d))
                                self.assertIsNone(rec["prefer"])
                            elif rec["prefer"] is not None:
                                self.assertEqual(rec["cell_row"], "tx_sm90a", (stack, word, N, d))
                                self.assertEqual(rec["prefer"], ("tx_sm90a",))
                            else:
                                self.assertEqual(rec["cell_row"], alone.row, (stack, word, N, d))
                            if rec["cell_row"] in TRI.STOCK_ROWS:
                                self.assertIn(alone.row, TRI.STOCK_ROWS, (stack, word, N, d))
            for stack in ("H100:2.13.0+cu130/3.7.1/nocueq", "H100:2.13.0+cu130/3.7.1/cueq0.11.1"):
                for N in (128, 256, 257, 400, 512):
                    for d in ("outgoing", "incoming"):
                        sel = TRI.select(
                            "9.0", "bf16", 256, 256, N, d, word="big", prefer=("tx_sm90a",), stack=stack, has_cueq=False
                        )
                        self.assertEqual(sel.row, "tx_sm90a", (stack, N, d, TRI.describe(sel)))
            with self.assertRaises(TRI.Refusal):
                TRI.select("8.0", "bf16", 256, 256, 400, "outgoing", word="tx_sm90a")
        finally:
            W._TX.clear()
            W._TX.update(saved)

    def test_lever_line_carries_the_preference_under_big_only(self):
        W = _ef2_w4(self)
        from esmfold2_opt import report

        saved = dict(W._TX)
        try:
            sys.modules.setdefault("ef2_w4", W)
            for word, cc, want in (
                ("big", "9.0", "tx_sm90a:eager:N<=512"),
                ("fast", "9.0", None),
                ("exact", "9.0", None),
                ("big", "8.0", None),
            ):
                W._TX.update(
                    on=True,
                    bound=True,
                    word=word,
                    cc=cc,
                    stack="H100:stub",
                    abi="stub",
                    classes={},
                    rows={},
                    refused={},
                    stock_classes=0,
                )
                ev = report.lever_evidence("tx")
                self.assertEqual(ev.get("prefer"), want, (word, cc))
                self.assertEqual(ev["word"], word)
                keys = list(ev)
                self.assertEqual(keys[:6], ["word", "row", "cell", "stack", "abi", "cc"])
                self.assertEqual(keys[-2:], ["refused", "stock_classes"])
        finally:
            W._TX.clear()
            W._TX.update(saved)


if __name__ == "__main__":
    unittest.main()
