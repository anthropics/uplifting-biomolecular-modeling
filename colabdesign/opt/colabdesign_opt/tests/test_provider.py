"""Tests for the kernel dispatcher bindings in kernels/provider.py."""

import re
import unittest

from colabdesign_opt.kernels import provider as P

TIER_WORDS = tuple(P.provider().TIER_WORDS)


class TestBindings(unittest.TestCase):
    def setUp(self):
        P.reset_for_tests()

    def test_words_name_bindable_rows_and_modules_are_located(self):
        core = P.provider()
        for lever, b in P.BINDINGS.items():
            if b.word in core.TIER_WORDS:
                self.assertEqual(b.word, P.TIER_WORD, lever)
            else:
                self.assertIn(b.word, b.rows, lever)
            self.assertTrue(b.rows, lever)
            for row, path in b.rows.items():
                self.assertTrue(path.startswith("opt_core.kernels."), path)
                self.assertIsNotNone(P.row_file(lever, row), f"{lever}: {path} not found in the core")
            self.assertRegex(P.kernel_word(lever), r"^[a-z_]+@[0-9a-f]{8}$")

    def test_bound_word_serves_a_bindable_row_or_the_stock_statement_by_name_in_every_cell_on_both_cards(self):
        core = P.provider()
        for lever, b in P.BINDINGS.items():
            fam = core.family(b.op, **b.main)
            tier = b.word in core.TIER_WORDS
            for cc in ("9.0", "8.0"):
                # Cached kernel choices are not keyed by compute capability, so reset them.
                b.reset()
                b.stack = ("0.6", cc)
                for n in (195, 500, 800, 3000):
                    arm, cfg = P._cell(lever, n, "bf16", None, 1, **b.main)
                    row = arm.split("@")[0].split(":")[0]
                    if tier:
                        self.assertIn(row, set(b.rows) | {"xla"}, f"{lever} {cc} {n}: {arm}")
                        self.assertIsInstance(cfg, dict, f"{lever} {cc} {n}")
                        if row == "xla":
                            self.assertEqual(
                                P.fallback_word(lever, n, "bf16", **b.main),
                                P.CELL_FALLBACK + "xla",
                                f"{lever} {cc} {n}",
                            )
                    else:
                        self.assertEqual(row, b.word, f"{lever} {cc} {n}: {arm}")
                        self.assertEqual(cfg, {}, f"{lever}: a row word carries no launch setting")
            f = P.facts(lever)
            for k in ("provider", "word", "row", "tier"):
                self.assertIn(k, f)
            for k, v in f.items():
                self.assertNotRegex(str(v), r"\s", f"{lever}.{k}={v!r}")
            self.assertTrue(f["provider"].startswith(P.PROVIDER + "@"))

    def test_tier_bound_levers_admit_on_both_measured_cards_of_this_line(self):
        core = P.provider()
        for lever, b in P.BINDINGS.items():
            if b.word not in core.TIER_WORDS:
                continue
            fam = core.family(b.op, **b.main)
            for cc in ("9.0", "8.0"):
                sel = core._select(
                    "0.6", cc, b.dtype, b.op, fam, P.MAIN_TOKENS, b.direction, word=b.word, prefer=tuple(b.rows)
                )
                self.assertIn(sel.row, set(b.rows) | {"xla"}, f"{lever} {cc}: {sel}")

    def test_unbindable_word_is_refused_by_name(self):
        b = P.BINDINGS["trimul"]
        keep = b.word
        try:
            b.word = "no_such_row_word"
            b.stack = ("0.6", "9.0")
            arm, _ = P._cell("trimul", 500, "bf16", None, 1, **b.main)
            self.assertTrue(arm.startswith("refused_"), arm)
            mod, cfg = P.resolve("trimul", 500, "bf16", **b.main)
            self.assertIsNone(mod)
            self.assertTrue(P.fallback_word("trimul", 500, "bf16", **b.main).startswith(P.CELL_FALLBACK + "refused_"))
        finally:
            b.word = keep
            P.reset_for_tests()


if __name__ == "__main__":
    unittest.main()
