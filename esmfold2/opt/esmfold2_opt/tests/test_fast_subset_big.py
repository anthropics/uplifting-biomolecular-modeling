"""Test that `big` is `fast` without CUDA graphs and with memory-saving changes."""

import os
import unittest

from esmfold2_opt import ablation, modes, registry, stack


def _kit():
    kit = stack.kit_home()
    return kit if os.path.isfile(os.path.join(kit, modes.SERVER_RELPATH)) else None


class FastSubsetBig(unittest.TestCase):
    def test_big_is_derived_from_the_fast_line(self):
        fast, big = modes.KIT_MODES["fast"], modes.KIT_MODES["big"]
        self.assertIs(fast, modes.FAST_LINE)
        self.assertIs(big, modes.BIG_FAST)
        self.assertEqual(big.server_mode, fast.server_mode)
        self.assertTrue(fast.xl)
        self.assertTrue(big.xl)
        self.assertEqual(fast.xl_set, modes.XL_FAST_SET)
        self.assertEqual(fast.drop, modes.FAST_DROP)
        self.assertEqual(big.xl_set, fast.xl_set + modes.BIG_MEMORY_XL)
        self.assertEqual(big.drop, fast.drop + modes.BIG_DROP_MEMORY)
        self.assertEqual(modes.BIG_DROP, modes.FAST_DROP + modes.BIG_DROP_MEMORY)
        self.assertEqual(
            {k: v for k, v in big.overrides.items() if k not in (modes.ENV_GRAPH_CAPTURE, modes.ENV_W4_IDPROBE)},
            dict(fast.overrides),
        )
        self.assertEqual(big.overrides[modes.ENV_GRAPH_CAPTURE], "0")
        self.assertEqual(modes.BIG_GRAPH_CAPTURE, "0")
        self.assertNotIn(modes.ENV_GRAPH_BUDGET, big.overrides)
        for g in ("tg", "sg", "eg", "ls", "rg", "ro"):
            self.assertIn(g, registry.LEVERS)
        self.assertEqual(big.xl_knobs, dict(fast.xl_knobs, esmc_min_tok=modes.X4_MIN_TOKENS))
        self.assertEqual((fast.line, big.line), (None, "fast"))
        self.assertEqual((fast.alloc_strict, big.alloc_strict), (False, True))
        for n in modes.XL_FAST_SET + modes.BIG_MEMORY_XL:
            self.assertEqual(registry.LEVERS[n].tier_vs_kit_line, "bitwise", n)
            self.assertEqual(registry.LEVERS[n].field, registry.FIELD_XL, n)
        self.assertNotIn("x4", modes.XL_FAST_SET)

    def test_resolved_sets_differ_only_by_the_numbered_memory_words(self):
        kit = _kit()
        if kit is None:
            self.skipTest("kit directory not found")
        for variant in modes.VARIANTS:
            f = modes.resolve("fast", variant, kit)
            b = modes.resolve("big", variant, kit)
            only_fast, only_big = set(f.levers) - set(b.levers), set(b.levers) - set(f.levers)
            self.assertLessEqual(only_fast, set(modes.BIG_DROP_MEMORY), (variant, only_fast))
            self.assertEqual(only_big, set(modes.BIG_MEMORY_XL), (variant, only_big))
            self.assertEqual(f.xl_set, modes.XL_FAST_SET)
            self.assertEqual(b.xl_set, modes.XL_BIG_SET)
            self.assertTrue(f.composition["xl"])
            self.assertFalse(f.composition["alloc_strict"])
            self.assertTrue(b.composition["alloc_strict"])
            for n in modes.FAST_DROP:
                self.assertNotIn(n, f.levers)
                self.assertNotIn(n, b.levers)
                self.assertIn(n, f.levers_off)
            self.assertEqual(f.overrides, {})
            self.assertEqual(modes.describe_line(f), "opt14_msa")
            self.assertEqual(modes.describe_line(b), "opt14_msa+EF2_GRAPH_CAPTURE=0,EF2_W4_IDENTITY_PROBE=0")
            self.assertFalse(b.composition["graph_capture"])
            self.assertTrue(f.composition["graph_capture"])
            for g in ("tg", "sg", "eg", "ls", "rg", "ro"):
                self.assertIn(g, b.levers)
                self.assertIn(g, f.levers)
        self.assertFalse(modes.resolve("exact", "fast", kit).composition["xl"])
        self.assertIn("disto", modes.resolve("exact", "full_msa", kit).levers)

    def test_every_xl_lever_is_individually_switchable_under_both_modes(self):
        kit = _kit()
        if kit is None:
            self.skipTest("kit directory not found")
        for mode, full in (("fast", modes.XL_FAST_SET), ("big", modes.XL_BIG_SET)):
            for n in full:
                res = modes.resolve(mode, "full_msa", kit, ablate=n)
                self.assertNotIn(n, res.levers)
                self.assertIn(n, res.ablate)
                self.assertIn(n, res.levers_off)
                self.assertEqual(res.xl_set, tuple(x for x in full if x != n), (mode, n))
            everything = modes.resolve(mode, "full_msa", kit, ablate=",".join(full))
            self.assertEqual(everything.xl_set, ())
            self.assertTrue(everything.composition["xl"])
            self.assertEqual(
                stack.xl_levers_on(dict(stack.xl_knobs(1, True, xl_set=everything.xl_set), **everything.xl_knobs)), []
            )


class LeversOffAlias(unittest.TestCase):
    """Test the MODEL_OPT_LEVERS_OFF alias for ESMFOLD2_OPT_ABLATE."""

    def test_alias_words_join_the_kit_variable(self):
        A, U = ablation.ENV_ABLATE, ablation.ENV_LEVERS_OFF
        self.assertEqual((A, U), ("ESMFOLD2_OPT_ABLATE", "MODEL_OPT_LEVERS_OFF"))
        self.assertEqual(ablation.ENV_WORDS, (A, U))
        self.assertIsNone(ablation.env_text({}))
        self.assertIsNone(ablation.env_text({U: "trimul_tx pallas:foo"}))
        self.assertEqual(ablation.env_text({A: ""}), "")
        self.assertEqual(ablation.env_text({U: "x3"}), "x3")
        self.assertEqual(ablation.env_text({U: "x3,trimul_tx dit.gemm=fp32"}), "x3,dit.gemm=fp32")
        self.assertEqual(ablation.env_text({A: "x6, x3", U: "x3 x7 trimul_tx"}), "x6,x3,x7")
        self.assertEqual(ablation.foreign_words({A: "x6", U: "x3 trimul_tx pallas:t15"}), ["trimul_tx", "pallas:t15"])
        self.assertEqual(ablation.foreign_words({U: "x3"}), [])
        self.assertIsNone(ablation.foreign_note({U: "x3"}))
        self.assertIn("trimul_tx", ablation.foreign_note({U: "x3 trimul_tx"}))
        self.assertTrue(ablation.kit_word("af.gemm=fp32"))
        self.assertFalse(ablation.kit_word("nope"))
        self.assertFalse(ablation.kit_word("triattn_xla:cuda_sm90a"))
        # `compile` is accepted as not applicable, since this kit does not use torch.compile.
        self.assertNotIn("compile", registry.LEVERS)
        self.assertFalse(ablation.kit_word("compile"))
        self.assertEqual(ablation.COMPILE_WORD, "compile")
        self.assertIsNone(ablation.env_text({U: "compile"}))
        self.assertEqual(ablation.foreign_words({U: "compile"}), ["compile"])
        self.assertIn("compile has no effect", ablation.foreign_note({U: "compile"}))
        self.assertNotIn("kernel packages", ablation.foreign_note({U: "compile"}))
        both = ablation.foreign_note({U: "compile trimul_tx"})
        self.assertIn("compile has no effect", both)
        self.assertIn("kernel packages: trimul_tx", both)
        from esmfold2_opt import report

        self.assertEqual(report.COMPILE_WORD, "compile=n/a")

    def test_alias_tokens_get_the_kit_checks(self):
        kit = _kit()
        if kit is None:
            self.skipTest("kit tree not present")
        text = ablation.env_text({ablation.ENV_LEVERS_OFF: "x3 trimul_tx"})
        res = modes.resolve("fast", "full_msa", kit, ablate=text)
        self.assertNotIn("x3", res.levers)
        self.assertEqual(res.ablate, ("x3",))
        self.assertNotIn("x3", res.xl_set)
        with self.assertRaises(ablation.AblationError):
            modes.resolve("exact", "full_msa", kit, ablate=ablation.env_text({ablation.ENV_LEVERS_OFF: "x3"}))


if __name__ == "__main__":
    unittest.main()
