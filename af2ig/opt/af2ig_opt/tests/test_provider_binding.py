"""Test that kernel adapters select opt_core kernels by mode, not by kernel name."""

import os
import unittest
from unittest import mock

from af2ig_opt import flash_attn, fused_trimul, modes, programs, stack, triattn


class TestTierWord(unittest.TestCase):
    def test_tier_word_and_class(self):
        self.assertEqual(modes.tier_word({}), "fast")
        self.assertEqual(modes.tier_word({"AF2IG_OPT_TIER": "big"}), "big")
        # `exact` uses no kernels, so kernel lookups map it to `fast`.
        self.assertEqual(modes.tier_word({"AF2IG_OPT_TIER": "exact"}), "fast")
        self.assertEqual(modes.F32_PRODUCTS, "tf32")
        self.assertIn(modes.ENV_TIER, stack.DECLARED_ENV)
        self.assertEqual(stack.LEVER_WORDS, ("AF2IG_OPT_TRIATTN_CORE_DTYPE",))
        for gone in ("BRIDGE_MIN_LEN", "ENV_BRIDGE_MIN_LEN", "ENV_ROW", "provider_for", "bridge_call", "PRECISION"):
            self.assertFalse(hasattr(triattn, gone), gone)
        self.assertFalse(hasattr(fused_trimul, "PRECISION"))
        self.assertFalse(hasattr(flash_attn, "MIN_TOKENS"))

    def test_faces(self):
        self.assertEqual(
            (triattn.FACE, fused_trimul.FACE, flash_attn.FACE),
            ("triangle_attention_block", "triangle_multiplication", "attention"),
        )
        self.assertEqual(flash_attn.kind_for(8, 32), "msarow")
        self.assertEqual(flash_attn.kind_for(8, 8), "extramsa")
        self.assertEqual(flash_attn.kind_for(4, 16), "tmpl")
        self.assertEqual(flash_attn.kind_for(4, 32), "tri")


class TestProviderResolvesTheTierWord(unittest.TestCase):
    def test_af2_families_resolve_on_both_cards(self):
        from opt_core.kernels import pallas as P
        from opt_core.kernels.pallas import serve as PS

        fams = {
            "triattn": P.family(
                "triattn", form="af2", unit="pair", c=128, heads=4, head_dim=32, orientation="starting"
            ),
            "trimul": P.family("trimul", form="af2", unit="pair", c=128, c_hidden=128, equation="outgoing"),
            "attn": P.family("attn", kind="msarow", heads=8, head_dim=32, n_seq=512),
        }
        for cc in ("9.0", "8.0"):
            for op, fam in fams.items():
                for word in ("fast", "big"):
                    sel = PS.resolve(op, fam, "float32", 400, word=word, jax_line="0.5", cc=cc)
                    # Upstream XLA op is the last candidate.
                    self.assertTrue(sel.candidates, (cc, op, word))
                    self.assertIn(
                        sel.candidates[-1].split(":")[0].split("@")[0],
                        ("xla", "xla_subbatch4", "xla_sdpa"),
                        sel.candidates,
                    )
                    self.assertIn(getattr(sel, "cls", None), ("tol", "exact", "stock", None))

    def test_levers_off_word_is_the_providers(self):
        from opt_core.kernels import pallas as P
        from opt_core.kernels.pallas import serve as PS

        fam = P.family("triattn", form="af2", unit="pair", c=128, heads=4, head_dim=32, orientation="starting")
        with mock.patch.dict(os.environ, {"MODEL_OPT_LEVERS_OFF": "pallas"}):
            try:
                sel = PS.resolve("triattn", fam, "float32", 400, word="fast", jax_line="0.5", cc="9.0")
            except P.Refusal:
                return
            self.assertEqual([c.split(":")[0] for c in sel.candidates][-1], "xla")


class TestL19AndKeys(unittest.TestCase):
    def test_core_dtype_words(self):
        self.assertEqual(triattn.core_dtype({}), "float32")
        self.assertEqual(triattn.core_dtype({"AF2IG_OPT_TRIATTN_CORE_DTYPE": "bf16"}), "bfloat16")
        self.assertEqual(triattn.core_dtype({"AF2IG_OPT_TRIATTN_CORE_DTYPE": "fp32"}), "float32")
        self.assertIsNone(triattn.core_dtype_note({"AF2IG_OPT_TRIATTN_CORE_DTYPE": "bf16"}))
        self.assertIn("unknown_word", triattn.core_dtype_note({"AF2IG_OPT_TRIATTN_CORE_DTYPE": "half"}))

    def test_program_key_carries_tier_and_dtype(self):
        with mock.patch.dict(os.environ, {"AF2IG_OPT_TIER": "fast"}, clear=False):
            f1 = programs.provider_facts("cc9.0")
        with mock.patch.dict(os.environ, {"AF2IG_OPT_TIER": "big"}, clear=False):
            f2 = programs.provider_facts("cc9.0")
        self.assertEqual((f1["tier"], f2["tier"]), ("fast", "big"))
        self.assertEqual(f1["binding"], "opt_core.kernels.pallas.serve")
        with mock.patch.dict(os.environ, {"AF2IG_OPT_TRIATTN_CORE_DTYPE": "bf16"}, clear=False):
            self.assertEqual(programs.provider_facts()["core_dtype"], "bfloat16")

    def test_bridge_words(self):
        with mock.patch.object(triattn._fused, "served_arms", return_value={"proj+triattn_xla:k": 40}), mock.patch.dict(
            triattn._STATE, {"core_dtype_applied": "bfloat16"}
        ):
            self.assertTrue(triattn.bridge_word().startswith("on:proj+triattn_xla"))
            self.assertTrue(triattn.bridge_word().endswith("+core_bfloat16"))
            self.assertEqual(triattn.providers_word(), "proj+triattn_xla:k=40")
            self.assertTrue(triattn.bridge_on())
        with mock.patch.object(triattn._fused, "served_arms", return_value={"fpf_block:tf32": 40}), mock.patch.dict(
            triattn._STATE, {"core_dtype_applied": "float32"}
        ):
            self.assertEqual(triattn.bridge_word(), "none")
            self.assertFalse(triattn.bridge_on())

    def test_forwarded_words(self):
        env = {
            "AF2IG_OPT_TRIATTN_CORE_DTYPE": "bf16",
            "AF2IG_OPT_TRIATTN_XLA_ROW": "triattn_native",
            "AF2IG_OPT_TRIATTN_XLA_MIN_LEN": "384",
        }
        self.assertEqual(stack.lever_words_env(env), {"AF2IG_OPT_TRIATTN_CORE_DTYPE": "bf16"})


if __name__ == "__main__":
    unittest.main()
