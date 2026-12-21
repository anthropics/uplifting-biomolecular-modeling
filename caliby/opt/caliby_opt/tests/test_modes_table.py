"""Tests for the mode table and resolver in modes.py."""

import unittest

from .. import _autoload, modes, registry

# Expected environment variables for each mode configuration.
ROW_X = {
    "CALIBY_FAST_SAMPLER": "2",
    "CALIBY_FAST_POTTS_PARAMS": "2",
    "CALIBY_X_SPARSE_EXACT": "2",
    "CALIBY_X_LCP": "1",
    "CALIBY_X_CLEAN": "0",
    "CALIBY_X_BG_CIF": "fork",
    "CALIBY_X_MULTISEQ": "1",
    "CALIBY_X_CIF_WORKERS": "8",
}
ROW_XL = dict(ROW_X, CALIBY_X_CLEAN="loader")
ROW_E32 = {
    "CALIBY_FAST_SAMPLER": "2",
    "CALIBY_FAST_POTTS_PARAMS": "2",
    "CALIBY_X_SPARSE_EXACT": "2",
    "CALIBY_X_LCP": "1",
    "CALIBY_X_TIED_DET": "1",
    "CALIBY_X_ENS_WORKERS": "8",
    "CALIBY_X_PP_CACHE": "1",
    "CALIBY_X_BG_CIF": "fork",
    "CALIBY_X_PP_NOSYNC": "1",
    "CALIBY_X_PP_FASTPDB": "1",
    "CALIBY_X_MULTISEQ": "1",
    "CALIBY_X_CIF_WORKERS": "8",
}


class TestModeTable(unittest.TestCase):
    def test_modes_and_defaults(self):
        self.assertEqual(modes.MODES, ("off", "exact", "fast"))
        self.assertEqual(modes.KIT_MODE_OF, {"single": "fast", "ensemble32": "exact"})
        self.assertEqual(modes.TIER_OF, {"exact": 1, "fast": 2})
        self.assertEqual(
            (modes.default_mode("single"), modes.default_mode("ensemble32"), modes.default_mode(None)),
            ("fast", "fast", "fast"),
        )
        self.assertEqual(modes.DEFAULT_MODE, "fast")
        self.assertEqual(modes.MODES_OF, {"single": ("off", "fast"), "ensemble32": ("off", "exact", "fast")})
        self.assertEqual(modes.VARIANTS, ("single", "ensemble32"))
        self.assertEqual(modes.DEFAULT_VARIANT, "single")
        self.assertEqual(modes.CLEAN_LEVER, "loader")
        self.assertFalse(hasattr(modes, "LCP_KERNELS") or hasattr(modes, "LCP_OFF"))
        self.assertEqual(set(_autoload.MODES), set(modes.MODES))

    def test_rows(self):
        t = modes.table()
        self.assertEqual(t["single/serial"], ROW_X)
        self.assertEqual(t["single/loader"], ROW_XL)
        self.assertEqual(t["ensemble32"], ROW_E32)
        self.assertEqual(
            modes.line_switches("A CALIBY_X_CLEAN=loader CALIBY_X_BG_CIF=fork   # a comment: CALIBY_X_CLEAN=0"),
            {"CALIBY_X_CLEAN": "loader", "CALIBY_X_BG_CIF": "fork"},
        )
        self.assertEqual(list(t["single/serial"]), list(ROW_X))
        self.assertEqual(list(t["ensemble32"]), list(ROW_E32))

    def test_clean_lever_values_are_the_two_rows(self):
        for key, sw in modes.table().items():
            self.assertIn(sw.get("CALIBY_X_CLEAN"), ("0", "loader", None), key)
        self.assertEqual(modes.resolve("fast", "single", clean_workers=8).row.key, "single/loader")
        self.assertFalse(hasattr(modes, "CLEAN_LEVERS"))

    def test_row_labels_and_shapes(self):
        self.assertEqual(
            {key: (row.label, row.variant, row.clean_workers, row.ensemble) for key, row in modes.ROWS.items()},
            {
                "single/serial": ("single", "single", 1, 0),
                "single/loader": ("single, parallel cleaning", "single", 4, 0),
                "ensemble32": ("ensemble", "ensemble32", 1, 32),
            },
        )

    def test_no_sub_selector(self):
        with self.assertRaises(TypeError):
            modes.resolve("fast", "single", lcp_kernel=0)
        for r in (
            modes.resolve("fast", "single"),
            modes.resolve("fast", "single", clean_workers=4),
            modes.resolve("exact", "ensemble32"),
        ):
            self.assertEqual(
                (r.env["CALIBY_X_LCP"], r.env, r.source), ("1", modes.row_switches(r.row), f"modes.py:{r.row.key}")
            )

    def test_resolver_rules(self):
        r = modes.resolve("off", "single")
        self.assertEqual((r.row, r.env, r.source), (None, {}, None))
        r = modes.resolve("fast", "single")
        self.assertEqual((r.row.key, r.env, r.clean_workers), ("single/serial", ROW_X, 1))
        self.assertEqual(r.source, "modes.py:single/serial")
        r = modes.resolve("fast", "single", clean_workers=4)
        self.assertEqual((r.row.key, r.env, r.label), ("single/loader", ROW_XL, "single, parallel cleaning"))
        # `clean_workers` does not change the ensemble32 configuration.
        r = modes.resolve("exact", "ensemble32", clean_workers=4)
        self.assertEqual((r.row.key, r.env, r.clean_workers), ("ensemble32", ROW_E32, 4))
        r = modes.resolve("exact", "ensemble32")
        self.assertEqual((r.row.key, r.env, r.source), ("ensemble32", ROW_E32, "modes.py:ensemble32"))
        self.assertEqual(r.line, " ".join(f"{k}={v}" for k, v in ROW_E32.items()))
        self.assertEqual(modes.resolve("fast", None).variant, "single")
        self.assertEqual(modes.resolve("exact", "single").env, {})
        rf = modes.resolve("fast", "ensemble32")
        self.assertEqual(
            (rf.row.key, rf.env, rf.source),
            ("ensemble32", modes.resolve("exact", "ensemble32").env, "modes.py:ensemble32"),
        )
        self.assertEqual([modes.mode_refusal(m, v) for v, ms in modes.MODES_OF.items() for m in ms], [None] * 5)
        self.assertEqual(sorted(modes.RUNS_AS_OFF), [("exact", "single")])
        self.assertTrue(modes.mode_refusal("turbo", "single").startswith("unknown mode 'turbo'"))
        with self.assertRaises(ValueError):
            modes.resolve("exact", "e32")
        with self.assertRaises(ValueError):
            modes.resolve("fast", "single", clean_workers=0)

    def test_single_fast_rows(self):
        self.assertEqual(modes.resolve("fast", "single").env, ROW_X)
        self.assertIs(modes.resolve("fast", "single").row, modes.ROWS["single/serial"])
        self.assertEqual(modes.resolve("fast", "single", clean_workers=4).env, ROW_XL)
        for key in ("single/serial", "single/loader"):
            self.assertEqual(modes.ROWS[key].variant, "single")
            self.assertEqual(modes.table()[key], modes.row_switches(modes.ROWS[key]))
        self.assertEqual(modes.resolve("exact", "ensemble32").env, ROW_E32)
        self.assertIs(modes.resolve("exact", "ensemble32").row, modes.ROWS["ensemble32"])

    def test_alternatives_named(self):
        r = modes.resolve("fast", "single")
        self.assertEqual(r.alternatives, ("cleaning",))
        r = modes.resolve("exact", "ensemble32")
        self.assertEqual(r.alternatives, ("ensemble workers",))
        for k in r.alternatives:
            self.assertIn(k, modes.ALTERNATIVES)
        self.assertEqual(modes.resolve("off", "single").alternatives, ())
        self.assertFalse(hasattr(modes, "OPEN_SLOTS"))

    def test_every_switch_is_registered(self):
        for key, sw in modes.table().items():
            for name in sw:
                self.assertIn(name, registry.LEVERS, f"{key}: {name}")
                lever = registry.LEVERS[name]
                self.assertIn(lever.cls, (registry.CLASS_FORWARD, registry.CLASS_DATAPATH))
        single = registry.for_variant("single")
        for name in ROW_XL:
            self.assertIn(name, single)
        for name in (
            "CALIBY_X_TIED_DET",
            "CALIBY_X_ENS_WORKERS",
            "CALIBY_X_PP_CACHE",
            "CALIBY_X_PP_NOSYNC",
            "CALIBY_X_PP_FASTPDB",
        ):
            self.assertNotIn(name, single)


if __name__ == "__main__":
    unittest.main()
