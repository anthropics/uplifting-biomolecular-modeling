"""Tests for the mode table and the kit's integration with opt_core."""

import os
import sys
import unittest

import opt_core
from opt_core import gates as core_gates, report as core_report

from colabdesign_opt import _autoload, modes, names, registry, report
from colabdesign_opt.names import PREFIX
from colabdesign_opt.tests._stubs import tree_present


class TestModes(unittest.TestCase):
    def test_table(self):
        self.assertEqual(list(modes.MODES), ["off", "exact", "fast"])
        self.assertEqual(modes.TABLE.modes, ("off", "exact", "fast"))
        self.assertEqual(modes.TABLE.default, "fast")
        self.assertEqual(modes.DEFAULT_MODE, "fast")
        self.assertEqual(
            {m: modes.MODES[m].levers for m in modes.MODES},
            {
                "off": (),
                "exact": ("compilecache", "lowercache", "parcompile", "hoist_prev"),
                "fast": (
                    "compilecache", "lowercache", "parcompile", "hoist_prev", "nosub", "nosub_fn", "trimul", "triatt",
                    "opm_fold", "ln", "proj", "transition", "txla",
                ),
            },
        )
        self.assertEqual(
            {m: (modes.MODES[m].tier, modes.MODES[m].numerics_class, modes.MODES[m].route) for m in modes.MODES},
            {"off": (None, None, "stock"), "exact": (1, "exact", "kit"), "fast": (2, "precision", "kit")},
        )
        self.assertEqual((modes.SIZE_GATE_TOKENS, modes.STOCK_SUBBATCH), (384, 4))
        for m in modes.MODES.values():
            for lever in m.levers:
                self.assertIn(lever, registry.LEVERS)

    def test_resolve(self):
        r = modes.resolve(None)
        self.assertEqual(
            (r.mode, r.levers, r.tier, r.numerics_class, r.route),
            (
                "fast",
                (
                    "compilecache", "lowercache", "parcompile", "hoist_prev", "nosub", "nosub_fn", "trimul", "triatt",
                    "opm_fold", "ln", "proj", "transition", "txla",
                ),
                2,
                "precision",
                "kit",
            ),
        )
        self.assertEqual(
            modes.resolve(" Fast ").levers,
            (
                "compilecache", "lowercache", "parcompile", "hoist_prev", "nosub", "nosub_fn", "trimul", "triatt",
                "opm_fold", "ln", "proj", "transition", "txla",
            ),
        )
        r = modes.resolve("off")
        self.assertEqual((r.mode, r.levers, r.tier, r.route), ("off", (), None, "stock"))
        r = modes.resolve("exact")
        self.assertEqual(
            (r.mode, r.levers, r.tier, r.numerics_class, r.route),
            ("exact", ("compilecache", "lowercache", "parcompile", "hoist_prev"), 1, "exact", "kit"),
        )
        with self.assertRaises(ValueError) as cm:
            modes.resolve("turbo")
        self.assertEqual(
            str(cm.exception),
            "unknown mode 'turbo' (expected off|exact|fast, or exact-no-<lever>[-no-<lever>...] without the named "
            "levers of exact's compilecache+lowercache+parcompile+hoist_prev, fast-no-<lever>[-no-<lever>...] "
            "without the named levers of fast's "
            "compilecache+lowercache+parcompile+hoist_prev+nosub+nosub_fn+trimul+triatt+opm_fold+ln+proj+transition+txla)",
        )
        self.assertEqual(
            modes.describe(modes.resolve("fast")),
            "mode=fast "
            "levers=compilecache+lowercache+parcompile+hoist_prev+nosub+nosub_fn+trimul+triatt+opm_fold+ln+proj+transition+txla "
            "route=kit",
        )

    def test_env_readers(self):
        self.assertIsNone(modes.mode_from_env({}))
        self.assertEqual(modes.mode_from_env({"COLABDESIGN_OPT": " Fast "}), "fast")
        self.assertFalse(hasattr(modes, "allow_partial_from_env"))
        self.assertFalse(hasattr(modes, "ENV_ALLOW_PARTIAL"))

    def test_autoload_names_equal_the_table(self):
        self.assertEqual(names.MODE_NAMES, tuple(modes.MODES))
        self.assertEqual(_autoload.ENV, modes.ENV)
        self.assertFalse(any(hasattr(_autoload, a) for a in ("MODES", "KIT_DIR_MARKERS", "NEVER_LEVERED")))
        f = _autoload.install({"COLABDESIGN_OPT": "not_a_mode"})
        try:
            self.assertIn("expected " + "|".join(modes.MODES), f.refusal)
        finally:
            sys.meta_path[:] = [x for x in sys.meta_path if x is not f]


HERE = os.path.dirname(os.path.abspath(__file__))
OPT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))


class CoreAdoption(unittest.TestCase):
    def test_partial_lines_are_the_core_templates(self):
        d = "nosub: fallback: grad_fn subbatch=4 (auto: peak exceeds the device)"
        self.assertTrue(
            core_report.PARTIAL_REFUSED.format(prefix=PREFIX, detail=d).startswith(
                f"{PREFIX} {report.PARTIAL_HEAD}{d}; exit 3 ("
            )
        )
        self.assertEqual(f"{PREFIX} {report.partial_line(d)}", f"{PREFIX} NOT ACTIVE: partial activation — {d}; exit 3")
        self.assertFalse(hasattr(report, "partial_allowed_line"))
        self.assertEqual(report.PARTIAL_HEAD, "NOT ACTIVE: partial activation — ")
        self.assertEqual((report.EXIT_OK, report.EXIT_FAIL, report.EXIT_USAGE, report.EXIT_NOT_ACTIVE), (0, 1, 2, 3))

    @unittest.skipUnless(tree_present(), "needs the release tree (opt/pyproject.toml, common/opt_core/kit_template)")
    def test_pin_and_backend(self):
        pin = core_gates.read_pin_table(os.path.join(OPT, "pyproject.toml"))
        self.assertTrue({"path", "version"} <= set(pin), sorted(pin))
        from colabdesign_opt._core_gate import version_tuple  # The pin is a minimum version, not an exact match.

        self.assertLessEqual(
            version_tuple(pin["version"]), version_tuple(opt_core.__version__), (pin["version"], opt_core.__version__)
        )
        g = core_gates.core_pin_check(os.path.join(OPT, "pyproject.toml"))
        self.assertTrue(g.ok, g.reason)
        template = os.path.join(OPT, pin["path"], "kit_template", "_build_backend.py")
        with open(template, "rb") as a, open(os.path.join(OPT, "_build_backend.py"), "rb") as b:
            self.assertEqual(a.read(), b.read())


if __name__ == "__main__":
    unittest.main()
