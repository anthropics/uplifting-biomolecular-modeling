"""Tests for the log lines formatted by report.py."""

import contextlib
import io
import re
import unittest
from unittest import mock

from flashzoi_opt import report, stack


def _rep(**kw):
    base = {
        "mode": "exact",
        "active": True,
        "gpu": {"name": "NVIDIA H100 80GB HBM3", "cc": "9.0"},
        "components_planned": ["a", "b"],
        "components_unavailable": [],
    }
    base.update(kw)
    return base


class TestReportFormats(unittest.TestCase):
    def setUp(self):
        report._ACTIVE_PRINTED["done"] = False
        report.ITEMS.update(items=0, ok=0, failed=0)

    def test_active_line(self):
        self.assertEqual(report.activation_line(_rep()), "[flashzoi-opt] ACTIVE mode=exact on NVIDIA H100 80GB HBM3")
        self.assertEqual(
            report.activation_line(_rep(drift=["a", "b"])),
            "[flashzoi-opt] ACTIVE mode=exact on NVIDIA H100 80GB HBM3. Differences from the tested setup: a; b",
        )

    def test_active_printed_once(self):
        s = io.StringIO()
        report.log_activation(_rep(), stream=s)
        report.log_activation(_rep(), stream=s)
        self.assertEqual(s.getvalue().count("ACTIVE mode=exact"), 1)

    def test_not_active_and_dry_run(self):
        self.assertEqual(report.not_active_line("why"), "[flashzoi-opt] NOT ACTIVE: why")
        line = report.dry_run_line(_rep(knobs_line="numerics=tf32", stack_key="9.0|3.1", would_refuse=None))
        self.assertTrue(
            line.startswith("[flashzoi-opt] checked mode=exact. GPU: NVIDIA H100 80GB HBM3. Problems: none"), line
        )

    def test_pred_and_exit(self):
        self.assertEqual(report.pred_line("chr1_1_2", 1.23456), "[flashzoi-opt] predicted chr1_1_2 in 1.235s")
        report.note_item(True)
        report.note_item(False)
        report.note_item(True)
        line = report.exit_tally_line("exact", wall_s=12.34)
        self.assertEqual(line, "[flashzoi-opt] EXIT mode=exact items=3 ok=2 failed=1 wall=12.3s partial=none")
        self.assertRegex(
            report.exit_tally_line("off"),
            r"^\[flashzoi-opt\] EXIT mode=off items=3 ok=2 failed=1 wall=\d+\.\ds partial=none$",
        )

    def test_what_prints_at_exit(self):
        def printed(verbose="", failed=0, **rep):
            report.ITEMS["failed"] = failed
            with mock.patch.dict("os.environ", MODEL_OPT_VERBOSE=verbose), mock.patch.multiple(
                stack, _REPORT=rep, _RUNNERS=[]
            ):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    report._print_exit_tally()
            return err.getvalue()

        self.assertIn("] EXIT mode=", printed(verbose="1"))
        self.assertIn("] EXIT mode=", printed(failed=1))
        self.assertEqual(printed(), "")
        self.assertEqual(printed(verbose="0"), "")
        self.assertEqual(printed(components_fallback=["pinned"]), "")
        self.assertEqual(printed(components_fallback=["graph"], trigger="pred"), "")
        self.assertEqual(
            printed(components_fallback=["graph", "pinned"]),
            "[flashzoi-opt] WARNING: could not confirm that these optimizations ran: graph\n",
        )

    def test_partial_line(self):
        self.assertEqual(
            report.partial_line("graph"),
            "[flashzoi-opt] WARNING: could not confirm that these optimizations ran: graph. The "
            "run may have been slower.",
        )

    def test_no_other_module_prints_the_prefix_lines(self):
        import glob, os

        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for p in glob.glob(os.path.join(here, "*.py")):
            # _autoload prints its own line for an unknown mode.
            if os.path.basename(p) in ("report.py", "_autoload.py"):
                continue
            src = open(p, encoding="utf-8").read()
            code = "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("#"))
            self.assertNotRegex(
                code,
                re.compile(r'(f?"\[flashzoi-opt\] (ACTIVE|NOT ACTIVE|checked|EXIT|predicted) )'),
                f"{p} formats a line outside report.py",
            )


if __name__ == "__main__":
    unittest.main()
