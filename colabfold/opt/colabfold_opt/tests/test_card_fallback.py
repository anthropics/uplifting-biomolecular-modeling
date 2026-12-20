"""Test that older GPUs run as `exact` and that activation fails if a required optimization does."""

import io
import sys
import tempfile
from contextlib import redirect_stderr
from unittest import mock

from colabfold_opt import manifest, report, stack, trimul_pallas
from colabfold_opt.tests import _stubs
from colabfold_opt.tests.test_activation import Base

REFUSED_HEAD = "[colabfold-opt] NOT ACTIVE: could not enable DEVICE_RESIDENT: Refusal("


class TestCardFallback(Base):
    def failing_start(self):
        failure = trimul_pallas.Refusal("not_gpu_backend", "no GPU")
        self.enterContext(mock.patch("colabfold_opt.device_resident.enable", side_effect=failure))
        self.enterContext(mock.patch.object(trimul_pallas, "enable", side_effect=failure))

    def tearDown(self):
        sys.modules[_stubs.STUB_TRIMUL].CC = "9.0"
        super().tearDown()

    def test_a_failed_required_lever_refuses_the_mode_by_name_exit_3(self):
        self.failing_start()
        out = tempfile.mkdtemp(dir=self.tmp)
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(stack.ActivationError):
            stack.activate("fast", queries=_stubs.queries(600, 705), strict=True, manifest_dir=out)
        lines = err.getvalue().splitlines()
        self.assertTrue(lines[0].startswith(REFUSED_HEAD), lines[0])
        self.assertIn("not_gpu_backend", lines[0])
        self.assertFalse(any(" ACTIVE mode=" in l for l in lines))
        rep = stack.status()
        self.assertFalse(rep["active"])
        self.assertEqual(rep["levers_unavailable"], list(rep["levers"]))
        self.assertTrue(rep["reason"].startswith("could not enable DEVICE_RESIDENT: "), rep["reason"])
        # TRIMUL_PALLAS did not replace the class in the AlphaFold module.
        self.assertFalse(trimul_pallas.marker_present(self.mods["alphafold.model.modules"]))
        man = manifest.read(manifest.path(out))
        self.assertFalse(man["active"])
        self.assertNotIn("lever_fallbacks", man)
        v = manifest.verdict(out, "fast", [], report.EXIT_NOT_ACTIVE)
        self.assertEqual((v["ok"], v["rc"]), (False, report.EXIT_NOT_ACTIVE))

    def test_non_strict_route_reports_inactive(self):
        self.failing_start()
        err = io.StringIO()
        with redirect_stderr(err):
            rep = stack.activate("fast", queries=_stubs.queries(600, 705), strict=False)
        self.assertFalse(rep["active"])
        self.assertFalse(rep.get("lever_fallbacks"))
        self.assertTrue(err.getvalue().splitlines()[0].startswith(REFUSED_HEAD))

    def test_every_refusal_is_named_in_one_line(self):
        self.failing_start()
        aserve = sys.modules[_stubs.STUB_ATTN_SERVE]

        def refuse2(*a, **k):
            raise RuntimeError("pallas_missing")

        saved = aserve.require
        aserve.require = refuse2
        try:
            err = io.StringIO()
            with redirect_stderr(err):
                rep = stack.activate("fast", queries=_stubs.queries(600, 705), strict=False)
        finally:
            aserve.require = saved
        line = err.getvalue().splitlines()[0]
        self.assertTrue(line.startswith(REFUSED_HEAD), line)
        self.assertIn("PALLAS_MSA: RuntimeError('pallas_missing')", line)
        self.assertFalse(rep["active"])
        self.assertEqual(rep["levers_unavailable"], list(rep["levers"]))

    def test_an_older_gpu_warns_and_runs_as_exact(self):
        sys.modules[_stubs.STUB_TRIMUL].CC = "7.5"
        with redirect_stderr(io.StringIO()) as err, mock.patch("atexit.register"):
            rep = stack.activate("fast", queries=_stubs.queries(600), strict=True)
        self.assertEqual((rep["active"], rep["levers"]), (True, ["DEVICE_RESIDENT"]))
        self.assertIn("WARNING: mode fast runs as exact", err.getvalue())

    def test_an_untested_8x_part_engages_the_lever(self):
        kern = sys.modules[_stubs.STUB_TRIMUL]
        kern.CC = "8.6"
        out = tempfile.mkdtemp(dir=self.tmp)
        err = io.StringIO()
        with redirect_stderr(err):
            rep = stack.activate("fast", queries=_stubs.queries(600, 705), strict=True, manifest_dir=out)
        self.assertTrue(rep["active"])
        self.assertIn("TRIMUL_PALLAS", rep["levers"])
        self.assertFalse(rep.get("lever_fallbacks"))
        self.assertNotIn("NOT ACTIVE", err.getvalue())
        self.assertNotIn("lever_fallbacks", manifest.read(manifest.path(out)))
        st = stack.trimul_lever_state()
        self.assertEqual((st["word"], st["cc"]), ("fast", "8.6"))

    def test_a_gpu_that_serves_every_lever_writes_no_fallback_key(self):
        out = tempfile.mkdtemp(dir=self.tmp)
        with redirect_stderr(io.StringIO()):
            rep = stack.activate("fast", queries=_stubs.queries(600, 705), strict=True, manifest_dir=out)
        self.assertTrue(rep["active"])
        self.assertNotIn("lever_fallbacks", manifest.read(manifest.path(out)))

    def test_the_table_backed_refusal_word_keeps_its_format(self):
        word = "fallback:no_tiles_cc75(trimul)"
        self.assertEqual(
            report.lever_refused_line({"lever_fallbacks": {"SOME_LEVER": word}}),
            f"[colabfold-opt] NOT ACTIVE: SOME_LEVER={word}: this optimization cannot run on this GPU; exit 3 (--mode "
            "off runs the original ColabFold)",
        )
