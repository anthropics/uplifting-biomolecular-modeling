"""Test skipped-optimization records, fast sampler fallbacks and `CALIBY_OPT` exit codes on CPU."""

import io
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

from .. import activate, fast_sampler, manifest, modes, multiseq, potts_params, registry, report, script_patches, stack
from . import _fixtures as fx

DENOISER = os.path.join(stack.kit_dir(stack.KIT_ADDON), "fast", "atom_mpnn_denoiser.py")
POTTS = os.path.join(stack.kit_dir(stack.KIT_ADDON), "fast", "potts.py")


def _reset():
    report._TALLY["gates"] = {}
    report._TALLY["lost"] = {}


class TestDeclaredGates(unittest.TestCase):
    def setUp(self):
        _reset()

    def test_the_registry_declares_every_gate_and_the_line_is_the_cores_lever_grammar(self):
        self.assertEqual(
            set().union(*registry.declared_gates().values()),
            {registry.GATE_SYMMETRY_DENSE_J, *script_patches.GATE_WORDS},
        )
        self.assertEqual(registry.GATE_SYMMETRY_DENSE_J, "symmetry_dense_J")
        self.assertEqual(report.DECLARED_GATES, registry.declared_gates())
        line = report.lever_gate_line(
            "CALIBY_FAST_POTTS_PARAMS", "symmetry_dense_J", structures="1/4", groups=2, J="dense", arithmetic="stock"
        )
        self.assertEqual(
            line,
            "[caliby-opt] LEVER name=CALIBY_FAST_POTTS_PARAMS state=skipped reason=symmetry_dense_J "
            "impl=atom_mpnn_denoiser origin=kit structures=1/4 groups=2 J=dense arithmetic=stock",
        )
        from opt_core import report as core

        self.assertEqual(
            line,
            core.lever_line(
                report.TAG,
                "CALIBY_FAST_POTTS_PARAMS",
                "skipped",
                reason="symmetry_dense_J",
                impl="atom_mpnn_denoiser",
                origin="kit",
                structures="1/4",
                groups=2,
                J="dense",
                arithmetic="stock",
            ),
        )

    def test_an_undeclared_gate_is_refused_never_printed(self):
        err = io.StringIO()
        with mock.patch.object(sys, "stderr", err):
            with self.assertRaises(ValueError):
                report.note_gate("CALIBY_FAST_POTTS_PARAMS", "some_other_reason")
            with self.assertRaises(ValueError):
                report.note_gate("CALIBY_X_LCP", "symmetry_dense_J")
            with self.assertRaises((ValueError, KeyError)):
                report.note_gate("CALIBY_NOT_A_LEVER", "symmetry_dense_J")
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(report.tally()["gates"], {})


class TestPottsParamsGate(unittest.TestCase):
    """Test `potts_params.keep_sparse` with fake symmetry groups, one list per structure."""

    def setUp(self):
        _reset()
        self.env = dict(os.environ)
        os.environ.pop("CALIBY_X_SPARSE_EXACT", None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.env)
        _reset()

    def _call(self, level, symmetry_pos):
        err = io.StringIO()
        with mock.patch.object(sys, "stderr", err):
            keep = potts_params.keep_sparse(level, symmetry_pos)
        lines = [ln for ln in err.getvalue().splitlines() if ln]
        return keep, lines

    def test_untied_batches_keep_the_sparse_couplings_silently(self):
        self.assertEqual(self._call(2, [[], [], []]), (True, []))
        self.assertEqual(self._call(2, []), (True, []))
        self.assertEqual(report.tally()["gates"], {})

    def test_levels_below_two_densify_as_stock_without_a_line(self):
        for level in (0, 1):
            self.assertEqual(self._call(level, [[], []]), (False, []))
            self.assertEqual(self._call(level, [[[1, 2, 3]], []]), (False, []))
        self.assertEqual(report.tally()["gates"], {})

    def test_a_symmetry_tied_batch_takes_the_dense_fold_and_says_so_once_per_call(self):
        keep, lines = self._call(2, [[[1, 2], [7, 8, 9]], [], [[4, 5]], []])  # 2 of 4 structures tied, 3 groups.
        self.assertFalse(keep)
        self.assertEqual(
            lines,
            [
                (
                    "[caliby-opt] LEVER name=CALIBY_FAST_POTTS_PARAMS state=skipped reason=symmetry_dense_J "
                    "impl=atom_mpnn_denoiser origin=kit structures=2/4 groups=3 J=dense arithmetic=stock"
                )
            ],
        )
        keep, lines = self._call(2, [[[1, 2]]])
        self.assertEqual((keep, len(lines)), (False, 1))
        t = report.tally()
        self.assertEqual(t["gates"], {"CALIBY_FAST_POTTS_PARAMS": {"symmetry_dense_J": 2}})
        self.assertEqual(t["lost"], {})  # Skipped optimizations are not counted as fallbacks.

    def test_the_idle_sparse_exact_lever_is_named_when_its_switch_is_set(self):
        os.environ["CALIBY_X_SPARSE_EXACT"] = "2"
        keep, lines = self._call(2, [[[1, 2]], []])
        self.assertFalse(keep)
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].endswith(" J=dense arithmetic=stock idle=CALIBY_X_SPARSE_EXACT"), lines[0])
        os.environ["CALIBY_X_SPARSE_EXACT"] = "0"
        _, lines = self._call(2, [[[1, 2]], []])
        self.assertNotIn("idle=", lines[0])

    def test_completion_records_the_gates_and_stays_whole(self):
        rep = {"active": True, "mode": "fast", "variant": "single", "switches": modes.resolve("fast", "single").env}
        self._call(2, [[[1, 2]], [[3, 4]]])
        done = activate.completion(rep)
        self.assertEqual(done["lever_gates"], {"CALIBY_FAST_POTTS_PARAMS": {"symmetry_dense_J": 1}})
        self.assertEqual((done["levers_fallback"], done["partial"]), ([], False))
        self.assertEqual(done["exit_tally"]["gates"], done["lever_gates"])
        with mock.patch.object(
            report, "tally", lambda: {"mode": "fast", "lcp_kernel": "available", "lost": {}, "switches": {}}
        ):
            self.assertEqual(activate.completion(rep)["lever_gates"], {})
        with tempfile.TemporaryDirectory() as d:
            manifest.write(d, dict(rep, **done), command="design", argv=["x"])
            man = manifest.read(d)
        self.assertEqual(man["lever_gates"], {"CALIBY_FAST_POTTS_PARAMS": {"symmetry_dense_J": 1}})
        self.assertFalse(man["partial"])
        self.assertEqual(manifest.build(None)["lever_gates"], {})

    def test_the_lever_file_asks_the_predicate_at_the_symmetry_fold(self):
        with open(DENOISER, encoding="utf-8") as fh:
            src = fh.read()
        self.assertEqual(len(re.findall(r"^import caliby_opt\.potts_params as _x_pp\b", src, re.M)), 1)
        calls = re.findall(r"_x_pp\.keep_sparse\((.*?)\):", src)
        self.assertEqual(calls, ['_x_level, sampling_inputs["symmetry_pos"]'])
        block = src[src.index("# Handle symmetric decoding by folding the Potts parameters.") :]
        block = block[: block.index("# Compute pseudolikelihood.") if "# Compute pseudolikelihood." in block else 900]
        self.assertRegex(
            block,
            r" and _x_pp\.keep_sparse\(.*\):\n\s+pass .*\n\s+else:\n\s+potts_decoder_aux = _fold_symmetry_pos\(potts_decoder_aux, sampling_inputs\[\"symmetry_pos\"\]\)",
        )
        self.assertNotIn("_no_groups", src)


class TestFastSamplerWords(unittest.TestCase):
    def setUp(self):
        _reset()

    def tearDown(self):
        _reset()

    def test_one_served_call_predicate_for_the_sampler_and_the_concurrent_path(self):
        served = ("dlmc", False, True, True)
        self.assertIsNone(fast_sampler.refusal(*served))
        self.assertIsNone(fast_sampler.refusal(*served, return_trajectory=False))
        self.assertEqual(fast_sampler.refusal("dlmc", False, True, False), "the model is on the CPU")
        cfg = "other_sampler"
        self.assertEqual(fast_sampler.refusal("chromatic", False, True, True), cfg)
        self.assertEqual(fast_sampler.refusal("dlmc", True, True, True), cfg)
        self.assertEqual(fast_sampler.refusal("dlmc", False, False, True), cfg)
        self.assertEqual(fast_sampler.refusal("dlmc", False, True, True, return_trajectory=True), cfg)
        for args in (
            ("dlmc", False, True, True),
            ("dlmc", False, True, False),
            ("chromatic", False, True, True),
            ("dlmc", True, False, False),
        ):
            self.assertEqual(multiseq.refusal(2, *args), fast_sampler.refusal(*args))
        self.assertTrue(multiseq.refusal(1, "dlmc", False, True, True).startswith("it needs CALIBY_FAST_SAMPLER=2"))

    def test_the_stock_sampler_line_is_a_counted_fallback_of_its_own_lever(self):
        err = io.StringIO()
        with mock.patch.object(sys, "stderr", err):
            fast_sampler.note_stock("the model is on the CPU")
            fast_sampler.note_stock("the model is on the CPU")
        self.assertEqual(err.getvalue().count("CALIBY_FAST_SAMPLER. Cause: the model is on the CPU."), 1)
        self.assertEqual(report.tally()["lost"], {"CALIBY_FAST_SAMPLER": "the model is on the CPU"})
        self.assertFalse(hasattr(fast_sampler, "STATE"))
        rep = {"active": True, "mode": "fast", "variant": "single", "switches": modes.resolve("fast", "single").env}
        done = activate.completion(rep)
        self.assertEqual((done["levers_fallback"], done["partial"]), (["CALIBY_FAST_SAMPLER"], True))

    def test_the_lever_file_uses_the_predicate_and_says_the_line(self):
        with open(POTTS, encoding="utf-8") as fh:
            src = fh.read()
        self.assertEqual(len(re.findall(r"^import caliby_opt\.fast_sampler as _x_fs\b", src, re.M)), 1)
        body = src[src.index("    _lvl = _fast_sampler_level()\n") :]
        body = body[: body.index("    S_reduced, h, J, mask_sample_reduced = normalize_potts_inputs(")]
        self.assertRegex(
            body,
            r"if _lvl > 0 and not _x_fs\.is_patched\(\):\n\s+_why = _x_fs\.refusal\(proposal, rejection_step, differentiable_penalty, bool\(h\.is_cuda\), return_trajectory\)",
        )
        self.assertRegex(
            body,
            r"if _why is None:\n\s+with torch\.cuda\.device_of\(h\), _x_fs\.gpu_lock\(h\.device\):.*\n"
            r"\s+return _sample_potts_fast\(",
        )
        self.assertRegex(body, r"\n\s+_x_fs\.note_stock\(_why\)")
        self.assertNotIn('proposal == "dlmc"', body)
        self.assertEqual(src.count("_x_fs.refusal("), 1)
        self.assertEqual(src.count("_x_fs.note_stock("), 1)


class TestEnvRouteExitGate(unittest.TestCase):
    """Test the exit code of a script run with `CALIBY_OPT=<mode>`.

    A `python -S` child process stands in for the script.
    """

    HOST = textwrap.dedent('''
        import os, sys
        from caliby_opt import activate, modes, overlay, report
        owned, fallback, host_rc, tree = sys.argv[1] == "owned", sys.argv[2] == "fallback", int(sys.argv[3]), sys.argv[4]
        row = modes.resolve("fast", "single").env
        os.environ.update(row)
        activate._REPORT = {"active": True, "mode": "fast", "variant": "single", "switches": dict(row)}
        if tree == "exact":
            overlay.install({})
        report.register_exit_tally("fast", "exact")
        if owned:
            report.exit_owned()
        if fallback:
            report.lose("a test", "CALIBY_X_MULTISEQ")
        print("host done")
        sys.exit(host_rc)
    ''')

    def _host(self, owner, lever, host_rc=0, tree="exact"):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CALIBY_", "MODEL_OPT"))}
        env.update(PYTHONPATH=fx.pythonpath(), MODEL_OPT_VERBOSE="1")
        r = subprocess.run(
            [sys.executable, "-S", "-c", self.HOST, owner, lever, str(host_rc), tree],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        return r.returncode, r.stdout, [ln for ln in r.stderr.splitlines() if ln]

    def test_a_script_that_loses_an_optimization_warns_and_keeps_its_exit_code(self):
        for code in (0, 7):
            rc, out, err = self._host("free", "fallback", host_rc=code)
            self.assertEqual(rc, code, err)
            self.assertIn("host done", out)
            warning = (
                "[caliby-opt] WARNING: fast mode couldn't use these optimizations: CALIBY_X_MULTISEQ. Cause: a test."
            )
            # Printed immediately and again at exit.
            self.assertEqual(sum(ln.startswith(warning) for ln in err), 2, err)
            self.assertTrue(any("partial=CALIBY_X_MULTISEQ" in ln for ln in err), err)
            self.assertFalse(any("NOT ACTIVE" in ln for ln in err), err)

    def test_a_mixed_module_set_on_the_environment_route_ends_not_active_exit_3(self):
        rc, out, err = self._host("free", "clean", host_rc=0, tree="mixed")
        self.assertEqual(rc, report.EXIT_NOT_ACTIVE, err)
        self.assertIn("host done", out)
        exit_i = [i for i, ln in enumerate(err) if ln.startswith("[caliby-opt] EXIT ")]
        gate_i = [
            i
            for i, ln in enumerate(err)
            if ln.startswith("[caliby-opt] NOT ACTIVE: Python did not load the optimized version of ")
        ]
        self.assertEqual((len(exit_i), len(gate_i)), (1, 1), err)
        self.assertLess(exit_i[0], gate_i[0])
        self.assertIn(" tree=mixed ", err[exit_i[0]])
        self.assertIn("partial=none", err[exit_i[0]])
        self.assertTrue(
            err[gate_i[0]].endswith(
                "outputs may not match the selected mode. Exiting with code 3. To run the original "
                "Caliby, set CALIBY_OPT=off."
            ),
            err[gate_i[0]],
        )
        rc, _, err = self._host("free", "fallback", host_rc=0, tree="mixed")
        self.assertEqual(rc, report.EXIT_NOT_ACTIVE, err)
        self.assertEqual(sum("NOT ACTIVE" in ln for ln in err), 1, err)
        rc, _, err = self._host("owned", "clean", host_rc=0, tree="mixed")
        self.assertEqual(rc, 0, err)
        self.assertFalse(any("NOT ACTIVE" in ln for ln in err), err)

    def test_the_gate_overrides_whatever_the_host_was_exiting_with(self):
        rc, _, err = self._host("free", "clean", host_rc=1, tree="mixed")
        self.assertEqual(rc, report.EXIT_NOT_ACTIVE, err)

    def test_a_whole_run_keeps_the_hosts_exit_code_and_says_nothing_more(self):
        for host_rc in (0, 5):
            rc, _, err = self._host("free", "clean", host_rc=host_rc)
            self.assertEqual(rc, host_rc, err)
            self.assertTrue(any(ln.startswith("[caliby-opt] EXIT ") and "partial=none" in ln for ln in err), err)
            self.assertFalse(any("NOT ACTIVE" in ln for ln in err), err)

    def test_an_owned_exit_is_the_callers_to_decide(self):
        rc, _, err = self._host("owned", "fallback")
        self.assertEqual(rc, 0, err)
        self.assertTrue(any("partial=CALIBY_X_MULTISEQ" in ln for ln in err), err)
        self.assertFalse(any("NOT ACTIVE" in ln for ln in err), err)

    def test_the_design_children_own_their_exit_and_the_gate_is_inert_before_activation(self):
        for mod in ("design_run.py", "stock_design.py"):
            with open(os.path.join(os.path.dirname(report.__file__), mod), encoding="utf-8") as fh:
                self.assertEqual(fh.read().count("_report.exit_owned()"), 1, mod)
        saved = dict(report._TALLY)
        try:
            report._TALLY.update(registered=False, exit_owned=False)
            with mock.patch.object(activate, "completion", side_effect=AssertionError("not consulted")):
                self.assertIsNone(report._exit_gate())
            report._TALLY.update(registered=True, exit_owned=True)
            with mock.patch.object(activate, "completion", side_effect=AssertionError("not consulted")):
                self.assertIsNone(report._exit_gate())
        finally:
            report._TALLY.clear()
            report._TALLY.update(saved)

    def test_wrong_modules_change_the_exit_code(self):
        whole = {
            "partial": False,
            "levers_fallback": [],
            "modules_state": "exact",
            "modules_expected": "exact",
            "modules_wrong": [],
        }
        mixed = dict(whole, modules_state="mixed", modules_wrong=["caliby.api"])
        self.assertTrue(activate.modules_wrong(mixed))
        self.assertFalse(activate.modules_wrong(whole))
        self.assertFalse(activate.modules_wrong({}))
        err = io.StringIO()
        with mock.patch.object(sys, "stderr", err):
            self.assertEqual(activate.modules_exit(0, mixed, 3), 3)
            self.assertEqual(activate.modules_exit(7, whole, 3), 7)
        self.assertEqual(
            [ln for ln in err.getvalue().splitlines() if ln],
            [report.modules_not_active_line(mixed, 3) + " (writer rc=0)"],
        )


if __name__ == "__main__":
    unittest.main()
