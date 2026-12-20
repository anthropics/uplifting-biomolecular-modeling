"""Tests for the `--n_gpu` option that run without a GPU."""

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest import mock

from opt_core.mem import ngpu

from esmfold2_opt import _autoload, big, cli, report, stack, tp
from esmfold2_opt.report import EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE


class Axis(unittest.TestCase):
    def test_request_parsing(self):
        self.assertEqual(tp.n_gpu_requested(None), 1)
        self.assertEqual(tp.n_gpu_requested(""), 1)
        self.assertEqual(tp.n_gpu_requested("1"), 1)
        self.assertEqual(tp.n_gpu_requested(1), 1)
        self.assertEqual(tp.n_gpu_requested(" 4 "), 4)
        for bad in ("x", "0", "-2", "2.5", 0):
            with self.assertRaises(tp.TpError) as cm:
                tp.n_gpu_requested(bad)
            self.assertEqual(cm.exception.code, EXIT_USAGE)

    def test_token_text_is_the_release_trees(self):
        self.assertEqual(tp.active_fields(1), "n_gpu=1 sharding=none")
        self.assertEqual(tp.active_fields(2), "n_gpu=2 sharding=rowpair")
        self.assertEqual(tp.active_fields(8), ngpu.active_fields(8, "rowpair"))
        self.assertEqual(tp.MODE, "big")
        self.assertIn(tp.SHARDING, ngpu.SCHEMES)
        self.assertEqual(tp.N_GPU_SHIPPED, (1, 2, 4, 8))

    def test_refusals_by_name_and_code(self):
        self.assertEqual(tp.refusal("big", 1), (None, EXIT_OK))
        self.assertEqual(tp.refusal("fast", 1), (None, EXIT_OK))
        self.assertEqual(tp.refusal("off", 1), (None, EXIT_OK))
        for mode in ("fast", "exact", "off"):
            why, code = tp.refusal(mode, 2)
            self.assertEqual((why, code), (ngpu.REFUSE_MODE, EXIT_USAGE))
            self.assertEqual(why, "refused: --n_gpu > 1 requires --mode big")
        for p in (2, 4, 8):
            self.assertEqual(tp.refusal("big", p), (None, EXIT_OK))
        for p in (3, 5, 16):
            why, code = tp.refusal("big", p)
            self.assertEqual(code, EXIT_NOT_ACTIVE)
            self.assertTrue(why.startswith(f"ERROR: n_gpu={p} is not supported, "), why)
            self.assertIn("1,2,4,8", why)
        self.assertEqual(tp.precheck("big", None), 1)
        self.assertEqual(tp.precheck("fast", "1"), 1)
        with self.assertRaises(tp.TpError) as cm:
            tp.precheck("fast", "2")
        self.assertEqual(cm.exception.code, EXIT_USAGE)
        with self.assertRaises(tp.TpError) as cm:
            tp.precheck("big", "3")
        self.assertEqual(cm.exception.code, EXIT_NOT_ACTIVE)
        self.assertEqual(tp.precheck("big", "2"), 2)
        self.assertEqual(tp.refusal("big", 8), (None, EXIT_OK))

    def test_lever_line_grammar(self):
        line = tp.lever_line(1)
        self.assertTrue(
            line.startswith("[esmfold2-opt] LEVER name=n_gpu state=off reason=n_gpu=1:single_gpu_line "), line
        )
        self.assertIn(f"strategy={ngpu.TP_LEVER}", line)
        self.assertIn(" n_gpu=1 sharding=none", line)
        self.assertIn(" shipped=1,2,4,8 ", line)
        line2 = tp.lever_line(2)
        self.assertTrue(line2.startswith("[esmfold2-opt] LEVER name=n_gpu state=on "), line2)
        self.assertIn(" impl=esmfold2_opt.rowpair ", line2)
        self.assertIn(" n_gpu=2 sharding=rowpair", line2)
        self.assertIn(" tier=2", line2)
        from opt_core.strategies import check_strategy

        check_strategy(ngpu.TP_LEVER)

    def test_big_apply_refuses_n_gpu_above_one(self):
        kit = stack.kit_home()
        from esmfold2_opt import modes

        if not os.path.isfile(os.path.join(kit, modes.SERVER_RELPATH)):
            self.skipTest("kit tree not present")
        res = modes.resolve("big", "fast", kit)
        with self.assertRaises(stack.ActivationError) as cm:
            big.apply(object(), res, 1, None, n_gpu=3)
        self.assertIn(tp.REFUSE_NOT_SHIPPED.format(P=3), str(cm.exception))
        with self.assertRaises(stack.ActivationError) as cm:
            big.apply(object(), res, 1, None, n_gpu=2)
        self.assertIn("rowpair.install_rank", str(cm.exception))


class Lines(unittest.TestCase):
    def test_active_dry_run_and_exit_lines_carry_the_token(self):
        rep = {
            "active": True,
            "mode": "fast",
            "variant": "fast",
            "server_line": "opt14_msa",
            "server_mode": "opt14_msa",
            "gpu": {"name": "H100", "sm": "sm90"},
            "levers_applied": ["fused"],
            "levers_fallback": [],
            "applied": "configured",
        }
        line = report.activation_line(rep)
        self.assertIn(" gpu=H100(sm90) n_gpu=1 sharding=none levers=fused ", line)
        self.assertTrue(line.startswith("[esmfold2-opt] ACTIVE mode=fast variant=fast server_mode=opt14_msa "))
        self.assertIn(" n_gpu=1 sharding=none", report.activation_line(dict(rep, active=False, dry_run=True)))
        self.assertEqual(
            report.activation_line({"active": False, "mode": "off", "variant": "full_msa", "reason": "r"}),
            "[esmfold2-opt] NOT ACTIVE: r (mode=off variant=full_msa)",
        )
        self.assertIn(" n_gpu=1 sharding=none", report.exit_tally_line({}))
        self.assertIn(" n_gpu=1 sharding=none ", report.exit_tally_line({"ef2_opt": {"trunk_calls": 3}}))
        with mock.patch.dict(report.N_GPU, {"P": 2}):
            self.assertIn(" n_gpu=2 sharding=rowpair ", report.activation_line(rep))


class Routes(unittest.TestCase):
    def _inp(self, d):
        inp = os.path.join(d, "in.json")
        json.dump({"id": "x", "sequences": [{"type": "protein", "id": "A", "sequence": "M"}]}, open(inp, "w"))
        return inp

    def test_pred_n_gpu_above_one_under_fast_is_a_usage_error_before_any_gate(self):
        with tempfile.TemporaryDirectory() as d:
            err = io.StringIO()
            with mock.patch.dict(os.environ, {"ESMFOLD2_VARIANT": "fast"}, clear=False), redirect_stderr(err):
                rc = cli.main(["pred", "--mode", "fast", "--n_gpu", "2", "--input", self._inp(d), "--out_dir", d])
            self.assertEqual(rc, EXIT_USAGE)
            self.assertIn(ngpu.REFUSE_MODE, err.getvalue())

    def test_pred_n_gpu_above_one_under_big_is_not_active_before_any_gate(self):
        with tempfile.TemporaryDirectory() as d:
            err = io.StringIO()
            with mock.patch.dict(os.environ, {"ESMFOLD2_VARIANT": "fast"}, clear=False), redirect_stderr(err):
                rc = cli.main(["pred", "--mode", "big", "--n_gpu", "3", "--input", self._inp(d), "--out_dir", d])
            self.assertEqual(rc, EXIT_NOT_ACTIVE)
            self.assertIn(tp.REFUSE_NOT_SHIPPED.format(P=3), err.getvalue())
            self.assertFalse(os.path.exists(os.path.join(d, "pred_rows.jsonl")))
            self.assertFalse(os.path.exists(os.path.join(d, "cif_all")))

    def test_pred_n_gpu_above_the_visible_count_is_not_active_by_name_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as d:
            err = io.StringIO()
            with mock.patch.dict(os.environ, {"ESMFOLD2_VARIANT": "fast"}, clear=False), mock.patch(
                "opt_core.mem.rowpair.visible_gpus", return_value=0
            ), redirect_stderr(err):
                rc = cli.main(["pred", "--mode", "big", "--n_gpu", "2", "--input", self._inp(d), "--out_dir", d])
            self.assertEqual(rc, EXIT_NOT_ACTIVE, err.getvalue()[-600:])
            line = [l for l in err.getvalue().splitlines() if l.startswith("[esmfold2-opt] NOT ACTIVE: ")]
            self.assertEqual(len(line), 1, err.getvalue()[-600:])
            self.assertIn("NGpuRefused", line[0])
            self.assertIn(ngpu.visible_refusal(2, 0), line[0])
            self.assertEqual(ngpu.visible_refusal(2, 0), "refused: not enough visible GPUs: n_gpu=2 visible=0")
            self.assertNotIn("Traceback", err.getvalue())
            self.assertFalse(os.path.exists(os.path.join(d, "pred_rows.jsonl")))
            self.assertFalse(os.path.exists(os.path.join(d, "cif_all")))

    def test_pred_an_input_sample_count_against_the_flag_is_a_usage_error_before_anything_loads(self):
        with tempfile.TemporaryDirectory() as d:
            inp = os.path.join(d, "in.json")
            json.dump(
                {
                    "id": "x1",
                    "num_diffusion_samples": 1,
                    "sequences": [{"type": "protein", "id": "A", "sequence": "M"}],
                },
                open(inp, "w"),
            )
            err = io.StringIO()
            with mock.patch.dict(os.environ, {"ESMFOLD2_VARIANT": "fast"}, clear=False), redirect_stderr(err):
                rc = cli.main(
                    ["pred", "--mode", "exact", "--input", inp, "--out_dir", d, "--num_diffusion_samples", "5"]
                )
            self.assertEqual(rc, EXIT_USAGE, err.getvalue()[-600:])
            line = [l for l in err.getvalue().splitlines() if l.startswith("[esmfold2-opt] ERROR: ")]
            self.assertEqual(len(line), 1, err.getvalue()[-600:])
            self.assertIn("'x1'", line[0])
            self.assertIn("num_diffusion_samples=1", line[0])
            self.assertIn("--num_diffusion_samples 5", line[0])
            self.assertNotIn("Traceback", err.getvalue())
            self.assertNotIn("ACTIVE", err.getvalue())
            self.assertFalse(os.path.exists(os.path.join(d, "pred_rows.jsonl")))
            self.assertFalse(os.path.exists(os.path.join(d, "cif_all")))
            for mode in ("off", "exact"):
                a = cli.pred_parser().parse_args(["--mode", mode, "--variant", "fast", "--input", inp, "--out_dir", d])
                self.assertEqual(cli._samples_gate(a), (1, "inputs"))
                a.run_samples = cli._samples_gate(a)
                st = cli._run_settings(a)
                self.assertEqual(st.num_diffusion_samples, 1)
                self.assertIn("inputs: num_diffusion_samples 1", st.source)
                a5 = cli.pred_parser().parse_args(
                    [
                        "--mode", mode, "--variant", "fast", "--input", inp, "--out_dir", d,
                        "--num_diffusion_samples", "1",
                    ]
                )
                self.assertEqual(cli._samples_gate(a5), (1, "flag"))

    def test_pred_withdraws_the_env_import_hook_before_the_sample_gate_and_the_gate_imports_nothing_of_the_library(
        self,
    ):
        with tempfile.TemporaryDirectory() as d:
            order = []

            def gate(a):
                order.append("gate")
                raise cli.CliError("stop here", EXIT_USAGE)

            with mock.patch.dict(os.environ, {"ESMFOLD2_VARIANT": "fast"}, clear=False), mock.patch.object(
                cli.stack if hasattr(cli, "stack") else __import__("esmfold2_opt.stack", fromlist=["x"]),
                "_disarm_autoload",
                lambda: order.append("disarm"),
            ), mock.patch.object(cli, "_samples_gate", gate), redirect_stderr(io.StringIO()):
                rc = cli.main(["pred", "--mode", "off", "--input", self._inp(d), "--out_dir", d])
            self.assertEqual(rc, EXIT_USAGE)
            self.assertEqual(order, ["disarm", "gate"])
            from esmfold2_opt import settings

            boom = mock.Mock(
                side_effect=AssertionError("the sample gate must not resolve fold settings / import the library")
            )
            with mock.patch.object(cli, "_resolve_settings", boom), mock.patch.object(settings, "upstream", boom):
                a = cli.pred_parser().parse_args(
                    ["--mode", "off", "--variant", "fast", "--input", self._inp(d), "--out_dir", d]
                )
                self.assertEqual(cli._samples_gate(a), (None, "default"))
                a5 = cli.pred_parser().parse_args(
                    [
                        "--mode", "exact", "--variant", "fast", "--input", self._inp(d), "--out_dir", d,
                        "--num_diffusion_samples", "5",
                    ]
                )
                self.assertEqual(cli._samples_gate(a5), (5, "flag"))
            boom.assert_not_called()

    def test_check_routes(self):
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(cli.main(["check", "--mode", "big", "--n_gpu", "3", "--variant", "fast"]), EXIT_NOT_ACTIVE)
        self.assertIn(tp.REFUSE_NOT_SHIPPED.format(P=3), err.getvalue())
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(cli.main(["check", "--mode", "fast", "--n_gpu", "4", "--variant", "fast"]), EXIT_USAGE)
        self.assertIn(ngpu.REFUSE_MODE, err.getvalue())
        with redirect_stderr(io.StringIO()):
            try:
                cli.main(["check", "--mode", "big", "--n_gpu", "1", "--variant", "fast"])
            except SystemExit:
                pass

    def test_no_environment_spelling(self):
        self.assertFalse([n for n in _autoload.ENV_NAMES if "GPU" in n])
        src = open(tp.__file__, encoding="utf-8").read()
        self.assertFalse(re.findall(r"ESMFOLD2_OPT_[A-Z]+", src))


class Producer(unittest.TestCase):
    def test_the_axis_words_come_from_the_core_producer(self):
        from opt_core.mem import ngpu

        self.assertEqual(tp.MODE, ngpu.MEMORY_MODE)
        self.assertIs(tp.ngpu, ngpu)
        self.assertEqual(tp.active_fields(1), ngpu.active_fields(1, tp.SHARDING))
        self.assertIn(tp.SHARDING, ngpu.SCHEMES)


class Cards(unittest.TestCase):
    def test_table_and_words(self):
        from esmfold2_opt import cards, registry

        t = cards.table()
        self.assertEqual(set(t), set(registry.LEVERS))
        for flag, row in t.items():
            self.assertEqual(row["sm90"], "supported", flag)
        self.assertEqual(t["t10"]["sm100"], "unsupported:tmem_528_gt_512")
        self.assertEqual(
            (t["tx"]["sm80"], t["tx"]["sm103"], t["tx"]["sm100"]), ("supported", "uncertified", "uncertified")
        )
        for flag in cards.SM80_TESTED:
            self.assertEqual(t[flag]["sm80"], "supported", flag)
        for flag in set(registry.LEVERS) - set(cards.SM80_TESTED):
            self.assertNotEqual(t[flag]["sm80"], "supported", flag)
        self.assertEqual(cards.words_for("t10", "sm90"), {"sm": "sm90"})
        self.assertEqual(cards.words_for("t10", "sm80"), {"sm": "sm80"})
        self.assertEqual(
            cards.words_for("t10", "sm100"), {"card_reason": "tmem_528_gt_512", "card": "unsupported_card:sm100"}
        )
        self.assertEqual(cards.words_for("fused", "sm80"), {"sm": "sm80"})
        self.assertEqual(cards.words_for("t1", "sm80")["card_support"].split(":")[-1], "sm80")
        self.assertEqual(cards.words_for("x4", "sm80"), {"sm": "sm80"})
        self.assertEqual(cards.words_for("fused", None)["card_reason"], "no_gpu")
        rep = {"mode": "fast", "variant": "fast", "gpu": {"name": "B200", "cc": "10.0"}}
        line = [l for l in report.lever_lines(rep, {"levers_applied": ["t10"], "model_index": 0}) if " name=t10 " in l][
            0
        ]
        self.assertIn(" state=on ", line)
        self.assertIn(
            " card=unsupported_card:sm100 card_reason=tmem_528_gt_512",
            line.replace(
                "card_reason=tmem_528_gt_512 card=unsupported_card:sm100",
                "card=unsupported_card:sm100 card_reason=tmem_528_gt_512",
            ),
        )


class NGpuReachesTheLauncher(unittest.TestCase):
    """Check that `--n_gpu` reaches the launcher unchanged and mismatches are rejected."""

    def test_pred_hands_P_to_the_launcher(self):
        import sys, tempfile, types
        from unittest import mock
        from esmfold2_opt import cli

        calls = []
        fake = types.ModuleType("esmfold2_opt.rowpair")
        fake.is_rank_process = lambda: False
        fake.launch = lambda argv, mode, P, **kw: (calls.append((list(argv), mode, P)), 7)[1]
        fake.refuse_unless_visible = lambda P, visible=None: P
        fake.RL = types.SimpleNamespace(world_size=lambda: 1)
        with tempfile.TemporaryDirectory() as d:
            inp = os.path.join(d, "in.json")
            with open(inp, "w") as fh:
                fh.write('[{"id": "t", "sequences": [{"type": "protein", "id": "A", "sequence": "MKV", "msa": null}]}]')
            argv = [
                "pred", "--mode", "big", "--variant", "fast", "--n_gpu", "2", "--input", inp,
                "--out_dir", os.path.join(d, "o"),
            ]
            from esmfold2_opt import stack as _stack

            # Skip the weights check, as this test has no weights.
            with mock.patch.object(tp, "N_GPU_SHIPPED", (1, 2)), mock.patch.dict(
                sys.modules, {"esmfold2_opt.rowpair": fake}
            ), mock.patch.object(__import__("esmfold2_opt"), "rowpair", fake, create=True), mock.patch.object(
                _stack, "data_path_gate", lambda env=None, variant=None, pins=None: (None, [])
            ):
                rc = cli.main(argv)
        self.assertEqual(rc, 7)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1:], ("big", 2))
        self.assertIn("--n_gpu", calls[0][0])
        self.assertEqual(report.N_GPU["P"], 2)
        report.set_n_gpu(1)

    def test_census_refuses_any_disagreement(self):
        from esmfold2_opt.cli import n_gpu_census

        report.set_n_gpu(2)
        try:
            self.assertIsNone(n_gpu_census(2, adapter={"n_gpu": 2, "installed": True}, world=2))
            self.assertEqual(
                n_gpu_census(2, adapter={"n_gpu": 1, "installed": True}, world=2),
                "n_gpu_mismatch requested=2 active=2 world=2 adapter=1",
            )
            self.assertEqual(
                n_gpu_census(2, adapter={"n_gpu": 2, "installed": True}, world=1),
                "n_gpu_mismatch requested=2 active=2 world=1 adapter=2",
            )
            self.assertEqual(
                n_gpu_census(2, adapter={"n_gpu": 2, "installed": False}, world=2),
                "n_gpu_mismatch requested=2 active=2 world=2 adapter=2 adapter_installed=False",
            )
            report.set_n_gpu(1)
            self.assertEqual(
                n_gpu_census(2, adapter={"n_gpu": 2, "installed": True}, world=2),
                "n_gpu_mismatch requested=2 active=1 world=2 adapter=2",
            )
            self.assertIsNone(n_gpu_census(1, adapter=None, world=1))
        finally:
            report.set_n_gpu(1)


def _pth_installed() -> bool:
    """Return True if the kit's autoload .pth file is in a site directory."""
    import site

    dirs = list(site.getsitepackages()) + ([site.getusersitepackages()] if hasattr(site, "getusersitepackages") else [])
    return any(os.path.isfile(os.path.join(d, "esmfold2_opt_autoload.pth")) for d in dirs if d)


class UndeclaredNameAtInterpreterStart(unittest.TestCase):
    """Check that an undeclared ESMFOLD2_OPT_* variable is rejected at interpreter startup."""

    @classmethod
    def setUpClass(cls):
        if not _pth_installed():
            raise unittest.SkipTest("the .pth route needs an editable install of the kit (pip install -e opt)")
        from esmfold2_opt.tests import _stubs

        cls.real_kit = _stubs.require_kit()
        cls.pins = _stubs.require_pins()
        cls.tmp = tempfile.mkdtemp()
        cls.site = _stubs.write_stub_upstream(cls.tmp, cls.pins)
        cls.kit = _stubs.write_stub_kit(cls.tmp, cls.real_kit)
        cls.tree = _stubs.write_stub_tree(cls.tmp, cls.pins)

    @classmethod
    def tearDownClass(cls):
        import shutil

        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _run(self, **extra):
        from esmfold2_opt.tests import _stubs

        env = _stubs.env_for_stub(self.site, self.kit, self.tree, **extra)
        return subprocess.run(
            [sys.executable, "-c", "import transformers.models.esmfold2; print('REACHED')"],
            env=env,
            capture_output=True,
            text=True,
        )

    def test_gpus_name_refuses_as_undeclared(self):
        for extra in (
            {"ESMFOLD2_OPT_GPUS": "2"},
            {"ESMFOLD2_OPT_GPUS": "2", "ESMFOLD2_OPT": "off"},
            {"ESMFOLD2_OPT_N_GPU": "2", "ESMFOLD2_OPT": "fast", "ESMFOLD2_VARIANT": "fast"},
        ):
            r = self._run(**extra)
            self.assertEqual(r.returncode, EXIT_NOT_ACTIVE, r.stderr[-1500:])
            self.assertNotIn("REACHED", r.stdout)
            self.assertIn("NOT ACTIVE", r.stderr)
            self.assertIn("unknown environment variable", r.stderr)
            self.assertIn(sorted(k for k in extra if k != "ESMFOLD2_OPT" and k != "ESMFOLD2_VARIANT")[0], r.stderr)

    def test_no_switch_leaves_stock_alone(self):
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertIn("REACHED", r.stdout)


if __name__ == "__main__":
    unittest.main()
