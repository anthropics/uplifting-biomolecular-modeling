"""Tests for the mosaic-opt CLI against a stub kit and driver.

The stub driver runs under the plain interpreter, so no JAX, torch or GPU is needed.
"""

import hashlib
import shutil
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import pytest

from . import _stubs, core_src
from mosaic_opt import cli, modes, outputs, stack
from mosaic_opt.stack import WEIGHTS_MISSING_MARKER


def shown(*on):
    """Return the expected optimization flags, True for the given ids."""
    from mosaic_opt import registry

    return {k: k in on for k in registry.LEVERS}


# Label that `check` prints for whether mosaic.fast is installed.
INSTALL_VERDICT = stack.installed_fast_label(stack.installed_fast_check())


@unittest.skipUnless(_stubs.tree_present(), "release tree not present around the package")
class TestCli(unittest.TestCase):
    def setUp(self):
        self.state = _stubs.StubState()
        self.state.restore()
        self.mp = pytest.MonkeyPatch()
        self.tmp = tempfile.mkdtemp(prefix="mosaic_opt_cli_")
        self.kit = _stubs.make_stub_kit(self.tmp)
        for k in (
            "XLA_FLAGS", "JAX_COMPILATION_CACHE_DIR", "MOSAIC_OPT", "MOSAIC_OPT_CACHE_DIR", "MOSAIC_OPT_FORCE",
            "MODEL_OPT_TARGET_GPU", "STUB_DRIVER_FAIL", "STUB_DRIVER_SLEEP", "STUB_DRIVER_DROP",
            "STUB_DRIVER_NO_RESULTS",
        ):
            self.mp.delenv(k, raising=False)
        self.mp.setenv("MOSAIC_OPT_HOME", _stubs.TREE)
        self.mp.setenv("MOSAIC_OPT_KIT", self.kit)
        self.root = os.path.join(self.tmp, "jitcache")
        os.makedirs(self.root)
        self.mp.setenv("MOSAIC_OPT_CACHE_ROOT", self.root)
        self.weights = os.path.join(self.tmp, "weights")
        os.makedirs(os.path.join(self.weights, "boltz"))
        open(os.path.join(self.weights, "boltz", "boltz2_conf.ckpt"), "wb").write(b"x")
        self.mp.setenv("MOSAIC_CACHE_DIR", self.weights)
        _stubs.stub_gates(self.mp)

    def tearDown(self):
        self.mp.undo()
        self.state.restore()

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def warm_shape(self, key="L80_c1"):
        d = os.path.join(self.root, key)
        os.makedirs(os.path.join(d, "xla_cache"), exist_ok=True)
        open(os.path.join(d, f"features_{key}.npz"), "wb").write(b"frozen")
        open(os.path.join(d, "xla_cache", "xla_autotune_results.pb"), "wb").write(b"pb")
        return d

    def test_usage(self):
        rc, out, err = self.run_cli([])
        self.assertEqual(rc, 2)
        self.assertIn("usage:", err)
        rc, out, err = self.run_cli(["--help"])
        self.assertEqual(rc, 0)
        self.assertIn("design", out)
        self.assertTrue(all(f"\n  {mode} " in out for mode in modes.MODES))

    def test_check_lines(self):
        rc, out, err = self.run_cli(["check", "--mode", "off"])
        self.assertEqual(rc, 0)
        self.assertIn("DRY-RUN mode=off route=driver row=A_stock1[stock]", err)
        self.assertIn("shape=L80_c1(169 tokens)", err)
        self.assertIn(" mosaic.fast=" + INSTALL_VERDICT, err)
        rc, out, err = self.run_cli(["check", "--mode", "exact"])
        self.assertEqual(rc, 0)
        self.assertIn("DRY-RUN mode=exact route=driver row=B_p1populate_p2[P1,P2,P3]", err)
        self.assertIn("run.sh warm", err)
        self.assertIn("features=absent", err)
        self.assertNotIn("would_refuse", err)
        self.warm_shape()
        rc, out, err = self.run_cli(["check", "--mode", "exact", "--json"])
        self.assertEqual(rc, 0)
        rep = json.loads(out)
        self.assertEqual(rep["row"], "C_p1warm_p2")
        self.assertEqual(rep["levers_planned"], ["P1", "P2", "P3"])
        self.assertTrue(rep["features"]["present"])
        self.assertEqual(rep["env"]["JAX_COMPILATION_CACHE_DIR"], os.path.join(self.root, "L80_c1", "xla_cache"))
        self.assertIn("row=C_p1warm_p2[P1,P2,P3]", err)
        self.assertIn("features=present", err)
        self.mp.delenv("MOSAIC_OPT_CACHE_ROOT")
        rc, out, err = self.run_cli(["check", "--mode", "exact"])
        self.assertEqual(rc, 0)
        self.assertIn("no finished warm-up", err)

    def test_check_refuses_without_gpu(self):
        _stubs.stub_gates(self.mp, gpu={"name": None, "cc": None, "sm": None, "probe": "none"})
        rc, out, err = self.run_cli(["check", "--mode", "exact"])
        self.assertEqual(rc, 3)
        self.assertIn("would_refuse=", err)
        self.assertIn("no GPU visible", err)

    def test_design_off_runs_the_stock_caller(self):
        out_dir = os.path.join(self.tmp, "out_off")
        rc, out, err = self.run_cli(["design", "--mode", "off", "--out", out_dir, "--seed", "5"])
        self.assertEqual(rc, 0, err)
        self.assertIn("NOT ACTIVE: mode off runs the original mosaic", err)
        self.assertIn("ENV-CLEAN ok", err)
        self.assertIn("[mosaic-opt] [run] off_L80_c1_s5:", err)
        self.assertIn("DONE mode=off rc=0", err)
        res = outputs.read_results(out_dir, "off_L80_c1_s5")
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["manifest"]["load_path"][:12], "stock Boltz2")
        self.assertTrue(res["manifest"]["features"]["source"].startswith("in-process"))
        seen = res["manifest"]["env_seen"]
        for k in ("XLA_FLAGS", "JAX_COMPILATION_CACHE_DIR", "MOSAIC_OPT"):
            self.assertNotIn(k, seen)
        self.assertNotIn("XLA_PYTHON_CLIENT_PREALLOCATE", seen)
        self.assertEqual(seen["MOSAIC_CACHE_DIR"], self.weights)
        rc, out, err = self.run_cli(
            ["design", "--mode", "off", "--out", os.path.join(self.tmp, "out_off_det1"), "--seed", "5", "--det", "1"]
        )
        self.assertEqual(rc, 0, err)
        seen1 = outputs.read_results(os.path.join(self.tmp, "out_off_det1"), "off_L80_c1_s5")["manifest"]["env_seen"]
        self.assertEqual(seen1["PYTHONUNBUFFERED"], "1")
        self.assertNotIn("XLA_PYTHON_CLIENT_PREALLOCATE", seen1)
        self.assertEqual(outputs.classify(res), shown())
        self.assertEqual(outputs.run_summary(res).get("n_tokens"), 169)
        self.assertEqual(
            outputs.written_files(out_dir, "off_L80_c1_s5"),
            ["off_L80_c1_s5/pssm_seed5.npz", "off_L80_c1_s5/refold_seed5.npz", "off_L80_c1_s5/results.json"],
        )
        self.assertEqual(sorted(os.listdir(out_dir)), ["off_L80_c1_s5"])
        self.assertIn("stock subprocess:", err)
        self.assertIn("mosaic_opt.stock_design", err)

    def test_input_options_refused_by_name_or_named_on_every_route(self):
        multi = os.path.join(self.tmp, "two.fasta")
        open(multi, "w").write(">t1 first\nMKTAYIAKQRQISFVKSHFS\n>t2\nGGGG\n")
        for cmd in (
            ["check", "--mode", "off"],
            ["check", "--mode", "exact"],
            ["design", "--mode", "off", "--out", os.path.join(self.tmp, "o_refused")],
            ["design", "--mode", "fast", "--out", os.path.join(self.tmp, "o_refused2")],
            ["warm", "--mode", "exact"],
        ):
            rc, out, err = self.run_cli(cmd + ["--target-fasta", multi])
            self.assertEqual(rc, 2, (cmd, err))
            self.assertIn("fasta_multi_record", err)
            self.assertIn("--first-record", err)
            self.assertIn("has 2 sequences", err)
            self.assertNotIn("ACTIVE", err)
            self.assertNotIn("[run]", err)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "o_refused")))
        # The default target has 89 residues.
        rc, out, err = self.run_cli(["check", "--mode", "off", "--epitope", "90"])
        self.assertEqual(rc, 2, err)
        self.assertIn("epitope_out_of_range", err)
        self.assertIn("1..89", err)
        rc, out, err = self.run_cli(
            ["check", "--mode", "off", "--target-fasta", multi, "--first-record", "--epitope", "3,21"]
        )
        self.assertEqual(rc, 2, err)
        self.assertIn("epitope_out_of_range", err)
        self.assertIn("1..20", err)
        rc, out, err = self.run_cli(["check", "--mode", "off", "--epitope", "5-3"])
        self.assertEqual(rc, 2, err)
        self.assertIn("epitope_format", err)
        rc, out, err = self.run_cli(["check", "--mode", "off", "--first-record"])
        self.assertEqual(rc, 2, err)
        self.assertIn("first_record_without_fasta", err)
        out_dir = os.path.join(self.tmp, "out_inputs_off")
        rc, out, err = self.run_cli(
            [
                "design", "--mode", "off", "--out", out_dir, "--tag", "in_off", "--target-fasta", multi,
                "--msa", "empty", "--first-record", "--target-copies", "2", "--epitope", "5, 2,4-5",
            ]
        )
        self.assertEqual(rc, 0, err)
        self.assertIn("[mosaic-opt] INPUT target_fasta records=2 used=1 (--first-record)", err)
        self.assertIn(
            "[mosaic-opt] INPUT epitope residues=2,4-5 positions=3 target_length=20 copies=2 epitope_idx=6 "
            "(--epitope: 1-based target residue positions, applied on every target copy)",
            err,
        )
        self.assertIn("DONE mode=off rc=0", err)
        man = outputs.read_results(out_dir, "in_off")["manifest"]
        self.assertEqual(
            (man["args"]["first_record"], man["args"]["epitope"], man["args"]["target_copies"]), (True, "2,4-5", 2)
        )
        self.assertEqual(
            (man["target"]["fasta_records"], man["target"]["fasta_record_used"], man["target"]["first_record"]),
            (2, 1, True),
        )
        self.assertEqual(
            (man["epitope"]["residues"], man["epitope"]["idx"], man["epitope"]["copies"]),
            ([2, 4, 5], [1, 3, 4, 21, 23, 24], 2),
        )
        out_x = os.path.join(self.tmp, "out_inputs_exact")
        rc, out, err = self.run_cli(
            [
                "design", "--mode", "exact", "--out", out_x, "--tag", "in_x", "--target-fasta", multi, "--msa", "empty",
                "--first-record", "--epitope", "4-5,2",
            ]
        )
        self.assertEqual(rc, 0, err)
        import hashlib as _h

        ep8 = _h.sha256(b"2,4-5").hexdigest()[:8]
        self.assertRegex(
            err, r"No finished warm-up for t1-[0-9a-f]{8}_ep" + ep8 + r"_L80_c1 in .*Running without P1,P3"
        )
        self.assertEqual(err.count("INPUT target_fasta records=2 used=1 (--first-record)"), 1)
        self.assertIn("ACTIVE mode=exact route=driver", err)
        self.assertIn("DONE mode=exact rc=0", err)
        manx = outputs.read_results(out_x, "in_x")["manifest"]
        self.assertEqual(
            (manx["args"]["epitope"], manx["epitope"]["idx"], manx["target"]["first_record"]),
            ("2,4-5", [1, 3, 4], True),
        )
        plain = os.path.join(self.tmp, "out_plain")
        rc, out, err = self.run_cli(["design", "--mode", "off", "--out", plain, "--tag", "plain"])
        self.assertEqual(rc, 0, err)
        self.assertNotIn("INPUT ", err)
        manp = outputs.read_results(plain, "plain")["manifest"]
        self.assertEqual(
            (manp["epitope"], manp["args"]["first_record"], manp["args"]["epitope"], manp["target"]["first_record"]),
            (None, False, None, False),
        )

    def test_design_exact_warms_a_cold_shape_first_then_composes_from_the_row(self):
        out0 = os.path.join(self.tmp, "out_exact_cold")
        rc, out, err = self.run_cli(["design", "--mode", "exact", "--out", out0, "--target-copies", "2"])
        self.assertEqual(rc, 0, err)
        self.assertIn("[mosaic-opt] No finished warm-up for L80_c2 in ", err)
        self.assertIn("Running without P1,P3", err)
        self.assertNotIn("NOT ACTIVE", err)
        self.assertNotIn("WARM ", err)
        self.assertIn(
            "ACTIVE mode=exact route=driver row=C_p1warm_p2[P2]-aside[P1,P3] levers=P2 unavailable=none "
            "p1=none(shape_not_warm:_run.sh_warm)",
            err,
        )
        self.assertFalse(os.path.isfile(os.path.join(self.root, "L80_c2", "features_L80_c2.npz")))
        seen = outputs.read_results(out0, "exact_L80_c2_s" + err.split("using --seed ")[1].split()[0])["manifest"][
            "env_seen"
        ]
        self.assertNotIn("JAX_COMPILATION_CACHE_DIR", seen)
        self.assertNotIn("XLA_FLAGS", seen)
        rc, out, err = self.run_cli(
            ["design", "--mode", "exact", "--out", os.path.join(self.tmp, "out_exact_cold2"), "--target-copies", "2"]
        )
        self.assertEqual(rc, 0, err)
        self.assertIn("not warm", err)
        out_dir = os.path.join(self.tmp, "out_exact")
        d = self.warm_shape()
        rc, out, err = self.run_cli(["design", "--mode", "exact", "--out", out_dir, "--seed", "7", "--tag", "run7"])
        self.assertEqual(rc, 0, err)
        self.assertIn(
            "ACTIVE mode=exact route=driver row=C_p1warm_p2[P1,P2,P3] levers=P1,P2,P3 unavailable=none p1=load:", err
        )
        res = outputs.read_results(out_dir, "run7")
        seen = res["manifest"]["env_seen"]
        self.assertEqual(seen["JAX_COMPILATION_CACHE_DIR"], os.path.join(d, "xla_cache"))
        self.assertEqual(
            seen["XLA_FLAGS"],
            f"--xla_gpu_load_autotune_results_from={os.path.join(d, 'xla_cache', 'xla_autotune_results.pb')}",
        )
        self.assertEqual(seen["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"], "0")
        self.assertEqual(seen["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"], "0")
        self.assertNotIn("MOSAIC_OPT", seen)
        self.assertNotIn("XLA_PYTHON_CLIENT_PREALLOCATE", seen)
        self.assertEqual(res["manifest"]["args"]["weights"], "fastinit")
        self.assertEqual(res["manifest"]["args"]["seed"], 7)
        self.assertEqual(outputs.classify(res), shown("P1", "P2", "P3"))
        self.assertNotIn(" partial=", err)
        self.assertEqual(sorted(os.listdir(out_dir)), ["run7"])
        self.assertNotIn("WARNING", err)

    def test_design_exact_exit_code_follows_the_driver(self):
        self.warm_shape()
        self.mp.setenv("STUB_DRIVER_FAIL", "1")
        rc, out, err = self.run_cli(["design", "--mode", "exact", "--out", os.path.join(self.tmp, "out_fail")])
        self.assertEqual(rc, 1)
        self.assertIn("DONE mode=exact rc=1", err)
        self.assertNotIn(" partial=", err)
        self.assertNotIn(" incomplete=", err)
        self.mp.setenv("STUB_DRIVER_DROP", "P2")  # A failed run exits 1 even when also partial.
        rc, out, err = self.run_cli(["design", "--mode", "exact", "--out", os.path.join(self.tmp, "out_fail2")])
        self.assertEqual(rc, 1)
        self.assertNotIn("NOT ACTIVE", err)

    def test_design_exact_partial_is_exit_3_and_recorded(self):
        self.warm_shape()
        self.mp.setenv("STUB_DRIVER_DROP", "P2")
        out_dir = os.path.join(self.tmp, "out_partial")
        rc, out, err = self.run_cli(["design", "--mode", "exact", "--out", out_dir, "--tag", "p"])
        self.assertEqual(rc, 3, err)
        self.assertIn(
            "[mosaic-opt] NOT ACTIVE: partial activation — results.json does not confirm that P2 ran (see "
            f"{outputs.results_path(out_dir, 'p')}); exit 3 (--allow-partial records and proceeds)",
            err,
        )
        self.assertIn("DONE mode=exact rc=3", err)
        self.assertIn(" partial=P2 (results.json does not confirm that they ran) out=", err)
        self.assertEqual(outputs.classify(outputs.read_results(out_dir, "p")), shown("P1", "P3"))
        self.assertNotIn(" allow_partial=1", err)
        self.assertTrue(os.path.isfile(outputs.results_path(out_dir, "p")))
        self.mp.setenv("MOSAIC_OPT_ALLOW_PARTIAL", "1")  # The CLI ignores MOSAIC_OPT_ALLOW_PARTIAL.
        rc, out, err = self.run_cli(["design", "--mode", "exact", "--out", os.path.join(self.tmp, "out_env_ignored")])
        self.assertEqual(rc, 3, err)
        self.assertNotIn(" allow_partial=1", err)
        self.assertNotIn("PARTIAL allowed", err)
        self.mp.delenv("MOSAIC_OPT_ALLOW_PARTIAL")
        out2 = os.path.join(self.tmp, "out_allowed_flag")
        rc, out, err = self.run_cli(["design", "--mode", "exact", "--out", out2, "--allow-partial"])
        self.assertEqual(rc, 0, err)
        self.assertIn("[mosaic-opt] PARTIAL allowed: results.json does not confirm that P2 ran (see ", err)
        self.assertIn(" (--allow-partial, recorded)", err)
        self.assertIn(" partial=P2 (results.json does not confirm that they ran) allow_partial=1 out=", err)
        self.mp.setenv("STUB_DRIVER_DROP", "P1,P3")
        rc, out, err = self.run_cli(["design", "--mode", "exact", "--out", os.path.join(self.tmp, "out_p13")])
        self.assertEqual(rc, 3)
        self.assertIn(" partial=P1,P3 (results.json does not confirm that they ran) out=", err)

    def test_design_incomplete_outputs_is_exit_1_never_partial(self):
        self.warm_shape()
        self.mp.setenv("STUB_DRIVER_NO_RESULTS", "1")
        out_dir = os.path.join(self.tmp, "out_inc")
        rc, out, err = self.run_cli(["design", "--mode", "exact", "--out", out_dir])
        self.assertEqual(rc, 1, err)
        self.assertIn("design FAILED: the design process finished without writing", err)
        self.assertIn(" incomplete=0/1 out=", err)
        self.assertNotIn(" partial=", err)
        rc, out, err = self.run_cli(["design", "--mode", "off", "--out", os.path.join(self.tmp, "out_inc_off")])
        self.assertEqual(rc, 1, err)
        self.assertIn(" incomplete=0/1 out=", err)

    def test_warm_partial_populate_row_is_exit_3(self):
        self.mp.setenv("STUB_DRIVER_DROP", "P2")
        rc, out, err = self.run_cli(["warm", "--target-copies", "2"])
        self.assertEqual(rc, 3, err)
        self.assertIn(
            "[mosaic-opt] NOT ACTIVE: partial activation — results.json does not confirm that P2 ran (see ", err
        )
        self.assertIn("; exit 3 (--allow-partial records and proceeds)", err)
        self.assertIn("WARM NOT ACTIVE mode=exact shape=L80_c2 features=present autotune=present", err)
        self.assertIn(" partial=P2 (results.json does not confirm that they ran) out=", err)
        d = os.path.join(self.root, "L80_c2")
        self.assertEqual(
            outputs.classify(outputs.read_results(os.path.join(d, "warm"), "warm_B_populate")), shown("P1", "P3")
        )
        self.assertNotIn(" allow_partial=1", err)
        shutil.rmtree(d)  # `warm` rejects an already warmed shape, so remove its directory first.
        rc, out, err = self.run_cli(["warm", "--target-copies", "2", "--allow-partial"])
        self.assertEqual(rc, 0, err)
        self.assertIn("WARM PASS mode=exact shape=L80_c2", err)
        self.assertIn(" partial=P2 (results.json does not confirm that they ran) allow_partial=1 out=", err)
        self.assertFalse(os.path.exists(os.path.join(d, "warm", "warm_result.json")))
        self.mp.delenv("STUB_DRIVER_DROP")
        self.mp.setenv("STUB_DRIVER_FAIL", "1")
        shutil.rmtree(d)
        rc, out, err = self.run_cli(["warm", "--target-copies", "2"])
        self.assertEqual(rc, 1)
        self.assertIn("WARM FAIL", err)

    def test_warm_makes_the_shape_ready(self):
        rc, out, err = self.run_cli(["warm", "--target-copies", "2"])
        self.assertEqual(rc, 0, err)
        d = os.path.join(self.root, "L80_c2")
        self.assertTrue(os.path.isfile(os.path.join(d, "features_L80_c2.npz")))
        self.assertIn("WARM PASS mode=exact shape=L80_c2 features=present", err)
        a = outputs.read_results(os.path.join(d, "warm"), "warm_A_stock")
        self.assertEqual(a["manifest"]["args"]["target_copies"], 2)
        self.assertEqual(a["manifest"]["args"]["weights"], "torch")
        self.assertIn("--xla_gpu_dump_autotune_results_to=", a["manifest"]["env_seen"]["XLA_FLAGS"])
        b = outputs.read_results(os.path.join(d, "warm"), "warm_B_populate")
        self.assertIn("--xla_gpu_load_autotune_results_from=", b["manifest"]["env_seen"]["XLA_FLAGS"])
        self.assertEqual(b["manifest"]["args"]["weights"], "fastinit")
        self.assertEqual(b["manifest"]["features"]["source"], "frozen npz " + os.path.join(d, "features_L80_c2.npz"))
        self.assertIn("autotune=present", err)
        self.assertTrue(os.path.isfile(os.path.join(d, "xla_cache", "xla_autotune_results.pb")))
        rc, out, err = self.run_cli(["check", "--mode", "exact", "--target-copies", "2"])
        self.assertEqual(rc, 0)
        self.assertIn("row=C_p1warm_p2[P1,P2,P3] shape=L80_c2(258 tokens)", err)
        self.assertNotIn("no finished warm-up", err.lower())
        self.assertIn(" mosaic.fast=" + INSTALL_VERDICT, err)

    def test_warm_refuses_a_warm_shape(self):
        d = self.warm_shape("L80_c2")
        stale = os.path.join(d, "xla_cache", "stale_entry")
        open(stale, "wb").write(b"old")
        rc, out, err = self.run_cli(["warm", "--target-copies", "2"])
        self.assertEqual(rc, 2)
        self.assertIn("already has saved features and 2 compilation cache entries", err)
        self.assertIn(f"remove {d} first", err)
        self.assertTrue(os.path.isfile(stale))
        self.assertEqual(open(os.path.join(d, "features_L80_c2.npz"), "rb").read(), b"frozen")
        shutil.rmtree(d)
        rc, out, err = self.run_cli(["warm", "--target-copies", "2"])
        self.assertEqual(rc, 0, err)
        self.assertFalse(os.path.exists(stale))
        self.assertNotEqual(open(os.path.join(d, "features_L80_c2.npz"), "rb").read(), b"frozen")
        self.assertIn("WARM PASS mode=exact shape=L80_c2 features=present autotune=present", err)

    def test_exit_tally_line_at_process_exit(self):
        self.warm_shape()
        # Pin checks are not stubbed in a subprocess.
        env = {**os.environ, "PYTHONPATH": _stubs.OPT_DIR + os.pathsep + core_src(), "MOSAIC_OPT_FORCE": "1"}
        out = subprocess.run(
            [
                sys.executable, "-m", "mosaic_opt", "design", "--mode", "off",
                "--out", os.path.join(self.tmp, "out_tally"),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("[mosaic-opt] EXIT pid=", out.stderr)
        self.assertIn("no optimizations applied in this process", out.stderr)
        self.assertTrue(
            out.stderr.rstrip().splitlines()[-1].startswith("[mosaic-opt] EXIT pid="), "the tally is the last line"
        )
        self.assertTrue(
            out.stderr.rstrip().endswith(
                "no optimizations applied in this process jax_cache=off autotune=off via=none "
                "autotune_sha256=none cache_entries=0"
            ),
            out.stderr.rstrip().splitlines()[-1],
        )

    def test_precision_variable_refused_before_launch(self):
        self.mp.setenv("JAX_DEFAULT_MATMUL_PRECISION", "highest")
        rc, out, err = self.run_cli(["design", "--mode", "off", "--out", os.path.join(self.tmp, "out_prec")])
        self.assertEqual(rc, 3)
        self.assertIn("JAX_DEFAULT_MATMUL_PRECISION must be unset", err)

    # Boltz has no offline flag, so `design` rejects a missing checkpoint, but `warm` fetches it.

    def test_warm_proceeds_with_the_checkpoint_missing(self):
        os.remove(os.path.join(self.weights, "boltz", "boltz2_conf.ckpt"))
        rc, out, err = self.run_cli(["warm", "--target-copies", "2"])
        self.assertEqual(rc, 0, err)
        self.assertNotIn(WEIGHTS_MISSING_MARKER, err)
        self.assertIn("WARM PASS mode=exact shape=L80_c2", err)

    def test_design_refuses_before_load_with_the_checkpoint_missing(self):
        self.warm_shape()
        os.remove(os.path.join(self.weights, "boltz", "boltz2_conf.ckpt"))
        out_dir = os.path.join(self.tmp, "out_no_ckpt")
        rc, out, err = self.run_cli(["design", "--mode", "exact", "--out", out_dir])
        self.assertEqual(rc, 2)
        self.assertIn(WEIGHTS_MISSING_MARKER, err)
        self.assertIn("install --weights", err)
        self.assertFalse(os.path.exists(out_dir) and os.listdir(out_dir))

    def test_design_refuses_with_cache_dir_unset(self):
        self.warm_shape()
        self.mp.delenv("MOSAIC_CACHE_DIR")
        rc, out, err = self.run_cli(["design", "--mode", "exact", "--out", os.path.join(self.tmp, "out_unset")])
        self.assertEqual(rc, 2)
        self.assertIn("MOSAIC_CACHE_DIR is not set", err)

    def test_design_inert_with_the_checkpoint_present(self):
        self.warm_shape()
        out_dir = os.path.join(self.tmp, "out_present")
        rc, out, err = self.run_cli(["design", "--mode", "exact", "--out", out_dir, "--tag", "t"])
        self.assertEqual(rc, 0, err)
        self.assertNotIn(WEIGHTS_MISSING_MARKER, err)
        self.assertNotIn("MOSAIC_CACHE_DIR is not set", err)
        self.assertTrue(os.path.isfile(outputs.results_path(out_dir, "t")))


if __name__ == "__main__":
    unittest.main()


class TestPartialVerdictGrammar(unittest.TestCase):
    def test_literal_parts_and_exit_codes(self):
        from mosaic_opt import report

        rep = {"partial": True, "levers_fallback": ["P2"], "levers_applied": ["P1", "P2", "P3"]}
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(report.exit_for(0, False, rep, False, what="see r.json"), report.EXIT_NOT_ACTIVE)
        line = err.getvalue().strip()
        self.assertEqual(
            line,
            "[mosaic-opt] NOT ACTIVE: partial activation — results.json does not confirm that P2 ran (see r.json); "
            "exit 3 (--allow-partial records and proceeds)",
        )
        self.assertTrue(
            line.startswith(report.PREFIX + " " + report.PARTIAL_HEAD)
            and line.endswith("; exit 3 " + report.PARTIAL_TAIL)
        )
        self.assertIs(rep["allow_partial"], False)
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(report.exit_for(0, False, rep, True, what="see r.json"), report.EXIT_OK)
        line = err.getvalue().strip()
        self.assertEqual(
            line,
            "[mosaic-opt] PARTIAL allowed: results.json does not confirm that P2 ran (see r.json) "
            "(--allow-partial, recorded)",
        )
        self.assertTrue(
            line.startswith(report.PREFIX + " " + report.ALLOWED_HEAD) and line.endswith(" " + report.ALLOWED_TAIL)
        )
        self.assertIs(rep["allow_partial"], True)
        plan = {"partial": True, "levers_unavailable": ["P2", "P3"], "unavailable_reason": "call-site replacements"}
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(report.exit_for(0, False, plan, False, what="check"), 3)
        self.assertEqual(
            err.getvalue().strip(),
            "[mosaic-opt] NOT ACTIVE: partial activation — P2,P3 can't run on this machine (call-site replacements); "
            "exit 3 (--allow-partial records and proceeds)",
        )
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(report.exit_for(0, False, {"partial": False}, False), 0)
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(report.exit_for(1, False, dict(rep), True), report.EXIT_FAIL)
        self.assertEqual(report.exit_for(0, True, dict(rep), True), report.EXIT_FAIL)
        from mosaic_opt import cli

        self.assertIs(cli.exit_for, report.exit_for)
        self.assertEqual((cli.EXIT_OK, cli.EXIT_FAIL, cli.EXIT_USAGE, cli.EXIT_NOT_ACTIVE), (0, 1, 2, 3))


class TestDefaultModeIsFast(unittest.TestCase):
    def test_default(self):
        self.assertEqual(modes.DEFAULT_MODE, "fast")
        self.assertIn("fast", modes.MODES)
