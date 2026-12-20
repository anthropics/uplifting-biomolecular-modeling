"""Tests for the launcher that runs predict_pdb.py in mode `off`."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

from af2ig_opt import cli, stack, stock_cli
from . import _stubs


class TestStockCaller(unittest.TestCase):
    def test_clean_env(self):
        env = {
            "AF2IG_OPT": "exact",
            "AF2IG_OPT_FORCE": "1",
            "JAX_COMPILATION_CACHE_DIR": "/c",
            "AF2_SUBBATCH_SIZE": "0",
            "CUDA_MPS_PIPE_DIRECTORY": "/x",
            "XLA_FLAGS": "--xla_gpu_autotune_level=0",
            "AF2_PARAMS": "/p",
            "AF2IG_DIR": "/d",
            "PATH": "/bin",
        }
        prefixes = [
            "AF2IG_OPT",
            "JAX_COMPILATION_CACHE_DIR",
            "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
            "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES",
            "AF2_SUBBATCH_SIZE",
        ]
        with unittest.mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(stock_cli.stock_environment(stack.pins())[0], prefixes)
            out, stripped = cli.child_env(None)
        self.assertEqual(stripped, ["AF2IG_OPT", "AF2IG_OPT_FORCE", "AF2_SUBBATCH_SIZE", "JAX_COMPILATION_CACHE_DIR"])
        self.assertEqual(set(out), {"CUDA_MPS_PIPE_DIRECTORY", "XLA_FLAGS", "AF2_PARAMS", "AF2IG_DIR", "PATH"})

    def test_stock_route_passes_only_inputs_and_outputs(self):
        argv = cli.driver_args("/in", "/out", "/params", "/out/timers.jsonl")
        self.assertEqual(
            argv,
            [
                "-pdbdir", "/in", "-outpdbdir", "/out/pdbs", "-scorefilename", "/out/out.sc",
                "-checkpoint_name", "/out/check.point", "-af2_dir", "/params", "-timers", "/out/timers.jsonl",
            ],
        )
        self.assertEqual(
            [a for a in argv if a.startswith("-")],
            ["-pdbdir", "-outpdbdir", "-scorefilename", "-checkpoint_name", "-af2_dir", "-timers"],
        )

    def test_proof_flags(self):
        pins = {
            "stock_environment": {
                "must_be_absent_prefixes": ["AF2IG_OPT"],
                "recipe_exceptions": ["XLA_FLAGS"],
                "pass_through": [],
            }
        }
        P = stock_cli.proof(pins, 0, sys.executable, [sys.executable, "-I", "-u", "d.py", "-pdbdir", "x", "-fast"], [])
        self.assertEqual(P["lever_flags_in_argv"], ["-fast"])
        self.assertFalse(P["ok"])

    def test_fresh_interpreter_runs_the_driver(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            in_dir, names = _stubs.inputs(tmp, 1)
            out = os.path.join(tmp, "out")
            os.makedirs(out)
            driver = os.path.join(env["AF2IG_DIR"], "predict_pdb.py")
            cmd = [
                sys.executable, "-I", "-m", "af2ig_opt.stock_cli", "--pins", os.path.join(tree, "stock", "PINS.json"),
                "--det", "0", "--python", sys.executable, "--driver", driver, "--", "-pdbdir", in_dir,
                "-outpdbdir", os.path.join(out, "pdbs"), "-scorefilename", os.path.join(out, "out.sc"),
                "-checkpoint_name", os.path.join(out, "check.point"), "-af2_dir", env["AF2_PARAMS"],
                "-timers", os.path.join(out, "timers.jsonl"),
            ]
            # Remove `AF2IG_OPT*` environment variables, as `cli.child_env` does.
            env = {k: v for k, v in env.items() if not k.startswith("AF2IG_OPT")}
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            prefixes = stock_cli.stock_environment(json.load(open(os.path.join(tree, "stock", "PINS.json"))))[0]
            self.assertIn(
                f"[af2ig-opt stock] ENV-CLEAN ok: absent={','.join(prefixes)} kit_modules=none kit_dirs=none "
                "no_user_site=True autoload=none package_modules=af2ig_opt det=0\n",
                r.stderr,
            )
            self.assertEqual(r.stderr.count("ENV-CLEAN"), 1)
            self.assertNotIn("NOT STOCK", r.stderr)
            self.assertTrue(os.path.isfile(os.path.join(out, "pdbs", names[0] + "_af2pred.pdb")))
            first = json.loads(open(os.path.join(out, "timers.jsonl")).readline())
            self.assertEqual(first["kind"], "proc_start")
            self.assertEqual(first["argv"][0], driver)
            self.assertNotIn("-fast", first["argv"])
            self.assertEqual(sorted(os.listdir(out)), ["check.point", "out.sc", "pdbs", "timers.jsonl"])
            bad = dict(env, JAX_COMPILATION_CACHE_DIR="/tmp/c")
            out2 = os.path.join(tmp, "out2")
            os.makedirs(out2)
            cmd2 = list(cmd)
            cmd2[cmd2.index("-outpdbdir") + 1] = os.path.join(out2, "pdbs")
            r = subprocess.run(cmd2, env=bad, capture_output=True, text=True)
            self.assertEqual(r.returncode, stock_cli.EXIT_REFUSED)
            self.assertIn("REFUSED", r.stderr)
            self.assertIn(
                "[af2ig-opt stock] NOT STOCK: mode off needs a clean process, so nothing ran. Found: forbidden "
                "environment variables ['JAX_COMPILATION_CACHE_DIR'], kit modules [], kit directories [], autoload "
                "finders [], kit sitecustomize None, torch loaded False; af2ig_opt modules [], kit folders on "
                "sys.path [], optimization flags []",
                r.stderr,
            )
            self.assertNotIn("ENV-CLEAN", r.stderr)
            self.assertEqual(os.listdir(out2), [])

    def test_refusals_by_name_before_the_driver_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            pins_path = os.path.join(tree, "stock", "PINS.json")
            kit_dir = os.path.join(tree, "opt", "forward", "af2ig_kit")
            os.makedirs(kit_dir)

            def run(tag):
                argv = [
                    "--pins", pins_path, "--det", "0", "--python", sys.executable,
                    "--driver", os.path.join(env["AF2IG_DIR"], "predict_pdb.py"), "--", "-pdbdir", "/in",
                    "-outpdbdir", "/out/pdbs",
                ]
                err = io.StringIO()
                clean = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith(("AF2IG_OPT", "AF2_SUBBATCH", "JAX_COMPILATION", "JAX_PERSISTENT", "CUDA_MPS_"))
                }
                with unittest.mock.patch.dict(os.environ, clean, clear=True), unittest.mock.patch.object(
                    stock_cli.os, "execv"
                ) as start, contextlib.redirect_stderr(err):
                    rc = stock_cli.main(argv)
                return rc, err.getvalue(), start

            # This process has already imported other af2ig_opt modules, so expect a rejection.
            rc, err, start = run("modules")
            self.assertEqual(rc, stock_cli.EXIT_REFUSED)
            start.assert_not_called()
            self.assertIn("[af2ig-opt stock] NOT STOCK: ", err)
            self.assertIn("af2ig_opt modules [", err)
            self.assertIn("'af2ig_opt.cli'", err)
            self.assertIn("so nothing ran", err)
            self.assertIn("[af2ig-opt] stock_cli REFUSED: ", err)
            self.assertNotIn("ENV-CLEAN", err)
            sys.path.insert(0, kit_dir)
            try:
                rc, err, start = run("kitdir")
            finally:
                sys.path.remove(kit_dir)
            self.assertEqual(rc, stock_cli.EXIT_REFUSED)
            start.assert_not_called()
            self.assertIn(f"kit directories ['{kit_dir}']", err)
            self.assertIn(f"kit folders on sys.path ['{kit_dir}']", err)
            Finder = type("StubKitFinder", (), {"armed": True, "find_spec": lambda self, *a, **k: None})
            Finder.__module__ = "stubkit._autoload"
            finder = Finder()
            sys.meta_path.insert(0, finder)
            try:
                rc, err, start = run("autoload")
            finally:
                sys.meta_path.remove(finder)
            self.assertEqual(rc, stock_cli.EXIT_REFUSED)
            start.assert_not_called()
            self.assertIn("autoload finders ['StubKitFinder']", err)


if __name__ == "__main__":
    unittest.main()
