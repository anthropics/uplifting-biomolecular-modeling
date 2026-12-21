"""Tests for `--seed` and the patched temporary copy of the driver."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

from af2ig_opt import cli, seed, stack

from . import _stubs

REAL_DRIVER = os.path.join(
    _stubs.TREE, "opt", "forward", "af2ig_kit", "patches", "patched_files", "af2_initial_guess", "predict_pdb.py"
)


class TestSeedPatch(unittest.TestCase):
    def test_patch_yields_seeded_driver(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "af2_initial_guess")
            os.makedirs(src)
            shutil.copyfile(REAL_DRIVER, os.path.join(src, "predict_pdb.py"))
            with unittest.mock.patch.dict(os.environ, {"TMPDIR": os.path.join(tmp, "tmp")}):
                os.makedirs(os.path.join(tmp, "tmp"))
                tempfile.tempdir = None
                info = seed.seeded_dir(src)
            self.assertEqual(sorted(info), ["dir", "driver"])
            self.assertTrue(info["dir"].startswith(os.path.join(tmp, "tmp")), info["dir"])
            self.assertFalse(info["dir"].startswith(src))
            before = open(REAL_DRIVER, encoding="utf-8").read().splitlines()
            after = open(info["driver"], encoding="utf-8").read().splitlines()
            self.assertEqual(len(after), len(before) + 1)
            changed = [
                (a, b)
                for a, b in zip(before, [l for l in after if not l.startswith('parser.add_argument( "-seed"')])
                if a != b
            ]
            self.assertEqual(len(changed), 3, changed)
            self.assertTrue(
                all("args.seed" in b and ("random_seed=0" in a or "PRNGKey(0)" in a) for a, b in changed), changed
            )
            self.assertEqual(sum(1 for l in after if 'parser.add_argument( "-seed", type=int, default=0' in l), 1)
            self.assertEqual(_stubs.sha256(os.path.join(src, "predict_pdb.py")), _stubs.sha256(REAL_DRIVER))
            seed.remove(info)
            self.assertFalse(os.path.exists(os.path.dirname(info["dir"])))
            tempfile.tempdir = None

    def test_patch_applies_without_fuzz_and_the_seeded_driver_compiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "af2_initial_guess")
            os.makedirs(src)
            shutil.copyfile(REAL_DRIVER, os.path.join(src, "predict_pdb.py"))
            dry = subprocess.run(
                ["patch", "-p2", "--dry-run", "--fuzz=0", "-i", seed.PATCH], cwd=src, capture_output=True, text=True
            )
            self.assertEqual(dry.returncode, 0, dry.stdout + dry.stderr)
            self.assertNotIn("fuzz", dry.stdout + dry.stderr)
            self.assertNotIn("FAILED", dry.stdout + dry.stderr)
            with unittest.mock.patch.dict(os.environ, {"TMPDIR": os.path.join(tmp, "tmp")}):
                os.makedirs(os.path.join(tmp, "tmp"))
                tempfile.tempdir = None
                info = seed.seeded_dir(src)
            try:
                self.assertEqual([f for f in os.listdir(info["dir"]) if f.endswith((".rej", ".orig"))], [])
                pc = subprocess.run(
                    [sys.executable, "-m", "py_compile", info["driver"]], capture_output=True, text=True
                )
                self.assertEqual(pc.returncode, 0, pc.stdout + pc.stderr)
                text = open(info["driver"], encoding="utf-8").read()
                lines = text.splitlines()
                k = next(
                    i for i, l in enumerate(lines) if l.startswith('parser.add_argument( "-seed", type=int, default=0')
                )
                self.assertTrue(
                    lines[k - 1].rstrip().endswith(")") and lines[k + 1].startswith('parser.add_argument( "-timers"'),
                    lines[k - 1 : k + 2],
                )
                self.assertEqual(text.count("random_seed=args.seed"), 1)
                self.assertEqual(text.count("jax.random.PRNGKey(args.seed)"), 2)
                self.assertEqual(
                    [
                        l
                        for l in lines
                        if ("random_seed=0" in l or "PRNGKey(0)" in l)
                        and not l.lstrip().startswith(
                            ("af2_util.check_residue_distances", "jax.random.PRNGKey(0), scores")
                        )
                    ],
                    [],
                )
            finally:
                seed.remove(info)
                tempfile.tempdir = None

    def test_a_garbled_seeded_driver_refuses_by_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "af2_initial_guess")
            os.makedirs(src)
            shutil.copyfile(REAL_DRIVER, os.path.join(src, "predict_pdb.py"))
            real_run = subprocess.run

            def garble(argv, **kw):
                r = real_run(argv, **kw)
                drv = os.path.join(kw["cwd"], "predict_pdb.py")
                t = open(drv, encoding="utf-8").read()
                open(drv, "w", encoding="utf-8").write(
                    t.replace(
                        'parser.add_argument( "-timers"',
                        'parser.add_argument( "-af2_dir", type=str,\nparser.add_argument( "-timers"',
                        1,
                    )
                )
                return r

            before = set(os.listdir(tempfile.gettempdir()))
            with unittest.mock.patch.object(seed.subprocess, "run", garble), self.assertRaises(RuntimeError) as cm:
                seed.seeded_dir(src)
            self.assertIn("does not compile", str(cm.exception))
            self.assertEqual(
                {d for d in os.listdir(tempfile.gettempdir()) if d.startswith("af2ig_seeded_")} - before, set()
            )

    def test_patch_does_not_apply_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "af2_initial_guess")
            os.makedirs(src)
            with open(os.path.join(src, "predict_pdb.py"), "w") as fh:
                fh.write("print('not the driver')\n")
            before = set(os.listdir(tempfile.gettempdir()))
            with self.assertRaises(RuntimeError):
                seed.seeded_dir(src)
            self.assertEqual(
                {d for d in os.listdir(tempfile.gettempdir()) if d.startswith("af2ig_seeded_")} - before, set()
            )


class TestSeedCli(unittest.TestCase):
    def _stub_seeded(self, af2ig_dir):  # Replace `seed.seeded_dir`, since the stub checkout lacks the real driver.
        dest = os.path.join(tempfile.mkdtemp(prefix="af2ig_seeded_"), "af2_initial_guess")
        shutil.copytree(af2ig_dir, dest)
        self.seeded_dirs.append(dest)
        return {"dir": dest, "driver": os.path.join(dest, "predict_pdb.py")}

    def test_no_seed_never_builds_the_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            in_dir, _ = _stubs.inputs(tmp, 2)
            out = os.path.join(tmp, "out")
            rc, so, err = _stubs.run_cli(["pred", "--mode", "off", "--pdbdir", in_dir, "--out", out], env)
            self.assertEqual(rc, 0, err)
            self.assertFalse(os.path.exists(os.path.join(out, "seeded_checkout")))
            self.assertNotIn("-seed", _stubs.records(so)[0]["argv"])
            self.assertNotIn("seed=", err)

    def test_seed_zero_is_the_unseeded_driver_and_never_builds_the_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            in_dir, _ = _stubs.inputs(tmp, 2)
            for mode in ("off", "exact"):
                out = os.path.join(tmp, "out0_" + mode)
                buf, obuf = io.StringIO(), io.StringIO()
                built = unittest.mock.Mock(side_effect=AssertionError("--seed 0 built the seeded copy"))
                stack._PINS_MOD = None
                try:
                    with unittest.mock.patch.dict(os.environ, env, clear=True), unittest.mock.patch.object(
                        cli._seed, "seeded_dir", built
                    ), contextlib.redirect_stderr(buf), contextlib.redirect_stdout(obuf):
                        rc = cli.main(["pred", "--mode", mode, "--seed", "0", "--pdbdir", in_dir, "--out", out])
                finally:
                    stack._PINS_MOD = None
                err, so = buf.getvalue(), obuf.getvalue()
                self.assertEqual(rc, 0, err)
                built.assert_not_called()
                argv = _stubs.records(so)[0]["argv"]
                self.assertNotIn("-seed", argv)
                self.assertEqual(
                    next(a for a in argv if a.endswith("predict_pdb.py")),
                    os.path.join(env["AF2IG_DIR"], "predict_pdb.py"),
                )
                self.assertNotIn("seed=", err)

    def test_seed_runs_the_seeded_copy_on_both_routes(self):
        self.seeded_dirs = []
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            in_dir, _ = _stubs.inputs(tmp, 2)
            for mode in ("off", "exact"):
                out = os.path.join(tmp, "out_" + mode)
                rc, _, err = _stubs.run_cli(
                    ["pred", "--mode", mode, "--pdbdir", in_dir, "--out", os.path.join(tmp, "out_plain_" + mode)], env
                )
                self.assertEqual(rc, 0, err)
                buf, obuf = io.StringIO(), io.StringIO()
                stack._PINS_MOD = None  # Reset the cached pins module so it reloads from the stub tree.
                try:
                    with unittest.mock.patch.dict(os.environ, env, clear=True), unittest.mock.patch.object(
                        cli._seed, "seeded_dir", self._stub_seeded
                    ), contextlib.redirect_stderr(buf), contextlib.redirect_stdout(obuf):
                        rc = cli.main(["pred", "--mode", mode, "--seed", "7", "--pdbdir", in_dir, "--out", out])
                finally:
                    stack._PINS_MOD = None
                err, so = buf.getvalue(), obuf.getvalue()
                self.assertEqual(rc, 0, err)
                records = _stubs.records(so)
                argv = records[0]["argv"]
                k = argv.index("-seed")
                self.assertEqual(argv[k + 1], "7")
                drv = next(a for a in argv if a.endswith("predict_pdb.py"))
                self.assertEqual(drv, os.path.join(self.seeded_dirs[-1], "predict_pdb.py"))
                self.assertFalse(drv.startswith(out))
                self.assertFalse(os.path.exists(os.path.dirname(self.seeded_dirs[-1])))
                self.assertEqual(sorted(os.listdir(out)), sorted(os.listdir(os.path.join(tmp, "out_plain_" + mode))))
                self.assertEqual(
                    [r["argv"][r["argv"].index("-seed") + 1] for r in records if r["kind"] == "proc_start"], ["7"]
                )
                self.assertRegex(err, r"EXIT pid=\d+ mode=%s .* seed=7" % mode)
                if mode == "off":
                    self.assertRegex(err, r"STOCK line='.* -seed 7' det=off stripped=\S+ seed=7")


if __name__ == "__main__":
    unittest.main()
