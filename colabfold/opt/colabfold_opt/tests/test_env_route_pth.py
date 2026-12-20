"""Test that run.sh checks the autoload .pth hook for `COLABFOLD_OPT` modes other than `off`.

The check is skipped when `--mode` is given.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from colabfold_opt import report, stack

OPT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUN_SH = os.path.join(os.path.dirname(OPT), "run.sh")
A3M = os.path.join(os.path.dirname(OPT), "tests", "inputs", "1BRS_AD.a3m")


class TestAutoloadHookGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        # Install from a copy, since editable installs write build files into the source tree.
        tree_copy = os.path.join(cls.tmp, "tree")
        shutil.copytree(
            os.path.dirname(OPT),
            tree_copy,
            ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "build", ".pytest_cache", "*.whl", "src"),
        )
        cls.opt_copy = os.path.join(tree_copy, "opt")
        cls.pkg_only = os.path.join(cls.tmp, "pkgonly")
        shutil.copytree(
            os.path.join(cls.opt_copy, "colabfold_opt"),
            os.path.join(cls.pkg_only, "colabfold_opt"),
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        shutil.copy(os.path.join(cls.opt_copy, "pyproject.toml"), os.path.join(cls.pkg_only, "pyproject.toml"))
        import opt_core

        cls.core_dir = os.path.dirname(os.path.dirname(os.path.abspath(opt_core.__file__)))
        cls.py = {}
        for name in ("A", "B"):
            venv = os.path.join(cls.tmp, "venv" + name)
            subprocess.run([sys.executable, "-m", "venv", venv], check=True, capture_output=True)
            cls.py[name] = os.path.join(venv, "bin", "python")
        r = subprocess.run(
            [cls.py["A"], "-m", "pip", "install", "-q", "-e", cls.core_dir, "-e", cls.opt_copy],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise unittest.SkipTest(f"editable install failed (pip needs setuptools from the index): {r.stderr[-500:]}")
        r = subprocess.run(
            [cls.py["B"], "-m", "pip", "install", "-q", "-e", cls.core_dir], capture_output=True, text=True
        )
        if r.returncode != 0:
            raise unittest.SkipTest(f"core install failed: {r.stderr[-500:]}")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def env(self, **kw):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("COLABFOLD_OPT", "AF_PALLAS_ATTN", "PYTHONPATH"))}
        e.pop("PYTHONNOUSERSITE", None)  # Drop PYTHONNOUSERSITE so the user site follows Python's default.
        e["COLABFOLD_OPT_HOME"] = os.path.dirname(self.opt_copy)
        e.update(kw)
        return e

    def run_sh(self, venv, *args, **env):
        e = self.env(**env)
        e["PATH"] = os.path.dirname(self.py[venv]) + os.pathsep + e.get("PATH", "")
        if venv == "B":
            e["PYTHONPATH"] = self.pkg_only
        # Run from a directory where the package is not importable.
        return subprocess.run(["bash", RUN_SH, *args], capture_output=True, text=True, env=e, cwd=self.tmp)

    def probe(self, venv, **env):
        code = (
            "from colabfold_opt import stack; import json; r, d = stack.autoload_pth_check(); print(json.dumps([r, d]))"
        )
        r = subprocess.run(
            [self.py[venv], "-c", code], capture_output=True, text=True, env=self.env(**env), cwd=self.tmp
        )
        self.assertEqual(r.returncode, 0, r.stderr[-400:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_e_user_site_install_passes_the_gate(self):
        venv = os.path.join(self.tmp, "venvC")
        ub = os.path.join(self.tmp, "userbase")
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", venv], check=True, capture_output=True)
        py = os.path.join(venv, "bin", "python")
        self.py["C"] = py
        r = subprocess.run(
            [py, "-c", "import site; print(site.ENABLE_USER_SITE, site.getusersitepackages())"],
            capture_output=True,
            text=True,
            env=self.env(PYTHONUSERBASE=ub),
        )
        enabled, usersite = r.stdout.split()
        self.assertEqual(enabled, "True", r.stdout)
        r = subprocess.run(
            [py, "-m", "pip", "install", "-q", "--user", "-e", self.core_dir, "-e", self.opt_copy],
            capture_output=True,
            text=True,
            env=self.env(PYTHONUSERBASE=ub),
        )
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        self.assertTrue(os.path.isfile(os.path.join(usersite, stack.PTH_NAME)), os.listdir(usersite))
        reasons, det = self.probe("C", PYTHONUSERBASE=ub)
        self.assertEqual(reasons, [], det)
        self.assertTrue(det["probe"]["live"], det)
        c = self.run_sh("C", "check", COLABFOLD_OPT="fast", PYTHONUSERBASE=ub)
        self.assertNotIn(stack.HOOK_MODULE + " does not load when", c.stdout + c.stderr)

    def refused(self, verbs):
        want = report.NOT_ACTIVE_FMT.format(prefix=report.PREFIX, reason="").rstrip()
        out = []
        for verb in verbs:
            c = self.run_sh("B", *verb, COLABFOLD_OPT="fast")
            with self.subTest(verb=verb[0]):
                self.assertEqual(c.returncode, report.EXIT_NOT_ACTIVE, (c.stdout[:300], c.stderr[:400]))
                lines = [l for l in c.stderr.splitlines() if l.startswith(report.PREFIX)]
                self.assertEqual(len(lines), 1, c.stderr[-600:])
                self.assertTrue(lines[0].startswith(want), lines[0])
                self.assertIn(stack.HOOK_MODULE + " does not load when", lines[0])
                self.assertIn("would have no effect", lines[0])
                out.append(lines[0])
        return out

    VERBS = [["check"], ["pred", A3M, "out", "--data", "."]]

    def test_a_hook_live_passes_the_gate(self):
        reasons, det = self.probe("A")
        self.assertEqual(reasons, [], det)
        self.assertTrue(det["probe"]["live"], det)
        self.assertTrue(
            det["probe"]["file"].startswith(os.path.realpath(self.opt_copy))
            or det["probe"]["file"].startswith(self.opt_copy),
            det,
        )
        c = self.run_sh("A", "check", COLABFOLD_OPT="fast")
        self.assertNotIn(stack.HOOK_MODULE + " does not load when", c.stdout + c.stderr)

    def test_b_no_pth_in_site_refuses_by_name_before_anything_runs(self):
        r = subprocess.run(
            [self.py["B"], "-c", "import colabfold_opt; print(colabfold_opt.__file__)"],
            capture_output=True,
            text=True,
            env=self.env(PYTHONPATH=self.pkg_only),
            cwd=self.tmp,
        )
        self.assertEqual(r.returncode, 0, r.stderr[-300:])
        self.assertIn("pkgonly/colabfold_opt", r.stdout)
        reasons, det = self.probe("B", PYTHONPATH=self.pkg_only)
        self.assertEqual(len(reasons), 1, det)
        self.assertFalse(det["probe"]["live"], det)
        self.assertIn("was not found in site-packages", reasons[0])
        lines = self.refused(self.VERBS)
        self.assertTrue(all("was not found in site-packages" in l for l in lines), lines)

    def test_c_pth_copied_beside_pythonpath_is_present_but_not_processed(self):
        # site.py ignores .pth files on PYTHONPATH.
        shutil.copy(os.path.join(OPT, stack.PTH_NAME), os.path.join(self.pkg_only, stack.PTH_NAME))
        try:
            reasons, det = self.probe("B", PYTHONPATH=self.pkg_only)
            self.assertEqual(len(reasons), 1, det)
            self.assertFalse(det["probe"]["live"], det)
            self.assertIn("which is not a site-packages directory", reasons[0])
            lines = self.refused(self.VERBS[:1])
            self.assertIn("which is not a site-packages directory", lines[0])
        finally:
            os.remove(os.path.join(self.pkg_only, stack.PTH_NAME))

    def test_d_mode_route_is_ungated_and_off_is_exempt(self):
        c = self.run_sh("B", "check", "--mode", "fast")
        self.assertNotIn(stack.HOOK_MODULE, c.stdout + c.stderr)
        for e in ({"COLABFOLD_OPT": "off"}, {}):
            c = self.run_sh("B", "check", **e)
            self.assertNotIn(stack.HOOK_MODULE, c.stdout + c.stderr)


if __name__ == "__main__":
    unittest.main()
