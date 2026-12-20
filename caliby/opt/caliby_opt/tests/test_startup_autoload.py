"""Test packaging, the startup .pth hook and CALIBY_OPT activation in a fresh venv."""

import glob
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from .. import __version__, stack
from ._fixtures import core_dir

OPT = stack.opt_home()
PTH = "caliby_opt_autoload.pth"


class TestStartup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.venv = os.path.join(cls.tmp, "venv")
        r = subprocess.run([sys.executable, "-m", "venv", cls.venv], capture_output=True, text=True)
        if r.returncode != 0:
            raise AssertionError(
                "venv unavailable (a precondition of this test, not a reason to skip): " + r.stderr[-300:]
            )
        cls.python = os.path.join(cls.venv, "bin", "python")
        cls.env = {
            "PATH": os.path.join(cls.venv, "bin") + os.pathsep + os.environ.get("PATH", ""),
            "HOME": cls.tmp,
            "MODEL_OPT": stack.tree_home(),
        }
        for k in (
            "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "no_proxy", "NO_PROXY", "PIP_INDEX_URL",
            "PIP_EXTRA_INDEX_URL", "PIP_TRUSTED_HOST",
        ):
            if k in os.environ:
                cls.env[k] = os.environ[k]
        r = subprocess.run(
            [cls.python, "-m", "pip", "install", "-q", "-e", core_dir(), "-e", OPT],
            capture_output=True,
            text=True,
            env=cls.env,
        )
        if r.returncode != 0:
            raise AssertionError("pip install -e failed: " + (r.stdout + r.stderr)[-1500:])
        cls.site = glob.glob(os.path.join(cls.venv, "lib", "python*", "site-packages"))[0]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _run(self, code, extra_env=None, args=None):
        env = dict(self.env)
        env.update(extra_env or {})
        return subprocess.run([self.python] + (args or ["-c", code]), capture_output=True, text=True, env=env)

    def test_pth_installed_and_inert(self):
        self.assertTrue(os.path.isfile(os.path.join(self.site, PTH)))
        with open(os.path.join(self.site, PTH)) as installed, open(os.path.join(OPT, PTH)) as shipped:
            self.assertEqual(installed.read(), shipped.read())
        code = (
            "import sys; print(sorted(m for m in sys.modules if m.startswith('caliby_opt') or m in ('torch','caliby')))"
        )
        for extra in ({}, {"CALIBY_OPT": "exact"}, {"CALIBY_OPT": "off"}):
            r = self._run(code, extra)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.strip(), "['caliby_opt', 'caliby_opt._autoload']", (extra, r.stdout))
            r2 = self._run(
                "import sys; print(sorted(m for m in sys.modules if m == 'opt_core' or m.startswith('opt_core.')))",
                extra,
            )
            self.assertEqual(r2.stdout.strip(), "[]", (extra, r2.stdout))
        r = self._run(
            "import sys; print([type(f).__name__ for f in sys.meta_path if type(f).__name__=='Finder' and f.armed])",
            {"CALIBY_OPT": "exact"},
        )
        self.assertEqual(r.stdout.strip(), "['Finder']")
        r = self._run(
            "import sys; print([type(f).__name__ for f in sys.meta_path if type(f).__name__=='Finder' and f.armed])",
            {"CALIBY_OPT": "off"},
        )
        self.assertEqual(r.stdout.strip(), "[]")
        r = self._run("pass", {"CALIBY_OPT": "turbo"})
        self.assertEqual((r.returncode, r.stderr.strip()), (0, ""), r.stderr)

    def test_env_route_refuses_before_the_package_body(self):
        fake = os.path.join(self.tmp, "fakesp")
        os.makedirs(os.path.join(fake, "caliby"), exist_ok=True)
        with open(os.path.join(fake, "caliby", "__init__.py"), "w") as fh:
            fh.write("print('BODY RAN')\n")
        code = "import caliby; print('after import')"
        r = self._run(code, {"CALIBY_OPT": "fast", "PYTHONPATH": fake})
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("[caliby-opt] NOT ACTIVE:", r.stderr)
        self.assertNotIn("BODY RAN", r.stdout)
        self.assertNotIn("after import", r.stdout)
        r = self._run(code, {"PYTHONPATH": fake})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("BODY RAN", r.stdout)
        r = self._run(code, {"CALIBY_OPT": "turbo", "PYTHONPATH": fake})
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("[caliby-opt] NOT ACTIVE: unknown CALIBY_OPT='turbo'", r.stderr)
        self.assertNotIn("BODY RAN", r.stdout)
        r = self._run(code, {"CALIBY_OPT": "exact", "PYTHONPATH": fake})
        self.assertEqual((r.returncode, r.stderr.count("NOT ACTIVE")), (3, 1), r.stderr)
        self.assertIn("[caliby-opt] WARNING: using the original code (--mode off) instead of exact mode", r.stderr)
        self.assertNotIn("BODY RAN", r.stdout)
        self.assertNotIn("Traceback", r.stderr)
        hide = os.path.join(self.tmp, "nocore")  # A shadowing `opt_core` should be located but never imported.
        os.makedirs(os.path.join(hide, "opt_core"), exist_ok=True)
        with open(os.path.join(hide, "opt_core", "__init__.py"), "w") as fh:
            fh.write("raise ImportError('opt_core hidden by the test')\n")
        r = self._run(code, {"CALIBY_OPT": "fast", "PYTHONPATH": hide + os.pathsep + fake})
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertEqual(r.stderr.count("NOT ACTIVE"), 1, r.stderr)
        self.assertIn("[caliby-opt] NOT ACTIVE: reason=core_mismatch: requires opt_core ", r.stderr)
        self.assertIn("found v? at " + hide, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertNotIn("BODY RAN", r.stdout)

    def test_console_script_and_check(self):
        r = subprocess.run(
            [os.path.join(self.venv, "bin", "caliby-opt"), "--version"], capture_output=True, text=True, env=self.env
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"caliby_opt {__version__}", r.stdout)
        r = subprocess.run(
            [os.path.join(self.venv, "bin", "caliby-opt"), "check", "--mode", "fast", "--no-gpu"],
            capture_output=True,
            text=True,
            env=self.env,
        )
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("[caliby-opt] CHECK mode=fast variant=single gpu=", r.stdout)
        self.assertIn("cannot run: A required package is missing or has the wrong version", r.stdout)
        self.assertIn("Optimizations: CALIBY_FAST_SAMPLER=2", r.stdout)
        r = subprocess.run(
            [os.path.join(self.venv, "bin", "caliby-opt"), "check", "--no-gpu"],
            capture_output=True,
            text=True,
            env=self.env,
        )
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("[caliby-opt] CHECK mode=fast variant=single gpu=", r.stdout)
        r = subprocess.run(
            [os.path.join(self.venv, "bin", "caliby-opt"), "check", "--no-gpu"],
            capture_output=True,
            text=True,
            env={**self.env, "CALIBY_OPT": "off"},
        )
        self.assertIn("[caliby-opt] CHECK mode=off variant=single gpu=", r.stdout)


if __name__ == "__main__":
    unittest.main()
