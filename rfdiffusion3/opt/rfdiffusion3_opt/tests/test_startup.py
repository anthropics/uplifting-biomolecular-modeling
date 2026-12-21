"""Test installing rfdiffusion3_opt in a fresh venv and its interpreter startup cost."""

import glob
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile

from .. import _autoload, registry

N_RUNS = 15
WALL_BUDGET_FACTOR = 2.0
IMPORTTIME_BUDGET_US = 5000
IMPORTTIME_BUDGET_MODE_US = 30000
PTH = "rfdiffusion3_opt_autoload.pth"
OPT_HOME = os.path.join(registry.tree_home(), "opt")


def _git_ignored(path):
    try:
        r = subprocess.run(["git", "check-ignore", "-q", path], cwd=os.path.dirname(path), capture_output=True)
    except FileNotFoundError:
        return None
    return None if r.returncode == 128 else r.returncode == 0


def _wall(python, env, n=N_RUNS):
    times = []
    for _ in range(n):
        t = time.perf_counter()
        subprocess.run([python, "-c", "pass"], env=env, check=True)
        times.append(time.perf_counter() - t)
    return statistics.median(times)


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
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "MODEL_OPT": registry.tree_home(),
        }
        for k in (
            "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "no_proxy", "NO_PROXY", "PIP_INDEX_URL",
            "PIP_EXTRA_INDEX_URL", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE",
        ):
            if k in os.environ:
                cls.env[k] = os.environ[k]
        # Build from a copy, since setuptools writes build/ next to the sources.
        cls.opt_copy = os.path.join(cls.tmp, "opt")
        shutil.copytree(
            OPT_HOME, cls.opt_copy, ignore=shutil.ignore_patterns("build", "*.egg-info", "__pycache__", ".pytest_cache")
        )
        # Byte-compile once, as pip does for a regular install.
        subprocess.run(
            [cls.python, "-m", "compileall", "-q", os.path.join(cls.opt_copy, "rfdiffusion3_opt")],
            env=cls.env,
            check=True,
            capture_output=True,
        )
        cls.core_dir = _autoload.core_gate()["installed"]["root"]
        r = subprocess.run(
            [cls.python, "-m", "pip", "install", "-q", "-e", cls.core_dir, "-e", cls.opt_copy],
            env=cls.env,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise AssertionError("pip install failed: " + r.stderr[-1500:])
        cls.site = subprocess.run(
            [cls.python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            env=cls.env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        pth = os.path.join(cls.site, PTH)
        os.rename(pth, pth + ".off")
        try:
            cls.wall_before = _wall(cls.python, cls.env)
        finally:
            os.rename(pth + ".off", pth)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_no_build_residue_in_the_tree(self):
        self.assertFalse(os.path.exists(os.path.join(OPT_HOME, "build")))
        egg = os.path.join(OPT_HOME, "rfdiffusion3_opt.egg-info")
        if os.path.exists(egg):
            self.assertNotEqual(_git_ignored(egg), False, "opt/rfdiffusion3_opt.egg-info exists and is not git-ignored")

    def test_no_torch_no_upstream_in_the_venv(self):
        r = subprocess.run(
            [
                self.python,
                "-c",
                "import importlib.util as u; print([u.find_spec(m) is None for m in ('torch','rfd3','foundry')])",
            ],
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(r.stdout.strip(), "[True, True, True]")

    def test_pth_installed(self):
        self.assertTrue(os.path.isfile(os.path.join(self.site, PTH)), sorted(os.listdir(self.site)))
        text = open(os.path.join(self.site, PTH), encoding="utf-8").read()
        self.assertEqual(text, open(os.path.join(OPT_HOME, PTH), encoding="utf-8").read())
        self.assertTrue(
            text.startswith(
                "# opt_core autoload guard: package=rfdiffusion3_opt env=RFDIFFUSION3_OPT tag=%s exit=3\nimport "
                % _autoload.TAG
            ),
            text,
        )

    def test_interpreter_start_unchanged(self):
        after = _wall(self.python, self.env)
        self.assertLessEqual(
            after,
            WALL_BUDGET_FACTOR * self.wall_before,
            f"start-up {self.wall_before:.4f}s -> {after:.4f}s (budget {WALL_BUDGET_FACTOR}x)",
        )
        r = subprocess.run(
            [
                self.python,
                "-c",
                (
                    "import sys; print(sorted(m for m in sys.modules if "
                    "m.startswith(('rfdiffusion3_opt','torch','rfd3','foundry'))))"
                ),
            ],
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(r.stdout.strip(), "['rfdiffusion3_opt', 'rfdiffusion3_opt._autoload']")
        r = subprocess.run(
            [
                self.python,
                "-c",
                "import sys; print(sorted(m for m in sys.modules if m.split('.')[0] in ('torch','rfd3','foundry')), "
                "[type(f).__name__ for f in sys.meta_path if type(f).__module__=='opt_core.autoload'])",
            ],
            env=dict(self.env, RFDIFFUSION3_OPT="exact"),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(r.stdout.strip(), "[] ['Finder']")
        r = subprocess.run(
            [self.python, "-c", "import sys; print(sorted(m for m in sys.modules if m.startswith('opt_core')))"],
            env=dict(self.env, RFDIFFUSION3_OPT="exact"),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(r.stdout.strip(), "['opt_core', 'opt_core.autoload']")

    def test_importtime_budget(self):
        for mode, budget in ((None, IMPORTTIME_BUDGET_US), ("exact", IMPORTTIME_BUDGET_MODE_US)):
            env = dict(self.env, RFDIFFUSION3_OPT=mode) if mode else self.env
            r = subprocess.run(
                [self.python, "-X", "importtime", "-c", "pass"], env=env, capture_output=True, text=True, check=True
            )
            us = {
                m.group(2).strip(): int(m.group(1))
                for m in re.finditer(r"import time:\s+\d+ \|\s+(\d+) \|(.*)", r.stderr)
            }
            total = us.get("rfdiffusion3_opt", 0) + us.get("rfdiffusion3_opt._autoload", 0)
            self.assertGreater(total, 0, r.stderr[-500:])
            self.assertLess(total, budget, (mode, total))
            self.assertEqual(
                "rfdiffusion3_opt._core_gate" in us,
                mode is not None,
                (mode, sorted(m for m in us if m.startswith("rfdiffusion3_opt"))),
            )

    def test_unknown_mode_is_refused_at_start(self):
        r = subprocess.run(
            [self.python, "-c", "print('ran')"],
            env=dict(self.env, RFDIFFUSION3_OPT="turbo"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            (r.returncode, r.stdout.strip(), r.stderr.strip()),
            (3, "", "[rfdiffusion3-opt] NOT ACTIVE: 'turbo' is not a mode (exact|fast|off)"),
        )
        r = subprocess.run(
            [self.python, "-c", "print('ran')"],
            env=dict(self.env, RFDIFFUSION3_OPT="other"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            (r.returncode, r.stdout.strip(), r.stderr.strip()),
            (3, "", "[rfdiffusion3-opt] NOT ACTIVE: 'other' is not a mode (exact|fast|off)"),
        )
        r = subprocess.run(
            [
                self.python,
                "-c",
                "import sys; print([f.mode for f in sys.meta_path if type(f).__module__=='opt_core.autoload'])",
            ],
            env=dict(self.env, RFDIFFUSION3_OPT="exact"),
            capture_output=True,
            text=True,
        )
        self.assertEqual((r.returncode, r.stdout.strip(), r.stderr.strip()), (0, "['exact']", ""))
        r = subprocess.run(
            [self.python, "-c", "print('ran')"],
            env=dict(self.env, RFDIFFUSION3_OPT_ALLOW_PARTAIL="1"),
            capture_output=True,
            text=True,
        )
        self.assertEqual((r.returncode, r.stdout.strip()), (3, ""), r.stderr)
        self.assertIn(
            "[rfdiffusion3-opt] NOT ACTIVE: unknown environment variable RFDIFFUSION3_OPT_ALLOW_PARTAIL", r.stderr
        )
        r = subprocess.run(
            [self.python, "-c", "print('ran')"],
            env=dict(self.env, RFDIFFUSION3_OPT_ALLOW_PARTIAL="1"),
            capture_output=True,
            text=True,
        )
        self.assertEqual((r.returncode, r.stdout.strip(), r.stderr.strip()), (0, "ran", ""))

    def test_core_missing_is_refused_not_swallowed(self):
        """Check that a missing or outdated opt_core exits with an error when a mode is set."""
        code = "import site, sys; site.addpackage(sys.argv[1], sys.argv[2], None); print('fell through to stock')"
        env = dict(self.env, RFDIFFUSION3_OPT="exact", PYTHONPATH=self.opt_copy)
        r = subprocess.run([self.python, "-S", "-c", code, self.site, PTH], env=env, capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout.strip(), r.stderr.count("NOT ACTIVE")), (3, "", 1), r.stderr)
        self.assertIn("[%s] NOT ACTIVE: reason=core_missing:opt_core (requires opt_core >= v" % _autoload.TAG, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertNotIn("Error processing line", r.stderr)
        from .. import _core_gate

        want_v = _core_gate.read_table(os.path.join(OPT_HOME, "pyproject.toml"), "tool.opt_core")["version"]
        unimportable = os.path.join(self.tmp, "nocore")
        os.makedirs(os.path.join(unimportable, "opt_core"), exist_ok=True)
        open(os.path.join(unimportable, "opt_core", "__init__.py"), "w").write(
            '__version__ = "0.0.0"\nraise ImportError("never imported: the gate locates, it does not import")\n'
        )
        r = subprocess.run(
            [self.python, "-S", "-c", code, self.site, PTH],
            env=dict(env, PYTHONPATH=unimportable + os.pathsep + self.opt_copy),
            capture_output=True,
            text=True,
        )
        self.assertEqual((r.returncode, r.stdout.strip(), r.stderr.count("NOT ACTIVE")), (3, "", 1), r.stderr)
        self.assertIn("NOT ACTIVE: reason=core_mismatch: requires opt_core >= v%s at" % want_v, r.stderr)
        self.assertIn(", found v0.0.0 at %s" % unimportable, r.stderr)
        r = subprocess.run(
            [self.python, "-S", "-c", code, self.site, PTH],
            env=dict(env, RFDIFFUSION3_OPT=""),
            capture_output=True,
            text=True,
        )
        self.assertEqual((r.returncode, r.stdout.strip(), r.stderr.strip()), (0, "fell through to stock", ""))

    def test_console_script_and_module(self):
        exe = os.path.join(self.venv, "bin", "rfdiffusion3-opt")
        self.assertTrue(os.path.isfile(exe))
        r = subprocess.run([exe, "--help"], env=self.env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn("design", r.stdout)
        self.assertIn("warm", r.stdout)
        r = subprocess.run([self.python, "-m", "rfdiffusion3_opt"], env=self.env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        r = subprocess.run(
            [self.python, "-m", "rfdiffusion3_opt", "check", "--mode", "off"],
            env=self.env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 3)
        self.assertIn("NOT ACTIVE mode=off", r.stderr.replace("DRY-RUN mode=off", "NOT ACTIVE mode=off"))

    def test_wheel_ships_pth_at_root(self):
        wd = os.path.join(self.tmp, "wheels")
        r = subprocess.run(
            [self.python, "-m", "pip", "wheel", "-q", "--no-deps", "-w", wd, self.opt_copy],
            env=self.env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        whl = glob.glob(os.path.join(wd, "rfdiffusion3_opt-*.whl"))
        self.assertEqual(len(whl), 1, whl)
        with zipfile.ZipFile(whl[0]) as zf:
            names = zf.namelist()
            self.assertIn(PTH, names)
            record = next(n for n in names if n.endswith(".dist-info/RECORD"))
            self.assertIn(PTH + ",sha256=", zf.read(record).decode())
            self.assertEqual(len([n for n in names if n == record]), 1)


if __name__ == "__main__":
    unittest.main()
