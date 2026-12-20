"""Test packaging and interpreter startup with the esmfold2_opt autoload .pth.

Runs in a temporary venv.
"""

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

from esmfold2_opt import stack

N_RUNS = 15
WALL_BUDGET_FACTOR = 3.0  # Allowed slowdown of a bare `python -c pass` after install.
IMPORTTIME_BUDGET_US = 30000  # Import-time limit for the autoload hook, in microseconds.
PTH = "esmfold2_opt_autoload.pth"
FINDER_MODULE = "opt_core.autoload"
TRIGGER = "transformers.models.esmfold2"
UNKNOWN_MODE_LINE = "[esmfold2-opt] NOT ACTIVE: unknown ESMFOLD2_OPT='turbo' (expected exact|fast|off|big)"
FINDERS = f"[type(f).__name__ for f in sys.meta_path if type(f).__module__ == {FINDER_MODULE!r}]"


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
        }
        for k in (
            "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "no_proxy", "NO_PROXY", "PIP_INDEX_URL",
            "PIP_EXTRA_INDEX_URL", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE",
        ):
            if k in os.environ:
                cls.env[k] = os.environ[k]
        cls.wall_before = _wall(cls.python, cls.env)
        # Install editable, since the opt_core pin check reads pyproject.toml from the source tree.
        from opt_core.gates import core_pin

        core_dir = core_pin(os.path.join(stack.opt_home(), "pyproject.toml"))["abs_path"]
        r = subprocess.run(
            [cls.python, "-m", "pip", "install", "-q", "-e", core_dir, "-e", stack.opt_home()],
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
        # Stub `transformers.models.esmfold2` package whose import triggers the autoload finder.
        cls.stub = os.path.join(cls.tmp, "stub")
        os.makedirs(os.path.join(cls.stub, *TRIGGER.split(".")))
        for i in range(1, len(TRIGGER.split(".")) + 1):
            open(os.path.join(cls.stub, *TRIGGER.split(".")[:i], "__init__.py"), "w").close()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_no_torch_no_upstream_in_the_venv(self):
        r = subprocess.run(
            [
                self.python,
                "-c",
                "import importlib.util as u; print([u.find_spec(m) is None for m in ('torch','esm','transformers')])",
            ],
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(r.stdout.strip(), "[True, True, True]")

    def test_run_sh_hook_live_gate_env_route_two_venvs(self):
        """Check that run.sh rejects a non-`off` ESMFOLD2_OPT when the autoload hook is not live."""
        from esmfold2_opt import pth_gate

        self.assertEqual(pth_gate.PTH_NAME, PTH)
        run_sh = os.path.join(os.path.dirname(stack.opt_home()), "run.sh")
        venv_b = os.path.join(self.tmp, "venv_b")
        subprocess.run([sys.executable, "-m", "venv", venv_b], capture_output=True, text=True, check=True)
        from opt_core.gates import core_pin

        core_src = core_pin(os.path.join(stack.opt_home(), "pyproject.toml"))["abs_path"]
        pkg_copy = os.path.join(self.tmp, "pkg_copy")
        os.makedirs(pkg_copy)
        shutil.copytree(
            os.path.join(stack.opt_home(), "esmfold2_opt"),
            os.path.join(pkg_copy, "esmfold2_opt"),
            ignore=shutil.ignore_patterns("__pycache__", "tests"),
        )
        # Point HF_HOME at an existing directory so the weights check passes.
        base_b = dict(self.env, PATH=os.path.join(venv_b, "bin") + os.pathsep + self.env["PATH"], HF_HOME=self.tmp)
        for label, pythonpath, diag in (
            ("B1", stack.opt_home(), "was found at"),
            ("B2", pkg_copy, "not found in site directories"),
        ):
            env_b = dict(base_b, PYTHONPATH=pythonpath + os.pathsep + core_src)
            for verb in ("check", "pred"):
                rb = subprocess.run(
                    ["bash", run_sh, verb, "--variant", "fast"],
                    env=dict(env_b, ESMFOLD2_OPT="exact"),
                    capture_output=True,
                    text=True,
                    timeout=120,
                    cwd=self.tmp,
                )
                self.assertEqual(rb.returncode, 3, (label, verb, rb.stderr[-600:]))
                lines = [l for l in rb.stderr.splitlines() if l.strip()]
                self.assertEqual(len(lines), 1, rb.stderr[-600:])
                self.assertTrue(
                    lines[0].startswith("[esmfold2-opt] NOT ACTIVE: cannot use ESMFOLD2_OPT because "), lines[0]
                )
                self.assertIn("at startup: " + PTH + " " + diag, lines[0])
                self.assertIn("pip install -e", lines[0])
            rb = subprocess.run(
                ["bash", run_sh, "pred", "--mode", "exact", "--variant", "fast"],
                env=env_b,
                capture_output=True,
                text=True,
                timeout=120,
                cwd=self.tmp,
            )
            self.assertNotIn("does not load esmfold2_opt._autoload", rb.stderr, (label, rb.stderr[-400:]))
            self.assertIn("original ESMFold2 packages", rb.stderr, (label, rb.stderr[-400:]))
            for env_off in (dict(env_b, ESMFOLD2_OPT="off"), env_b):
                rb = subprocess.run(
                    [
                        "bash",
                        run_sh,
                        "pred",
                        "--variant",
                        "fast",
                        *(["--mode", "off"] if "ESMFOLD2_OPT" not in env_off else []),
                    ],
                    env=env_off,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    cwd=self.tmp,
                )
                self.assertNotIn("does not load esmfold2_opt._autoload", rb.stderr, (label, rb.stderr[-400:]))
        ra = subprocess.run(
            ["bash", run_sh, "check", "--variant", "fast"],
            env=dict(self.env, HF_HOME=self.tmp, ESMFOLD2_OPT="exact"),
            capture_output=True,
            text=True,
            timeout=120,
            cwd=self.tmp,
        )
        self.assertNotIn("does not load esmfold2_opt._autoload", ra.stderr, ra.stderr[-600:])
        venv_c = os.path.join(self.tmp, "venv_c")
        userbase = os.path.join(self.tmp, "userbase")
        subprocess.run(
            [sys.executable, "-m", "venv", "--system-site-packages", venv_c], capture_output=True, text=True, check=True
        )
        env_c = dict(
            self.env,
            PATH=os.path.join(venv_c, "bin") + os.pathsep + self.env["PATH"],
            PYTHONUSERBASE=userbase,
            HF_HOME=self.tmp,
        )
        rc_ = subprocess.run(
            [
                os.path.join(venv_c, "bin", "python"), "-m", "pip", "install", "-q", "--user", "-e", core_src,
                "-e", stack.opt_home(),
            ],
            env=env_c,
            capture_output=True,
            text=True,
        )
        self.assertEqual(rc_.returncode, 0, "user-site pip install failed: " + rc_.stderr[-800:])
        user_site = subprocess.run(
            [os.path.join(venv_c, "bin", "python"), "-c", "import site; print(site.getusersitepackages())"],
            env=env_c,
            capture_output=True,
            text=True,
        ).stdout.strip()
        self.assertTrue(
            os.path.isfile(os.path.join(user_site, PTH)),
            (user_site, sorted(os.listdir(user_site)) if os.path.isdir(user_site) else None),
        )
        rg = subprocess.run(
            [os.path.join(venv_c, "bin", "python"), "-m", "esmfold2_opt.pth_gate"],
            env=env_c,
            capture_output=True,
            text=True,
            cwd=self.tmp,
        )
        self.assertEqual(
            (rg.returncode, rg.stderr),
            (0, ""),
            "the user-site install must pass the gate (the probe is the route's own python, the user site enabled)",
        )
        rcheck = subprocess.run(
            ["bash", run_sh, "check", "--variant", "fast"],
            env=dict(env_c, ESMFOLD2_OPT="exact"),
            capture_output=True,
            text=True,
            timeout=120,
            cwd=self.tmp,
        )
        self.assertNotIn("does not load esmfold2_opt._autoload", rcheck.stderr, rcheck.stderr[-600:])
        rno = subprocess.run(
            [os.path.join(venv_c, "bin", "python"), "-m", "esmfold2_opt.pth_gate"],
            env=dict(env_c, PYTHONNOUSERSITE="1", PYTHONPATH=stack.opt_home() + os.pathsep + core_src),
            capture_output=True,
            text=True,
            cwd=self.tmp,
        )
        sys_sites = subprocess.run(
            [os.path.join(venv_c, "bin", "python"), "-c", "import site; print(chr(10).join(site.getsitepackages()))"],
            env=dict(env_c, PYTHONNOUSERSITE="1"),
            capture_output=True,
            text=True,
        ).stdout.split()
        if any(os.path.isfile(os.path.join(d, PTH)) for d in sys_sites):
            self.skipTest(
                f"the interpreter's system site already carries {PTH} ({sys_sites}): with the user site disabled the "
                "hook is still live from the system site, so the user-site-disabled refusal has no premise here (run "
                "from an interpreter without the kit installed system-wide to exercise it)"
            )
        self.assertEqual(rno.returncode, 3, rno.stderr[-400:])
        self.assertIn("user site", rno.stderr)
        rg = subprocess.run(
            [self.python, "-m", "esmfold2_opt.pth_gate"], env=self.env, capture_output=True, text=True, cwd=self.tmp
        )
        self.assertEqual((rg.returncode, rg.stderr), (0, ""))
        self.assertTrue(pth_gate.hook_live(self.python))

    def _mutated_tree(self, drop_marker: str, label: str) -> str:
        """Copy run.sh without the block from `drop_marker` to its closing `fi`."""
        tree = os.path.dirname(stack.opt_home())
        mut = os.path.join(self.tmp, label)
        os.makedirs(mut, exist_ok=True)
        for d in ("stock", "opt", "configs"):
            if os.path.exists(os.path.join(tree, d)) and not os.path.exists(os.path.join(mut, d)):
                os.symlink(os.path.join(tree, d), os.path.join(mut, d))
        lines = open(os.path.join(tree, "run.sh"), encoding="utf-8").read().split("\n")
        i = next(n for n, l in enumerate(lines) if drop_marker in l)
        j = next(n for n in range(i, len(lines)) if lines[n].strip() == "fi")
        open(os.path.join(mut, "run.sh"), "w", encoding="utf-8").write("\n".join(lines[:i] + lines[j + 1 :]))
        return os.path.join(mut, "run.sh")

    def test_env_route_probes_survive_the_core_gate_at_interpreter_start(self):
        from esmfold2_opt.tests.test_core_missing import shadow_core

        run_sh = os.path.join(os.path.dirname(stack.opt_home()), "run.sh")
        env_file = os.path.join(os.path.dirname(stack.opt_home()), "configs", "h100.env")
        stale = shadow_core(os.path.join(self.tmp, "stale_core"), version="0.0.1")
        env = dict(self.env, PYTHONPATH=stale, ESMFOLD2_OPT="exact", HF_HOME=self.tmp)
        probes = (
            (["bash", run_sh, "check", "--variant", "fast"], "run.sh env route"),
            (["bash", "-c", f'source "{env_file}" || exit $?; echo REACHED'], "configs/h100.env"),
        )
        for cmd, what in probes:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180, cwd=self.tmp)
            lines = [l for l in r.stderr.splitlines() if l.strip()]
            self.assertEqual(r.returncode, 3, (what, r.stderr[-600:]))
            self.assertTrue(
                lines
                and all(
                    l.startswith("[esmfold2-opt] NOT ACTIVE: reason=core_mismatch: requires opt_core ") for l in lines
                ),
                (what, lines),
            )
            for false_diag in (
                "is out of date (cannot import esmfold2_opt.pth_gate)",
                "is not installed",
                "does not load esmfold2_opt._autoload",
                "not importable",
            ):
                self.assertNotIn(false_diag, r.stderr, what)
            self.assertNotIn("REACHED", r.stdout, what)
        ok = subprocess.run(
            ["bash", run_sh, "check", "--variant", "fast"],
            env=dict(self.env, ESMFOLD2_OPT="exact", HF_HOME=self.tmp),
            capture_output=True,
            text=True,
            timeout=180,
            cwd=self.tmp,
        )
        self.assertNotIn("reason=core_", ok.stderr, ok.stderr[-400:])

    def test_run_sh_hook_gate_mutation_stale_copy_and_older_package(self):
        run_sh = os.path.join(os.path.dirname(stack.opt_home()), "run.sh")
        from opt_core.gates import core_pin

        core_src = core_pin(os.path.join(stack.opt_home(), "pyproject.toml"))["abs_path"]
        venv_b = os.path.join(self.tmp, "venv_mut")
        subprocess.run([sys.executable, "-m", "venv", venv_b], capture_output=True, text=True, check=True)
        env_b = dict(
            self.env,
            PATH=os.path.join(venv_b, "bin") + os.pathsep + self.env["PATH"],
            HF_HOME=self.tmp,
            PYTHONPATH=stack.opt_home() + os.pathsep + core_src,
            ESMFOLD2_OPT="exact",
        )
        rb = subprocess.run(
            ["bash", run_sh, "check", "--variant", "fast"],
            env=env_b,
            capture_output=True,
            text=True,
            timeout=120,
            cwd=self.tmp,
        )
        self.assertEqual(rb.returncode, 3, rb.stderr[-600:])
        self.assertIn("does not load esmfold2_opt._autoload", rb.stderr)
        mutated = self._mutated_tree("env route only", "tree_no_gate")
        rm = subprocess.run(
            ["bash", mutated, "check", "--variant", "fast"],
            env=env_b,
            capture_output=True,
            text=True,
            timeout=120,
            cwd=self.tmp,
        )
        self.assertNotIn("does not load esmfold2_opt._autoload", rm.stderr, rm.stderr[-600:])
        self.assertIn("original ESMFold2 packages", rm.stderr, rm.stderr[-600:])
        site_b = subprocess.run(
            [os.path.join(venv_b, "bin", "python"), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            env=env_b,
            capture_output=True,
            text=True,
        ).stdout.strip()
        open(os.path.join(site_b, PTH), "w").write("# a stale copy: not the hook line\n")
        rs_ = subprocess.run(
            ["bash", run_sh, "check", "--variant", "fast"],
            env=env_b,
            capture_output=True,
            text=True,
            timeout=120,
            cwd=self.tmp,
        )
        self.assertEqual(rs_.returncode, 3, rs_.stderr[-600:])
        line = [l for l in rs_.stderr.splitlines() if "NOT ACTIVE" in l][0]
        self.assertIn("at startup: " + os.path.join(site_b, PTH), line)
        self.assertIn("expected the contents of ", line)
        self.assertIn("esmfold2_opt_autoload.pth", line)
        os.remove(os.path.join(site_b, PTH))
        old_pkg = os.path.join(self.tmp, "pkg_old")
        os.makedirs(old_pkg)
        shutil.copytree(
            os.path.join(stack.opt_home(), "esmfold2_opt"),
            os.path.join(old_pkg, "esmfold2_opt"),
            ignore=shutil.ignore_patterns("__pycache__", "tests", "pth_gate.py"),
        )
        ro = subprocess.run(
            ["bash", run_sh, "check", "--variant", "fast"],
            env=dict(env_b, PYTHONPATH=old_pkg + os.pathsep + core_src),
            capture_output=True,
            text=True,
            timeout=120,
            cwd=self.tmp,
        )
        self.assertEqual(ro.returncode, 3, ro.stderr[-600:])
        self.assertIn(
            "[esmfold2-opt] NOT ACTIVE: the installed esmfold2_opt ("
            + os.path.join(old_pkg, "esmfold2_opt")
            + ") is out of date (cannot import esmfold2_opt.pth_gate)",
            ro.stderr,
        )
        self.assertNotIn("No module named", ro.stderr)

    def test_run_sh_weights_gate_refuses_by_name_and_defaults_to_offline(self):
        run_sh = os.path.join(os.path.dirname(stack.opt_home()), "run.sh")
        base = {k: v for k, v in self.env.items() if k not in ("HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
        for verb in ("pred", "warm"):
            r = subprocess.run(
                ["bash", run_sh, verb, "--mode", "off" if verb == "pred" else "fast", "--variant", "fast"],
                env=base,
                capture_output=True,
                text=True,
                timeout=120,
                cwd=self.tmp,
            )
            self.assertEqual(r.returncode, 3, (verb, r.stderr[-400:]))
            self.assertTrue(
                r.stderr.strip().startswith("[esmfold2-opt] NOT ACTIVE: HF_HOME is not set"), (verb, r.stderr[-400:])
            )
        r = subprocess.run(
            ["bash", run_sh, "pred", "--mode", "off", "--variant", "fast"],
            env=dict(base, HF_HOME=os.path.join(self.tmp, "nope")),
            capture_output=True,
            text=True,
            timeout=120,
            cwd=self.tmp,
        )
        self.assertEqual(r.returncode, 3, r.stderr[-400:])
        self.assertTrue(
            r.stderr.strip().startswith(
                "[esmfold2-opt] NOT ACTIVE: weights directory HF_HOME=" + os.path.join(self.tmp, "nope") + " not found"
            ),
            r.stderr[-400:],
        )
        tr_ = subprocess.run(
            ["bash", "-x", run_sh, "pred", "--mode", "off", "--variant", "fast"],
            env=dict(base, HF_HOME=self.tmp),
            capture_output=True,
            text=True,
            timeout=120,
            cwd=self.tmp,
        )
        self.assertIn("export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1", tr_.stderr, tr_.stderr[-800:])
        self.assertNotIn(" HF_HOME", tr_.stderr)
        tr2 = subprocess.run(
            ["bash", "-x", run_sh, "pred", "--mode", "off", "--variant", "fast"],
            env=dict(base, HF_HOME=self.tmp, HF_HUB_OFFLINE="0"),
            capture_output=True,
            text=True,
            timeout=120,
            cwd=self.tmp,
        )
        self.assertIn("export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1", tr2.stderr, tr2.stderr[-800:])

    def test_pth_installed(self):
        self.assertTrue(os.path.isfile(os.path.join(self.site, PTH)), sorted(os.listdir(self.site)))
        from esmfold2_opt import pth_gate

        self.assertEqual(open(os.path.join(self.site, PTH)).read().strip(), pth_gate.pth_text())
        self.assertIn("import esmfold2_opt._autoload", pth_gate.pth_text())
        self.assertTrue(
            pth_gate.pth_text().startswith(
                "# opt_core autoload guard: package=esmfold2_opt env=ESMFOLD2_OPT tag=esmfold2-opt exit=3"
            )
        )

    def _py(self, code, **env):
        return subprocess.run([self.python, "-c", code], env=dict(self.env, **env), capture_output=True, text=True)

    def test_interpreter_start_unchanged(self):
        after = _wall(self.python, self.env)
        self.assertLessEqual(
            after,
            WALL_BUDGET_FACTOR * self.wall_before,
            f"start-up {self.wall_before:.4f}s -> {after:.4f}s (budget {WALL_BUDGET_FACTOR}x)",
        )
        loaded = (
            "import sys; print(sorted(m for m in sys.modules if "
            "m.startswith(('esmfold2_opt','opt_core','torch','esm','transformers'))))"
        )
        for env in ({}, {"ESMFOLD2_OPT": "off"}, {"ESMFOLD2_OPT": " OFF "}, {"ESMFOLD2_OPT_FORCE": "1"}):
            r = self._py(loaded, **env)
            self.assertEqual(
                (r.returncode, r.stdout.strip()),
                (0, "['esmfold2_opt', 'esmfold2_opt._autoload']"),
                (env, r.stderr[-500:]),
            )
        r = self._py(
            "import sys; print(sorted(m for m in sys.modules if m.split('.')[0] in ('torch','esm','transformers')), "
            + FINDERS
            + ")",
            ESMFOLD2_OPT="fast",
            ESMFOLD2_VARIANT="fast",
        )
        self.assertEqual(r.stdout.strip(), "[] ['Finder']", r.stderr[-500:])
        self.assertNotIn(
            "opt_core.gates", self._py("import sys; print(sorted(sys.modules))", ESMFOLD2_OPT="fast").stdout
        )

    def test_known_mode_arms_the_finder_case_folded(self):
        for raw, mode in (("exact", "exact"), ("FAST", "fast"), (" Exact ", "exact")):
            r = self._py(
                "import sys; f = [f for f in sys.meta_path if type(f).__module__ == %r]; print(len(f), f[0].mode, "
                "f[0].armed, f[0].spec.package, f[0].spec.triggers)" % FINDER_MODULE,
                ESMFOLD2_OPT=raw,
            )
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            self.assertEqual(
                r.stdout.strip(),
                f"1 {mode} True esmfold2_opt ('transformers.models.esmfold2', 'esm.models.esmfold2')",
                raw,
            )

    def test_probe_survives_and_the_trigger_import_fires(self):
        env = {"PYTHONPATH": self.stub}
        fire = f"import {TRIGGER}; print('REACHED')"
        probe = (
            f"import importlib.util as u, sys; assert u.find_spec({TRIGGER!r}) is not None; " + FINDERS + "[0]; " + fire
        )
        for code in (fire, probe):
            r = self._py(code, ESMFOLD2_OPT="exact", **env)
            self.assertEqual(r.returncode, 3, (code, r.stderr[-1200:]))
            self.assertIn("[esmfold2-opt] NOT ACTIVE: ", r.stderr)
            self.assertNotIn("Traceback", r.stderr)
            self.assertNotIn("REACHED", r.stdout)
        r = self._py(fire + "; import sys; print(" + FINDERS + ")", **env)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "REACHED\n[]"), r.stderr[-500:])
        r = self._py(fire + "; import sys; print(" + FINDERS + ")", ESMFOLD2_OPT="off", **env)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "REACHED\n[]"), r.stderr[-500:])
        self.assertNotIn("[esmfold2-opt]", r.stderr)

    def test_pending_mode_refuses_at_the_trigger(self):
        from esmfold2_opt.tests.test_merge_locks import TABLE_PENDING

        fire = f"import {TRIGGER}; print('REACHED')"
        for mode in TABLE_PENDING + tuple(" " + m.capitalize() + " " for m in TABLE_PENDING):
            r = self._py(fire, ESMFOLD2_OPT=mode, PYTHONPATH=self.stub)
            self.assertEqual(r.returncode, 3, (mode, r.stderr[-1200:]))
            self.assertIn(
                f"[esmfold2-opt] NOT ACTIVE: unknown mode {mode.strip().lower()!r}; expected one of ",
                r.stderr,
                (mode, r.stderr[-800:]),
            )
            self.assertNotIn("Traceback", r.stderr)
            self.assertNotIn("REACHED", r.stdout)

    def test_python_S_is_untouched(self):
        r = subprocess.run(
            [self.python, "-S", "-c", "import sys; print('REACHED', " + FINDERS + ", 'esmfold2_opt' in sys.modules)"],
            env=dict(self.env, ESMFOLD2_OPT="turbo"),
            capture_output=True,
            text=True,
        )
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "REACHED [] False"), r.stderr[-500:])
        self.assertNotIn("[esmfold2-opt]", r.stderr)

    def test_importtime_budget(self):
        r = subprocess.run(
            [self.python, "-X", "importtime", "-c", "pass"],
            env=dict(self.env, ESMFOLD2_OPT="fast"),
            capture_output=True,
            text=True,
            check=True,
        )
        us = {
            m.group(2).strip(): int(m.group(1)) for m in re.finditer(r"import time:\s+\d+ \|\s+(\d+) \|(.*)", r.stderr)
        }
        total = us.get("esmfold2_opt", 0) + us.get("esmfold2_opt._autoload", 0)
        self.assertGreater(total, 0, r.stderr[-500:])
        print(f"importtime esmfold2_opt+_autoload = {total} us (budget {IMPORTTIME_BUDGET_US})")
        self.assertLess(total, IMPORTTIME_BUDGET_US)

    def test_unknown_mode_exits_not_active(self):
        r = self._py("print('REACHED')", ESMFOLD2_OPT="turbo")
        self.assertEqual(r.returncode, 3, r.stderr[-800:])
        self.assertEqual(r.stderr.strip().splitlines()[-1], UNKNOWN_MODE_LINE)
        self.assertNotIn("Traceback", r.stderr)
        self.assertNotIn("REACHED", r.stdout)
        r = self._py("print('REACHED')", ESMFOLD2_OPT="turbo", PYTHONPATH=self.stub)
        self.assertEqual((r.returncode, r.stdout), (3, ""), r.stderr[-800:])

    def test_undeclared_switch_name_exits_not_active(self):
        r = subprocess.run(
            [self.python, "-c", "print('REACHED')"],
            env=dict(self.env, ESMFOLD2_OPT_MODE="exact"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 3, r.stderr[-800:])
        self.assertIn("[esmfold2-opt] NOT ACTIVE: unknown environment variable ESMFOLD2_OPT_MODE", r.stderr)
        self.assertNotIn("REACHED", r.stdout)
        r = subprocess.run(
            [self.python, "-c", "print('REACHED')"],
            env=dict(self.env, ESMFOLD2_OPT_FORCE="1"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr[-800:])

    def test_console_script_and_module(self):
        exe = os.path.join(self.venv, "bin", "esmfold2-opt")
        self.assertTrue(os.path.isfile(exe))
        r = subprocess.run([exe, "--help"], env=self.env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn("commands", r.stdout)
        self.assertIn("pred", r.stdout)
        r = subprocess.run([self.python, "-m", "esmfold2_opt"], env=self.env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        r = subprocess.run(
            [self.python, "-m", "esmfold2_opt", "check", "--mode", "off", "--variant", "fast"],
            env=self.env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0)
        self.assertIn("NOT ACTIVE: mode off", r.stderr)

    def test_wheel_ships_pth_at_root(self):
        wd = os.path.join(self.tmp, "wheels")
        r = subprocess.run(
            [self.python, "-m", "pip", "wheel", "-q", "--no-deps", "-w", wd, stack.opt_home()],
            env=self.env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        whl = glob.glob(os.path.join(wd, "esmfold2_opt-*.whl"))
        self.assertEqual(len(whl), 1, whl)
        with zipfile.ZipFile(whl[0]) as zf:
            names = zf.namelist()
            self.assertIn(PTH, names)
            record = next(n for n in names if n.endswith(".dist-info/RECORD"))
            self.assertIn(PTH + ",sha256=", zf.read(record).decode())
            self.assertEqual(len([n for n in names if n == record]), 1)


if __name__ == "__main__":
    unittest.main()
