"""Test that run.sh rejects CHAI1_OPT without --mode unless the autoload hook is live."""

import glob
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OPT = os.path.abspath(os.path.join(HERE, "..", ".."))
TREE = os.path.abspath(os.path.join(OPT, ".."))
CORE = os.path.abspath(os.path.join(TREE, "..", "common", "opt_core"))
PTH = "chai1_opt_autoload.pth"
REFUSAL = "does not load chai1_opt_autoload.pth at startup"
STALE = "is set, but chai1_opt is imported from"
NOT_IN_SITE = "but not in a site directory of this interpreter"
ABSENT = "the .pth is absent from the sites searched"
PARENT_SITES_PTH = "_parent_sites.pth"
VENV_NO_USER_SITE = (
    "the user site is disabled inside a venv (sys.prefix != sys.base_prefix; pip refuses --user there): the "
    "user-site route is exercised on a plain interpreter"
)


def parent_sites():
    import site

    dirs = (
        [sysconfig_purelib()]
        + list(site.getsitepackages())
        + ([site.getusersitepackages()] if site.ENABLE_USER_SITE else [])
    )
    dirs += [d for d in sys.path if d.endswith(("site-packages", "dist-packages"))]
    out = []
    for d in dirs:
        d = os.path.realpath(d)
        if os.path.isdir(d) and d not in out:
            out.append(d)
    return out


def sysconfig_purelib():
    import sysconfig

    return sysconfig.get_paths()["purelib"]


def upstream_absent_reason():
    """Return None if the pin check passes, else a skip reason."""
    r = subprocess.run(
        [sys.executable, "-I", os.path.join(TREE, "stock", "check_pins.py"), "--quiet"], capture_output=True, text=True
    )
    if r.returncode == 0:
        return None
    words = " ".join((r.stdout + r.stderr).split()) or f"exit {r.returncode}"
    return (
        f"run.sh's pin check refuses on this interpreter ({sys.executable}), so a run that passes the autoload "
        f"gate stops there: {words}"
    )


def _venv(path):
    """Create a venv that can import this interpreter's packages but skips its .pth files."""
    r = subprocess.run([sys.executable, "-m", "venv", "--without-pip", path], capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError("venv unavailable (a precondition of this test, not a reason to skip): " + r.stderr[-300:])
    py = os.path.join(path, "bin", "python")
    site_dir = subprocess.run(
        [py, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"], capture_output=True, text=True
    ).stdout.strip()
    if not os.path.isdir(site_dir):
        raise AssertionError(f"venv site directory not found (a precondition of this test): {site_dir!r}")
    with open(os.path.join(site_dir, PARENT_SITES_PTH), "w", encoding="utf-8") as f:
        f.write("\n".join(parent_sites()) + "\n")
    return py


class TestAutoloadGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.py_a = _venv(os.path.join(cls.tmp, "venvA"))
        cls.py_b = _venv(os.path.join(cls.tmp, "venvB"))
        r = subprocess.run(
            [
                sys.executable, "-m", "pip", "--python", cls.py_a, "install", "-q", "--no-build-isolation",
                "--no-deps", "-e", CORE, "-e", OPT,
            ],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise AssertionError(
                "the template install into venv A failed (a precondition of this test — the parent interpreter needs "
                "pip >= 22.3 and setuptools >= 64, the [test] extra): " + (r.stdout + r.stderr)[-800:]
            )
        cls.upstream_absent = upstream_absent_reason()
        cls.site_a = subprocess.run(
            [cls.py_a, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        cls.mutant = os.path.join(cls.tmp, "run_nogate.sh")
        with open(os.path.join(TREE, "run.sh"), encoding="utf-8") as f:
            src = f.read()
        a, b = src.index("# autoload gate"), src.index("# /autoload gate\n") + len("# /autoload gate\n")
        with open(cls.mutant, "w", encoding="utf-8") as f:
            f.write(src[:a] + src[b:])
        os.chmod(cls.mutant, 0o755)
        cls.nopth = os.path.join(cls.tmp, "nopth")
        shutil.copytree(
            os.path.join(OPT, "chai1_opt"),
            os.path.join(cls.nopth, "chai1_opt"),
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        # Copy of the kit directory. The editable install still points at TREE.
        cls.tree2 = os.path.join(cls.tmp, "tree2")
        shutil.copytree(
            TREE, cls.tree2, ignore=shutil.ignore_patterns("__pycache__", "forward", "src", "*.whl"), symlinks=True
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @staticmethod
    def env(python, pythonpath=None, chai1_opt=None, extra=None):
        e = {
            "PATH": os.path.dirname(python) + os.pathsep + os.environ.get("PATH", ""),
            "HOME": os.path.dirname(os.path.dirname(python)),
            "PYTHONDONTWRITEBYTECODE": "1",
            "LANG": os.environ.get("LANG", "C.UTF-8"),
        }
        if pythonpath:
            e["PYTHONPATH"] = pythonpath
        if chai1_opt:
            e["CHAI1_OPT"] = chai1_opt
        e.update(extra or {})
        return e

    def run_sh(self, python, args, pythonpath=None, chai1_opt=None, script=None, tree=None, extra=None):
        tree = tree or TREE
        script = script or os.path.join(tree, "run.sh")
        r = subprocess.run(
            ["bash", script] + args,
            capture_output=True,
            text=True,
            env=self.env(python, pythonpath, chai1_opt, extra),
            cwd=tree,
        )
        return r.returncode, r.stdout + r.stderr

    def test_a_startup_refusal_is_relayed_by_name_not_misread_as_absent(self):
        for args in (["check"], ["check", "--config", "h100"]):
            rc, out = self.run_sh(self.py_a, args, chai1_opt="bogus")
            self.assertEqual(rc, 3, (args, out[-600:]))
            self.assertIn(
                "[chai1-opt] NOT ACTIVE: unknown CHAI1_OPT='bogus' (expected exact|fast|big|off)",
                out,
                (args, out[-600:]),
            )
            self.assertNotIn("is not installed", out, (args, out[-600:]))
            rc, out = self.run_sh(self.py_a, args, chai1_opt="exact", extra={"CHAI1_OPT_BOGUS": "1"})
            self.assertEqual(rc, 3, (args, out[-600:]))
            self.assertIn("[chai1-opt] NOT ACTIVE: unknown variable(s) CHAI1_OPT_BOGUS", out, (args, out[-600:]))
            self.assertNotIn("is not installed", out, (args, out[-600:]))
        probe = subprocess.run(
            [self.py_a, "-c", "import chai1_opt; print('importable')"],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(self.py_a),
            env=self.env(self.py_a, chai1_opt="fast"),
        )
        self.assertEqual((probe.returncode, probe.stdout.strip()), (0, "importable"), probe.stderr[-300:])

    def needs_upstream(self):
        if self.upstream_absent:
            self.skipTest(self.upstream_absent)

    def test_a_template_install_hook_live_passes_the_gate(self):
        self.assertTrue(os.path.isfile(os.path.join(self.site_a, PTH)), f"{PTH} not in venv A's site {self.site_a}")
        probe = subprocess.run(
            [
                self.py_b,
                "-c",
                (
                    "import sys, importlib.util as u; print('chai1_opt._autoload' in sys.modules, "
                    "u.find_spec('chai1_opt') is not None)"
                ),
            ],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(self.py_b),
            env=self.env(self.py_b),
        )
        self.assertEqual(probe.stdout.strip(), "False False", probe.stderr[-300:])
        self.needs_upstream()
        probe = subprocess.run(
            [self.py_a, "-c", "import sys; print('chai1_opt._autoload' in sys.modules)"],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(self.py_a),
            env={k: v for k, v in os.environ.items() if k != "CHAI1_OPT"},
        )
        self.assertEqual(probe.stdout.strip(), "True", probe.stderr[-300:])
        rc, out = self.run_sh(self.py_a, ["check"], chai1_opt="exact")
        self.assertNotIn(REFUSAL, out, out[-600:])
        self.assertNotIn(STALE, out, out[-600:])
        self.assertIn("[chai1-opt]", out, out[-600:])

    def test_b_pth_beside_pythonpath_is_refused_present_but_not_processed(self):
        rc, out = self.run_sh(self.py_b, ["check"], pythonpath=OPT + os.pathsep + CORE, chai1_opt="exact")
        self.assertEqual(rc, 3, out[-600:])
        lines = [l for l in out.splitlines() if REFUSAL in l]
        self.assertEqual(len(lines), 1, out[-600:])
        self.assertIn(NOT_IN_SITE, lines[0])
        self.assertIn("pip install -e", lines[0])

    def test_b_pythonpath_copy_without_pth_is_refused_absent(self):
        rc, out = self.run_sh(self.py_b, ["check"], pythonpath=self.nopth + os.pathsep + CORE, chai1_opt="exact")
        self.assertEqual(rc, 3, out[-600:])
        lines = [l for l in out.splitlines() if REFUSAL in l]
        self.assertEqual(len(lines), 1, out[-600:])
        self.assertIn(ABSENT, lines[0])

    def test_b_mode_route_is_not_gated(self):
        self.needs_upstream()
        for chai1_opt in ("exact", None):
            rc, out = self.run_sh(
                self.py_b, ["check", "--mode", "exact"], pythonpath=OPT + os.pathsep + CORE, chai1_opt=chai1_opt
            )
            self.assertNotIn(REFUSAL, out, out[-600:])
            self.assertIn("[chai1-opt]", out, out[-600:])

    def test_usersite_install_passes_the_gate(self):
        if sys.prefix != sys.base_prefix:
            self.skipTest(VENV_NO_USER_SITE)
        self.needs_upstream()
        ub = os.path.join(self.tmp, "userbase")
        env = {k: v for k, v in os.environ.items() if k not in ("CHAI1_OPT", "PYTHONNOUSERSITE")}
        env["PYTHONUSERBASE"] = ub
        r = subprocess.run(
            [
                sys.executable, "-m", "pip", "install", "-q", "--user", "--no-build-isolation",
                "--no-deps", "-e", CORE, "-e", OPT,
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(
            r.returncode,
            0,
            "the user-site install (a precondition of this case) failed: " + (r.stdout + r.stderr)[-600:],
        )
        usite = subprocess.run(
            [sys.executable, "-c", "import site; print(site.getusersitepackages())"],
            capture_output=True,
            text=True,
            env=env,
        ).stdout.strip()
        self.assertTrue(
            usite.startswith(ub) and os.path.isfile(os.path.join(usite, PTH)), f"{PTH} not in the user site {usite}"
        )
        e = self.env(sys.executable, chai1_opt="exact")
        e["PYTHONUSERBASE"] = ub
        r = subprocess.run(
            ["bash", os.path.join(TREE, "run.sh"), "check"], capture_output=True, text=True, env=e, cwd=TREE
        )
        out = r.stdout + r.stderr
        self.assertNotIn(REFUSAL, out, out[-600:])
        self.assertNotIn(STALE, out, out[-600:])
        self.assertIn("[chai1-opt]", out, out[-600:])

    def test_stale_copy_is_refused(self):
        rc, out = self.run_sh(self.py_a, ["check"], chai1_opt="exact", tree=self.tree2)
        self.assertEqual(rc, 3, out[-600:])
        self.assertEqual(sum(1 for l in out.splitlines() if STALE in l), 1, out[-600:])

    def test_b_off_is_exempt(self):
        rc, out = self.run_sh(self.py_b, ["check"], pythonpath=OPT + os.pathsep + CORE, chai1_opt="off")
        self.assertNotIn(REFUSAL, out, out[-600:])

    def test_mutation_gate_removed_lets_venv_b_through(self):
        for pp in (OPT, self.nopth):
            rc, out = self.run_sh(
                self.py_b, ["check"], pythonpath=pp + os.pathsep + CORE, chai1_opt="exact", script=self.mutant
            )
            self.assertNotIn(REFUSAL, out, out[-600:])


class TestSkipDiscipline(unittest.TestCase):
    def test_upstream_skip_reason_is_the_pin_checks_words(self):
        reason = upstream_absent_reason()
        rc = subprocess.run(
            [sys.executable, "-I", os.path.join(TREE, "stock", "check_pins.py"), "--quiet"],
            capture_output=True,
            text=True,
        ).returncode
        if rc == 0:
            self.assertIsNone(reason)
        else:
            self.assertTrue(reason.startswith("run.sh's pin check refuses on this interpreter ("), reason)
            self.assertIn("chai_lab", reason)
            self.assertIn("check_pins", reason)

    def test_parent_sites_are_directories_of_this_interpreter(self):
        dirs = parent_sites()
        self.assertTrue(dirs and all(os.path.isabs(d) and os.path.isdir(d) for d in dirs), dirs)
        self.assertIn(os.path.realpath(sysconfig_purelib()), dirs)


class TestStartup(unittest.TestCase):
    """Test packaging, the .pth and the autoload trigger in a fresh venv."""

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
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        for k, v in os.environ.items():  # Build isolation downloads setuptools, so keep proxy, CA and pip settings.
            if k.upper() in (
                "HTTP_PROXY",
                "HTTPS_PROXY",
                "NO_PROXY",
                "ALL_PROXY",
                "SSL_CERT_FILE",
                "REQUESTS_CA_BUNDLE",
                "CURL_CA_BUNDLE",
            ) or k.startswith("PIP_"):
                cls.env[k] = v
        r = subprocess.run(
            [cls.python, "-m", "pip", "install", "-q", "-e", CORE, "-e", OPT],
            capture_output=True,
            text=True,
            env=cls.env,
        )
        if r.returncode != 0:
            raise AssertionError("pip install -e failed: " + (r.stdout + r.stderr)[-800:])
        cls.site = subprocess.run(
            [cls.python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            capture_output=True,
            text=True,
            env=cls.env,
        ).stdout.strip()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_py(self, code, extra_env=None, cwd=None):
        env = dict(self.env)
        env.update(extra_env or {})
        return subprocess.run(
            [self.python, "-c", textwrap.dedent(code)], capture_output=True, text=True, env=env, cwd=cwd or self.tmp
        )

    def test_pth_installed_and_start_is_clean(self):
        self.assertTrue(os.path.isfile(os.path.join(self.site, PTH)), os.listdir(self.site))
        for extra in ({}, {"CHAI1_OPT": "exact"}, {"CHAI1_OPT": "off"}):
            r = self.run_py(
                "import sys; print(sorted(m for m in sys.modules if m.split('.')[0] in ('torch','chai_lab','numpy')))",
                extra,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.strip(), "[]", (extra, r.stdout))
        r = self.run_py(
            "import sys; f=[x for x in sys.meta_path if type(x).__name__=='Finder']; print(len(f), "
            "f[0].mode if f else None)",
            {"CHAI1_OPT": "exact"},
        )
        self.assertEqual(r.stdout.strip(), "1 exact")
        r = self.run_py("import sys; print(len([x for x in sys.meta_path if type(x).__name__=='Finder']))")
        self.assertEqual(r.stdout.strip(), "0")
        r = self.run_py("pass", {"CHAI1_OPT": "turbo"})
        self.assertIn("NOT ACTIVE: unknown CHAI1_OPT='turbo'", r.stderr)
        self.assertEqual(r.returncode, 3, r.stderr)

    def test_console_script(self):
        r = subprocess.run(
            [os.path.join(self.venv, "bin", "chai1-opt"), "--help"], capture_output=True, text=True, env=self.env
        )
        self.assertEqual(r.returncode, 0)
        self.assertIn("usage: chai1-opt <command>", r.stdout)
        env = {k: v for k, v in self.env.items() if k != "CHAI1_OPT"}
        r = subprocess.run(
            [os.path.join(self.venv, "bin", "chai1-opt"), "check"], capture_output=True, text=True, env=env
        )
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("[chai1-opt] NOT ACTIVE: version check failed: chai_lab", r.stderr)
        r = subprocess.run(
            [os.path.join(self.venv, "bin", "chai1-opt"), "check", "--mode", "turbo"],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(r.returncode, 2)
        self.assertIn("invalid mode", r.stderr)

    def test_trigger_fires_and_refuses_to_run_stock_silently(self):
        stub = os.path.join(self.tmp, "stubpath")
        os.makedirs(os.path.join(stub, "chai_lab"), exist_ok=True)
        open(os.path.join(stub, "chai_lab", "__init__.py"), "w").write("")
        open(os.path.join(stub, "chai_lab", "chai1.py"), "w").write("BODY_RAN = True\n")
        code = "import chai_lab.chai1 as c; print('imported', c.BODY_RAN)"
        r = self.run_py(code, {"CHAI1_OPT": "exact", "PYTHONPATH": stub})
        self.assertEqual(r.returncode, 3, (r.stdout, r.stderr))
        self.assertIn("[chai1-opt] NOT ACTIVE:", r.stderr)
        self.assertNotIn("imported True", r.stdout)
        r = self.run_py(code, {"CHAI1_OPT": "exact", "PYTHONPATH": stub, "CHAI_DETERMINISTIC": "warn"})
        self.assertEqual(r.returncode, 3, (r.stdout, r.stderr))
        self.assertIn("NOT ACTIVE: invalid CHAI_DETERMINISTIC='warn', expected 0 or 1", r.stderr)
        self.assertNotIn("imported True", r.stdout)
        r = self.run_py(code, {"PYTHONPATH": stub})
        self.assertEqual(r.returncode, 0)
        self.assertIn("imported True", r.stdout)
        self.assertNotIn("[chai1-opt]", r.stderr)
        r = self.run_py("import chai1_opt._autoload as a; print(a.TRIGGERS, a.MODES)")
        self.assertEqual(r.stdout.strip(), "('chai_lab.chai1',) ('exact', 'fast', 'big')")

    def test_wheel_has_the_pth_at_its_root(self):
        wd = os.path.join(self.tmp, "wheel")
        # Build from a copy, since setuptools writes build/ in the source directory.
        src = os.path.join(self.tmp, "opt_copy")
        shutil.copytree(OPT, src, ignore=shutil.ignore_patterns("build", "*.egg-info", "__pycache__", "forward"))
        r = subprocess.run(
            [self.python, "-m", "pip", "wheel", "-q", "--no-deps", "-w", wd, src],
            capture_output=True,
            text=True,
            env=self.env,
        )
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-500:])
        whl = glob.glob(os.path.join(wd, "chai1_opt-*.whl"))[0]
        with zipfile.ZipFile(whl) as z:
            names = z.namelist()
            self.assertIn(PTH, names)
            rec = [n for n in names if n.endswith("RECORD")][0]
            self.assertIn(PTH + ",sha256=", z.read(rec).decode())
            self.assertTrue(any(n.startswith("chai1_opt/tests/") for n in names))


if __name__ == "__main__":
    unittest.main()
