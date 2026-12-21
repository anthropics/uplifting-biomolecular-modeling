"""Tests that the kit uses opt_core correctly and fails cleanly without it."""

import importlib
import importlib.util
import io
import shutil
import stat
import subprocess
import re
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr

from chai1_opt import _autoload, _core, stack, stock_fold

OPT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TREE = os.path.dirname(OPT)


class TestCorePin(unittest.TestCase):
    def test_pin_is_a_floor_the_imported_core_clears(self):
        facts = _core.core_gate()
        self.assertIn("package_dir", facts["installed"])
        from chai1_opt._core_gate import version_tuple

        self.assertGreaterEqual(
            version_tuple(facts["installed"]["version"]),
            version_tuple(facts["pinned"]["version"]),
            (facts["installed"]["version"], facts["pinned"]["version"]),
        )
        self.assertEqual(facts["tag"], "chai1-opt")
        from opt_core.gates import core_pin_check

        g = core_pin_check(_core.PYPROJECT)
        self.assertTrue(g.ok, g.reason)

    def test_core_gate_is_the_template(self):
        import hashlib

        kit_copy = os.path.join(os.path.dirname(_core.__file__), "_core_gate.py")
        template = os.path.join(_core.tree_core_dir(), "kit_template", "_core_gate.py")
        self.assertTrue(os.path.isfile(template), template)
        self.assertEqual(
            hashlib.sha256(open(kit_copy, "rb").read()).hexdigest(),
            hashlib.sha256(open(template, "rb").read()).hexdigest(),
        )

    def test_backend_is_the_template(self):
        tpl = os.path.join(_core.tree_core_dir(), "kit_template", "_build_backend.py")
        self.assertEqual(open(os.path.join(OPT, "_build_backend.py"), "rb").read(), open(tpl, "rb").read())

    def test_stock_proof_carries_the_core(self):
        env = {"PATH": "/bin", "CHAI_DOWNLOADS_DIR": "/data/chai_downloads"}
        proof = stock_fold.env_proof(environ=env, path=["/usr/lib/python3"], modules={"os": None, "sys": None})
        self.assertTrue(proof["clean"])
        self.assertTrue(proof["core"]["ok"], proof["core"])
        with self.assertRaises(RuntimeError):
            stock_fold.env_proof(environ=env, path=[os.path.join(OPT, "forward", "fast_inference", "kit")], modules={})


class TestAutoloadHook(unittest.TestCase):
    def test_core_missing_at_activation_is_not_active_exit_3(self):
        from chai1_opt.tests import _stubs

        torch, chai1, esm, saved = _stubs.install()
        keep = (_core.ensure_importable, sys.modules.pop("opt_core", None), sys.modules.pop("opt_core.gates", None))
        core_mods = {
            k: sys.modules.pop(k) for k in [k for k in sys.modules if k == "opt_core" or k.startswith("opt_core.")]
        }

        def absent():
            raise ImportError(
                "opt_core is neither installed nor at the pin's path /nonexistent/common/opt_core (install the core "
                "beside this kit: pip install -e <tree>/common/opt_core)"
            )

        _core.ensure_importable = absent
        stack.reset_for_tests()
        err = io.StringIO()
        try:
            f = _autoload.Finder("exact")
            with redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                f._fire("chai_lab.chai1")
            self.assertEqual(cm.exception.code, _autoload.EXIT_NOT_ACTIVE)
            self.assertIn(
                "[chai1-opt] NOT ACTIVE: reason=core_missing:opt_core (opt_core is neither "
                "installed nor at the pin's path",
                err.getvalue(),
            )
            self.assertNotIn("Traceback", err.getvalue())
        finally:
            _core.ensure_importable = keep[0]
            sys.modules.update(core_mods)
            _stubs.remove(saved)
            stack.reset_for_tests()

    def test_package_import_failure_at_activation_is_named_core_missing(self):
        import builtins

        real_import = builtins.__import__

        def fail_det(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "chai1_opt" and fromlist and "det" in fromlist:
                raise ImportError("No module named 'opt_core'", name="opt_core")
            return real_import(name, globals, locals, fromlist, level)

        err = io.StringIO()
        builtins.__import__ = fail_det
        try:
            f = _autoload.Finder("exact")
            with redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                f._fire("chai_lab.chai1")
        finally:
            builtins.__import__ = real_import
        self.assertEqual(cm.exception.code, _autoload.EXIT_NOT_ACTIVE)
        self.assertIn(
            "[chai1-opt] NOT ACTIVE: reason=core_missing:opt_core (No module named 'opt_core')", err.getvalue()
        )

    def test_unknown_selection_exits_not_active(self):
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            _autoload.install({"CHAI1_OPT": "bogus"})
        self.assertEqual(cm.exception.code, _autoload.EXIT_NOT_ACTIVE)
        self.assertIn("[chai1-opt] NOT ACTIVE: unknown CHAI1_OPT='bogus' (expected exact|fast|big|off)", err.getvalue())

    def test_undeclared_variable_is_refused_in_both_routes(self):
        self.assertEqual(tuple(_autoload.DECLARED_ENV), tuple(stack.DECLARED_ENV))
        env = {"CHAI1_OPT_MODE": "exact", "PATH": "/bin"}
        self.assertEqual(_autoload.undeclared(env), ["CHAI1_OPT_MODE"])
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            _autoload.install(env)
        self.assertEqual(cm.exception.code, _autoload.EXIT_NOT_ACTIVE)
        self.assertIn(
            "NOT ACTIVE: unknown variable(s) CHAI1_OPT_MODE (supported: CHAI1_OPT, CHAI1_OPT_HOME", err.getvalue()
        )
        saved = os.environ.get("CHAI1_OPT_MODE")
        os.environ["CHAI1_OPT_MODE"] = "exact"
        try:
            self.assertTrue(
                stack.gates({"mode": "exact"}, need_gpu=False).startswith("unknown variable(s) CHAI1_OPT_MODE")
            )
        finally:
            if saved is None:
                os.environ.pop("CHAI1_OPT_MODE")
            else:
                os.environ["CHAI1_OPT_MODE"] = saved

    def test_find_spec_probe_then_import_fires_once(self):
        """Check that find_spec does not fire the hook, and that import fires it once."""
        tmp = tempfile.mkdtemp()
        pkg = os.path.join(tmp, "chai_lab")
        os.makedirs(pkg)
        open(os.path.join(pkg, "__init__.py"), "w").close()
        open(os.path.join(pkg, "chai1.py"), "w").write("MARK = 1\n")
        fired = []
        saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "chai_lab" or k.startswith("chai_lab.")}
        sys.path.insert(0, tmp)
        try:
            f = _autoload.Finder("exact")
            f._fire = lambda trigger: (fired.append(trigger), setattr(f, "fired", trigger))
            sys.meta_path.insert(0, f)
            self.assertIsNotNone(importlib.util.find_spec("chai_lab.chai1"))
            self.assertEqual(fired, [])
            mod = importlib.import_module("chai_lab.chai1")
            self.assertEqual(mod.MARK, 1)
            self.assertEqual(fired, ["chai_lab.chai1"])
            importlib.reload(mod)
            self.assertEqual(fired, ["chai_lab.chai1"])
        finally:
            if f in sys.meta_path:
                sys.meta_path.remove(f)
            sys.path.remove(tmp)
            for k in list(sys.modules):
                if k == "chai_lab" or k.startswith("chai_lab."):
                    sys.modules.pop(k)
            sys.modules.update(saved)


OPT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHAI1 = os.path.dirname(OPT)


API_PROBE = (
    "import chai1_opt, sys\n"
    "r = chai1_opt.enable('{mode}')\n"
    "print('ACTIVE' if r['active'] else 'INACTIVE ' + r['reason'])\n"
    "try:\n"
    "    chai1_opt.enable('{mode}', strict=True)\n"
    "except chai1_opt.ActivationError as e:\n"
    "    sys.exit(3 if str(e) == r.get('reason') else 5)\n"
    "sys.exit(4)\n"
)


def _coreless_tree():
    tmp = tempfile.mkdtemp(prefix="chai1_opt_nocore_")
    dst = os.path.join(tmp, "tree", "chai1")
    shutil.copytree(
        OPT, os.path.join(dst, "opt"), ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", ".pytest_cache")
    )
    for name in ("run.sh",):
        shutil.copy2(os.path.join(CHAI1, name), os.path.join(dst, name))
    for name in ("configs", "stock"):
        shutil.copytree(
            os.path.join(CHAI1, name), os.path.join(dst, name), ignore=shutil.ignore_patterns("src", "*.whl")
        )
    return tmp, dst


def _shadow_older_core():
    """Create a stub opt_core package that defines only an old `__version__`."""
    tmp = tempfile.mkdtemp(prefix="chai1_opt_oldcore_")
    os.makedirs(os.path.join(tmp, "opt_core"))
    with open(os.path.join(tmp, "opt_core", "__init__.py"), "w") as fh:
        fh.write('__version__ = "0.2.5"\n')
    return tmp


class TestCoreAbsentOrOlderRefusesByName(unittest.TestCase):
    def _run(self, argv, env_extra, cwd):
        env = {k: v for k, v in os.environ.items() if not k.startswith("CHAI1_OPT")}
        env.update(env_extra)
        return subprocess.run(argv, capture_output=True, text=True, env=env, cwd=cwd)

    def test_cli_and_run_sh_at_an_absent_core_exit_3_named(self):
        tmp, dst = _coreless_tree()
        try:
            bindir = os.path.join(tmp, "bin")
            os.makedirs(bindir)
            # Fake `python` for run.sh that skips the pin check and runs with -S to hide installed opt_core.
            stub = os.path.join(bindir, "python")
            with open(stub, "w") as fh:
                fh.write(
                    "#!/bin/bash\n"
                    'if [ "$1" = -I ] && [[ "$2" == *check_pins.py ]]; then exit 0; fi\n'
                    f'exec "{sys.executable}" -S "$@"\n'
                )
            os.chmod(stub, os.stat(stub).st_mode | stat.S_IEXEC)
            env = {"PYTHONPATH": os.path.join(dst, "opt"), "PATH": bindir + os.pathsep + os.environ.get("PATH", "")}
            probes = [
                ([sys.executable, "-S", "-m", "chai1_opt", "check", "--mode", "fast"], "python -m chai1_opt check"),
                (
                    [
                        sys.executable, "-S", "-m", "chai1_opt", "pred", "--mode", "big",
                        "--input", "x.fasta", "--out_dir", "q",
                    ],
                    "python -m chai1_opt pred",
                ),
                (
                    [
                        sys.executable, "-S", "-m", "chai1_opt.driver", "--mode", "fast", "--no-low-memory",
                        "--uids", "x", "--seeds", "0", "--out_dir", "q", "--tag", "t", "--msa_dir", "m",
                    ],
                    "python -m chai1_opt.driver",
                ),
                (["bash", os.path.join(dst, "run.sh"), "check", "--mode", "fast"], "run.sh check"),
                (
                    [
                        "bash", os.path.join(dst, "run.sh"), "pred", "--mode", "exact",
                        "--input", "x.fasta", "--out_dir", "q",
                    ],
                    "run.sh pred",
                ),
                (
                    ["bash", os.path.join(dst, "run.sh"), "check", "--config", "h100", "--mode", "big"],
                    "run.sh check --config h100 (configs/h100.env's own guard)",
                ),
                (
                    [
                        sys.executable,
                        "-S",
                        "-c",
                        "import chai1_opt._autoload as a; a.Finder('fast')._fire('chai_lab.chai1')",
                    ],
                    "the .pth hook's activation",
                ),
                (
                    [sys.executable, "-S", "-c", API_PROBE.format(mode="exact")],
                    "in-process enable() / enable(strict=True)",
                ),
            ]
            for argv, label in probes:
                r = self._run(argv, env, tmp)
                self.assertEqual(r.returncode, 3, (label, r.stdout[-400:], r.stderr[-600:]))
                self.assertIn(
                    "[chai1-opt] NOT ACTIVE: reason=core_missing:opt_core (requires opt_core >= v", r.stderr, label
                )
                self.assertIn(", but opt_core was not found on sys.path)", r.stderr, label)
                self.assertNotIn("Traceback", r.stderr, label)
                self.assertNotIn("ModuleNotFoundError", r.stderr, label)
                if "enable()" in label:
                    self.assertIn("INACTIVE reason=core_missing:opt_core (requires opt_core >= v", r.stdout)
                self.assertFalse(os.path.exists(os.path.join(tmp, "q")), label)  # No output directory was created.
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_every_route_at_a_stale_core_names_the_mismatch_exit_3(self):
        shadow = _shadow_older_core()
        tmp, dst = _coreless_tree()
        try:
            bindir = os.path.join(tmp, "bin")
            os.makedirs(bindir)
            stub = os.path.join(bindir, "python")
            with open(stub, "w") as fh:
                fh.write(
                    "#!/bin/bash\n"
                    'if [ "$1" = -I ] && [[ "$2" == *check_pins.py ]]; then exit 0; fi\n'
                    f'exec "{sys.executable}" -S "$@"\n'
                )
            os.chmod(stub, os.stat(stub).st_mode | stat.S_IEXEC)
            env = {
                "PYTHONPATH": shadow + os.pathsep + os.path.join(dst, "opt"),
                "PATH": bindir + os.pathsep + os.environ.get("PATH", ""),
            }
            hook = "import chai1_opt._autoload as a; a.Finder('big')._fire('chai_lab.chai1')"
            api = API_PROBE.format(mode="fast")
            probes = [
                ([sys.executable, "-S", "-m", "chai1_opt", "check", "--mode", "exact"], "python -m chai1_opt check"),
                (
                    [sys.executable, "-S", "-m", "chai1_opt", "check", "--mode", "big", "--n_gpu", "2"],
                    "python -m chai1_opt check big P=2",
                ),
                (
                    [
                        sys.executable, "-S", "-m", "chai1_opt", "pred", "--mode", "fast",
                        "--input", "x.fasta", "--out_dir", "q",
                    ],
                    "python -m chai1_opt pred",
                ),
                ([sys.executable, "-S", "-m", "chai1_opt", "warm", "--mode", "fast"], "python -m chai1_opt warm"),
                (
                    [
                        sys.executable, "-S", "-m", "chai1_opt.driver", "--mode", "fast", "--no-low-memory",
                        "--uids", "x", "--seeds", "0", "--out_dir", "q", "--tag", "t", "--msa_dir", "m",
                    ],
                    "python -m chai1_opt.driver",
                ),
                (["bash", os.path.join(dst, "run.sh"), "check", "--mode", "fast"], "run.sh check"),
                (
                    ["bash", os.path.join(dst, "run.sh"), "check", "--config", "h100", "--mode", "big"],
                    "run.sh check --config h100",
                ),
                (
                    [
                        "bash", os.path.join(dst, "run.sh"), "pred", "--mode", "exact",
                        "--input", "x.fasta", "--out_dir", "q",
                    ],
                    "run.sh pred",
                ),
                ([sys.executable, "-S", "-c", hook], "the .pth hook's activation"),
                ([sys.executable, "-S", "-c", api], "in-process enable() / enable(strict=True)"),
            ]
            for argv, label in probes:
                r = self._run(argv, env, tmp)
                self.assertEqual(r.returncode, 3, (label, r.stdout[-400:], r.stderr[-600:]))
                self.assertIn("[chai1-opt] NOT ACTIVE: reason=core_mismatch: requires opt_core ", r.stderr, label)
                self.assertIn(", found v0.2.5 at " + shadow, r.stderr, label)
                self.assertEqual(r.stderr.count("NOT ACTIVE"), 2 if "enable()" in label else 1, label)
                self.assertNotIn("Traceback", r.stderr, label)
                self.assertNotIn("ModuleNotFoundError", r.stderr, label)
                self.assertFalse(os.path.exists(os.path.join(tmp, "q")), label)
                if "enable()" in label:
                    self.assertIn("INACTIVE reason=core_mismatch: requires opt_core ", r.stdout)
        finally:
            shutil.rmtree(shadow, ignore_errors=True)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_in_process_api_and_pth_hook_at_an_older_core(self):
        keep = _core.missing_producers
        _core.missing_producers = lambda: ["opt_core.mem.ngpu"]
        stack.reset_for_tests()
        try:
            rep = stack.activate("fast")
            self.assertFalse(rep["active"])
            self.assertTrue(rep["reason"].startswith("reason=producer_missing:opt_core.mem.ngpu ("), rep["reason"])
            err = io.StringIO()
            f = _autoload.Finder("big")
            with redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                f._fire("chai_lab.chai1")
            self.assertEqual(cm.exception.code, _autoload.EXIT_NOT_ACTIVE)
            self.assertIn("[chai1-opt] NOT ACTIVE: reason=producer_missing:opt_core.mem.ngpu (", err.getvalue())
            self.assertNotIn("Traceback", err.getvalue())
        finally:
            _core.missing_producers = keep
            stack.reset_for_tests()

    def test_required_producers_is_the_packages_import_list(self):
        pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        found = set()
        pat = re.compile(r"^\s*(?:from (opt_core(?:\.\w+)*) import ([\w, ]+)|import (opt_core(?:\.\w+)+))", re.M)
        modpat = re.compile(r"""(?:CORE_MODULE|SERVE_MODULE)\s*=\s*["'](opt_core[.\w]+)["']""")
        for name in os.listdir(pkg):
            if not name.endswith(".py"):
                continue
            src = open(os.path.join(pkg, name), encoding="utf-8").read()
            for m in pat.finditer(src):
                if m.group(3):
                    found.add(m.group(3))
                    continue
                base = m.group(1)
                for leaf in (x.strip().split(" ")[0] for x in m.group(2).split(",") if x.strip()):
                    cand = f"{base}.{leaf}"
                    # A `from opt_core...` import may name either a module or a symbol.
                    found.add(cand if cand in _core.REQUIRED_PRODUCERS else base)
            found.update(modpat.findall(src))
        found.discard("opt_core")
        self.assertEqual(sorted(found), list(_core.REQUIRED_PRODUCERS))
        self.assertEqual(_core.missing_producers(), [])


class TestInstallProbe(unittest.TestCase):
    SCENARIOS = {  # Fake interpreter's (stderr, returncode) for `python -c "import chai1_opt"`.
        "refused": (
            (
                "[chai1-opt] NOT ACTIVE: undeclared variable(s) CHAI1_OPT_MODE (this package reads "
                "CHAI1_OPT, CHAI1_OPT_HOME)"
            ),
            3,
        ),
        "broken": (
            (
                "Traceback (most recent call last):\n"
                "  File \"<string>\", line 1, in <module>\n"
                "ImportError: cannot import name 'thing' from 'torch'"
            ),
            1,
        ),
        "absent": (
            (
                "Traceback (most recent call last):\n"
                "  File \"<string>\", line 1, in <module>\n"
                "ModuleNotFoundError: No module named 'chai1_opt'"
            ),
            1,
        ),
    }

    def _run(self, argv, scenario):
        import subprocess, tempfile, textwrap

        text, rc = self.SCENARIOS[scenario]
        with tempfile.TemporaryDirectory() as bindir:
            stub = os.path.join(bindir, "python")
            with open(stub, "w") as fh:
                fh.write(
                    textwrap.dedent(f"""\
                    #!/bin/bash
                    # Stub interpreter that only answers the import check.
                    if [ "$1" = "-c" ] && [ "$2" = "import chai1_opt" ]; then printf '%s\\n' {text!r} >&2; exit {rc}; fi
                    echo "fake python reached past the probe: $*" >&2; exit 97
                    """).replace(repr(text), "'" + text.replace("'", "'\\''") + "'")
                )
            os.chmod(stub, 0o755)
            env = {"PATH": bindir + os.pathsep + "/usr/bin:/bin", "HOME": bindir}
            r = subprocess.run(argv, cwd=TREE, env=env, capture_output=True, text=True)
            return r.returncode, r.stderr

    def test_run_sh_relays_the_imports_refusal_and_rc(self):
        rc, err = self._run(["bash", os.path.join(TREE, "run.sh"), "check", "--mode", "fast"], "refused")
        self.assertEqual(rc, 3, err)
        self.assertIn("NOT ACTIVE: undeclared variable(s) CHAI1_OPT_MODE", err)
        self.assertNotIn("not installed", err)
        rc, err = self._run(["bash", os.path.join(TREE, "run.sh"), "check", "--mode", "fast"], "broken")
        self.assertEqual(rc, 1, err)
        self.assertIn("ImportError: cannot import name 'thing' from 'torch'", err)
        self.assertNotIn("not installed", err)
        rc, err = self._run(["bash", os.path.join(TREE, "run.sh"), "check", "--mode", "fast"], "absent")
        self.assertEqual(rc, 3, err)
        self.assertIn("run.sh: chai1_opt is not installed for", err)
        self.assertNotIn("fake python reached", err)

    def test_the_config_relays_the_imports_refusal_and_rc(self):
        cfg = os.path.join(TREE, "configs", "h100.env")
        rc, err = self._run(["bash", "-c", f'source "{cfg}"'], "refused")
        self.assertEqual(rc, 3, err)
        self.assertIn("NOT ACTIVE: undeclared variable(s) CHAI1_OPT_MODE", err)
        self.assertNotIn("not installed", err)
        rc, err = self._run(["bash", "-c", f'source "{cfg}"'], "broken")
        self.assertEqual(rc, 1, err)
        self.assertIn("ImportError: cannot import name 'thing' from 'torch'", err)
        self.assertNotIn("not installed", err)
        rc, err = self._run(["bash", "-c", f'source "{cfg}"'], "absent")
        self.assertEqual(rc, 2, err)
        self.assertIn("[chai1-opt] NOT ACTIVE: chai1_opt is not installed for", err)
        rc, err = self._run(
            ["bash", os.path.join(TREE, "run.sh"), "check", "--config", "h100", "--mode", "fast"], "broken"
        )
        self.assertEqual(rc, 1, err)
        self.assertIn("ImportError", err)
        self.assertNotIn("not installed", err)


if __name__ == "__main__":
    unittest.main()
