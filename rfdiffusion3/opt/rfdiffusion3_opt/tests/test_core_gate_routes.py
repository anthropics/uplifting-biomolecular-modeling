"""Test that entry points exit with an error unless a matching opt_core is installed."""

import ast
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import venv

import rfdiffusion3_opt as pkg

from .. import _autoload, _core_gate, registry

TREE = registry.tree_home()
OPT_HOME = os.path.join(TREE, "opt")
PKG = "rfdiffusion3_opt"
PTH = "rfdiffusion3_opt_autoload.pth"
MARKER = "stock would run here"
STALE_VERSION = "0.2.5"


class _Tree:
    """Temporary kit copy without opt_core, plus a stale opt_core and a stub rfd3 package."""

    def __init__(self):
        self.root = tempfile.mkdtemp(prefix="rfd3_core_gate_routes_")
        kit = os.path.join(self.root, "rfdiffusion3")
        self.opt = os.path.join(kit, "opt")
        os.makedirs(self.opt)
        for name in ("pyproject.toml", "_build_backend.py", PTH):
            shutil.copy(os.path.join(OPT_HOME, name), os.path.join(self.opt, name))
        shutil.copytree(
            os.path.join(OPT_HOME, PKG),
            os.path.join(self.opt, PKG),
            ignore=shutil.ignore_patterns("tests", "__pycache__", "*.egg-info"),
        )
        shutil.copy(os.path.join(TREE, "run.sh"), os.path.join(kit, "run.sh"))
        shutil.copytree(os.path.join(TREE, "configs"), os.path.join(kit, "configs"))
        self.kit = kit
        assert not os.path.exists(os.path.join(self.root, "common"))
        self.stale = self._core(STALE_VERSION)
        self.bin = os.path.join(self.root, "bin")
        os.makedirs(self.bin)
        wrapper = os.path.join(self.bin, "python")
        with open(wrapper, "w") as fh:
            # -S skips site-packages so an installed opt_core can't be imported.
            fh.write("#!/bin/sh\nexec '%s' -S \"$@\"\n" % sys.executable)
        os.chmod(wrapper, os.stat(wrapper).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        self.site = os.path.join(self.root, "site")
        os.makedirs(self.site)
        shutil.copy(os.path.join(self.opt, PTH), os.path.join(self.site, PTH))
        self.upstream = os.path.join(self.root, "upstream")
        os.makedirs(os.path.join(self.upstream, "rfd3"))
        with open(os.path.join(self.upstream, "rfd3", "__init__.py"), "w") as fh:
            fh.write("print(%r)\n" % MARKER)
        pin = _core_gate.read_table(os.path.join(self.opt, "pyproject.toml"), "tool.opt_core")
        self.want_version = pin["version"]
        self.venv = os.path.join(self.root, "venv")
        venv.create(self.venv, with_pip=False, symlinks=os.name != "nt")
        self.venv_python = os.path.join(self.venv, "bin", "python")
        self.venv_site = subprocess.run(
            [self.venv_python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        ).stdout.strip()
        shutil.copy(os.path.join(self.opt, PTH), os.path.join(self.venv_site, PTH))
        # .pth files load in name order, so these paths are added before the kit's .pth runs.
        self.venv_paths_pth = os.path.join(self.venv_site, "aaa_rfd3_core_gate_paths.pth")

    def _core(self, version):
        root = os.path.join(self.root, "stale_core")
        os.makedirs(os.path.join(root, "opt_core"))
        with open(os.path.join(root, "opt_core", "__init__.py"), "w") as fh:
            fh.write('__version__ = "%s"\n' % version)
        return root

    def env(self, fixture, mode=None, upstream=False):
        paths = {"absent": [], "stale": [self.stale]}[fixture] + [self.opt] + ([self.upstream] if upstream else [])
        env = {
            "PATH": self.bin + os.pathsep + os.environ.get("PATH", ""),
            "PYTHONPATH": os.pathsep.join(paths),
            "HOME": self.root,
            "PYTHONDONTWRITEBYTECODE": "1",
            "LANG": os.environ.get("LANG", "C.UTF-8"),
        }
        if mode is not None:
            env[_autoload.ENV] = mode
        return env

    def python(self, args, fixture, mode=None, upstream=False):
        return subprocess.run(
            [sys.executable, "-S"] + list(args),
            env=self.env(fixture, mode, upstream),
            capture_output=True,
            text=True,
            cwd=self.root,
            timeout=120,
        )

    def bash(self, script, fixture, mode=None):
        return subprocess.run(
            ["bash", "-c", script],
            env=self.env(fixture, mode),
            capture_output=True,
            text=True,
            cwd=self.kit,
            timeout=120,
        )

    def venv_bash(self, script, fixture, extra_env):
        paths = {"absent": [], "stale": [self.stale]}[fixture] + [self.opt]
        with open(self.venv_paths_pth, "w") as fh:
            fh.write("\n".join(paths) + "\n")
        env = {
            "PATH": os.path.join(self.venv, "bin") + os.pathsep + os.environ.get("PATH", ""),
            "HOME": self.root,
            "PYTHONDONTWRITEBYTECODE": "1",
            "LANG": os.environ.get("LANG", "C.UTF-8"),
        }
        env.update(extra_env)
        return subprocess.run(
            ["bash", "-c", script], env=env, capture_output=True, text=True, cwd=self.kit, timeout=120
        )


T = None


def setUpModule():
    global T
    T = _Tree()


def tearDownModule():
    shutil.rmtree(T.root, ignore_errors=True)


CONSOLE = "import sys; from rfdiffusion3_opt.__main__ import main; sys.exit(main())"
PTH_CHILD = "import site; site.addsitedir(%r); import rfd3; print('after the trigger')"
STOCK_DESIGN = "import sys; from rfdiffusion3_opt.stock_design import main; sys.exit(main(['--', 'design', 'x=1']))"

PY_ROUTES = {
    "python_m_check_mode_exact": (["-m", PKG, "check", "--mode", "exact"], None, False),
    "console_script_check_mode_fast": (["-c", CONSOLE, "check", "--mode", "fast"], None, False),
    "enable_exact_in_process": (
        ["-c", "import rfdiffusion3_opt as k; k.enable('exact'); print('REACHED')"],
        None,
        False,
    ),
    "pth_import_rfd3_under_RFDIFFUSION3_OPT_exact": (["-c", PTH_CHILD], "exact", True),
    "child_stock_design_main": (["-c", STOCK_DESIGN], None, False),
    "lazy_attribute_MODES": (["-c", "import rfdiffusion3_opt as k; k.MODES; print('REACHED')"], None, False),
}
BASH_ROUTES = {
    "run_sh_check_mode_exact": ("bash run.sh check --mode exact", None),
    "source_configs_h100_env": ("source configs/h100.env || exit $?; echo REACHED", None),
}
VENV_ROUTES = {
    "VAR_exact_run_sh_check": ("bash run.sh check", {"RFDIFFUSION3_OPT": "exact"}),
    "VAR_exact_source_configs_h100_env": (
        "source configs/h100.env || exit $?; echo REACHED",
        {"RFDIFFUSION3_OPT": " Exact "},
    ),
}
REASON = {"absent": "NOT ACTIVE: reason=core_missing:opt_core", "stale": "NOT ACTIVE: reason=core_mismatch:"}
CORE_FREE_NAMES = (
    "registry", "settings", "manifest", "install", "det", "stock_design", "_autoload", "ActivationError", "__version__",
)


def module_level_core_closure():
    """Map each lazy public name to whether importing it reaches opt_core."""
    pkg_dir = os.path.dirname(os.path.abspath(pkg.__file__))
    mods = {fn[:-3] for fn in os.listdir(pkg_dir) if fn.endswith(".py")}

    def imports(mod):
        found = set()

        def walk(nodes):
            for n in nodes:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    continue
                if isinstance(n, ast.Import):
                    found.update(a.name.split(".")[0] for a in n.names)
                elif isinstance(n, ast.ImportFrom):
                    if n.level:
                        found.update(["." + n.module.split(".")[0]] if n.module else ["." + a.name for a in n.names])
                    else:
                        found.add(n.module.split(".")[0])
                walk(ast.iter_child_nodes(n))

        walk(ast.parse(open(os.path.join(pkg_dir, mod + ".py"), encoding="utf-8").read()).body)
        return found

    table = {m: imports(m) for m in mods}

    def reaches(mod, seen):
        if mod in seen or mod == "_autoload" or mod not in mods:
            return False
        seen.add(mod)
        return "opt_core" in table[mod] or any(reaches(i[1:], seen) for i in table[mod] if i.startswith("."))

    names = {n: ("modes" if n in ("MODES", "VARIANTS") else n) for n in tuple(pkg._LAZY) + ("MODES", "VARIANTS")}
    return {n: reaches(m, set()) for n, m in names.items()}


class TestCoreGateRoutes(unittest.TestCase):
    def refused(self, r, fixture):
        """Assert exit code 3, one NOT ACTIVE line, and that nothing ran afterward."""
        msg = "rc=%s\nstdout=%r\nstderr=%r" % (r.returncode, r.stdout[-600:], r.stderr[-900:])
        self.assertEqual(r.returncode, _autoload.EXIT_NOT_ACTIVE, msg)
        self.assertEqual(r.stderr.count("NOT ACTIVE"), 1, msg)
        line = next(l for l in r.stderr.splitlines() if "NOT ACTIVE" in l)
        self.assertTrue(line.startswith("[%s] %s" % (_autoload.TAG, REASON[fixture])), msg)
        self.assertIn("v%s" % T.want_version, line, msg)
        if fixture == "stale":
            self.assertIn("v%s" % STALE_VERSION, line, msg)
            self.assertIn(T.stale, line, msg)
        for word in ("Traceback", "Error processing line", "ModuleNotFoundError", "can't import"):
            self.assertNotIn(word, r.stderr, msg)
        for marker in ("REACHED", MARKER, "after the trigger", "DRY-RUN", "ACTIVE mode="):
            self.assertNotIn(marker, r.stdout, msg)
            self.assertNotIn(marker, r.stderr.replace("NOT ACTIVE", ""), msg)

    def inert(self, r, marker):
        msg = "rc=%s\nstdout=%r\nstderr=%r" % (r.returncode, r.stdout[-600:], r.stderr[-900:])
        self.assertEqual(r.returncode, 0, msg)
        self.assertNotIn("NOT ACTIVE", r.stderr, msg)
        self.assertIn(marker, r.stdout, msg)

    def test_absent__package_import_is_inert_and_core_free_unset_and_off(self):
        code = (
            "import sys, rfdiffusion3_opt, rfdiffusion3_opt._autoload as a; assert a.FINDER is None; "
            "loaded = sorted(m for m in sys.modules if m.startswith(('opt_core', 'rfdiffusion3_opt'))); "
            "assert loaded == ['rfdiffusion3_opt', 'rfdiffusion3_opt._autoload'], loaded; print('inert')"
        )
        self.inert(T.python(["-c", code], "absent"), "inert")
        self.inert(T.python(["-c", code], "absent", mode="off"), "inert")
        self.inert(T.python(["-c", code], "absent", mode=""), "inert")

    def test_absent__pth_line_is_inert_unset_and_off(self):
        for mode in (None, "off", " OFF "):
            r = T.python(
                [
                    "-c",
                    PTH_CHILD % T.site
                    + "; import sys; assert not [m for m in sys.modules if m.startswith('opt_core')]",
                ],
                "absent",
                mode=mode,
                upstream=True,
            )
            self.inert(r, MARKER)
            self.assertIn("after the trigger", r.stdout)

    def test_absent__core_free_modules_load_nothing_of_the_core(self):
        code = (
            "import sys, rfdiffusion3_opt.install, rfdiffusion3_opt.registry, rfdiffusion3_opt.settings, "
            "rfdiffusion3_opt.stock_design, rfdiffusion3_opt.det, rfdiffusion3_opt.routes, "
            "rfdiffusion3_opt.census, rfdiffusion3_opt._core_gate; assert not [m for m in sys.modules if "
            "m.startswith('opt_core')]; print('core-free')"
        )
        self.inert(T.python(["-c", code], "absent"), "core-free")

    def test_absent__run_sh_usage_and_install_are_not_gated(self):
        r = T.bash("bash run.sh", "absent")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertNotIn("NOT ACTIVE", "\n".join(l for l in r.stderr.splitlines() if not l.startswith("#")))
        r = T.bash("bash run.sh install", "absent")
        self.assertNotEqual(r.returncode, _autoload.EXIT_NOT_ACTIVE, r.stderr)
        self.assertNotIn("NOT ACTIVE", r.stderr)

    def test_core_names_are_exactly_the_lazy_names_that_reach_the_core(self):
        closure = module_level_core_closure()
        self.assertEqual(sorted(n for n, core in closure.items() if core), sorted(pkg._CORE_NAMES))
        self.assertTrue(set(pkg.__all__) <= set(closure) | {"enable", "status", "ActivationError"}, pkg.__all__)
        for n in CORE_FREE_NAMES:
            self.assertFalse(closure.get(n, False), n)

    def test_absent__core_free_lazy_names_are_inert(self):
        code = (
            "import sys, rfdiffusion3_opt as k; [getattr(k, n) for n in %r]; "
            "assert not [m for m in sys.modules if m.startswith('opt_core')], sorted(sys.modules); print('inert')"
            % (CORE_FREE_NAMES,)
        )
        self.inert(T.python(["-c", code], "absent"), "inert")

    def test_absent__venv_typo_name_is_refused_by_name_not_as_not_importable(self):
        r = T.venv_bash("bash run.sh check --mode exact", "absent", {"RFDIFFUSION3_OPT_TYPO": "1"})
        msg = "rc=%s stderr=%r" % (r.returncode, r.stderr[-600:])
        self.assertEqual(r.returncode, _autoload.EXIT_NOT_ACTIVE, msg)
        self.assertEqual(r.stderr.count("NOT ACTIVE"), 1, msg)
        self.assertIn("NOT ACTIVE: unknown environment variable RFDIFFUSION3_OPT_TYPO", r.stderr, msg)
        self.assertNotIn("can't import", r.stderr, msg)

    def test_the_fixture_gate_passes_on_a_matching_core(self):
        root = _autoload.core_gate()["installed"]["root"]
        r = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                (
                    "from rfdiffusion3_opt._autoload import core_gate; f = core_gate(); print('OK', "
                    "f['installed']['version'], f['tag'])"
                ),
            ],
            env=dict(T.env("absent"), PYTHONPATH=root + os.pathsep + T.opt),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            (r.returncode, r.stdout.strip(), r.stderr.strip()),
            (0, "OK %s %s" % (_autoload.core_gate()["installed"]["version"], _autoload.TAG), ""),
        )


def _make_py(route_id, fixture):
    def test(self):
        args, mode, upstream = PY_ROUTES[route_id]
        args = [a % T.site if (a.startswith("import site") and "%r" in a) else a for a in args]
        self.refused(T.python(args, fixture, mode=mode, upstream=upstream), fixture)

    test.__name__ = "test_%s__%s" % (fixture, route_id)
    return test


def _make_bash(route_id, fixture):
    def test(self):
        script, mode = BASH_ROUTES[route_id]
        self.refused(T.bash(script, fixture, mode=mode), fixture)

    test.__name__ = "test_%s__%s" % (fixture, route_id)
    return test


def _make_venv(route_id, fixture):
    def test(self):
        script, extra = VENV_ROUTES[route_id]
        self.refused(T.venv_bash(script, fixture, extra), fixture)

    test.__name__ = "test_%s__venv_%s" % (fixture, route_id)
    return test


for _rid in PY_ROUTES:
    setattr(TestCoreGateRoutes, "test_absent__%s" % _rid, _make_py(_rid, "absent"))
for _rid in BASH_ROUTES:
    setattr(TestCoreGateRoutes, "test_absent__%s" % _rid, _make_bash(_rid, "absent"))
for _fixture in ("absent", "stale"):
    for _rid in VENV_ROUTES:
        setattr(TestCoreGateRoutes, "test_%s__venv_%s" % (_fixture, _rid), _make_venv(_rid, _fixture))
del _fixture, _rid


if __name__ == "__main__":
    unittest.main()
