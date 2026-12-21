"""Tests that the kit requires and uses the shared `opt_core` library."""

import importlib.util
import io
import os
import unittest
from contextlib import redirect_stderr
from unittest import mock

from . import core_src
import mosaic_opt
from mosaic_opt import _autoload, _core_gate, det, modes, report, stack


PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPT = os.path.dirname(PKG)
TREE = os.path.dirname(OPT)
PTH = os.path.join(OPT, "mosaic_opt_autoload.pth")


def kit_backend():
    """Import the kit's opt/_build_backend.py by path."""
    spec = importlib.util.spec_from_file_location("_mosaic_opt_build_backend", os.path.join(OPT, "_build_backend.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestCorePin(unittest.TestCase):
    def test_pin_table_names_the_core_in_this_tree(self):
        from opt_core.gates import core_pin, version_tuple

        pin = core_pin(os.path.join(OPT, "pyproject.toml"))
        self.assertEqual(set(pin), {"path", "version", "abs_path"})
        self.assertEqual(pin["abs_path"], core_src())
        self.assertTrue(os.path.isfile(os.path.join(pin["abs_path"], "opt_core", "__init__.py")), pin["abs_path"])
        import opt_core

        self.assertGreaterEqual(
            version_tuple(opt_core.__version__),
            version_tuple(pin["version"]),
            "the tree's installed core is older than opt/pyproject.toml [tool.opt_core]'s floor",
        )

    def test_the_pin_is_the_installed_core(self):
        import opt_core
        from opt_core.gates import version_tuple

        facts = mosaic_opt.core_gate()
        self.assertEqual(set(facts), {"pinned", "installed", "tag"})
        self.assertEqual(set(facts["pinned"]), {"path", "version", "pyproject"})
        self.assertEqual(set(facts["installed"]), {"package_dir", "root", "version"})
        self.assertEqual(os.path.abspath(facts["pinned"]["pyproject"]), os.path.abspath(stack.core_pin_path()))
        self.assertEqual(stack.core_pin_path(), os.path.join(stack.opt_home(), "pyproject.toml"))
        self.assertGreaterEqual(version_tuple(facts["installed"]["version"]), version_tuple(facts["pinned"]["version"]))
        self.assertEqual(facts["installed"]["version"], opt_core.__version__)
        self.assertEqual(
            os.path.abspath(facts["installed"]["package_dir"]), os.path.dirname(os.path.abspath(opt_core.__file__))
        )

    def test_a_core_below_the_floor_is_refused_by_name(self):
        from opt_core.gates import core_pin, version_tuple

        real = _core_gate.installed_core()
        self.assertIsNotNone(real)
        floor = core_pin(os.path.join(OPT, "pyproject.toml"))["version"]
        self.assertGreaterEqual(version_tuple(real["version"]), version_tuple(floor))
        older = "0.2.5"
        self.assertLess(version_tuple(older), version_tuple(floor))
        cases = [
            (lambda: dict(real, version=older), "core_mismatch", [f"requires opt_core >= v{floor}", f"found v{older}"]),
            (lambda: None, "core_missing:opt_core", ["opt_core was not found", f"requires opt_core >= v{floor}"]),
        ]
        for fake, reason, words in cases:
            err = io.StringIO()
            with mock.patch.object(_core_gate, "installed_core", fake), redirect_stderr(err), self.assertRaises(
                SystemExit
            ) as cm:
                mosaic_opt.core_gate()
            self.assertEqual(cm.exception.code, 3)
            self.assertIsInstance(cm.exception, _core_gate.CoreGateRefused)
            self.assertEqual(cm.exception.reason, reason.split(":")[0])
            lines = err.getvalue().splitlines()
            self.assertEqual(len(lines), 1, lines)
            self.assertTrue(lines[0].startswith(f"[mosaic-opt] NOT ACTIVE: reason={reason}"), lines[0])
            for w in words:
                self.assertIn(w, lines[0])
        head = version_tuple(floor)
        newer = ".".join(str(x) for x in (head[0], head[1] + 1, 0, 0))
        at_floor = dict(real, version=floor)
        for ok in (real, at_floor, dict(real, version=newer)):
            with mock.patch.object(_core_gate, "installed_core", lambda ok=ok: ok), redirect_stderr(
                io.StringIO()
            ) as err:
                self.assertEqual(mosaic_opt.core_gate()["installed"]["version"], ok["version"])
            self.assertEqual(err.getvalue(), "")

    def test_pth_is_the_backends_generated_text(self):
        b = kit_backend()
        text = open(PTH, encoding="utf-8").read()
        self.assertEqual(text, b.pth_text("mosaic_opt", _autoload.ENV, mosaic_opt.TAG))
        self.assertEqual(b.pth_fields(text), ("mosaic_opt", "MOSAIC_OPT", "mosaic-opt", report.EXIT_NOT_ACTIVE))
        self.assertEqual(b.PTH, "mosaic_opt_autoload.pth")
        self.assertIn("import mosaic_opt._autoload", text)


class TestP1IsTheSharedPrimitive(unittest.TestCase):
    """Check that P1 is the persistent compilation cache in `opt_core.jax_design.pcc`."""

    def test_stack_key(self):
        from opt_core.jax_design import pcc

        self.assertEqual(
            modes.jit_cache_key("0.10.2", "0.10.2", "0.10.2", "NVIDIA H100 80GB HBM3"),
            "jax0.10.2-jaxlib0.10.2-cuda12plugin0.10.2-nvidia-h100-80gb-hbm3",
        )
        self.assertEqual(
            modes.jit_cache_key("0.10.2", "0.10.2", "0.10.2", "NVIDIA H100 80GB HBM3"),
            pcc.key("0.10.2", "0.10.2", "0.10.2", "NVIDIA H100 80GB HBM3"),
        )
        self.assertTrue(
            modes.jit_cache_key("0.10.2", "0.10.2", "0.10.2", "NVIDIA H100 NVL").endswith("-nvidia-h100-nvl")
        )
        for missing in (dict(gpu_name=""), dict(plugin_version=None)):
            kw = dict(
                jax_version="0.10.2", jaxlib_version="0.10.2", plugin_version="0.10.2", gpu_name="NVIDIA H100 80GB HBM3"
            )
            kw.update(missing)
            if missing.get("plugin_version", "") is None and __import__(
                "opt_core.gates", fromlist=["dist_version"]
            ).dist_version("jax-cuda12-plugin"):
                continue  # If the plugin is installed, its version is used and nothing raises.
            with mock.patch("opt_core.gates.nvidia_smi_probe", lambda *a, **k: {}), self.assertRaises(RuntimeError):
                modes.jit_cache_key(**kw)
        self.assertEqual(modes.AUTOTUNE_FILENAME, pcc.AUTOTUNE_FILENAME)
        self.assertIs(stack.p1_lever(), pcc)

    def test_rows_export_what_pcc_composes(self):
        import tempfile
        from opt_core.jax_design import pcc

        p1_vars = {pcc.CACHE_DIR_VAR, pcc.XLA_FLAGS_VAR, *pcc.STORE_ALL}
        root = tempfile.mkdtemp(prefix="mosaic_opt_pcc_")
        for phase, autotune in (("warm", "load"), ("populate", "dump")):
            d = os.path.join(root, phase, "xla_cache")
            os.makedirs(d)
            if autotune == "load":
                open(os.path.join(d, modes.AUTOTUNE_FILENAME), "wb").write(b"x")
            res = modes.resolve("exact", cache_dir=d, features="$F1", features_sha="$FSHA", phase=phase)
            row_env = {k: v for k, v in res.env.items() if k in p1_vars}
            self.assertEqual(row_env, pcc.env(d, autotune=autotune, environ={}), (phase, res.row))
            self.assertEqual(
                set(res.env) - p1_vars, set(), f"the row exports a variable pcc does not know: {set(res.env) - p1_vars}"
            )
        for word in ("fast", "big"):
            d = os.path.join(root, f"xla_cache_{word}")
            res = modes.resolve(word, cache_dir=d)
            self.assertEqual(res.env, pcc.env(d, autotune="off", environ={}), (word, res.row))
            self.assertNotIn(pcc.XLA_FLAGS_VAR, res.env)

    def test_in_process_route_puts_the_rows_settings_in_force(self):
        import sys, tempfile, types
        from opt_core.jax_design import pcc

        d = os.path.join(tempfile.mkdtemp(prefix="mosaic_opt_pcc_"), "xla_cache")
        updates = {}
        fake_jax = types.SimpleNamespace(
            config=types.SimpleNamespace(update=lambda k, v: updates.__setitem__(k, v), jax_compilation_cache_dir=None)
        )
        bridge = types.ModuleType("jax._src.xla_bridge")
        bridge.backends_are_initialized = lambda: False
        saved = sys.modules.get("jax._src.xla_bridge")
        sys.modules["jax._src.xla_bridge"] = bridge
        try:
            environ = {}
            rec = pcc.enable(d, autotune="dump", environ=environ, jax_module=fake_jax)
        finally:
            if saved is None:
                del sys.modules["jax._src.xla_bridge"]
            else:
                sys.modules["jax._src.xla_bridge"] = saved
        res = modes.resolve("exact", cache_dir=d, features="$F1", features_sha="$FSHA", phase="populate")
        row_env = {k: v for k, v in res.env.items() if k != pcc.XLA_FLAGS_VAR}
        self.assertEqual(rec["applied_via"], "environ+jax.config")
        self.assertEqual({k: v for k, v in environ.items() if k != pcc.XLA_FLAGS_VAR}, row_env)
        self.assertEqual(environ[pcc.XLA_FLAGS_VAR], res.env[pcc.XLA_FLAGS_VAR])
        self.assertEqual({k.upper() for k in updates}, set(row_env))
        for k, v in updates.items():
            self.assertEqual(
                float(v) if isinstance(v, (int, float)) else v,
                float(row_env[k.upper()]) if isinstance(v, (int, float)) else row_env[k.upper()],
                k,
            )


class TestDetRecipeShape(unittest.TestCase):
    def test_levels_are_recipes(self):
        from opt_core.det import Recipe

        self.assertEqual(set(det.RECIPES), set(det.LEVELS))
        self.assertTrue(all(isinstance(r, Recipe) for r in det.RECIPES.values()))
        self.assertEqual(dict(det.RECIPES[1].env), det.ENV)
        self.assertEqual(dict(det.RECIPES[0].env), {})
        self.assertEqual([r.unset for r in det.RECIPES.values()], [(), ()])
        self.assertEqual(det.apply_env({"PYTHONUNBUFFERED": "0"}, 1), {"PYTHONUNBUFFERED": "0"})
        self.assertEqual(det.apply_env({}, 1), {"PYTHONUNBUFFERED": "1"})
        self.assertFalse(any(k.startswith("XLA_PYTHON_CLIENT") for k in det.ENV))
        self.assertEqual(det.apply_env({"A": "1"}, 0), {"A": "1"})
        self.assertIn("PYTHONUNBUFFERED", det.describe(1))
        self.assertNotIn("XLA_PYTHON_CLIENT", det.describe(1))
        self.assertTrue(det.describe(1).startswith("det=1 "))


if __name__ == "__main__":
    unittest.main()
