"""Check that broad exception handlers around optimizations re-raise out-of-memory errors."""

import ast
import io
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr
from unittest import mock

from .. import stack

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FORWARD = os.path.join(stack.opt_home(), "forward")
BROAD_NAMES = {"Exception", "BaseException", "RuntimeError"}
ADDON_TESTS = ("model_overlay/tests/",)

PACKAGE_SERVED_OTHER = [
    ("_autoload.py", "find_spec"),
    ("bg_writers.py", "_hand_over"),
    ("bg_writers.py", "join"),
    ("design_run.py", "run_main"),
    ("fast_sampler.py", "capture"),
    ("fast_sampler.py", "repeat_without"),
    ("stack.py", "dist_version"),
    ("stack.py", "gpu_info"),
    ("weights.py", "fetch"),
    ("weights.py", "fetch"),
    ("weights.py", "fetch"),
]
CARRIED_REROUTE = [
    ("model_overlay/fast/api.py", "clean_pdbs"),
    ("model_overlay/fast/complexity.py", "_x_entropy_rows"),
]
CARRIED_OTHER = [("model_overlay/fast/complexity.py", "<module>"), ("model_overlay/fast/complexity.py", "<module>")]


def _is_broad(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    names = {n.id for n in ast.walk(handler.type) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(handler.type) if isinstance(n, ast.Attribute)
    }
    return bool(names & BROAD_NAMES)


def _reraises_oom_first(handler: ast.ExceptHandler) -> bool:
    first = handler.body[0]
    if not (
        isinstance(first, ast.If) and isinstance(first.test, ast.Call) and not first.orelse and len(first.body) == 1
    ):
        return False
    f = first.test.func
    called = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
    arg_ok = (
        len(first.test.args) == 1 and isinstance(first.test.args[0], ast.Name) and first.test.args[0].id == handler.name
    )
    return called == "is_oom" and arg_ok and isinstance(first.body[0], ast.Raise) and first.body[0].exc is None


def broad_handlers(path: str, rel: str) -> list:
    """Return (rel, scope, handler) for each broad except handler in the file."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), path)
    found = []

    def visit(node, scope):
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else scope
            if isinstance(child, ast.ExceptHandler) and _is_broad(child):
                found.append((rel, scope, child))
            visit(child, inner)

    visit(tree, "<module>")
    return found


def carried_handlers() -> list:
    out = []
    for d, dns, fns in os.walk(FORWARD):
        dns[:] = sorted(x for x in dns if x != "__pycache__")
        for f in sorted(fns):
            rel = os.path.relpath(os.path.join(d, f), FORWARD)
            if f.endswith(".py") and not rel.startswith(ADDON_TESTS):
                out += broad_handlers(os.path.join(d, f), rel)
    return out


class TestOomClassifier(unittest.TestCase):
    def test_is_oom_is_the_cores_and_needs_no_torch(self):
        from opt_core.oom import is_oom

        OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {"__module__": "torch.cuda"})
        self.assertTrue(is_oom(OutOfMemoryError("CUDA out of memory (mock)")))
        self.assertTrue(is_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")))
        self.assertTrue(is_oom(MemoryError()))
        wrapped = RuntimeError("DataLoader worker failed")
        wrapped.__cause__ = OutOfMemoryError("CUDA out of memory (mock)")
        self.assertTrue(is_oom(wrapped))
        self.assertFalse(is_oom(RuntimeError("Triton JIT: no C compiler")))
        self.assertFalse(is_oom(ValueError("x")))


class TestServedHandlers(unittest.TestCase):
    def test_package_served_modules_reroute_nothing(self):
        got = [h for f in sorted(os.listdir(PKG)) if f.endswith(".py") for h in broad_handlers(os.path.join(PKG, f), f)]
        self.assertEqual(
            sorted((rel, scope) for rel, scope, _ in got),
            sorted(PACKAGE_SERVED_OTHER),
            [(r, s, h.lineno) for r, s, h in got],
        )

    def test_carried_lever_files_broad_handlers_are_the_named_set(self):
        got = carried_handlers()
        self.assertEqual(
            sorted((rel, scope) for rel, scope, _ in got),
            sorted(CARRIED_REROUTE + CARRIED_OTHER),
            [(r, s, h.lineno) for r, s, h in got],
        )

    def test_carried_reroutes_reraise_oom_first(self):
        got = [(rel, scope, h) for rel, scope, h in carried_handlers() if (rel, scope) in CARRIED_REROUTE]
        self.assertEqual(len(got), len(CARRIED_REROUTE))
        for rel, scope, h in got:
            self.assertTrue(_reraises_oom_first(h), (rel, scope, h.lineno))
        for rel in sorted({rel for rel, _ in CARRIED_REROUTE}):
            with open(os.path.join(FORWARD, rel), encoding="utf-8") as fh:
                src = fh.read()
            self.assertEqual(src.count("from opt_core.oom import is_oom"), 1, rel)
            self.assertNotIn("def is_oom", src, rel)
        pkg_src = "".join(
            open(os.path.join(PKG, f), encoding="utf-8").read() for f in os.listdir(PKG) if f.endswith(".py")
        )
        self.assertNotIn("def is_oom", pkg_src)

    def test_addon_tests_are_not_served(self):
        served = {os.path.join(FORWARD, stack.KIT_ADDON, "fast", name) for name in stack.TOUCHED}
        for path in served:
            rel = os.path.relpath(path, FORWARD)
            self.assertFalse(rel.startswith(ADDON_TESTS), rel)
        self.assertTrue(any(os.path.isfile(p) for p in served))


def _carried_clean_pdbs():
    from pathlib import Path
    from opt_core.oom import is_oom

    path = os.path.join(FORWARD, "model_overlay", "fast", "api.py")
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    body = ast.parse(src, path).body
    fn = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == "clean_pdbs")
    helpers = [
        n
        for n in body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in ("_XCleanDataset", "_x_identity")
    ]
    ns = {
        "os": os,
        "tempfile": tempfile,
        "Path": Path,
        "Any": object,
        "is_oom": is_oom,
        "__name__": "carried_api_clean_pdbs",
    }
    exec(compile(ast.Module(body=helpers + [fn], type_ignores=[]), path, "exec"), ns)  # noqa: S102
    return ns["clean_pdbs"]


class TestCarriedCleanLeverUnderMockedOom(unittest.TestCase):
    # Mock of torch.cuda.OutOfMemoryError.
    OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {"__module__": "torch.cuda"})

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="oom_clean_")
        stub = types.ModuleType("caliby.data.preprocessing.atomworks.clean_pdbs")
        stub.clean_pdb = lambda pdb_path, out_dir: os.path.join(str(out_dir), os.path.basename(str(pdb_path)) + ".cif")
        parents = {
            n: types.ModuleType(n)
            for n in ("caliby", "caliby.data", "caliby.data.preprocessing", "caliby.data.preprocessing.atomworks")
        }
        joblib = types.ModuleType("joblib")
        joblib.Parallel = joblib.delayed = None
        self.torch_data = types.ModuleType("torch.utils.data")
        torch_pkg, torch_utils = types.ModuleType("torch"), types.ModuleType("torch.utils")
        torch_pkg.Generator = object
        self.modules = mock.patch.dict(
            sys.modules,
            {
                **parents,
                stub.__name__: stub,
                "joblib": joblib,
                "torch": torch_pkg,
                "torch.utils": torch_utils,
                "torch.utils.data": self.torch_data,
            },
        )
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.env = mock.patch.dict(os.environ, {"CALIBY_X_CLEAN": "loader"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.clean_pdbs = _carried_clean_pdbs()

    def _loader_raising(self, exc):
        def DataLoader(*args, **kwargs):  # noqa: N802
            raise exc

        self.torch_data.DataLoader = DataLoader

    def test_oom_from_the_loader_route_is_raised_not_rerouted(self):
        self._loader_raising(self.OutOfMemoryError("CUDA out of memory (mock)"))
        with redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(self.OutOfMemoryError):
                self.clean_pdbs(["a.pdb", "b.pdb"], out_dir=self.tmp, num_workers=2)
        self.assertNotIn("one at a time", err.getvalue())

    def test_an_ordinary_loader_failure_still_takes_the_serial_fallback(self):
        self._loader_raising(RuntimeError("DataLoader worker exited unexpectedly (mock)"))
        with redirect_stderr(io.StringIO()) as err:
            got = self.clean_pdbs(["a.pdb", "b.pdb"], out_dir=self.tmp, num_workers=2)
        self.assertEqual(got, [os.path.join(self.tmp, "a.pdb.cif"), os.path.join(self.tmp, "b.pdb.cif")])
        self.assertIn("CALIBY_X_CLEAN. Cause: a cleaning worker failed", err.getvalue())
        self.assertIn("one at a time", err.getvalue())


if __name__ == "__main__":
    unittest.main()
