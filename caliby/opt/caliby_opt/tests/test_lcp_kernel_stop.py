"""Tests for the fused LCP kernel's fallback and launch."""

import ast
import importlib.util
import io
import os
import sys
import types
import unittest
from unittest import mock

from ._fixtures import kit_sources

try:
    import torch
except ImportError:
    torch = None

STOCK, ADDON = kit_sources()
FAST_PATH, STOCK_PATH = ADDON["complexity.py"], STOCK["complexity.py"]


def _fn(tree, name):
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)


def _collect_neighbors(node_h, edge_idx):
    """Gather neighbor features like chroma.layers.graph.collect_neighbors."""
    b, n, k = edge_idx.shape
    idx = edge_idx.reshape(b, n * k, 1).expand(-1, -1, node_h.shape[-1])
    return torch.gather(node_h, 1, idx).reshape(b, n, k, node_h.shape[-1])


def _load(path, name):
    stubs = {
        "chroma": types.ModuleType("chroma"),
        "chroma.constants": types.ModuleType("chroma.constants"),
        "chroma.layers": types.ModuleType("chroma.layers"),
        "chroma.layers.graph": types.ModuleType("chroma.layers.graph"),
    }
    stubs["chroma.constants"].AA20 = "ACDEFGHIKLMNPQRSTVWY"
    stubs["chroma.layers.graph"].collect_neighbors = _collect_neighbors
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


@unittest.skipUnless(torch is not None, "torch is not installed: the CALIBY_X_LCP behaviour tests need CPU torch")
class KernelStop(unittest.TestCase):
    # Mimics torch.cuda.OutOfMemoryError.
    OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {"__module__": "torch.cuda"})

    @classmethod
    def setUpClass(cls):
        cls.fast = _load(FAST_PATH, "chroma._x_lcp_fast_complexity")
        cls.stock = _load(STOCK_PATH, "_x_lcp_stock_complexity")
        g = torch.Generator().manual_seed(7)
        cls.S = torch.softmax(4.0 * torch.randn(2, 50, 20, generator=g), dim=-1)  # [B, N, Q] probabilities.
        cls.C = torch.ones(2, 50, dtype=torch.long)

    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"CALIBY_X_LCP": "1"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_a_kernel_that_cannot_build_warns_once_and_gives_upstreams_values(self):
        self.addCleanup(setattr, self.fast, "_X_LCP_DISABLED_REASON", self.fast._X_LCP_DISABLED_REASON)
        self.fast._X_LCP_DISABLED_REASON = None
        S = torch.softmax(torch.randn(2, 150, 20) + 4.0 * torch.eye(20)[0], dim=-1).requires_grad_()
        C = torch.ones(2, 150, dtype=torch.long)
        (want,) = torch.autograd.grad(self.stock.complexity_lcp(S, C).sum(), S)
        self.assertTrue(want.any())
        with mock.patch.object(self.fast, "_x_lcp_usable", return_value=True), mock.patch.object(
            sys, "stderr", io.StringIO()
        ) as err:
            with mock.patch.object(
                self.fast, "_x_fused_entropy_rows", side_effect=RuntimeError("no C compiler (mock)")
            ) as kernel:
                for _ in range(2):
                    self.assertTrue(torch.equal(torch.autograd.grad(self.fast.complexity_lcp(S, C).sum(), S)[0], want))
        kernel.assert_called_once()
        self.assertEqual(err.getvalue().count("WARNING"), 1)
        self.assertIn("no C compiler (mock)", err.getvalue())

    def test_an_out_of_memory_propagates_as_itself(self):
        with mock.patch.object(self.fast, "_x_lcp_usable", return_value=True), mock.patch.object(
            self.fast, "_x_fused_entropy_rows", side_effect=self.OutOfMemoryError("CUDA out of memory (mock)")
        ):
            with self.assertRaises(self.OutOfMemoryError):
                self.fast.complexity_lcp(self.S, self.C)

    def test_which_calls_are_the_kernels(self):
        served = types.SimpleNamespace(is_cuda=True, dtype=torch.float32, shape=(1, 50, 20))
        self.assertTrue(self.fast._x_lcp_usable(served, "naive"))
        self.assertFalse(self.fast._x_lcp_usable(served, "chao-shen"))
        self.assertFalse(
            self.fast._x_lcp_usable(
                types.SimpleNamespace(is_cuda=False, dtype=torch.float32, shape=(1, 50, 20)), "naive"
            )
        )
        self.assertFalse(
            self.fast._x_lcp_usable(
                types.SimpleNamespace(is_cuda=True, dtype=torch.float32, shape=(1, 50, 80)), "naive"
            )
        )
        with mock.patch.dict(os.environ, {"CALIBY_X_LCP": "0"}):
            self.assertFalse(self.fast._x_lcp_usable(served, "naive"))

    def test_calls_the_kernel_does_not_serve_take_upstreams_lines(self):
        want = self.stock.complexity_lcp(self.S, self.C)
        want_idx = self.stock.complexity_lcp(self.S.argmax(-1), self.C)
        for level in ("1", "0"):
            with mock.patch.dict(os.environ, {"CALIBY_X_LCP": level}), mock.patch.object(
                self.fast, "_x_fused_entropy_rows", side_effect=AssertionError("kernel called on CPU")
            ):
                self.assertTrue(torch.equal(self.fast.complexity_lcp(self.S, self.C), want), level)
                self.assertTrue(torch.equal(self.fast.complexity_lcp(self.S.argmax(-1), self.C), want_idx), level)
                for method in ("chao-shen", "miller-maddow"):
                    self.assertTrue(
                        torch.equal(
                            self.fast.complexity_lcp(self.S, self.C, method=method),
                            self.stock.complexity_lcp(self.S, self.C, method=method),
                        ),
                        (level, method),
                    )


class LaunchGeometry(unittest.TestCase):
    def test_the_constant_and_the_launch_in_the_source(self):
        with open(FAST_PATH, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        geom = [
            n for n in ast.walk(tree) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "_X_LCP_GEOMETRY"
        ]
        self.assertEqual([ast.literal_eval(n.value) for n in geom], [(8, 2)])
        rows = _fn(tree, "_x_fused_entropy_rows")
        self.assertIn("BLOCK, warps = _X_LCP_GEOMETRY", ast.unparse(rows))
        self.assertNotIn("get_device_capability", ast.unparse(rows))
        launch = next(
            n
            for n in ast.walk(rows)
            if isinstance(n, ast.Call) and ast.unparse(n.func).startswith("_x_lcp_rows_kernel[")
        )
        kw = {k.arg: ast.unparse(k.value) for k in launch.keywords}
        # FP fusion is disabled for numerical reasons.
        self.assertEqual(
            (kw["BLOCK"], kw["num_warps"], kw["enable_fp_fusion"], kw["L"]), ("BLOCK", "warps", "False", "L")
        )


if __name__ == "__main__":
    unittest.main()
