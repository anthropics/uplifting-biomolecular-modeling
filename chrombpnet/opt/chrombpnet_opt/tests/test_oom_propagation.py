"""Test that out-of-memory errors propagate instead of triggering a fallback.

Runs on CPU without TensorFlow, torch or a GPU.
"""

import importlib.util
import os
import unittest
from unittest import mock

from chrombpnet_opt import stack

OPT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COPIES = [
    os.path.join(OPT, "kit_host", "tf", "chrombpnet_fastkit", "_oom.py"),
    os.path.join(OPT, "kit", "torch", "chrombpnet_k1", "_oom.py"),
]


class OutOfMemoryError(RuntimeError):
    __module__ = "torch"


class ResourceExhaustedError(Exception):
    __module__ = "tensorflow.python.framework.errors_impl"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestRouteDecisionPropagatesOom(unittest.TestCase):
    def setUp(self):
        self.kit_host = stack.kit_home()
        self.kit = stack.kit_tables_root(self.kit_host)
        self.assertTrue(os.path.isdir(os.path.join(self.kit, "torch", "chrombpnet_k1")), self.kit)

    def _resolve_with(self, exc):
        fd = stack.fastdefault(self.kit_host)  # Fresh module per call, since it memoizes the nvidia-smi result.
        env = {k: v for k, v in os.environ.items() if not k.startswith("CHROMBPNET_")}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(fd.subprocess, "run", side_effect=exc):
            return fd.resolve(kit_root=self.kit)

    def test_out_of_memory_propagates(self):
        for exc in (
            OutOfMemoryError("CUDA out of memory."),
            ResourceExhaustedError("OOM when allocating tensor"),
            MemoryError(),
        ):
            with self.subTest(exc=type(exc).__name__), self.assertRaises(type(exc)):
                self._resolve_with(exc)

    def test_other_failure_keeps_the_named_route(self):
        r = self._resolve_with(FileNotFoundError("nvidia-smi"))
        self.assertEqual(r["gpu_class"], "unknown")
        self.assertIn("nvidia-smi unavailable (", r["gpu_name"])
        self.assertNotEqual(r["forward"], "k1")


class TestClassifier(unittest.TestCase):
    def setUp(self):
        self.is_oom = _load(COPIES[0], "chrombpnet_fastkit_oom_under_test").is_oom

    def test_the_carried_copies_are_one_text(self):
        texts = [open(p, "rb").read() for p in COPIES]
        self.assertTrue(all(t == texts[0] for t in texts), [p for p, t in zip(COPIES, texts) if t != texts[0]])

    def test_out_of_memory_spellings(self):
        cuda_oom = type("OutOfMemoryError", (RuntimeError,), {"__module__": "torch.cuda"})
        xla = type("XlaRuntimeError", (RuntimeError,), {"__module__": "jaxlib.xla_extension"})
        wrapped = ImportError("could not import torch")
        wrapped.__cause__ = cuda_oom("CUDA out of memory")
        during = KeyError("raised while handling")
        during.__context__ = ResourceExhaustedError("OOM")
        for e in (
            OutOfMemoryError("x"),
            cuda_oom("x"),
            ResourceExhaustedError("OOM when allocating tensor"),
            MemoryError(),
            RuntimeError("CUDA out of memory. Tried to allocate a block"),
            RuntimeError("CUDA error: out of memory"),
            xla("RESOURCE_EXHAUSTED: Out of memory while trying to allocate"),
            wrapped,
            during,
        ):
            self.assertTrue(self.is_oom(e), repr(e))

    def test_everything_else_is_not(self):
        xla = type("XlaRuntimeError", (RuntimeError,), {"__module__": "jaxlib.xla_extension"})
        two_deep = ValueError("top")
        two_deep.__cause__ = ValueError("mid")
        two_deep.__cause__.__cause__ = MemoryError()
        for e in (
            RuntimeError("boom"), ValueError("out of memory?"), OSError(12, "Cannot allocate memory"),
            FileNotFoundError("nvidia-smi"), xla("INTERNAL: ptxas failed"), two_deep, KeyboardInterrupt(), None,
        ):
            self.assertFalse(self.is_oom(e), repr(e))


if __name__ == "__main__":
    unittest.main()
