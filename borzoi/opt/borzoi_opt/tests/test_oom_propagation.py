"""Check that OOM errors in the eager call propagate and no broad handler hides them."""

import ast
import importlib.util
import os

import numpy as np
import pytest

from ._fixtures import REAL_KIT

FORWARD = os.path.join(REAL_KIT, "optimized_scripts", "kitlib", "forward.py")
SERVED_DIRS = (
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    os.path.join(REAL_KIT, "optimized_scripts"),
    os.path.join(REAL_KIT, "optimized_scripts", "kitlib"),
)
# Allowed broad exception handlers, as (file, function).
AUDITED_BROAD_HANDLERS = {
    ("optimized_scripts/kitlib/forward.py", "contents"),  # Handles an unreadable layer attribute by running the model eagerly.
    ("optimized_scripts/kitlib/onehot.py", "<module>"),
}


class ResourceExhaustedError(Exception):
    __module__ = "tensorflow.python.framework.errors_impl"


def _load_forward():
    spec = importlib.util.spec_from_file_location("kitlib_forward_under_test", FORWARD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Model:
    ensemble = None

    def __init__(self, exc):
        self._exc = exc

    def model(self, x):
        raise self._exc


@pytest.mark.parametrize(
    "exc",
    [
        ResourceExhaustedError("OOM when allocating tensor with shape[1,524288,1536]"),
        MemoryError(),
        ValueError("any other failure of the model call"),
    ],
)
def test_forward_call_has_no_fallback(monkeypatch, exc):
    monkeypatch.setenv("KIT_FWD", "1")
    fwd = _load_forward()
    wrapped, stamp = fwd.install(_Model(exc))
    assert stamp["enabled"] and stamp["kit_fwd"] == "graph_copy_free"
    with pytest.raises(type(exc)):
        wrapped(np.zeros((1, 8, 4), dtype="float32"))
    assert stamp["n_calls"] == 0 and stamp["n_stock_calls"] == 0 and stamp["n_graph_calls"] == 0


def _broad_handlers(path):
    tree = ast.parse(open(path, encoding="utf-8").read(), path)
    out = []

    def walk(node, fn):
        for child in ast.iter_child_nodes(node):
            name = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn
            if isinstance(child, ast.ExceptHandler):
                t = child.type
                names = (
                    []
                    if t is None
                    else [t.id]
                    if isinstance(t, ast.Name)
                    else [e.id for e in t.elts if isinstance(e, ast.Name)]
                    if isinstance(t, ast.Tuple)
                    else ["?"]
                )
                if t is None or {"Exception", "BaseException", "RuntimeError"} & set(names):
                    out.append(fn)
            walk(child, name)

    walk(tree, "<module>")
    return out


def test_served_broad_handlers_are_the_audited_set():
    found = set()
    for d in SERVED_DIRS:
        for f in sorted(os.listdir(d)):
            if f.endswith(".py"):
                rel = os.path.relpath(os.path.join(d, f), REAL_KIT) if d.startswith(REAL_KIT) else "borzoi_opt/" + f
                for fn in _broad_handlers(os.path.join(d, f)):
                    found.add((rel, fn))
    assert found == AUDITED_BROAD_HANDLERS, sorted(found ^ AUDITED_BROAD_HANDLERS)
