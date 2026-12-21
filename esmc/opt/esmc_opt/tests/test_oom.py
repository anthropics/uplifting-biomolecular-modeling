"""Test OOM detection, and that applying a kit propagates OOM but records other errors."""

import ast
import importlib
import os
import types

import pytest

from esmc_opt import _oom, stack
from esmc_opt._oom import is_oom

from ._paths import KITS, PKG


class OutOfMemoryError(RuntimeError):
    """Stub named like torch's OutOfMemoryError, for runs without torch."""


class KitRefused(RuntimeError):
    pass


def _oom_classes():
    out = [OutOfMemoryError]
    try:
        import torch  # noqa: F401

        for k in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None)):
            if isinstance(k, type) and k not in out:
                out.append(k)
    except ImportError:
        pass
    return out


@pytest.mark.parametrize("cls", _oom_classes(), ids=lambda c: f"{c.__module__}.{c.__qualname__}")
def test_is_oom_true_for_the_oom_classes(cls):
    assert is_oom(cls("CUDA out of memory. Tried to allocate more than the device holds"))
    assert is_oom(cls(""))


def test_is_oom_true_for_messages_memoryerror_and_one_level_of_chaining():
    assert is_oom(RuntimeError("CUDA out of memory. Tried to allocate more than the device holds"))
    assert is_oom(RuntimeError("CUDA error: out of memory"))
    assert is_oom(MemoryError())
    try:
        try:
            raise OutOfMemoryError("CUDA out of memory")
        except Exception as inner:
            raise KitRefused("prewarm failed") from inner
    except KitRefused as wrapped:
        assert is_oom(wrapped)
    XlaRuntimeError = type("XlaRuntimeError", (RuntimeError,), {})
    assert is_oom(XlaRuntimeError("RESOURCE_EXHAUSTED: Out of memory while trying to allocate"))
    assert not is_oom(XlaRuntimeError("INTERNAL: something else"))
    assert is_oom(type("ResourceExhaustedError", (Exception,), {})("OOM when allocating tensor"))


def test_is_oom_false_for_everything_else():
    for e in (
        KitRefused("unsupported model"),
        RuntimeError("shape mismatch"),
        ValueError("bad"),
        KeyError("k"),
        OSError("disk"),
        Exception("limit reached"),
    ):
        assert not is_oom(e), repr(e)


def test_one_classifier_one_home():
    assert not os.path.exists(os.path.join(KITS, "oom.py"))
    assert _oom.__all__ == ["is_oom"]


def test_every_served_reroute_site_asks_is_oom_first():
    """Check each listed handler re-raises OOM first."""
    sites = {
        "esmc_opt/stack.py": 2,
        "esmc_opt/kits/fused/__init__.py": 2,
        "esmc_opt/kits/fused/_patch.py": 1,
        "esmc_opt/kits/fused/_hs_write.py": 1,
        "esmc_opt/kits/thin/thin_launch.py": 1,
    }
    opt = os.path.dirname(PKG)
    for rel, n in sites.items():
        nodes = list(ast.walk(ast.parse(open(os.path.join(opt, rel), encoding="utf-8").read())))
        hits = [node for node in nodes if isinstance(node, ast.If) and ast.unparse(node.test).startswith("is_oom(")]
        assert len(hits) == n, (rel, len(hits), n)
        caught = {node.body[0]: node.name for node in nodes if isinstance(node, ast.ExceptHandler) and node.name}
        for hit in hits:
            assert (
                hit in caught
                and ast.unparse(hit.test) == f"is_oom({caught[hit]})"
                and ast.unparse(hit.body[0]) == "raise"
            ), (rel, ast.unparse(hit))
        imports = [
            node
            for node in nodes
            if isinstance(node, ast.ImportFrom) and ast.unparse(node) == "from esmc_opt._oom import is_oom"
        ]
        assert len(imports) == 1, (rel, imports)


class _FakeKit(types.ModuleType):
    def __init__(self, exc):
        super().__init__("fake_kit")
        self.exc = exc
        self.calls = 0

    def apply(self, *a, **kw):
        self.calls += 1
        raise self.exc

    def resolve_levers(self, route, wd):
        return ("boot", "tok"), True


@pytest.fixture
def fake_kit(monkeypatch):
    holder = {}

    def _install(exc):
        kit = _FakeKit(exc)
        monkeypatch.setattr(stack, "_kit", lambda name: kit)
        monkeypatch.setattr(stack, "weights_dir", lambda variant: "/nonexistent/weights")
        holder["kit"] = kit
        return kit

    return _install


@pytest.mark.parametrize("cls", _oom_classes(), ids=lambda c: f"{c.__module__}.{c.__qualname__}")
@pytest.mark.parametrize("lever", ["fused"])
def test_served_model_lever_apply_propagates_oom(fake_kit, cls, lever):
    kit = fake_kit(cls("CUDA out of memory. Tried to allocate more than the device holds"))
    with pytest.raises(cls):
        stack._apply_model_lever(lever, types.SimpleNamespace(model=object()), {"variant": "300m"})
    assert kit.calls == 1


@pytest.mark.parametrize("cls", _oom_classes(), ids=lambda c: f"{c.__module__}.{c.__qualname__}")
def test_served_pipe_apply_propagates_oom(fake_kit, cls):
    fake_kit(cls("CUDA out of memory."))
    with pytest.raises(cls):
        stack._apply_pipe({"variant": "300m"})


@pytest.mark.parametrize("lever", ["fused"])
def test_served_model_lever_apply_keeps_the_named_route_for_other_exceptions(fake_kit, lever):
    fake_kit(KitRefused("unsupported model size"))
    rec = stack._apply_model_lever(lever, types.SimpleNamespace(model=object()), {"variant": "300m"})
    assert rec["applied"] is False and rec["refused"].startswith("KitRefused: unsupported model"), rec
    assert rec["lever"] == lever


def test_served_pipe_apply_keeps_the_named_route_for_other_exceptions(fake_kit):
    fake_kit(KitRefused("pins unreadable"))
    rec = stack._apply_pipe({"variant": "300m"})
    assert rec["applied"] is False and rec["refused"].startswith("KitRefused: pins unreadable"), rec
