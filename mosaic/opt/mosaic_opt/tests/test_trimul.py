"""Tests for the channel-major triangle multiplication and its fused-kernel dispatch."""

import importlib.util
import json
import os
import subprocess
import sys
import types
import unittest
from unittest import mock

from . import _stubs
from mosaic_opt import levers, modes, registry


LID_F6 = "F6"
LID_F8 = "F8"

F6_KIT_FILE = os.path.join(_stubs.KIT, "mosaic_fast", "trimul_layout.py")
F6_TOOLS_FILE = os.path.join(_stubs.KIT, "tools", "trimul_layout.py")

KIT_FAST = os.path.join(_stubs.KIT, "mosaic_fast")
F8_KIT_FILE = os.path.join(KIT_FAST, "trimul_fused.py")
OP_FILE = os.path.join(KIT_FAST, "trimul_provider.py")


def _importable(*mods):
    return all(importlib.util.find_spec(m) is not None for m in mods)


def _gpu():
    try:
        import jax  # noqa: WPS433

        return jax.default_backend() == "gpu"
    except Exception:  # noqa: BLE001
        return False


def _load_trimul_layout(name="trimul_layout_under_test"):
    spec = importlib.util.spec_from_file_location(name, F6_KIT_FILE)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, _stubs._standins()):
        spec.loader.exec_module(mod)
    return mod


def _load_trimul_fused(path=F8_KIT_FILE, name="trimul_fused_under_test"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, _stubs._standins()):
        spec.loader.exec_module(mod)
    return mod


def _standin_joltz(calls):
    """Return stub joltz, jax and equinox modules with both triangle-multiplication classes."""

    class Out:
        def __call__(self, x, mask):
            calls.append(("out", x, mask))
            return ("stock-out", x)

    class In:
        def __call__(self, x, mask):
            calls.append(("in", x, mask))
            return ("stock-in", x)

    for cls, name in ((Out, "TriangleMultiplicationOutgoing"), (In, "TriangleMultiplicationIncoming")):
        cls.__call__.__module__ = "joltz"
        cls.__call__.__qualname__ = f"{name}.__call__"
    fake = types.ModuleType("joltz")
    fake.TriangleMultiplicationOutgoing = Out
    fake.TriangleMultiplicationIncoming = In
    jx = types.ModuleType("jax")
    jx.clear_caches = lambda: None
    eq = types.ModuleType("equinox")
    eq.clear_caches = lambda: None
    return Out, In, fake, {"joltz": fake, "jax": jx, "equinox": eq}


def _wrap_like_p5(cls):
    """Wrap `cls.__call__` the way another optimization would, and return the original."""
    orig = cls.__call__

    def call(self, *args, **kwargs):
        return ("remat", orig(self, *args, **kwargs))

    call.__name__ = getattr(orig, "__name__", "__call__")
    call.__qualname__ = getattr(orig, "__qualname__", "__call__")
    call.__module__ = "mosaic.fast.memlevers"
    cls.__call__ = call
    return orig


class _Shape:
    def __init__(self, shape):
        self.shape = tuple(shape)


def _op_module(ok=True, kind=None, calls=None, words=("fast", "big"), xla_below=0):
    """Return a stub of the fused triangle-multiplication kernel module.

    Calls with fewer than `xla_below` tokens are counted as XLA fallbacks.
    """
    op = types.ModuleType("mosaic.fast.trimul_provider")
    op.VERSION = "vtest"
    op.WORDS = tuple(words)
    op.SETTING = "fast"
    op.probe = lambda: {
        "ok": ok,
        "kind": kind or ("ok" if ok else "unknown"),
        "cc": "test",
        "bf16_fwdbwd": "rowA@cellA",
    }
    state = {"on": False, "word": None}

    class OpRefusal(RuntimeError):
        def __init__(self, kind, detail=""):
            self.kind = self.reason = kind
            super().__init__(f"{kind}: {detail}")

    def configure(word=None):
        w = word or "fast"
        if w not in words:
            raise OpRefusal("unknown_word", w)
        state.update(on=True, word=w)
        return dict(state)

    op.configure = configure
    counter = {}

    def reset():
        state.update(on=False, word=None)
        counter.clear()
        return dict(state)

    op.reset = reset
    op.settings = lambda: dict(state, version="vtest")

    def trimul(module, x, mask, direction):
        n = x.shape[-2]
        body = "kernel" if n >= xla_below else "xla(cell)"
        key = f"{direction}:N{n}:word={state['word']}:body={body}"
        calls.append(("op", direction, x.shape, state["word"]))
        counter[key] = counter.get(key, 0) + 1
        return ("op-out", direction)

    trimul.__serves_dtypes__ = ("float32", "bfloat16")
    op.trimul = trimul

    def census():
        k = sum(v for kk, v in counter.items() if kk.endswith("body=kernel"))
        xl = sum(v for kk, v in counter.items() if "body=xla(" in kk)
        return {
            "kernel_calls": k,
            "xla_calls": xl,
            "calls": sum(counter.values()),
            "words": dict(counter),
            "rows": {"f32:rowA/rowB": sum(counter.values())} if counter else {},
            "cells": ["cellA"] if counter else [],
            "traces": {},
        }

    op.census = census
    return op


@unittest.skipUnless(_stubs.tree_present(), "release tree not present around the package")
class TestTrimulLayoutLever(unittest.TestCase):
    def test_registry_entry(self):
        lv = registry.LEVERS[LID_F6]
        self.assertEqual(
            (lv.route, lv.klass, lv.origin, lv.wired, lv.module, lv.flag),
            ("install", "fast", "kit", True, "mosaic.fast.trimul_layout", "--levers fast"),
        )
        self.assertIn(LID_F6, registry.INSTALL)
        self.assertIn(LID_F6, registry.WIRED)
        self.assertTrue(os.path.isfile(F6_KIT_FILE))
        self.assertFalse(os.path.exists(F6_TOOLS_FILE), "F6 has one home: no tools/ twin")
        self.assertEqual(lv.kit_file, "mosaic_fast/trimul_layout.py")
        fast, big = list(modes.install_levers_of("fast")), list(modes.install_levers_of("big"))
        self.assertEqual(fast[fast.index("E10") + 1], LID_F6)
        self.assertEqual(fast[fast.index(LID_F6) + 1], "F8")
        self.assertEqual(tuple(big[big.index(LID_F6) + 1 : big.index(LID_F6) + 4]), ("F8", "F9", "P5"))
        plan = levers.plan("fast")
        self.assertIn(LID_F6, plan["levers"])
        self.assertIsNone(plan["specs"][LID_F6])

    def test_spec_grammar(self):
        T = _load_trimul_layout("trimul_grammar")
        self.assertEqual(T.SETTING, "cmajor")
        self.assertEqual(T.ENV_REQUIRED, {})
        self.assertEqual(T.KLASS, "fast")
        for spec in (None, "", "cmajor", "CMAJOR"):
            self.assertEqual(T.parse(spec), {"on": True, "spec": "cmajor"}, spec)
        for spec in ("stock", "off"):
            self.assertEqual(T.parse(spec), {"on": False, "spec": "stock"}, spec)
        with self.assertRaises(T.Refusal) as cm:
            T.parse("rows64")
        self.assertEqual(cm.exception.reason, "unknown_spec")

    def test_install_roundtrip_over_a_standin_joltz(self):
        T = _load_trimul_layout("trimul_standins")
        calls = []

        Out, In, fake, standins = _standin_joltz(calls)
        stock_out, stock_in = Out.__call__, In.__call__
        with mock.patch.dict(sys.modules, standins):
            with self.assertRaises(T.Refusal) as cm:
                T.configure(None)
            self.assertEqual(cm.exception.reason, "not_installed")
            T.install()
            T.install()
            self.assertTrue(T.installed())
            self.assertIsNot(Out.__call__, stock_out)
            self.assertEqual(Out()("x", "m"), ("stock-out", "x"))
            self.assertEqual(In()("y", "n"), ("stock-in", "y"))
            rec = T.configure("stock")
            self.assertEqual((rec["on"], rec["installed"]), (0, 1))
            with self.assertRaises(T.Refusal) as cm:
                T.gate()
            self.assertEqual(cm.exception.reason, "not_configured")
            T.uninstall()
            self.assertIs(Out.__call__, stock_out)
            self.assertIs(In.__call__, stock_in)
            self.assertFalse(T.installed())
        self.assertEqual([c[0] for c in calls], ["out", "in"])


@unittest.skipUnless(_stubs.tree_present(), "release tree not present around the package")
class TestInstallOrder(unittest.TestCase):
    def test_set_body_extension_point(self):
        T = _load_trimul_layout("trimul_setbody")
        calls = []
        Out, In, fake, standins = _standin_joltz(calls)
        with mock.patch.dict(sys.modules, standins):
            with self.assertRaises(T.Refusal) as cm:
                T.set_body(lambda *a: None)
            self.assertEqual(cm.exception.reason, "not_installed")
            T.install()
            T.configure(None)
            with self.assertRaises(T.Refusal) as cm:
                T.set_body("not a function")
            self.assertEqual(cm.exception.reason, "body_not_callable")
            seen = []
            T.trimul_cmajor = lambda module, x, mask, direction: seen.append(("cmajor", direction, x.shape)) or (
                "cmajor",
                direction,
            )

            class X:
                shape = (1, 8, 8, 16)

            self.assertEqual(T.describe()["body"], "xla")
            self.assertIsNone(T.STATE["body"])
            self.assertEqual(Out()(X(), "m"), ("cmajor", "outgoing"))
            self.assertEqual(In()(X(), "m"), ("cmajor", "incoming"))
            body_calls = []
            T.set_body(
                lambda module, x, mask, direction: body_calls.append((type(module).__name__, x.shape, mask, direction))
                or ("body", direction),
                "test kernel",
            )
            self.assertEqual(T.describe()["body"], "test_kernel")
            self.assertEqual(Out()(X(), "m"), ("body", "outgoing"))
            self.assertEqual(In()(X(), "n"), ("body", "incoming"))
            self.assertEqual(
                body_calls, [("Out", (1, 8, 8, 16), "m", "outgoing"), ("In", (1, 8, 8, 16), "n", "incoming")]
            )
            self.assertIn("body=test_kernel", T.emit_line("t"))
            T.set_body(None)
            self.assertEqual(T.describe()["body"], "xla")
            self.assertEqual(Out()(X(), "m"), ("cmajor", "outgoing"))
            T.set_body(lambda *a: ("again",), "k2")
            T.uninstall()
            self.assertEqual((T.STATE["body"], T.STATE["body_word"]), (None, "xla"))
        self.assertEqual([c[0] for c in seen], ["cmajor", "cmajor", "cmajor"])

    def test_wrapper_installed_first_is_refused_by_name(self):
        """Check that install is rejected if another wrapper was installed first."""
        T = _load_trimul_layout("trimul_order_refused")
        calls = []
        Out, In, fake, standins = _standin_joltz(calls)
        with mock.patch.dict(sys.modules, standins):
            _wrap_like_p5(Out)
            wrapped_out, own_in = Out.__call__, In.__call__
            with self.assertRaises(T.Refusal) as cm:
                T.install()
            self.assertEqual(cm.exception.reason, "install_order")
            self.assertIn("TriangleMultiplicationOutgoing", str(cm.exception))
            self.assertIs(Out.__call__, wrapped_out)
            self.assertIs(In.__call__, own_in)
            self.assertFalse(T.installed())

    def test_wrapper_installed_after_composes(self):
        """Check that a wrapper installed afterward wraps the patched `__call__`."""
        T = _load_trimul_layout("trimul_order_composes")
        calls = []
        Out, In, fake, standins = _standin_joltz(calls)
        own_out, own_in = Out.__call__, In.__call__
        with mock.patch.dict(sys.modules, standins):
            T.install()
            served_out = Out.__call__
            self.assertEqual(getattr(served_out, "__trimul_direction__", None), "outgoing")
            found_by_p5 = _wrap_like_p5(Out)
            _wrap_like_p5(In)
            self.assertIs(found_by_p5, served_out)
            self.assertEqual(Out()("x", "m"), ("remat", ("stock-out", "x")))
            self.assertEqual(In()("y", "n"), ("remat", ("stock-in", "y")))
            Out.__call__ = served_out
            In.__call__ = T._CALLS["incoming"]
            T.uninstall()
            self.assertIs(Out.__call__, own_out)
            self.assertIs(In.__call__, own_in)
        self.assertEqual([c[0] for c in calls], ["out", "in"])


@unittest.skipUnless(_stubs.tree_present(), "release tree not present around the package")
class TestTrimulFusedLever(unittest.TestCase):
    def test_registry_entry(self):
        lv = registry.LEVERS[LID_F8]
        self.assertEqual(
            (lv.route, lv.klass, lv.origin, lv.wired, lv.module, lv.flag),
            ("install", "fast", "kit", True, "mosaic.fast.trimul_fused", "--levers fast"),
        )
        self.assertIn(LID_F8, registry.INSTALL)
        self.assertIn(LID_F8, registry.WIRED)
        self.assertLess(
            registry.INSTALL.index("F6"), registry.INSTALL.index(LID_F8), "F8 installs after F6 in registry row order"
        )
        for word in ("fast", "big"):
            row = modes.KIT_MODES[word]["levers"]
            self.assertEqual(row[row.index("F6") + 1], LID_F8)
        self.assertEqual(
            modes.KIT_MODES["big"]["levers"][
                modes.KIT_MODES["big"]["levers"].index(LID_F8) + 1 : modes.KIT_MODES["big"]["levers"].index(LID_F8) + 3
            ],
            ("F9", "P5"),
        )
        for p in (F8_KIT_FILE, OP_FILE):
            self.assertTrue(os.path.isfile(p), p)
            self.assertFalse(
                os.path.exists(os.path.join(_stubs.KIT, "tools", os.path.basename(p))), "one home: no tools/ twin"
            )

    def test_tier_rows_carry_the_tier_word(self):
        self.assertEqual(modes.specs_of("fast").get(LID_F8), "fast")
        self.assertEqual(modes.specs_of("big").get(LID_F8), "big")
        self.assertIn(LID_F8, modes.TIER_FOLLOWING)
        self.assertNotIn(LID_F8, modes.BIG_SPECS_DIFFER)
        self.assertEqual(levers.plan("fast")["specs"][LID_F8], "fast")
        self.assertEqual(levers.plan("big")["specs"][LID_F8], "big")
        q = levers.plan("fast", F8="big")
        self.assertEqual((q["label"], q["specs"][LID_F8]), ("fast+F8=big", "big"))

    def test_spec_grammar(self):
        F = _load_trimul_fused(name="trimul_fused_grammar")
        self.assertEqual(F.SETTING, "fast")
        self.assertEqual(F.WORDS, ("fast", "big"))
        self.assertEqual(F.OP_MODULE, "mosaic.fast.trimul_provider")
        self.assertEqual(F.parse(None), {"on": True, "spec": "fast", "word": "fast"})
        for w in F.WORDS:
            self.assertEqual(F.parse(w), {"on": True, "spec": w, "word": w})
            self.assertEqual(F.parse(f" {w.upper()} ")["word"], w)
        for off in ("stock", "off", "OFF"):
            self.assertEqual(F.parse(off), {"on": False, "spec": "stock", "word": None})
        for bad in ("xla", "exact", "tier", "pallas", "a=b", "", "kernel"):
            with self.assertRaises(F.Refusal) as cm:
                F.parse(bad)
            self.assertEqual(cm.exception.reason, "unknown_spec", bad)

    def test_configure_refusals_and_dispatch_through_f6(self):
        F = _load_trimul_fused(name="trimul_fused_dispatch")
        T = _load_trimul_layout("trimul_layout_for_f8")
        calls = []
        Out, In, fake, standins = _standin_joltz(calls)
        standins = dict(standins)
        standins.pop("mosaic.fast.trimul_layout", None)
        standins.pop("mosaic.fast.trimul_provider", None)
        with mock.patch.dict(sys.modules, standins):
            sys.modules.pop("mosaic.fast.trimul_layout", None)
            sys.modules.pop("mosaic.fast.trimul_provider", None)
            with self.assertRaises(F.Refusal) as cm:
                F.configure(None)
            self.assertEqual(cm.exception.reason, "not_installed")
            F.install()
            F.install()
            self.assertTrue(F.installed())
            with self.assertRaises(F.Refusal) as cm:
                F.configure(None)
            self.assertEqual(cm.exception.reason, "needs_F6")
            sys.modules["mosaic.fast.trimul_layout"] = T
            T.install()
            T.configure("stock")
            with self.assertRaises(F.Refusal) as cm:
                F.configure(None)
            self.assertEqual(cm.exception.reason, "needs_F6")
            T.configure(None)
            sys.modules["mosaic.fast.trimul_provider"] = None  # A None entry in sys.modules makes the import fail.
            with self.assertRaises(F.Refusal) as cm:
                F.configure(None)
            self.assertEqual(cm.exception.reason, "op_missing")
            sys.modules["mosaic.fast.trimul_provider"] = _op_module(ok=False, kind="backend_not_gpu", calls=calls)
            with self.assertRaises(F.Refusal) as cm:
                F.configure(None)
            self.assertEqual(cm.exception.reason, "probe_failed:backend_not_gpu")
            self.assertIsNone(T.STATE["body"])
            self.assertEqual(T.describe()["body"], "xla")
            self.assertEqual(F.describe()["probe"], "backend_not_gpu")
            self.assertEqual(F.serves_dtypes(), ())
            sys.modules["mosaic.fast.trimul_provider"] = _op_module(ok=True, calls=calls, words=("fast",))
            with self.assertRaises(F.Refusal) as cm:
                F.configure("big")
            self.assertEqual(cm.exception.reason, "op_refused:unknown_word")
            self.assertIsNone(T.STATE["body"])
            sys.modules["mosaic.fast.trimul_provider"] = op_ok = _op_module(ok=True, calls=calls, xla_below=8)
            rec = F.configure("big")
            self.assertEqual((rec["on"], rec["spec"], rec["word"], rec["body"]), (1, "big", "big", "big"))
            self.assertIs(T.STATE["body"], F._body)
            rec = F.configure(None)
            self.assertEqual(
                (
                    rec["on"], rec["spec"], rec["word"], rec["body"], rec["probe"], rec["op_version"],
                    rec["kernel_calls"], rec["xla_calls"],
                ),
                (1, "fast", "fast", "fast", "ok", "vtest", 0, 0),
            )
            self.assertIn("bf16_fwdbwd:rowA@cellA", rec["probe_facts"])
            self.assertIs(T.STATE["body"], F._body)
            self.assertEqual(T.describe()["body"], "fast")
            self.assertEqual(F.serves_dtypes(), ("float32", "bfloat16"))
            with self.assertRaises(F.Refusal) as cm:
                F.gate()
            self.assertEqual(cm.exception.reason, "nothing_served")
            out = Out()(_Shape((1, 8, 8, 16)), "m")
            inn = In()(_Shape((2, 3, 8, 8, 16)), "m")
            self.assertEqual((out, inn), (("op-out", "outgoing"), ("op-out", "incoming")))
            self.assertEqual(
                [c for c in calls if c[0] == "op"],
                [("op", "outgoing", (1, 8, 8, 16), "fast"), ("op", "incoming", (2, 3, 8, 8, 16), "fast")],
            )
            d = F.describe()
            self.assertEqual(
                (d["served"], d["fallback"], d["op_calls"], d["kernel_calls"], d["xla_calls"]), (2, 0, 2, 2, 0)
            )
            self.assertIn("incoming:B6xN8xC16", d["shapes"])
            self.assertEqual((d["rows"], d["cells"]), ("f32:rowA/rowB:2", "cellA"))
            F.gate()
            line = F.emit_line("t")
            for tok in (
                "name=F8.trimul_fused state=on", "served=2", "body=fast", "word=fast", "kernel_calls=2", "xla_calls=0",
                "rows=f32:rowA/rowB:2", "cells=cellA", "op_version=vtest",
            ):
                self.assertIn(tok, line)
            for gone in ("minpx=", "backward=", "bf16=", "bf16_kernel_calls=", "xla_small_calls=", "precision="):
                self.assertNotIn(gone, line)
            Out()(_Shape((1, 4, 4, 16)), "m")  # Small inputs fall back to XLA and are counted.
            d = F.describe()
            self.assertEqual((d["served"], d["op_calls"], d["kernel_calls"], d["xla_calls"]), (3, 3, 2, 1))
            F.gate()
            op_ok.census = lambda: {
                "kernel_calls": 1,
                "xla_calls": 1,
                "calls": 3,
                "words": {},
                "rows": {},
                "cells": [],
                "traces": {},
            }
            with self.assertRaises(F.Refusal) as cm:
                F.gate()
            self.assertEqual(cm.exception.reason, "op_census_open")
            rec = F.configure("stock")
            self.assertEqual((rec["on"], rec["body"], rec["word"]), (0, "xla", "none"))
            self.assertIsNone(T.STATE["body"])
            self.assertFalse(op_ok.settings()["on"])
            F.configure(None)
            self.assertIs(T.STATE["body"], F._body)
            F.uninstall()
            self.assertIsNone(T.STATE["body"])
            self.assertFalse(F.installed())
            self.assertFalse(op_ok.settings()["on"])
            T.uninstall()
            sys.modules.pop("mosaic.fast.trimul_layout", None)
            sys.modules.pop("mosaic.fast.trimul_provider", None)


F6_NUMERICS_CHILD = r'''
import itertools, json, os, sys
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_default_matmul_precision", "highest")
import joltz
from joltz import TriangleMultiplicationOutgoing as TO, TriangleMultiplicationIncoming as TI
from joltz.backend import Linear, LayerNorm
from mosaic.fast import trimul_layout as T
stock = {"outgoing": joltz.TriangleMultiplicationOutgoing.__call__, "incoming": joltz.TriangleMultiplicationIncoming.__call__}
rng = np.random.default_rng(0)
def rel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64); return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
def lin(o, i): return Linear(weight=jnp.asarray(rng.normal(0, i ** -0.5, (o, i)), jnp.float32), bias=jnp.asarray(rng.normal(0, .1, (o,)), jnp.float32))
def ln(c): return LayerNorm(weight=jnp.asarray(1 + .1 * rng.normal(size=(c,)), jnp.float32), bias=jnp.asarray(.1 * rng.normal(size=(c,)), jnp.float32), eps=1e-5)
def mod(cls, c): return cls(norm_in=ln(c), p_in=lin(2 * c, c), g_in=lin(2 * c, c), norm_out=ln(c), p_out=lin(c, c), g_out=lin(c, c))
worst = 0.0; n = 0
for (cls, d), (B, N, C), mk in itertools.product([(TO, "outgoing"), (TI, "incoming")], [(1, 7, 8), (2, 11, 16), (1, 20, 32)], ["ones", "random", "padrows"]):
    m = mod(cls, C)
    x = jnp.asarray(rng.normal(0, 2, (B, N, N, C)) + rng.normal(0, 3, (1, 1, 1, C)), jnp.float32)
    if mk == "ones": mask = jnp.ones((B, N, N), bool)
    elif mk == "random": mask = jnp.asarray(rng.random((B, N, N)) > .3)
    else:
        live = np.ones((N,), bool); live[-3:] = False; mask = jnp.asarray(np.broadcast_to(live[:, None] & live[None, :], (B, N, N)))
    cot = jnp.asarray(rng.normal(size=(B, N, N, C)), jnp.float32)
    f_ref = lambda x, m: jnp.sum(stock[d](m, x, mask) * cot)
    f_got = lambda x, m: jnp.sum(T.trimul_cmajor(m, x, mask, d) * cot)
    y_ref, y_got = stock[d](m, x, mask), T.trimul_cmajor(m, x, mask, d)
    assert y_got.shape == y_ref.shape and bool(jnp.isfinite(y_got).all()), (d, B, N, C, mk)
    g_ref = jax.grad(f_ref, argnums=(0, 1))(x, m); g_got = jax.grad(f_got, argnums=(0, 1))(x, m)
    r = max([rel(y_got, y_ref), rel(g_got[0], g_ref[0])] + [rel(a, b) for a, b in zip(jax.tree_util.tree_leaves(g_got[1]), jax.tree_util.tree_leaves(g_ref[1]))])
    # The tolerance allows for f32 rounding, which differs between CPUs.
    assert r < 2e-4, (d, B, N, C, mk, r, "tolerance 2e-4 rel: XLA-CPU codegen varies by CPU generation")
    worst = max(worst, r); n += 1
T.install(); T.configure(None)
m = mod(TO, 16); x = jnp.asarray(rng.normal(size=(1, 9, 9, 16)), jnp.float32); mask = jnp.ones((1, 9, 9), bool)
assert rel(joltz.TriangleMultiplicationOutgoing.__call__(m, x, mask), stock["outgoing"](m, x, mask)) < 2e-4, "tolerance 2e-4 rel (XLA-CPU codegen varies by CPU generation; observed max 1.066e-4)"
d = T.describe(); assert d["served"] == 1 and d["shapes"] == "outgoing:B1xN9xC16:1" and d["norm_out"] == "channel_axis0", d
T.gate(); line = T.emit_line("t")
assert "name=F6.trimul_cmajor state=on" in line and "served=1" in line, line
T.configure("stock"); assert bool((joltz.TriangleMultiplicationOutgoing.__call__(m, x, mask) == stock["outgoing"](m, x, mask)).all())
T.uninstall(); assert joltz.TriangleMultiplicationOutgoing.__call__ is stock["outgoing"]
print(json.dumps({"cases": n, "worst_rel": worst}))
'''


@unittest.skipUnless(
    _stubs.tree_present() and _importable("jax", "equinox", "einops", "joltz", "opt_core"),
    "needs jax + equinox + joltz + opt_core importable (the kit venv)",
)
class TestChannelMajorNumericsCPU(unittest.TestCase):
    def test_served_arithmetic_equals_stock_bodies(self):
        """Check that `trimul_cmajor` matches joltz's outputs and gradients.

        Run in a subprocess to keep real jax away from the stubs.
        """
        r = subprocess.run([sys.executable, "-c", F6_NUMERICS_CHILD], capture_output=True, text=True, timeout=1200)
        self.assertEqual(r.returncode, 0, r.stderr[-4000:])
        self.assertIn('"cases": 18', r.stdout)


if __name__ == "__main__":
    unittest.main()
