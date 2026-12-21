"""Tests for the fused q/k/v/gate projection in AlphaFold attention."""

import importlib
import re
import unittest

_PROBE = {}


def _real_jax():
    """Return the real jax module, or None if jax is missing or a stub.

    Call this inside a test, not at module import.
    """
    if "jax" not in _PROBE:
        try:
            jax = importlib.import_module("jax")
            jnp = importlib.import_module("jax.numpy")
            _PROBE["jax"] = jax if hasattr(jax, "jit") and hasattr(jnp, "einsum") and hasattr(jax, "devices") else None
        except Exception:  # noqa: BLE001
            _PROBE["jax"] = None
    return _PROBE["jax"]


def _gpu():
    if "gpu" not in _PROBE:
        jax = _real_jax()
        try:
            _PROBE["gpu"] = bool(jax is not None and jax.devices()[0].platform == "gpu")
        except Exception:  # noqa: BLE001
            _PROBE["gpu"] = False
    return _PROBE["gpu"]


def need(gpu: bool):
    if _real_jax() is None:
        raise unittest.SkipTest("real jax not importable (stand-in stack)")
    if gpu and not _gpu():
        raise unittest.SkipTest("needs a GPU with the pallas_attn kernel")


class FusedProjectionAlgebra(unittest.TestCase):
    def setUp(self):
        need(gpu=False)

    def test_fused_gemm_equals_the_four_stock_contractions(self):
        import jax
        import jax.numpy as jnp
        from colabdesign_opt.kernels import proj_attn as P

        B, S, C, H, dk, dv = 3, 40, 128, 4, 32, 32
        ks = jax.random.split(jax.random.PRNGKey(0), 5)
        x = jax.random.normal(ks[0], (B, S, C), jnp.float32).astype(jnp.bfloat16)
        q_w, k_w = (jax.random.normal(k, (C, H, dk), jnp.float32).astype(jnp.bfloat16) * 0.09 for k in ks[1:3])
        v_w, g_w = (jax.random.normal(k, (C, H, dv), jnp.float32).astype(jnp.bfloat16) * 0.09 for k in ks[3:5])
        W = P.fused_projection_weights(q_w, k_w, v_w, g_w)
        self.assertEqual(W.shape, (C, 2 * H * dk + 2 * H * dv))
        y = jnp.einsum("bsa,ax->bsx", x, W)
        q, k, v, g = P.split_fused(y, H, dk, dv, gating=True)
        ref = {
            "q": jnp.einsum("bqa,ahc->bhqc", x, q_w),
            "k": jnp.einsum("bka,ahc->bhkc", x, k_w),
            "v": jnp.einsum("bka,ahc->bhkc", x, v_w),
            "g": jnp.einsum("bqc,chv->bqhv", x, g_w),
        }
        for name, got in (("q", q), ("k", k), ("v", v), ("g", g)):
            r = ref[name]
            self.assertEqual(got.shape, r.shape, name)
            d = float(jnp.max(jnp.abs(got.astype(jnp.float32) - r.astype(jnp.float32))))
            scale = float(jnp.max(jnp.abs(r.astype(jnp.float32))))
            # One bf16 ulp at the largest magnitude.
            self.assertLessEqual(d, scale * 2.0**-7, f"{name}: max|d|={d} scale={scale}")


class RebindingOnTheServedPath(unittest.TestCase):
    def setUp(self):
        need(gpu=True)
        from colabdesign_opt import pallas as KP
        from colabdesign_opt.kernels import proj_attn as P

        self.KP, self.P = KP, P
        KP.install()  # Install Pallas attention first, since the fused projection requires it.
        P.uninstall()

    def tearDown(self):
        self.P.uninstall()

    def _transformed(self):
        import haiku as hk
        import ml_collections
        from colabdesign.af.alphafold.model import modules as CDM

        cfg = ml_collections.ConfigDict(
            {"num_head": 4, "gating": True, "dropout_rate": 0.0, "orientation": "per_row", "shared_dropout": True}
        )
        gc = ml_collections.ConfigDict({"zero_init": False, "subbatch_size": None, "deterministic": True})

        def fwd(x, bias, nb):
            return CDM.Attention(cfg, gc, output_dim=int(x.shape[-1]))(x, x, bias, nb)

        return hk.transform(fwd)

    def _transformed_two_tracers(self):
        import haiku as hk
        import ml_collections
        from colabdesign.af.alphafold.model import modules as CDM

        cfg = ml_collections.ConfigDict(
            {"num_head": 4, "gating": True, "dropout_rate": 0.0, "orientation": "per_row", "shared_dropout": True}
        )
        gc = ml_collections.ConfigDict({"zero_init": False, "subbatch_size": None, "deterministic": True})

        def fwd(x, bias, nb):
            # Pass `m_data` as a distinct tracer with the same values.
            return CDM.Attention(cfg, gc, output_dim=int(x.shape[-1]))(x, x + 0, bias, nb)

        return hk.transform(fwd)

    def test_same_parameter_tree_same_values_same_gradients(self):
        import jax
        import jax.numpy as jnp

        B, S, C, H = 6, 96, 128, 4
        ks = jax.random.split(jax.random.PRNGKey(1), 4)
        x = (jax.random.normal(ks[0], (B, S, C), jnp.float32) * 0.7).astype(jnp.bfloat16)
        mask = (jax.random.uniform(ks[1], (B, S)) > 0.1).astype(jnp.float32)
        bias = (1e9 * (mask - 1.0))[:, None, None, :].astype(jnp.bfloat16)
        nb = (jax.random.normal(ks[2], (H, S, S), jnp.float32) * 0.5).astype(jnp.bfloat16)
        served = self._transformed()
        params = served.init(ks[3], x, bias, nb)
        self.P.install()
        fused = self._transformed()
        params_fused = fused.init(ks[3], x, bias, nb)
        flat = lambda p: sorted((f"{m}/{n}", tuple(v.shape), str(v.dtype)) for m, d in p.items() for n, v in d.items())  # noqa: E731
        self.assertEqual(flat(params), flat(params_fused))
        w = jax.random.normal(jax.random.PRNGKey(7), (B, S, C), jnp.float32)

        def loss(apply, p, xx):
            return jnp.sum(apply(p, None, xx, bias, nb).astype(jnp.float32) * w)

        out_s = served.apply(params, None, x, bias, nb).astype(jnp.float32)
        out_f = fused.apply(params, None, x, bias, nb).astype(jnp.float32)
        scale = float(jnp.max(jnp.abs(out_s)))
        self.assertLessEqual(float(jnp.max(jnp.abs(out_s - out_f))), 4 * scale * 2.0**-7)
        gx_s, gp_s = jax.grad(lambda xx, p: loss(served.apply, p, xx), argnums=(0, 1))(x, params)
        gx_f, gp_f = jax.grad(lambda xx, p: loss(fused.apply, p, xx), argnums=(0, 1))(x, params)

        def close(a, b, what):
            a, b = a.astype(jnp.float32), b.astype(jnp.float32)
            cos = float(jnp.vdot(a, b) / (jnp.linalg.norm(a) * jnp.linalg.norm(b) + 1e-30))
            rel = float(jnp.max(jnp.abs(a - b)) / (jnp.max(jnp.abs(a)) + 1e-30))
            self.assertGreater(cos, 0.9999, f"{what}: cosine {cos}")
            self.assertLess(rel, 0.05, f"{what}: max rel {rel}")

        close(gx_s, gx_f, "d q_data")
        for m in gp_s:
            for n in gp_s[m]:
                close(gp_s[m][n], gp_f[m][n], f"d {m}/{n}")
        ev = self.P.evidence()
        self.assertGreaterEqual(ev["served"], 1)
        self.assertEqual(ev["fallback"], 0)
        fused2 = self._transformed_two_tracers()
        out_2 = fused2.apply(params, None, x, bias, nb).astype(jnp.float32)
        self.assertLessEqual(float(jnp.max(jnp.abs(out_2 - out_f))), 4 * scale * 2.0**-7)


class ComposesOnTheActiveOp(unittest.TestCase):
    def setUp(self):
        need(gpu=True)

    def test_spy_op_receives_the_calls_and_scale_once(self):
        import jax
        import jax.numpy as jnp
        import haiku as hk
        import ml_collections
        from colabdesign.af.alphafold.model import modules as CDM
        from opt_core.kernels import pallas_attn_serve as F1
        from colabdesign_opt.kernels import proj_attn as P

        P.uninstall()
        F1.disable([CDM])
        seen = []
        ref = F1.kernel_module().reference_attention

        def spy(q, k, v, bias, kmask, scale):
            seen.append(float(scale))
            return ref(q, k, v, bias, kmask, scale).astype(q.dtype)

        led = F1.ledger(min_tokens=0, expected=(F1.HEAD_DIM_LT_16,))
        F1.enable([CDM], ledger=led, all_calls=True, op=spy)
        cfg = ml_collections.ConfigDict(
            {"num_head": 4, "gating": True, "dropout_rate": 0.0, "orientation": "per_row", "shared_dropout": True}
        )
        gc = ml_collections.ConfigDict({"zero_init": False, "subbatch_size": None, "deterministic": True})
        B, S, C, H = 3, 40, 128, 4
        ks = jax.random.split(jax.random.PRNGKey(3), 3)
        x = jax.random.normal(ks[0], (B, S, C), jnp.float32).astype(jnp.bfloat16)
        bias = jnp.zeros((B, 1, 1, S), jnp.bfloat16)
        nb = (jax.random.normal(ks[1], (H, S, S), jnp.float32) * 0.5).astype(jnp.bfloat16)
        mk = lambda: hk.transform(lambda xx, bb, nn: CDM.Attention(cfg, gc, output_dim=C)(xx, xx, bb, nn))  # noqa: E731
        served = mk()
        params = served.init(ks[2], x, bias, nb)
        seen.clear()
        out_served = served.apply(params, None, x, bias, nb).astype(jnp.float32)
        self.assertEqual(seen, [32**-0.5])
        try:
            P.install()
            before = led.served
            seen.clear()
            out_proj = mk().apply(params, None, x, bias, nb).astype(jnp.float32)
            self.assertEqual(seen, [32**-0.5])
            self.assertEqual(led.served, before + 1)
        finally:
            P.uninstall()
            F1.disable([CDM])
        scale = float(jnp.max(jnp.abs(out_served)))
        self.assertLessEqual(float(jnp.max(jnp.abs(out_served - out_proj))), 4 * scale * 2.0**-7)
        self.assertEqual(P.evidence()["fallback"], 0)


class InstallContract(unittest.TestCase):
    def setUp(self):
        need(gpu=True)

    def test_requires_pallas_idempotent_restorable_and_one_line(self):
        from colabdesign.af.alphafold.model import modules as CDM
        from opt_core.kernels import pallas_attn_serve as F1
        from colabdesign_opt import pallas as KP
        from colabdesign_opt.kernels import proj_attn as P

        P.uninstall()
        F1.disable([CDM])
        with self.assertRaises(P.LeverError):
            P.install()
        KP.install()
        a = P.install()
        b = P.install()
        self.assertTrue(a["installed"] and b["installed"])
        self.assertTrue(
            getattr(CDM.Attention, P.MARKER, False) and getattr(CDM.Attention, "_opt_core_pallas_attn", False)
        )
        self.assertEqual(CDM.Attention.__name__, "Attention")
        line = P.lever_line()
        self.assertTrue(
            re.match(
                r"^\[colabdesign-opt\] LEVER name=proj state=on impl=fused_qkvg@kit origin=kit .*\bnumerics=precision precision=bf16 requires=attn_kernel active=F1\.pallas_attn traced=\d+$",
                line,
            ),
            line,
        )
        self.assertTrue(
            P.off_line("ablated").startswith(
                "[colabdesign-opt] LEVER name=proj state=off reason=ablated impl=fused_qkvg@kit origin=kit"
            ),
            P.off_line("ablated"),
        )
        for attr in (
            "install", "installed", "uninstall", "off_line", "evidence", "REFUSALS", "NUMERICS", "EXPECTED_FALLBACKS",
        ):
            self.assertTrue(hasattr(P, attr), attr)
        self.assertTrue(P.uninstall())
        self.assertFalse(getattr(CDM.Attention, P.MARKER, False))
        self.assertTrue(getattr(CDM.Attention, "_opt_core_pallas_attn", False))


try:
    import pytest  # noqa: F401
except ImportError:  # Run with unittest when pytest is not installed.
    from colabdesign_opt.tests import _noptest as pytest

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
