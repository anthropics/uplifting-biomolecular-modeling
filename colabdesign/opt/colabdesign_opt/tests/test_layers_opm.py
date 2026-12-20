"""Test the optimized OuterProductMean against upstream and an fp32 reference."""

import re
import contextlib
import functools, sys, time

import numpy as np


try:
    import pytest
except ImportError:
    try:
        from colabdesign_opt.tests._noptest import pytest
    except ImportError:
        import importlib as _il, types as _ty

        pytest = _ty.SimpleNamespace(
            importorskip=_il.import_module, mark=_ty.SimpleNamespace(parametrize=lambda names, values: (lambda fn: fn))
        )


def _skip(why):
    import unittest

    sk = getattr(pytest, "skip", None)
    if sk is not None:
        sk(why)
    raise unittest.SkipTest(why)


def _stack():
    """Import jax, haiku and colabdesign on first use, skipping if unavailable."""
    g = globals()
    if g.get("_STACK_READY"):
        return
    try:
        import jax as _jax
    except ImportError:
        _skip("no jax")
    if not hasattr(_jax, "jit") or not hasattr(_jax, "numpy"):
        _skip("stand-in jax")
    try:
        import haiku as _hk
        from colabdesign.af.alphafold.model import modules as _mods, config as _cfg, utils as _au
        from colabdesign_opt.kernels import layers_opm as _O, provider as _P
    except ImportError as e:
        _skip(f"real stack not importable: {e}")
    if _jax.default_backend() != "gpu":
        _skip("opm_fold needs a GPU")
    g.update(jax=_jax, jnp=_jax.numpy, hk=_hk, modules=_mods, af_config=_cfg, af_utils=_au, layers_opm=_O, P=_P)
    g["_STACK_READY"] = True


@contextlib.contextmanager
def _row_word():
    P.reset_for_tests()
    b = P.BINDINGS[layers_opm.NAME]
    keep = b.word
    b.word = next(iter(b.rows))
    try:
        yield b.word
    finally:
        b.word = keep
        P.reset_for_tests()


def _gpu() -> bool:
    try:
        return jax.default_backend() == "gpu"
    except Exception:  # noqa: BLE001
        return False


def _configs():
    cfg = af_config.model_config("model_1_multimer_v3")
    c = cfg.model.embeddings_and_evoformer.evoformer.outer_product_mean
    gc = cfg.model.global_config
    return c, gc


def _make(S, N, C_m=256, F=128, seed=0):
    k = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(k, 3)
    act = jax.random.normal(k1, (S, N, C_m), jnp.float32)
    mask = jnp.ones((S, N), jnp.float32)
    ct = jax.random.normal(k3, (N, N, F), jnp.float32)
    return act, mask, ct, k2


def _transformed(use_lever: bool, F=128):
    c, gc = _configs()

    def f(act, mask):
        with af_utils.bfloat16_context():
            # install() rebinds modules.OuterProductMean, so fetch upstream's class separately.
            cls = modules.OuterProductMean if use_lever else layers_opm.stock_class()
            assert bool(getattr(cls, layers_opm.MARKER, False)) == bool(use_lever)
            return cls(c, gc, num_output_channel=F, name="outer_product_mean")(act, mask)

    return hk.without_apply_rng(hk.transform(f))


def _params(S, N, C_m, F, key):
    ks = jax.random.split(key, 6)
    c = 32
    return {
        "outer_product_mean/layer_norm_input": {
            "scale": 1.0 + 0.1 * jax.random.normal(ks[0], (C_m,)),
            "offset": 0.1 * jax.random.normal(ks[1], (C_m,)),
        },
        "outer_product_mean/left_projection": {
            "weights": jax.random.normal(ks[2], (C_m, c)) / np.sqrt(C_m),
            "bias": 0.1 * jax.random.normal(ks[3], (c,)),
        },
        "outer_product_mean/right_projection": {
            "weights": jax.random.normal(ks[4], (C_m, c)) / np.sqrt(C_m),
            "bias": jnp.zeros((c,)),
        },
        "outer_product_mean": {"output_w": jax.random.normal(ks[5], (c, c, F)) / c, "output_b": 0.05 * jnp.ones((F,))},
    }


def _reference(params, act, mask):
    p = params
    x = act
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    x = (x - mu) * jax.lax.rsqrt(var + 1e-5) * p["outer_product_mean/layer_norm_input"]["scale"] + p[
        "outer_product_mean/layer_norm_input"
    ]["offset"]
    m = mask[..., None]
    hp = jax.lax.Precision.HIGHEST
    l = m * (
        jnp.einsum("snc,cd->snd", x, p["outer_product_mean/left_projection"]["weights"], precision=hp)
        + p["outer_product_mean/left_projection"]["bias"]
    )
    r = m * (
        jnp.einsum("snc,cd->snd", x, p["outer_product_mean/right_projection"]["weights"], precision=hp)
        + p["outer_product_mean/right_projection"]["bias"]
    )
    P = jnp.einsum("abc,ade->bdce", l, r, precision=hp)
    out = (
        jnp.einsum("bdce,cef->bdf", P, p["outer_product_mean"]["output_w"], precision=hp)
        + p["outer_product_mean"]["output_b"]
    )
    norm = jnp.einsum("abc,adc->bdc", m, m)
    return out / (1e-3 + norm)


def _run(fn, params, act, mask, ct):
    a16 = act.astype(jnp.bfloat16)
    out, vjp = jax.vjp(lambda a: fn(params, a, mask).astype(jnp.float32), a16)
    (da,) = vjp(ct)
    return out, da.astype(jnp.float32)


def _relerr(x, ref):
    return float(jnp.linalg.norm((x - ref).ravel()) / (jnp.linalg.norm(ref.ravel()) + 1e-30))


# N=130 exceeds upstream's chunk size of 128.
@pytest.mark.parametrize("S,N", [(2, 48), (1, 40), (4, 72), (5, 40), (2, 130)])
def test_opm_matches_reference_within_stock_error(S, N):
    _stack()
    with _row_word():
        _reference_case(S, N)


def _reference_case(S, N):
    layers_opm.install()
    try:
        act, mask, ct, kp = _make(S, N)
        if N == 40:
            mask = mask.at[:, -5:].set(0.0)
        if S == 4:
            mask = mask.at[1, :9].set(0.0).at[3, 20:].set(0.0)
        if S == 5:
            mask = mask.at[:, 7].set(0.0).at[2, :].set(0.0)
        params = _params(S, N, 256, 128, kp)
        ref_out, ref_vjp = jax.vjp(lambda a: _reference(params, a, mask), act)
        (ref_da,) = ref_vjp(ct)
        so, sda = _run(jax.jit(_transformed(False).apply), params, act, mask, ct)
        lo, lda = _run(jax.jit(_transformed(True).apply), params, act, mask, ct)
        e_so, e_lo = _relerr(so, ref_out), _relerr(lo, ref_out)
        e_sd, e_ld = _relerr(sda, ref_da), _relerr(lda, ref_da)
        print(
            f"S={S} N={N}: out relerr stock={e_so:.3e} lever={e_lo:.3e} | d_act relerr "
            f"stock={e_sd:.3e} lever={e_ld:.3e}"
        )
        # Allow up to 5% more error than upstream's.
        assert e_lo <= 1.05 * e_so + 1e-6, (e_lo, e_so)
        assert e_ld <= 1.05 * e_sd + 1e-6, (e_ld, e_sd)
        assert e_lo < 2e-2 and e_ld < 2e-2
        cos = float(jnp.vdot(lda, sda) / (jnp.linalg.norm(lda) * jnp.linalg.norm(sda)))
        assert cos > 0.999, cos
    finally:
        layers_opm.uninstall()


def test_lever_line_grammar():
    _stack()
    with _row_word() as row:
        layers_opm.install()
        try:
            line = layers_opm.lever_line()
            assert re.match(
                r"^\[colabdesign-opt\] LEVER name=opm_fold state=on impl=layers_opm@[0-9a-f]{8} origin=core numerics=precision precision=tf32 served=",
                line,
            ), line
            assert (
                f" word={row} " in line
                and " provider=opt_core.kernels.pallas@" in line
                and " row=" in line
                and " tier=" in line
            ), line
        finally:
            layers_opm.uninstall()


def test_tier_word_binding_installs_or_refuses_by_name():
    _stack()
    P.reset_for_tests()
    assert P.BINDINGS[layers_opm.NAME].word == P.TIER_WORD, P.BINDINGS[layers_opm.NAME].word
    try:
        layers_opm.install()
    except layers_opm.Refusal as e:
        assert "kernel" in str(e) and layers_opm.NAME in str(e), str(e)
        print(f"tier word: install refused by name: {e}")
        return
    try:
        line = layers_opm.lever_line()
        assert f" word={P.TIER_WORD} " in line and re.search(r" row=cd_opm\b", line), line
        print(f"tier word: {line}")
    finally:
        layers_opm.uninstall()
        P.reset_for_tests()


def _bench_impl(sizes=(200, 500, 800), S=2, reps=20):
    P.reset_for_tests()
    P.BINDINGS[layers_opm.NAME].word = next(iter(P.BINDINGS[layers_opm.NAME].rows))
    layers_opm.install()
    print("device", jax.devices()[0])
    for N in sizes:
        act, mask, ct, kp = _make(S, N)
        params = _params(S, N, 256, 128, kp)
        a16 = act.astype(jnp.bfloat16)
        for label, use in (("stock", False), ("opm", True)):
            fn = _transformed(use).apply
            fwd = jax.jit(lambda p, a, m: fn(p, a, m))

            @jax.jit
            def fwdbwd(p, a, m, ct):
                out, vjp = jax.vjp(lambda a_: fn(p, a_, m), a)
                (da,) = vjp(ct.astype(out.dtype))
                return jnp.sum(out.astype(jnp.float32)) + jnp.sum(da.astype(jnp.float32))

            for f, args, nm in ((fwd, (params, a16, mask), "fwd"), (fwdbwd, (params, a16, mask, ct), "fwd+bwd")):
                jax.block_until_ready(f(*args))
                jax.block_until_ready(f(*args))
                t0 = time.perf_counter()
                for _ in range(reps):
                    r = f(*args)
                jax.block_until_ready(r)
                dt = (time.perf_counter() - t0) / reps
                print(f"N={N} S={S} {label:5s} {nm:8s} {dt * 1e3:8.3f} ms")
        ref_out, ref_vjp = jax.vjp(lambda a: _reference(params, a, mask), act)
        (ref_da,) = ref_vjp(ct)
        so, sda = _run(jax.jit(_transformed(False).apply), params, act, mask, ct)
        lo, lda = _run(jax.jit(_transformed(True).apply), params, act, mask, ct)
        print(
            f"N={N}: out relerr stock={_relerr(so, ref_out):.3e} lever={_relerr(lo, ref_out):.3e} | d_act relerr "
            f"stock={_relerr(sda, ref_da):.3e} lever={_relerr(lda, ref_da):.3e} | max|out| diff "
            f"lever-stock={float(jnp.max(jnp.abs(lo - so))):.3e}"
        )


def _main():
    for S, N in [(2, 48), (1, 40), (4, 72), (5, 40), (2, 130)]:
        test_opm_matches_reference_within_stock_error(S, N)
    test_lever_line_grammar()
    test_tier_word_binding_installs_or_refuses_by_name()
    print("test_layers_opm: all passed")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        _stack()
        _bench_impl()
    else:
        _main()
