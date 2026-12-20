"""Tests that the trimul bf16 cast cache for z is released when each call returns."""

import gc
import weakref

import pytest

from opt_core.kernels import trimul as T


def _weights(torch, C, H, seed=3):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    return {
        "ln_in_w": 1 + 0.1 * r(C),
        "ln_in_b": 0.1 * r(C),
        "w_ag": r(H, C) * C**-0.5,
        "w_ap": r(H, C) * C**-0.5,
        "w_bg": r(H, C) * C**-0.5,
        "w_bp": r(H, C) * C**-0.5,
        "ln_out_w": 1 + 0.1 * r(H),
        "ln_out_b": 0.1 * r(H),
        "w_o": r(C, H) * H**-0.5,
        "w_og": r(C, C) * C**-0.5,
    }


def test_the_cast_memo_hits_within_a_call_and_is_released_by_the_face_on_return(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(T, "_autocast_dtype", lambda z: torch.bfloat16)
    cache = {}
    z = torch.randn(8, 8, 16)
    s0 = T.cast_memo_stats()
    a = T.compute_input(z, cache)
    b = T.compute_input(z, cache)
    assert a.dtype == torch.bfloat16 and b is a and "_z_cast" in cache
    s1 = T.cast_memo_stats()
    assert s1["stores"] == s0["stores"] + 1 and s1["hits"] == s0["hits"] + 1 and s1["live"] == s0["live"] + 1
    T.release_call_scratch(cache)
    assert "_z_cast" not in cache and T.cast_memo_stats()["live"] == s0["live"]
    wr = weakref.ref(a)
    del a, b
    gc.collect()
    assert wr() is None


def test_no_cast_copy_survives_a_face_call_across_six_distinct_fp32_inputs(monkeypatch):
    torch = pytest.importorskip("torch")
    C, H, N = 16, 16, 8
    W = _weights(torch, C, H)
    cache = {}
    planted = []
    real = T.compute_input

    def planting_compute_input(z, cache=None):
        if cache is not None:
            zc = z.to(torch.bfloat16)
            if "_z_cast" not in cache:
                T._CAST_MEMO["live"] += 1
            cache["_z_cast"] = (z, torch.bfloat16, zc)
            planted.append(weakref.ref(zc))
        return real(z, cache)

    live0 = T.cast_memo_stats()["live"]
    for i in range(6):
        z = torch.randn(1, N, N, C, generator=torch.Generator().manual_seed(10 + i))
        cache_before = dict(cache)
        planting_compute_input(z, cache)
        try:
            out = T.triangle_multiplication(
                z, None, direction="outgoing", weights=W, word="torch_math", residual=False, cache=cache
            )
        except T.Refusal:
            out = None
        assert "_z_cast" not in cache, sorted(k for k in cache if isinstance(k, str))
        assert T.cast_memo_stats()["live"] == live0, T.cast_memo_stats()
        del out
        gc.collect()
        assert all(r() is None for r in planted), [r() is not None for r in planted]
        assert not any(isinstance(v, tuple) and len(v) == 3 and v[0] is z for v in cache.values())


def test_the_same_z_object_mutated_in_place_between_two_calls_is_recast_never_served_stale(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(T, "_autocast_dtype", lambda z: torch.bfloat16)
    cache = {}
    z = torch.randn(8, 8, 16)
    first = T.compute_input(z, cache)
    T.release_call_scratch(cache)
    with torch.no_grad():
        z.mul_(3.0).add_(1.0)
    T.release_call_scratch(cache)
    second = T.compute_input(z, cache)
    assert second is not first and torch.equal(second, z.to(torch.bfloat16)) and not torch.equal(second, first)
    with torch.no_grad():
        z.sub_(2.0)  # An in-place update bumps the tensor version, forcing a fresh cast.
    third = T.compute_input(z, cache)
    assert third is not second and torch.equal(third, z.to(torch.bfloat16))
    T.release_call_scratch(cache)
    assert "_z_cast" not in cache
    C, H, N = 16, 16, 8
    W = _weights(torch, C, H)
    z4 = torch.randn(1, N, N, C)
    stale = z4.to(torch.bfloat16)
    cache["_z_cast"] = (z4, torch.bfloat16, stale)
    T._CAST_MEMO["live"] += 1
    with torch.no_grad():
        z4.add_(5.0)
    seen = []
    real = T.compute_input
    monkeypatch.setattr(
        T,
        "compute_input",
        lambda z, cache=None: (
            seen.append(cache is None or "_z_cast" not in cache or cache["_z_cast"][2] is not stale),
            real(z, cache),
        )[1],
    )
    try:
        T.triangle_multiplication(
            z4, None, direction="outgoing", weights=W, word="torch_math", residual=False, cache=cache
        )
    except T.Refusal:
        pass
    assert "_z_cast" not in cache and all(seen)
