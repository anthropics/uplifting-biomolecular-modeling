"""CPU tests for the pair transition's row blocking and `transition_face_fn` fallback."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
torch = pytest.importorskip("torch")

from opt_core.mem.rowpair import RowpairRefused  # noqa: E402
from opt_core.mem.rowpair import dist as D  # noqa: E402
from opt_core.mem.rowpair import evidence  # noqa: E402
from opt_core.mem.rowpair import pairstack as PS  # noqa: E402
from opt_core.mem.rowpair import transition as TR  # noqa: E402
from opt_core.kernels import transition as KT  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("ROWPAIR_TRANSITION_FACE", raising=False)
    monkeypatch.delenv("ROWPAIR_TRANSITION_ROWS", raising=False)
    evidence.reset_schedule()
    yield


def test_face_and_rows_words(monkeypatch):
    engine = lambda x, m: x * 0  # noqa: E731
    assert (
        TR.transition_face_word() == ""
        and TR.transition_face_word("big") == "big"
        and TR.transition_face_word(" OFF ") == ""
    )
    for w in ("", "0", "off", "engine"):
        monkeypatch.setenv("ROWPAIR_TRANSITION_FACE", w)
        assert TR.transition_face_fn(w_a=None, n_tokens=8, engine_fn=engine) is engine
    assert "transition" not in evidence.schedule()
    with pytest.raises(RowpairRefused, match="optimized transition is disabled"):
        TR.transition_face_fn(n_tokens=8)
    monkeypatch.setenv("ROWPAIR_TRANSITION_FACE", "big")
    w_a, w_b, w_o, ln_w, ln_b = _weights(64, factor=2)
    fn = TR.transition_face_fn(w_a=w_a, w_b=w_b, w_o=w_o, ln_w=ln_w, ln_b=ln_b, n_tokens=8, engine_fn=engine)
    assert fn is not engine and fn.word == "big" and evidence.schedule()["transition"] == "face:big"
    assert PS.transition_rows_word() is None and PS.transition_rows_word(7) == 7
    monkeypatch.setenv("ROWPAIR_TRANSITION_ROWS", "chunk")
    assert PS.transition_rows_word() is None
    monkeypatch.setenv("ROWPAIR_TRANSITION_ROWS", "256")
    assert PS.transition_rows_word() == 256
    spy = _Spy()
    z = torch.randn(9, 5, 4)
    _bind(spy, 2).transition(z, torch.ones(9, 5), D.Layout(5, 2, 0, 8))
    assert spy.rows == [9] and evidence.schedule()["transition_rows"] == 256
    spy2 = _Spy()
    _bind(spy2, 2, transition_rows=4).transition(z, torch.ones(9, 5), D.Layout(5, 2, 0, 8))
    assert spy2.rows == [4, 4, 1]
    for bad in ("-3", "lots"):
        monkeypatch.setenv("ROWPAIR_TRANSITION_ROWS", bad)
        with pytest.raises(RowpairRefused, match="ROWPAIR_TRANSITION_ROWS"):
            PS.transition_rows_word()


class _Spy(object):
    """Stub transition that records each call's row count and returns tanh(x) * mask."""

    def __init__(self):
        self.rows = []

    def __call__(self, x_rows, mask_u_rows):
        self.rows.append(int(x_rows.shape[0]))
        return torch.tanh(x_rows) * mask_u_rows


def _bind(transition, chunk, **kw):
    return PS.bind(
        trimul_out=None,
        trimul_in=None,
        triatt_start=None,
        triatt_end=None,
        transition=transition,
        chunk=chunk,
        trimul_kw=dict(inplace_chunk=4),
        **kw,
    )


def test_bind_transition_rows_default_is_chunk_and_decoupled_when_given():
    g = torch.Generator().manual_seed(0)
    R, N, C = 11, 9, 4
    z = torch.randn(R, N, C, generator=g)
    mask = (torch.rand(R, N, generator=g) > 0.2).float()
    lay = D.Layout(N * 1, 2, 0, 8)
    spy0 = _Spy()
    ref = PS.transition_update_(spy0, z.clone(), mask, 3)
    assert spy0.rows == [3, 3, 3, 2]
    spy1 = _Spy()
    out1 = _bind(spy1, 3).transition(z.clone(), mask, lay)
    assert torch.equal(out1, ref) and spy1.rows == [3, 3, 3, 2] and "transition_rows" not in evidence.schedule()
    spy2 = _Spy()
    out2 = _bind(spy2, 3, transition_rows=8).transition(z.clone(), mask, lay)
    assert torch.equal(out2, ref) and spy2.rows == [8, 3] and evidence.schedule()["transition_rows"] == 8
    spy3 = _Spy()
    _bind(spy3, 3, transition_rows=256).transition(z.clone(), mask, lay)
    assert spy3.rows == [11]


def test_transition_update_residual_in_fn_equals_delta_form():
    g = torch.Generator().manual_seed(1)
    R, N, C = 10, 6, 4
    z = torch.randn(R, N, C, generator=g)
    mask = (torch.rand(R, N, generator=g) > 0.3).float()
    delta_fn = lambda x, m: torch.sin(x) * m  # noqa: E731
    ref = PS.transition_update_(delta_fn, z.clone(), mask, 4)

    def inplace_fn(x, m):
        x.add_(torch.sin(x) * m)
        return x

    def outofplace_fn(x, m):
        return x + torch.sin(x) * m

    a = PS.transition_update_(inplace_fn, z.clone(), mask, 4, residual_in_fn=True)
    b = PS.transition_update_(outofplace_fn, z.clone(), mask, 4, residual_in_fn=True)
    assert torch.equal(a, ref) and torch.equal(b, ref)
    inplace_fn.residual_in_fn = True
    lay = D.Layout(N, 2, 0, 8)
    c = _bind(inplace_fn, 4).transition(z.clone(), mask, lay)
    assert torch.equal(c, ref) and evidence.schedule()["transition_residual"] == "fn"
    d = _bind(inplace_fn, 4, transition_rows=7).transition(z.clone(), mask, lay)
    assert torch.equal(d, ref)


def _weights(c=128, factor=4, seed=2):
    g = torch.Generator().manual_seed(seed)
    hidden = factor * c
    w_a = torch.randn(hidden, c, generator=g) / c**0.5
    w_b = torch.randn(hidden, c, generator=g) / c**0.5
    w_o = torch.randn(c, hidden, generator=g) / hidden**0.5
    ln_w = 1.0 + 0.1 * torch.randn(c, generator=g)
    ln_b = 0.1 * torch.randn(c, generator=g)
    return w_a, w_b, w_o, ln_w, ln_b


def _engine_of(w_a, w_b, w_o, ln_w, ln_b, eps=1e-5):
    """Return a SwiGLU transition: LayerNorm, silu(a) * b, output projection, then mask."""
    import torch.nn.functional as F

    def engine(x_rows, mask_u_rows):
        n = F.layer_norm(x_rows, (x_rows.shape[-1],), ln_w, ln_b, eps)
        y = F.linear(F.silu(F.linear(n, w_a)) * F.linear(n, w_b), w_o)
        return y * mask_u_rows

    return engine


def test_max_rows_hidden():
    assert TR.max_rows_hidden(10120, 128) == (2**31 - 1) // (10120 * 512) == 414
    assert TR.max_rows_hidden(70320, 128) == 59 and TR.max_rows_hidden(4, 4, 4) == (2**31 - 1) // 64
    assert TR.max_rows_hidden(10**9, 512) == 1


@pytest.mark.parametrize("residual", [False, True])
def test_face_fn_refuses_on_cpu_by_name_and_engine_serves_bitwise(residual):
    c, N, rows = 128, 8, 5
    w_a, w_b, w_o, ln_w, ln_b = _weights(c)
    engine = _engine_of(w_a, w_b, w_o, ln_w, ln_b)
    g = torch.Generator().manual_seed(5)
    x = torch.randn(rows, N, c, generator=g)
    mask_u = (torch.rand(rows, N, 1, generator=g) > 0.25).float()
    lines = []
    fn = TR.transition_face_fn(
        w_a=w_a,
        w_b=w_b,
        w_o=w_o,
        ln_w=ln_w,
        ln_b=ln_b,
        word="big",
        n_tokens=N,
        engine_fn=engine,
        residual=residual,
        log=lines.append,
    )
    assert fn.residual_in_fn is residual and fn.n_tokens == N and fn.cap_rows == TR.max_rows_hidden(N, c)
    assert evidence.schedule()["transition"] == "face:big" and evidence.schedule()["transition_face_ntokens"] == N
    ref_delta = engine(x, mask_u)
    xin = x.clone()
    y = fn(xin, mask_u)
    if residual:
        assert y is xin and torch.equal(y, x + ref_delta)
    else:
        assert torch.equal(y, ref_delta) and torch.equal(xin, x)
    sched = evidence.schedule()
    kind = fn.face_state["refusal"]
    assert kind and sched["transition"] == f"engine:fallback({kind})" and fn.face_state["served"] == 0
    assert kind in ("x_not_cuda",) or "takes_no_mask" in kind or "tier" in kind, kind
    assert len(lines) == 1 and "Kernel option 'big' is not supported for this call" in lines[0]
    y2 = fn(x.clone(), mask_u)
    assert (
        torch.equal(y2, x + ref_delta if residual else ref_delta) and len(lines) == 1 and fn.face_state["engine"] == 2
    )
    R = 9
    z = torch.randn(R, N, c, generator=g)
    m2 = (torch.rand(R, N, generator=g) > 0.25).float()
    lay = D.Layout(N, 2, 0, 8)
    ref = _bind(engine, 2).transition(z.clone(), m2, lay)
    got = _bind(fn, 2, transition_rows=4).transition(z.clone(), m2, lay)
    assert torch.equal(got, ref)


def test_face_fn_without_engine_answers_with_the_stock_row_and_refusals():
    c, N, rows = 128, 6, 3
    w_a, w_b, w_o, ln_w, ln_b = _weights(c, seed=3)
    W = KT.pack(w_a=w_a, w_b=w_b, w_o=w_o, ln_w=ln_w, ln_b=ln_b)
    fn = TR.transition_face_fn(W, word="big", n_tokens=N)
    g = torch.Generator().manual_seed(6)
    x = torch.randn(rows, N, c, generator=g)
    mask_u = torch.ones(rows, N, 1)
    y = fn(x.clone(), mask_u)
    ref = KT.reference(x.reshape(-1, c), W, mask=mask_u.reshape(-1)).reshape(x.shape).float()
    assert y.shape == x.shape and torch.allclose(y, ref, atol=2e-4, rtol=2e-4) and fn.face_state["refusal"] is not None
    with pytest.raises(RowpairRefused, match="expected x_rows with last dimension 128"):
        fn(torch.randn(2, N, 64), torch.ones(2, N, 1))
    with pytest.raises(
        RowpairRefused, match="n_tokens must be the number of tokens in the input \\(layout\\.N\\), got 0"
    ):
        TR.transition_face_fn(W, word="big", n_tokens=0)


def test_face_fn_sub_blocks_below_the_hidden_budget(monkeypatch):
    c, N, rows = 64, 4, 5
    w_a, w_b, w_o, ln_w, ln_b = _weights(c, factor=2, seed=4)
    W = KT.pack(w_a=w_a, w_b=w_b, w_o=w_o, ln_w=ln_w, ln_b=ln_b)
    g = torch.Generator().manual_seed(8)
    x = torch.randn(rows, N, c, generator=g)
    mask_u = (torch.rand(rows, N, 1, generator=g) > 0.3).float()
    whole = TR.transition_face_fn(W, word="torch_swiglu", n_tokens=N)
    y_whole = whole(x.clone(), mask_u)
    assert whole.face_state["served"] == 1 and whole.face_state["refusal"] is None
    assert (
        evidence.schedule()["transition_face"].startswith("transition:torch_swiglu")
        and evidence.schedule()["transition_face_calls"] == 1
    )
    monkeypatch.setattr(TR, "max_rows_hidden", lambda N_, c_, factor=4, cap_elems=None: 2)
    split = TR.transition_face_fn(W, word="torch_swiglu", n_tokens=N)
    assert split.cap_rows == 2
    y_split = split(x.clone(), mask_u)
    # CPU GEMM blocking depends on row count, so compare to tolerance.
    assert split.face_state["served"] == 3 and torch.allclose(y_split, y_whole, atol=1e-5, rtol=1e-5)
    res = TR.transition_face_fn(W, word="torch_swiglu", n_tokens=N, residual=True)
    xin = x.clone()
    y_res = res(xin, mask_u)
    assert y_res is xin and torch.allclose(y_res, x + y_whole, atol=1e-5, rtol=1e-5)
