"""Test staging the triangle-attention bias once per plane, on CPU with stub kernels."""

from __future__ import annotations

import contextlib
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

torch = pytest.importorskip("torch")

from opt_core.mem.rowpair import RowpairRefused  # noqa: E402
from opt_core.mem.rowpair import triatt as RA  # noqa: E402
from opt_core.mem.rowpair.evidence import schedule, reset_schedule  # noqa: E402

H, D, S = 2, 8, 24
FP32_TOO = ("bfloat16", "float16", "float32")


def _eager_core(q, k, v, biases):
    a = torch.einsum("...qd,...kd->...qk", q * (D**-0.5), k)
    for b in biases:
        a = a + b
    return torch.einsum("...qk,...kd->...qd", torch.softmax(a, dim=-1), v)


def _same(a, b) -> bool:
    """Return True if shapes, dtypes and values match exactly, with NaN equal to NaN."""
    return tuple(a.shape) == tuple(b.shape) and a.dtype == b.dtype and bool(((a == b) | (a.isnan() & b.isnan())).all())


class _Calls(object):
    def __init__(self):
        self.n = 0

    def __call__(self, q, k, v, biases):
        self.n += 1
        return _eager_core(q, k, v, biases)


def _plane(g, transposed=False):
    tb_cl = torch.randn(S, S, H, generator=g)
    v = tb_cl.movedim(-1, 0)
    if transposed:
        v = v.transpose(-1, -2)
    return v[None, None]


def _windows(g, n=3, rows=4):
    out = []
    for _ in range(n):
        q, k, v = (torch.randn(1, rows, H, S, D, generator=g) for _ in range(3))
        keep = torch.rand(1, rows, 1, 1, S, generator=g) > 0.2
        keep[:, -1] = False
        out.append((q, k, v, torch.zeros(1, rows, 1, 1, S).masked_fill(~keep, float("-inf"))))
    return out


class _FakeFlash(object):
    """Stub kernel module with per-call and prepared-bias entry points that record calls."""

    BuildFailed = ()

    def __init__(self):
        self.calls, self.preps, self.prepped_calls = [], [], []

    def flash_supported(self, q, k, v, bias, mask=None):
        return True, "ok"

    def _attn(self, q, k, v, bias32, mask, scale):
        a = torch.einsum("...qd,...kd->...qk", q * float(scale), k) + bias32.to(q.dtype)
        if mask is not None:
            a = a.masked_fill(~mask, float("-inf"))
        return torch.einsum("...qk,...kd->...qd", torch.softmax(a, dim=-1), v)

    def flash_triangle_attention(self, q, k, v, bias, mask=None, scale=None, **kw):
        self.calls.append(
            dict(
                q=tuple(q.shape), bias=tuple(bias.shape), bias_dtype=bias.dtype, bias_contig=bool(bias.is_contiguous())
            )
        )
        return self._attn(q, k, v, bias.float(), mask, scale)

    def prep_bias(self, bias, *, head_dim, dtype, device=None):
        self.preps.append(dict(shape=tuple(bias.shape), dtype=bias.dtype, contig=bool(bias.is_contiguous())))
        b32 = bias.float().contiguous()
        return types.SimpleNamespace(
            bias32=b32,
            nbytes=int(b32.numel()) * 4,
            D=int(head_dim),
            dtype=dtype,
            dims=lambda: (int(b32.shape[0]), int(b32.shape[2]), int(b32.shape[3]), int(b32.shape[4])),
        )

    def flash_triangle_attention_prepped(self, q, k, v, prep, mask=None, scale=None, **kw):
        self.prepped_calls.append(dict(q=tuple(q.shape), bias=tuple(prep.bias32.shape)))
        return self._attn(q, k, v, prep.bias32, mask, scale)


@pytest.fixture()
def fake(monkeypatch):
    from opt_core.kernels import flash_triattn_serve as F1

    f = _FakeFlash()
    monkeypatch.setattr(F1, "_KMOD", f)
    monkeypatch.setattr(RA, "_lever_ready", lambda F1_, word, q: None)
    for e in (
        RA.ENV_TRIATT_STAGE,
        RA.ENV_TRIATT_BIG,
        RA.ENV_TRIATT_INT32_GUARD,
        RA.ENV_TRIATT_FLASH_QBLOCK,
        RA.ENV_TRIATT_CORE,
    ):
        monkeypatch.delenv(e, raising=False)
    RA.STAGE.release()
    reset_schedule()
    yield f
    RA.STAGE.release()


def test_words_defaults_env_and_refusals(monkeypatch):
    for e in (RA.ENV_TRIATT_STAGE, RA.ENV_TRIATT_BIG):
        monkeypatch.delenv(e, raising=False)
    assert RA.stage_word() == RA.STAGE_DEFAULT == "per_call" and RA.STAGE_WORDS == ("per_call", "once")
    assert RA.big_word() == RA.BIG_DEFAULT == "qblocks" and RA.BIG_WORDS == ("qblocks", "native", "auto")
    assert RA.stage_word("once") == "once" and RA.big_word("AUTO") == "auto"
    monkeypatch.setenv(RA.ENV_TRIATT_STAGE, "once")
    monkeypatch.setenv(RA.ENV_TRIATT_BIG, "native")
    assert RA.stage_word() == "once" and RA.big_word() == "native"
    assert RA.stage_word("per_call") == "per_call"
    for bad in ("yes", "1", "stage"):
        with pytest.raises(RowpairRefused, match=RA.ENV_TRIATT_STAGE):
            RA.stage_word(bad)
        with pytest.raises(RowpairRefused, match=RA.ENV_TRIATT_BIG):
            RA.big_word(bad)
    sl = RA.StageSlot()
    assert not sl.once()
    with sl.plane("once"):
        assert sl.once()
        with sl.plane("per_call"):
            assert not sl.once()
        assert sl.once()
    assert not sl.once() and sl.staged is None
    # [B*H, nq, 4*(nk+1), 4096] fp32, nq = nk = ceil(S/128)
    assert RA.native_staged_bytes(4, 24035) == 4 * 188 * 4 * 189 * 4096 * 4
    assert (
        RA.native_staged_bytes(4, 16304) == 4 * 128 * 4 * 129 * 4096 * 4
        and 16.0 < RA.native_staged_bytes(4, 16304) / 16304**2 < 16.6
    )


@pytest.mark.parametrize("inference_mode", [False, True])  # Inference tensors carry no version counter.
def test_stage_once_flash_word_prepares_once_per_plane_and_is_bitwise_per_call(fake, inference_mode):
    with torch.inference_mode() if inference_mode else contextlib.nullcontext():
        _stage_once_flash_word_body(fake)


def _stage_once_flash_word_body(fake):
    g = torch.Generator().manual_seed(5)
    tb = _plane(g)
    tbT = tb[0, 0].transpose(-1, -2)[None, None]
    wins = _windows(g)
    stock = _Calls()
    L = RA.core_ledger()
    L.clear()
    core = RA.attention_core(stock, kernel="flash_triattn", stock_qblock=8, serve_dtypes=FP32_TOO)
    ref = [core(q, k, v, [mb, tb]) for (q, k, v, mb) in wins]
    assert (
        len(fake.calls) == 3
        and not fake.preps
        and all(
            c["bias"] == (1, 1, H, S, S) and c["bias_dtype"] == torch.float32 and c["bias_contig"] for c in fake.calls
        )
    )
    assert stock.n == 0 and L.served == 3
    fake.calls.clear()
    with RA.STAGE.plane("per_call"):
        ref2 = [core(q, k, v, [mb, tb]) for (q, k, v, mb) in wins]
    assert len(fake.calls) == 3 and not fake.preps and all(_same(a, b) for a, b in zip(ref, ref2))
    assert schedule().get("triatt_stage") == "per_call", schedule()
    fake.calls.clear()
    with RA.STAGE.plane("once"):
        outs = [core(q, k, v, [mb, tb]) for (q, k, v, mb) in wins]
        assert (
            len(fake.preps) == 1 and fake.preps[0]["shape"] == (1, 1, H, S, S) and fake.preps[0]["contig"] is False
        ), fake.preps
        assert not fake.calls and len(fake.prepped_calls) == 3, (fake.calls, fake.prepped_calls)
        assert all(_same(a, b) for a, b in zip(outs, ref))
        sb = RA.STAGE.staged
        assert (
            isinstance(sb, RA.StagedBias)
            and sb.kernel == "flash_triattn"
            and sb.n_staged == 1
            and sb.n_served == 3
            and sb.nbytes == H * S * S * 4
        )
        assert RA.stage_bias_once(tb, "flash_triattn") is sb
        assert (
            schedule().get("triatt_stage") == "once:flash_triattn"
            and schedule().get("triatt_stage_planes") == 1
            and "triatt_stage_aside" not in schedule()
        ), schedule()
        outsT = [core(q, k, v, [mb, tbT]) for (q, k, v, mb) in wins]
        assert (
            len(fake.preps) == 2
            and RA.STAGE.staged is not sb
            and RA.STAGE.staged.n_served == 3
            and RA.STAGE.restaged == 1
        )
        refT = [
            _FakeFlash()._attn(q, k, v, tbT.float(), (mb == 0).expand(1, q.shape[1], 1, 1, S), D**-0.5)
            for (q, k, v, mb) in wins
        ]
        assert all(_same(a, b) for a, b in zip(outsT, refT))
    assert RA.STAGE.staged is None and not RA.STAGE.once()
    assert schedule().get("triatt_stage_served") == 6 and stock.n == 0 and L.served == 3 + 3 + 6


def test_stage_once_tier_word_with_an_unstaged_row_steps_aside_by_name(fake, monkeypatch):
    import opt_core.attn.pair_fused as PF

    pf_calls = []

    def provider(q, k, v, bias, mask5=None, *, core=None, scale=None):
        pf_calls.append((tuple(q.shape), tuple(bias.shape), bool(bias.is_contiguous())))
        return _FakeFlash()._attn(q, k, v, bias.float(), mask5, scale)

    monkeypatch.setattr(PF, "core_attention", provider)
    g = torch.Generator().manual_seed(6)
    tb = _plane(g)
    wins = _windows(g, n=2)
    core = RA.attention_core(_Calls(), kernel="tier:big", stock_qblock=8, serve_dtypes=FP32_TOO)
    ref = [core(q, k, v, [mb, tb]) for (q, k, v, mb) in wins]
    assert len(pf_calls) == 2 and all(c[2] for c in pf_calls)
    del pf_calls[:]
    with RA.STAGE.plane("once"):
        outs = [core(q, k, v, [mb, tb]) for (q, k, v, mb) in wins]
    assert len(pf_calls) == 2 and not fake.preps and all(_same(a, b) for a, b in zip(outs, ref))
    sch = schedule()
    assert str(sch.get("triatt_stage_aside", "")).startswith("unstaged_row:"), sch
    assert str(sch.get("triatt_cells", "")).split(":")[0] in ("nearest", "measured", "refused"), sch
    assert "triatt_tier_row" in sch or str(sch.get("triatt_cells")).startswith("refused"), sch


@pytest.mark.parametrize("bigword", ["native", "auto", "qblocks"])
def test_big_words_above_the_bound_on_a_box_without_triattn_native_take_qblocks_by_name(fake, monkeypatch, bigword):
    from opt_core.kernels import flash_triattn_serve as F1

    monkeypatch.setattr(RA, "INT32_MAX", H * S * S - 1)  # Lower `INT32_MAX` so the bias element count exceeds it.
    monkeypatch.setenv(RA.ENV_TRIATT_FLASH_QBLOCK, "8")
    monkeypatch.setenv(RA.ENV_TRIATT_BIG, bigword)
    g = torch.Generator().manual_seed(7)
    tb = _plane(g, transposed=True)
    wins = _windows(g, n=2)
    nb = len(F1.query_blocks(S, 8))
    core = RA.attention_core(_Calls(), kernel="tier:big", stock_qblock=8, serve_dtypes=FP32_TOO)
    ref = [core(q, k, v, [mb, tb]) for (q, k, v, mb) in wins]
    assert len(fake.calls) == 2 * 2 * nb and not fake.preps
    sch = schedule()
    assert str(sch.get("triatt_big", "")).startswith("qblocks:"), sch
    if bigword != "qblocks":
        assert "tier_row=" in sch["triatt_big"], sch
    assert sch.get("triatt_core_tier_big") == "flash_triattn:bias_elems>int32", sch
    fake.calls.clear()
    with RA.STAGE.plane("once"):
        outs = [core(q, k, v, [mb, tb]) for (q, k, v, mb) in wins]
        sb = RA.STAGE.staged
        assert sb is not None and sb.kernel == "flash_qblocks" and sb.n_staged == 1 and len(sb.ops) == nb
    assert len(fake.preps) == nb and not fake.calls and len(fake.prepped_calls) == 2 * 2 * nb, (
        len(fake.preps),
        len(fake.calls),
        len(fake.prepped_calls),
    )
    assert all(_same(a, b) for a, b in zip(outs, ref))
    exp = [RA.attend_query_blocks(_eager_core, q, k, v, [mb, tb], None) for (q, k, v, mb) in wins]
    assert all(torch.allclose(a, b, rtol=0, atol=1e-5, equal_nan=True) for a, b in zip(outs, exp))


def test_triatt_update_default_is_per_call_and_the_env_arms_once(monkeypatch):
    from opt_core.mem.rowpair.dist import Layout
    from opt_core.testing import run_ranks

    monkeypatch.delenv(RA.ENV_TRIATT_STAGE, raising=False)
    N_, C_ = 16, 8
    g = torch.Generator().manual_seed(9)
    z = torch.randn(N_, N_, C_, generator=g)
    w_b = torch.randn(H, C_, generator=g) * 0.3
    w_q, w_k, w_v = (torch.randn(C_, C_, generator=g) * 0.3 for _ in range(3))
    seen = []

    def fns_of():
        def ln(x):
            return torch.nn.functional.layer_norm(x, (C_,))

        def bias(x):
            return x @ w_b.t()

        def attend(x, mask_rows, tb_full, rows):
            seen.append((RA.stage_slot().mode, RA.stage_slot().armed, RA.stage_slot() is not RA.STAGE))
            q, k, v = x @ w_q, x @ w_k, x @ w_v
            a = torch.einsum("inc,imc->inm", q, k) + tb_full[..., 0][None] + (mask_rows[:, None, :] - 1.0) * 1e9
            return torch.softmax(a, -1) @ v

        return RA.TriAttFns(ln, bias, attend)

    def dense():
        f = fns_of()
        x = f.ln(z)
        return z + f.attend(x, torch.ones(N_, N_), f.bias(x), (0, N_))

    def rank(r, P):
        lay = Layout(N_, P, r, 4)
        zs = z[lay.r0 : lay.r1].clone()
        return RA.triatt_update_(fns_of(), zs, None, lay, rows=4)

    for env in (None, "once"):
        if env:
            monkeypatch.setenv(RA.ENV_TRIATT_STAGE, env)
        d = dense()
        del seen[:]
        shards = run_ranks(2, rank)
        assert torch.allclose(torch.cat(shards, 0), d, atol=1e-5)
        assert seen and all(m == (env or "per_call") and armed and own for m, armed, own in seen), seen
        assert not RA.STAGE.armed and RA.STAGE.staged is None


def test_native_stage_member_table_per_card_and_band():
    f = RA.native_stage_member
    for S, want in [
        (128, None), (511, None), (512, "cuda_b"), (2048, "cuda_b"), (3072, "cuda_b"), (3073, "cuda_b"),
        (3762, "cuda_b"), (4096, "cuda_b"), (4097, "cuda_b"), (6072, "cuda_b"), (8192, "cuda_b"),
        (16304, "cuda_b"), (24035, "cuda_b"),
    ]:
        assert f((9, 0), "bf16", 32, S) == want, (S, f((9, 0), "bf16", 32, S), want)
        assert f("9.0", "bf16", 32, S) == want and f(9.0, "bf16", 32, S) == want
    assert f((9, 0), "bf16", 32, 256, strided=False) is None
    for D_ in (16, 64, 128):
        assert f((9, 0), "bf16", D_, 8192) is None, D_
    assert f((9, 0), "fp16", 32, 8192) is None
    for S in (128, 2048, 3762, 6072, 8192, 24035):
        for D_ in (16, 32, 64):
            assert f((8, 0), "bf16", D_, S) == "cuda_80", (S, D_)
    assert f((8, 0), "fp16", 32, 2048) is None and f((8, 0), "bf16", 128, 2048) is None
    for cc in ((8, 6), (8, 9), (10, 0), (12, 0)):
        assert f(cc, "bf16", 32, 4096) is None, cc
    assert set(RA.NATIVE_STAGED_MEMBERS) == {"cuda_b", "cuda_c", "cuda_80"}


def test_triattn_native_test_vectors_are_unchanged():
    import glob
    import hashlib

    root = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "opt_core",
        "kernels",
        "triattn",
        "triattn_native",
        "pkg",
    )
    h, paths = hashlib.sha256(), sorted(glob.glob(os.path.join(root, "**", "*.pt"), recursive=True))
    for path in paths:
        with open(path, "rb") as fh:
            h.update(
                os.path.relpath(path, root).replace(os.sep, "/").encode()
                + b"\0"
                + hashlib.sha256(fh.read()).hexdigest().encode()
                + b"\n"
            )
    assert (h.hexdigest(), len(paths)) == ("82793f645f476bf9583f16e2d781e6b43d58ca959a28b952a3693e1a9425a91d", 78)


class _FakeMember(object):
    """CPU stub of a `triattn_native` kernel variant and its bias staging functions."""

    calls = {"stage_bias": 0, "fwd": 0}

    @staticmethod
    def geometry(D, small=False):
        return {"R": 4, "small_max": 0, "small_max_rows": 0}

    @staticmethod
    def stage_mask(mask5, B, N, S, R=None, device=None):
        m = mask5.reshape(B, N, S) if mask5.dtype == torch.bool else (mask5.reshape(B, N, S) != 0)
        return (m.any(dim=1), None, None)

    @staticmethod
    def stage_bias(bias5, scale, keyany=None):
        _FakeMember.calls["stage_bias"] += 1
        st = bias5[:, 0].float() / 1.0
        if keyany is not None:
            st = st.masked_fill(~keyany.reshape(keyany.shape[0], 1, 1, -1), float("-inf"))
        return st

    @staticmethod
    def triangle_attention_sm80(q, k, v, bias, mask=None, scale=None, *, bias_staged=None):
        _FakeMember.calls["fwd"] += 1
        B, N, Hh, S_, Dd = q.shape
        if bias_staged is None:
            keyany = _FakeMember.stage_mask(mask, B, N, S_)[0] if mask is not None else None
            bias_staged = _FakeMember.stage_bias(bias, scale, keyany)
        a = torch.einsum("bnhqd,bnhkd->bnhqk", q.float() * float(scale), k.float()) + bias_staged[:, None]
        if mask is not None:
            keep = (mask if mask.dtype == torch.bool else mask != 0).reshape(B, N, 1, 1, S_)
            dead = ~keep.any(dim=-1, keepdim=True)
            a = torch.where(keep | dead, a, torch.full_like(a, float("-inf")))
            a = torch.where(dead.expand_as(a), torch.zeros_like(a), a)
        return torch.einsum("bnhqk,bnhkd->bnhqd", torch.softmax(a, -1), v.float()).to(q.dtype)


def _native_cpu_rig(monkeypatch):
    """Patch attention dispatch to use `_FakeMember` and count host readbacks."""
    import types
    import opt_core.attn.pair_fused as PF

    monkeypatch.setattr(
        PF, "resolve_tier_core", lambda *a, **k: types.SimpleNamespace(row="triattn_native", measured=True, cell="fake")
    )
    monkeypatch.setattr(RA, "_native_member", lambda q5, k5, v5, tb5, mask5: ("cuda_80", _FakeMember, object()))
    monkeypatch.setattr(
        PF,
        "core_attention",
        lambda q, k, v, bias, mask5=None, *, core=None, scale=None: _FakeMember.triangle_attention_sm80(
            q, k, v, bias if bias.dim() == 5 else bias.unsqueeze(0), mask5, scale
        ),
    )
    monkeypatch.setattr(RA, "_lever_ready", lambda F1_, word, q: None)
    syncs = {"n": 0}
    real = RA._host_bools

    def counting(t):
        syncs["n"] += 1
        return real(t)

    monkeypatch.setattr(RA, "_host_bools", counting)
    return syncs


def _native_plane_and_windows(seed, Hh=2, Dd=16, S_=64, rows=4, dead_tail=True):
    g = torch.Generator().manual_seed(seed)
    tb = (torch.randn(1, 1, Hh, S_, S_, generator=g) * 0.7).to(torch.bfloat16)
    keep = torch.rand(S_, S_, generator=g) > 0.2
    keep[0::rows, :] = True
    keep[:, S_ - 5 :] = False
    if dead_tail:
        keep[S_ - rows :, :] = False
    wins = []
    for i0 in range(0, S_, rows):
        q, k, v = ((torch.randn(1, rows, Hh, S_, Dd, generator=g) * 0.8).to(torch.bfloat16) for _ in range(3))
        mb = (
            torch.zeros(1, rows, 1, 1, S_)
            .masked_fill(~keep[i0 : i0 + rows][None, :, None, None, :], float("-inf"))
            .to(torch.bfloat16)
        )
        wins.append((q, k, v, mb))
    return tb, keep, wins


@pytest.mark.parametrize("inference_mode", [False, True])
def test_stage_once_key_plan_one_readback_per_plane_and_bitwise(monkeypatch, inference_mode):
    syncs = _native_cpu_rig(monkeypatch)
    with torch.inference_mode() if inference_mode else contextlib.nullcontext():
        tb, keep, wins = _native_plane_and_windows(21)
        core = RA.attention_core(_Calls(), kernel="tier:big", stock_qblock=64, serve_dtypes=FP32_TOO + ("bfloat16",))
        ref = [core(q, k, v, [mb, tb]) for (q, k, v, mb) in wins]
        assert syncs["n"] == 0
        for plane_i in range(2):
            with RA.STAGE.plane("once", mask=keep, rows=4) as slot:
                outs = []
                for w, (q, k, v, mb) in enumerate(wins):
                    slot.window(w)
                    outs.append(core(q, k, v, [mb, tb]))
                sb = RA.STAGE.staged
                assert sb is not None and sb.kernel == "triattn_native" and sb.n_served == len(wins), schedule()
                assert sb.n_staged == 2 and slot.restaged == 1, (sb.n_staged, slot.restaged)
                assert slot.keysyncs == 1, slot.keysyncs
                sch = schedule()
                assert (
                    sch.get("triatt_stage_keyplan") == "plan"
                    and sch.get("triatt_stage_keysyncs") == 1
                    and sch.get("triatt_stage_member") == "cuda_80"
                ), sch
            assert all(_same(a, b) for a, b in zip(outs, ref)), [
                float((a.float() - b.float()).abs().max()) for a, b in zip(outs, ref)
            ]
        assert syncs["n"] == 2, syncs


def test_stage_once_key_plan_fallbacks_by_name(monkeypatch):
    syncs = _native_cpu_rig(monkeypatch)
    tb, keep, wins = _native_plane_and_windows(22)
    core = RA.attention_core(_Calls(), kernel="tier:big", stock_qblock=64, serve_dtypes=FP32_TOO + ("bfloat16",))
    ref = [core(q, k, v, [mb, tb]) for (q, k, v, mb) in wins]
    with RA.STAGE.plane("once") as slot:
        outs = [core(q, k, v, [mb, tb]) for (q, k, v, mb) in wins]
        assert slot.keysyncs == len(wins) - 1 and schedule().get("triatt_stage_keyplan") == "percall", (
            slot.keysyncs,
            schedule(),
        )
        assert slot.restaged == 1
    assert all(_same(a, b) for a, b in zip(outs, ref))
    wrong = keep.clone()
    wrong[0, 0] = ~wrong[0, 0]
    wrong[0, 1] = ~wrong[0, 1]
    if bool((wrong[0:4].any(0) == keep[0:4].any(0)).all()):
        wrong[1:4, 7] = False
        wrong[0, 7] = not bool(keep[0:4, 7].any())
    reset_schedule()
    with RA.STAGE.plane("once", mask=wrong, rows=4) as slot:
        outs = []
        for w, (q, k, v, mb) in enumerate(wins):
            slot.window(w)
            outs.append(core(q, k, v, [mb, tb]))
        sch = schedule()
        assert sch.get("triatt_stage_keyplan") == "mismatch", sch
        assert slot.keysyncs == 1 + (len(wins) - 1), slot.keysyncs
    assert all(_same(a, b) for a, b in zip(outs, ref))


def test_window_sigs_and_key_decision_table():
    keep = torch.ones(10, 12, dtype=torch.bool)
    keep[8:, :] = False
    keep[4:8, 3] = False
    keep[0:4, 3] = True
    blocks = list(RA.zblocks(10, 4))
    sig = RA._window_sigs(keep, blocks)
    assert sig.shape == (3, 12) and bool(sig[0].all()) and not bool(sig[1][3]) and not bool(sig[2].any())
    sig2 = RA._window_sigs(keep.float(), [(0, 4), (4, 10)])
    assert bool((sig2[1] == (keep[4:10].any(0))).all())


def test_stage_need_bytes_size_law():
    GiB = 2.0**30
    assert RA.native_staged_bytes(4, 8152) == 65536 * 4 * 64 * 65
    assert abs(RA.native_staged_bytes(4, 16304) / GiB - 4.03) < 0.01
    assert RA.stage_need_bytes("triattn_native", 4, 8192, member="cuda_80") == 4 * 4 * 8192 * 8192 + 2 * 4 * 8192 * 8192
    f = RA.stage_need_bytes("flash_triattn", 4, 70320)
    assert f > 6 * 4 * 70320 * 70320
    q = RA.stage_need_bytes("flash_qblocks", 4, 70320, qblock=2048)
    assert q == 6 * 4 * 70320 * 70320 + 4 * 4 * (70320 // 32 + 1) + 4 * 4 * 2048 * 70320
    assert RA.stage_room_margin(10 << 30) == 1 << 30 and RA.stage_room_margin(100 << 30) == (100 << 30) // 20


@pytest.mark.parametrize("case", ["room", "no_room", "room_off"])
def test_stage_once_no_room_guard_by_name(monkeypatch, case):
    syncs = _native_cpu_rig(monkeypatch)
    need = RA.stage_need_bytes("triattn_native", 2, 64, member="cuda_80")
    free = {"room": need + RA.stage_room_margin(need), "no_room": need + RA.stage_room_margin(need) - 1, "room_off": 0}[
        case
    ]
    readings = {"n": 0}

    def fake_free(device):
        readings["n"] += 1
        return free

    monkeypatch.setattr(RA, "_free_device_bytes", fake_free)
    if case == "room_off":
        monkeypatch.setenv(RA.ENV_TRIATT_STAGE_ROOM, "0")
    tb, keep, wins = _native_plane_and_windows(23)
    core = RA.attention_core(_Calls(), kernel="tier:big", stock_qblock=64, serve_dtypes=FP32_TOO + ("bfloat16",))
    ref = [core(q, k, v, [mb, tb]) for (q, k, v, mb) in wins]
    for plane_i in range(2):
        reset_schedule()
        with RA.STAGE.plane("once", mask=keep, rows=4) as slot:
            outs = []
            for w, (q, k, v, mb) in enumerate(wins):
                slot.window(w)
                outs.append(core(q, k, v, [mb, tb]))
            sch = schedule()
            sb = RA.STAGE.staged
            if case == "no_room":
                assert sb is not None and sb.ops is None and sb.n_staged == 0 and slot.no_room == sb.key, (
                    sch,
                    slot.no_room,
                )
                assert sch.get("triatt_stage_aside") == "no_room=%d" % len(wins), sch
                assert sch.get("triatt_stage_need_gib") is not None and sch.get("triatt_stage_free_gib") is not None
                assert readings["n"] == plane_i + 1
            else:
                assert (
                    sb is not None and sb.n_staged == 2 and sb.n_served == len(wins) and "triatt_stage_aside" not in sch
                ), sch
                assert readings["n"] == (0 if case == "room_off" else plane_i + 1)
        assert all(_same(a, b) for a, b in zip(outs, ref))
