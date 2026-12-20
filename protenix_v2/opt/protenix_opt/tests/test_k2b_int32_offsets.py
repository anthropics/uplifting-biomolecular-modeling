"""Check that the kit's triangle-attention operands keep the kernels' 32-bit offsets below 2**31."""

import os
import re

import pytest

from protenix_opt import stack
from opt_core.kernels import triattn as T

INT32_LIMIT = 2**31
PAIR_H, PAIR_D = 8, 32
TMPL_H, TMPL_D = 2, 32
REACH_BIG_X1 = 3036
SIZES = (20, 33, 199, 300, 400, 800, 1200, 1340, 2048, 2530, REACH_BIG_X1, 4096, 5120, 8192)
CROSSINGS = ((1449, 16, 64), (2897, 4, 64), (4097, 4, 32), (2897, PAIR_H, PAIR_D))
FPF_SRC = os.path.join(stack.kit_home(), "src", "ptx_trunk2_levers.py")


def _terms(n, h, d, pos_stride, mask_key_stride=0):
    return T.int32_offset_terms(
        n,
        n,
        d,
        q_pos_stride=pos_stride,
        k_pos_stride=pos_stride,
        v_pos_stride=pos_stride,
        mask_key_stride=mask_key_stride,
        bias_q_stride=n,
        bias_k_stride=1,
    )


@pytest.mark.parametrize("h,d", [(PAIR_H, PAIR_D), (TMPL_H, TMPL_D)])
@pytest.mark.parametrize("n", SIZES)
def test_kit_layouts_stay_below_the_int32_bound(n, h, d):
    for name, ps in (("prologue [I,H,J,D] contiguous", d), ("stock _prep_qkv view", h * d)):
        ok, why = T.int32_offsets_ok(_terms(n, h, d, ps, mask_key_stride=1))
        assert ok, f"{name} at {n} tokens (H={h}, D={d}): {why}"
        assert T.position_stride_bound(n, d) >= ps, (name, n, T.position_stride_bound(n, d))


def test_largest_terms_at_the_big_reach_ceiling_are_the_documented_numbers():
    n, h, d = REACH_BIG_X1, PAIR_H, PAIR_D
    view = _terms(n, h, d, h * d)
    pro = _terms(n, h, d, d)
    assert pro["q_pos"] == (n - 1) * d + d == 97_152 and view["q_pos"] == (n - 1) * h * d + d == 776_992
    # ceil16(3036) = 3040
    assert view["bias_src"] == n * n - 1 == 9_217_295 and view["bias_staged"] == n * 3040 == 9_229_440
    assert max(max(view.values()), max(pro.values())) < INT32_LIMIT // 200
    assert (INT32_LIMIT - d) // (h * d) + 1 == 8_388_608 and _terms(8_388_608, h, d, h * d)[
        "q_pos"
    ] < INT32_LIMIT <= _terms(8_388_609, h, d, h * d)["q_pos"]
    assert _terms(46_340, h, d, d)["bias_src"] < INT32_LIMIT <= _terms(46_341, h, d, d)["bias_src"]
    first_refused = next(n_ for n_ in range(46_300, 46_400) if not T.int32_offsets_ok(_terms(n_, h, d, d))[0])
    assert first_refused == 46_337 > 15 * REACH_BIG_X1
    assert (
        T.int32_offsets_ok(_terms(46_336, h, d, d)) == (True, "ok")
        and T.int32_offsets_ok(_terms(46_337, h, d, d))[1] == "int32_offset:bias_staged=2147812624>=2**31"
    )


@pytest.mark.parametrize("n,h,d", CROSSINGS)
def test_transposed_view_crossings_are_opt_cores_numbers(n, h, d):
    at = T.int32_offsets_ok(_terms(n, h, d, n * h * d))
    below = T.int32_offsets_ok(_terms(n - 1, h, d, (n - 1) * h * d))
    assert not at[0] and at[1].startswith("int32_offset:q_pos=") and below == (True, "ok"), (n, h, d, at, below)
    assert T.position_stride_bound(n, d) < n * h * d <= T.position_stride_bound(n - 1, d) + h * d


def test_this_models_view_crossing_is_inside_bigs_reach():
    """Check that a transposed view would overflow int32 at sizes that `big` mode can run."""
    h, d = PAIR_H, PAIR_D
    first_bad = next(n for n in range(2800, 3100) if not T.int32_offsets_ok(_terms(n, h, d, n * h * d))[0])
    assert first_bad == 2897 < REACH_BIG_X1
    assert not T.int32_offsets_ok(_terms(REACH_BIG_X1, h, d, REACH_BIG_X1 * h * d))[0]
    assert T.int32_offsets_ok(_terms(REACH_BIG_X1, h, d, d))[0]


def test_glue_writes_the_transposed_frame_never_serves_it_by_strides():
    src = open(FPF_SRC, encoding="utf-8").read()
    calls = re.findall(r"(?:prologue|_pro_pad)\(module[^\n]*", src)
    assert len(calls) >= 4, calls
    assert all("ending=False" in c for c in calls), [c[:80] for c in calls if "ending=False" not in c]
    assert "x = z.transpose(-2, -3) if ending else z" in src
    body = src[src.index("def _triatt_block_pro_epi(") : src.index("def _blk2_triatt_or_stock(")]
    for stmt in re.findall(r"\n\s*o(?:_r)? = (?:att|att_lean)\((.*?)\)", body):
        assert "transpose" not in stmt and "permute" not in stmt and ".T" not in stmt, stmt


def test_layout_strides_with_meta_tensors():
    torch = pytest.importorskip("torch")
    i = j = 257
    h, d = PAIR_H, PAIR_D
    assert torch.empty((i, h, j, d), device="meta").stride() == (h * j * d, j * d, d, 1)
    assert torch.empty((i, j, h * d), device="meta").view(i, j, h, d).transpose(-2, -3).stride() == (
        j * h * d,
        d,
        h * d,
        1,
    )
    n = 2897
    view = torch.empty((1, n, h, n, d), device="meta").transpose(1, 3)
    assert view.shape == (1, n, h, n, d) and view.stride(3) == h * n * d and (n - 1) * view.stride(3) + d >= INT32_LIMIT
