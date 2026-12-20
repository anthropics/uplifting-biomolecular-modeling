"""Tests for static K/V slot allocation per batch size and its memory fit check."""

import importlib.util
import math
import os
import sys

import pytest

from .conftest import OPT, TREE

SERVING = os.path.join(OPT, "serving", "sampling_pipeline")
COMPONENT = os.path.join(SERVING, "components", "decode_cache")
STOCK_SRC = os.path.join(TREE, "stock", "src", "progen2")
GiB = 1 << 30
# n_layer * slots * n_embd * (float32 K + float16 V), xlarge at max_length 512.
XLARGE_PER_SAMPLE_512 = 32 * 512 * 4096 * (4 + 2)


@pytest.fixture
def decode_mod():
    if SERVING not in sys.path:
        sys.path.insert(0, SERVING)
    spec = importlib.util.spec_from_file_location(
        "progen2_decode_memory_under_test", os.path.join(SERVING, "progen2_decode.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_fit_rule_is_need_against_free_plus_cache_less_a_margin_of_the_card(decode_mod):
    total = int(79.65 * GiB)
    assert decode_mod.STATIC_KV_FIT_MARGIN == 0.04
    assert decode_mod.static_kv_fits(64 * XLARGE_PER_SAMPLE_512, 66 * GiB, 0, total)
    assert decode_mod.static_kv_fits(128 * XLARGE_PER_SAMPLE_512, 66 * GiB, GiB, total)
    assert not decode_mod.static_kv_fits(256 * XLARGE_PER_SAMPLE_512, 66 * GiB, GiB, total)
    edge = 10 * GiB
    assert decode_mod.static_kv_fits(edge, edge + 0.04 * total, 0, total) and not decode_mod.static_kv_fits(
        edge + 1, edge + 0.08 * total, 0, total, margin=0.08
    )
    assert decode_mod.static_kv_fits(edge, edge, 0, total, margin=0.0)


def test_folder_contents(decode_mod):
    assert sorted(f for f in os.listdir(SERVING) if not f.startswith((".", "__"))) == [
        "_oom.py",
        "components",
        "components.json",
        "oneread_loader.py",
        "progen2_decode.py",
        "sampler_exact.py",
    ]


def test_buckets_and_levels(decode_mod):
    assert decode_mod.KIT_BUCKETS == (256, 512, 1024, 2048)
    assert [decode_mod.bucket(L, 1024) for L in (1, 64, 256, 257, 512, 513, 1024)] == [
        256,
        256,
        256,
        512,
        512,
        1024,
        1024,
    ]
    assert (
        decode_mod.bucket(2048, 1024) == 1024
        and decode_mod.bucket(1500, 2048) == 2048
        and decode_mod.bucket(4096, 2048) == 2048
    )
    assert decode_mod.batches_word([1, 64]) == "1,64" and decode_mod.batches_word([]) == "-"
    comp = decode_mod.components()
    assert comp["decode_kit"] == {
        "dir": "decode_cache",
        "module": "kit_t1",
        "level": "t3s",
        "levers": ["resident_rotary", "static_kv"],
    }
    assert set(comp) == {"decode_kit", "stock"} and decode_mod.AUTO_LEVERS == ("oneread_mmap", "sampler_exact")


class _FakeCuda:
    def __init__(self, free, total, reserved, allocated):
        self._m = (free, total, reserved, allocated)

    def mem_get_info(self):
        return self._m[0], self._m[1]

    def memory_reserved(self):
        return self._m[2]

    def memory_allocated(self):
        return self._m[3]


class _FakeTorch:
    def __init__(self, **kw):
        self.cuda = _FakeCuda(**kw)


class _FakeKit:
    def __init__(self, per_sample, held):
        self.per, self.held = per_sample, dict(held)

    def kv_bytes_per_sample(self, model):
        return self.per

    def allocated(self, B):
        return B in self.held

    def kv_bytes_held(self, B=None):
        return sum(v for b, v in self.held.items() if B is None or b == B)


def test_kit_fits_prices_a_batch_size_with_the_components_own_arithmetic(decode_mod):
    total = int(79.65 * GiB)
    weights = int(12.9e9)
    kit = _FakeKit(XLARGE_PER_SAMPLE_512, {1: XLARGE_PER_SAMPLE_512})
    torch = _FakeTorch(
        free=total - weights - XLARGE_PER_SAMPLE_512 - GiB,
        total=total,
        reserved=weights + 2 * GiB,
        allocated=weights + GiB,
    )
    ok, info = decode_mod.kit_fits(kit, None, 1, torch)
    assert ok and info["already_allocated"] is True
    ok, info = decode_mod.kit_fits(kit, None, 64, torch)
    assert (
        ok
        and info["need_bytes"] == 64 * XLARGE_PER_SAMPLE_512
        and info["per_sample_bytes"] == XLARGE_PER_SAMPLE_512
        and info["reserved_unused_bytes"] == GiB
        and info["margin"] == 0.04
    )
    assert decode_mod.kit_fits(kit, None, 128, torch)[0]
    ok, info = decode_mod.kit_fits(kit, None, 256, torch)
    assert not ok and info["need_bytes"] == 256 * XLARGE_PER_SAMPLE_512
    kit40 = _FakeKit(XLARGE_PER_SAMPLE_512, {1: XLARGE_PER_SAMPLE_512})
    total40 = 40 * GiB
    torch40 = _FakeTorch(
        free=total40 - weights - XLARGE_PER_SAMPLE_512 - GiB,
        total=total40,
        reserved=weights + GiB,
        allocated=weights + GiB,
    )
    assert decode_mod.kit_fits(kit40, None, 64, torch40)[0] and not decode_mod.kit_fits(kit40, None, 128, torch40)[0]
    partial = _FakeKit(1000, {5: 3000})
    ok, info = decode_mod.kit_fits(partial, None, 5, _FakeTorch(free=10**6, total=10**7, reserved=0, allocated=0))
    assert info["already_allocated"] is True
    partial.held = {}
    partial.kv_bytes_held = lambda B=None: 3000 if B in (None, 5) else 0
    ok, info = decode_mod.kit_fits(partial, None, 5, _FakeTorch(free=10**6, total=10**7, reserved=0, allocated=0))
    assert ok and info["need_bytes"] == 5 * 1000 - 3000


def test_the_named_row_answers_a_batch_size_that_cannot_fit(decode_mod):
    row = decode_mod.oom_row(
        "num_samples=256 and max_length=512",
        "the key/value cache for 256 samples of 512 tokens needs 96.00 GiB, and the GPU has 66.70 GiB free of 79.65 "
        "GiB (batch sizes already cached: 1)",
        mem_policy={"fit_info": {"need_bytes": 1}},
    )
    assert row["oom"] is True and "result" not in row and row["mem_policy"] == {"fit_info": {"need_bytes": 1}}
    assert row["error"].startswith(
        "OUT OF MEMORY with num_samples=256 and max_length=512: the key/value cache for 256 samples"
    ) and row["error"].endswith(decode_mod.OOM_ADVICE)
    e = decode_mod.OutOfMemory(row)
    assert isinstance(e, RuntimeError) and str(e) == row["error"] and e.row is row and decode_mod.is_oom(e)


@pytest.fixture
def tiny_progen():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    for p in (STOCK_SRC, COMPONENT):
        if p not in sys.path:
            sys.path.insert(0, p)
    from models.progen.configuration_progen import ProGenConfig
    from models.progen.modeling_progen import ProGenForCausalLM
    import kit_t1

    torch.manual_seed(0)
    model = ProGenForCausalLM(
        ProGenConfig(vocab_size=32, n_positions=64, n_ctx=64, n_embd=64, n_layer=2, n_head=8, rotary_dim=4)
    ).eval()
    yield torch, model, kit_t1
    mp = kit_t1.mp
    mp.fixed_pos_embedding = kit_t1._ORIG["fixed_pos_embedding"]
    mp.apply_rotary_pos_emb = kit_t1._ORIG["apply_rotary_pos_emb"]
    mp.ProGenAttention.forward = kit_t1._ORIG["attn_forward"]
    kit_t1.S.__init__()


def test_static_kv_slots_are_allocated_per_batch_size_when_asked_and_released_by_name(tiny_progen):
    torch, model, kit = tiny_progen
    ids = torch.tensor([[3, 5, 7, 9, 11]])
    nxt = torch.tensor([[13]])
    with torch.no_grad():
        ref = model(ids, use_cache=True, return_dict=True)
        ref_step = model(nxt, past_key_values=ref.past_key_values, use_cache=True, return_dict=True).logits
    info = kit.install(model, level="t3s", max_slots=32, device="cpu")
    assert (
        info["batches"] == []
        and kit.allocated_batches() == []
        and kit.kv_bytes_held() == 0
        and info["kv_bytes_per_sample"] == kit.kv_bytes_per_sample(model)
    )
    per = kit.kv_bytes_per_sample(model)
    assert per == 2 * 32 * 64 * (4 + 4)
    assert kit.allocate(model, 3) is True and kit.allocated(3) and kit.allocated_batches() == [3]
    assert kit.kv_bytes_held(3) == 3 * per and kit.kv_bytes_held() == 3 * per
    for (_, b), (kc, vc) in kit.S.kv.items():
        assert (
            b == 3
            and tuple(kc.shape) == (3, 8, 32, 8)
            and kc.dtype == kit.KEY_SLOT_DTYPE == torch.float32
            and tuple(vc.shape) == (3, 8, 32, 8)
        )
    assert (
        kit.S.batches == {3}
        and set(kit.S.stats) == {"rot_hits", "rot_builds", "allocations"}
        and info["level"] == "t3s"
    )
    assert kit.allocate(model, 3) is False and kit.S.stats["allocations"] == 1
    with torch.no_grad(), kit.bound(model):
        out = model(ids, use_cache=True, return_dict=True)
        step = model(
            nxt,
            past_key_values=out.past_key_values,
            attention_mask=torch.ones((1, 6), dtype=torch.long),
            use_cache=True,
            return_dict=True,
        ).logits
    # Static K/V slots give logits bit-identical to upstream's.
    assert torch.equal(out.logits, ref.logits) and torch.equal(step, ref_step)
    assert kit.allocated_batches() == [1, 3] and not kit.allocated(1) and kit.kv_bytes_held(1) == per
    assert kit.allocate(model, 1) is True and kit.allocated(1) and kit.S.stats["allocations"] == 2
    r = kit.release(keep={1})
    assert (
        r == {"evicted_kv_entries": 2, "released_batches": [3]}
        and kit.allocated_batches() == [1]
        and kit.kv_bytes_held() == per
        and 3 not in kit.S.batches
    )
    assert kit.allocate(model, 3) is True and kit.allocated_batches() == [1, 3]
    assert (
        kit.release(keep=())["released_batches"] == [1, 3]
        and kit.allocated_batches() == []
        and kit.kv_bytes_held() == 0
    )
