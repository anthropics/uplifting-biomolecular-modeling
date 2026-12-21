"""CPU tests for the input-feature part of GraphedDenoiseLoop's graph cache key."""

import os
import sys

import pytest
import torch

from .conftest import KIT

sys.path.insert(0, os.path.join(KIT, "lib", "graphs_src"))
from infopt_graphs.protenix.graphed import _input_feature_key, _tensor_value_digest  # noqa: E402


def test_key_differs_when_an_index_tensors_values_move_at_equal_shape():
    a = torch.tensor([0, 0, 1, 1, 2, 2, 2], dtype=torch.int64)
    b = a.clone()
    b[2], b[4] = a[4], a[2]
    assert a.shape == b.shape and not torch.equal(a, b)
    assert _input_feature_key({"atom_to_token_idx": a}) != _input_feature_key({"atom_to_token_idx": b})


def test_key_matches_for_identical_values():
    a = torch.tensor([0, 0, 1, 1, 2, 2, 2], dtype=torch.int64)
    b = a.clone()
    assert _input_feature_key({"atom_to_token_idx": a}) == _input_feature_key({"atom_to_token_idx": b})


def test_feature_key_differs_when_atom_to_token_idx_values_differ_at_equal_shape():
    s_inputs = torch.randn(4, 32)
    base = {
        "atom_to_token_idx": torch.tensor([0, 0, 1, 1, 2, 2, 2], dtype=torch.int64),
        "s_inputs": s_inputs,
    }
    same_mapping = {**base, "atom_to_token_idx": base["atom_to_token_idx"].clone()}
    different_mapping = {**base, "atom_to_token_idx": torch.tensor([0, 0, 1, 1, 1, 2, 2], dtype=torch.int64)}

    assert base["atom_to_token_idx"].shape == different_mapping["atom_to_token_idx"].shape
    assert _input_feature_key(base) == _input_feature_key(same_mapping)
    assert _input_feature_key(base) != _input_feature_key(different_mapping)


def test_feature_key_is_shape_only_for_floating_point_tensors():
    a = {"s_inputs": torch.zeros(4, 32)}
    b = {"s_inputs": torch.ones(4, 32)}
    assert a["s_inputs"].shape == b["s_inputs"].shape and a["s_inputs"].dtype == b["s_inputs"].dtype
    assert _input_feature_key(a) == _input_feature_key(b)
    for name, shape, dtype, digest in _input_feature_key(a):
        assert digest is None


def test_key_handles_empty_and_bool_and_complex_tensors():
    assert _input_feature_key({"e": torch.zeros(0, dtype=torch.int64)}) == _input_feature_key(
        {"e": torch.zeros(0, dtype=torch.int64)}
    )
    a = {"mask": torch.tensor([True, False, True])}
    b = {"mask": torch.tensor([True, True, False])}
    assert _input_feature_key(a) != _input_feature_key(b)
    c = {"z": torch.zeros(3, dtype=torch.complex64)}
    for name, shape, dtype, digest in _input_feature_key(c):
        assert digest is None


def test_digest_cache_none_matches_digest_cache_scoped_for_the_same_tensor():
    t = torch.tensor([0, 0, 1, 1, 2, 2, 2], dtype=torch.int64)
    assert _tensor_value_digest(t, None) == _tensor_value_digest(t, {})
    assert _input_feature_key({"atom_to_token_idx": t}, None) == _input_feature_key({"atom_to_token_idx": t}, {})


def test_digest_cache_reuses_across_chunk_calls_sharing_the_same_dict_and_tensors():
    cache: dict = {}
    d = {"atom_to_token_idx": torch.tensor([0, 0, 1, 1, 2, 2, 2], dtype=torch.int64), "s_inputs": torch.randn(4, 8)}
    first = _input_feature_key(d, cache)
    n_after_first = len(cache)
    assert n_after_first > 0
    second = _input_feature_key(d, cache)
    assert second == first
    assert len(cache) == n_after_first


def test_digest_cache_is_scoped_per_call_so_a_fresh_call_cannot_see_a_stale_hit():
    """Check that a fresh hash cache per call avoids stale hits from reused tensor addresses."""
    a = torch.tensor([0, 0, 1, 1, 2, 2, 2], dtype=torch.int64)
    b = torch.tensor([0, 0, 1, 1, 1, 2, 2], dtype=torch.int64)

    cache_a: dict = {}
    key_a = _input_feature_key({"atom_to_token_idx": a}, cache_a)

    cache_b: dict = {}
    key_b = _input_feature_key({"atom_to_token_idx": b}, cache_b)

    assert key_a != key_b
