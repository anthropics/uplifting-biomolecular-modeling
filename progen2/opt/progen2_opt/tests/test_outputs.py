"""Tests for item loading, stdout parsing and the writer in `outputs`."""

import os

import pytest

from progen2_opt import outputs


def test_load_items_defaults_and_argv(tmp_path):
    p = tmp_path / "items.jsonl"
    p.write_text(
        '{"item_id": "a"}\n{"item_id": "b", "max_length": 512, "rng_seed": 7, "context": "1MK", "prefix_id": "x"}\n'
    )
    items = outputs.load_items(str(p), "sample")
    assert items[0] == {
        "item_id": "a",
        "context": "1",
        "max_length": 256,
        "num_samples": 1,
        "t": 0.2,
        "p": 0.95,
        "rng_seed": 42,
    }
    assert (
        items[1]["max_length"] == 512
        and items[1]["rng_seed"] == 7
        and items[1]["context"] == "1MK"
        and "prefix_id" not in items[1]
    )
    assert outputs.sample_argv(items[0]) == [
        "--context", "1", "--max-length", "256", "--num-samples", "1", "--t", "0.2", "--p", "0.95", "--rng-seed", "42",
    ]
    assert not hasattr(outputs, "unit_of_item")
    assert (
        list(outputs.SAMPLE_ARG_OF)
        == list(outputs.SAMPLE_DEFAULTS)
        == ["context", "max_length", "num_samples", "t", "p", "rng_seed"]
    )
    lst = tmp_path / "items.json"
    lst.write_text('[{"context": "1", "max_length": 32}]')
    assert outputs.load_items(str(lst), "sample")[0]["item_id"] == "item0000"


def test_seed_key_is_refused_by_name(tmp_path):
    p = tmp_path / "items.jsonl"
    p.write_text('{"item_id": "old", "seed": 7}\n')
    with pytest.raises(ValueError, match="'seed' is not supported; use rng_seed"):
        outputs.load_items(str(p), "sample")


def test_score_items_take_the_stock_default_context(tmp_path, tree):
    p = tmp_path / "items.jsonl"
    p.write_text('{"item_id": "d"}\n')
    items = outputs.load_items(str(p), "score", os.path.join(tree, "stock", "src", "progen2"))
    assert items[0]["context"].startswith("1") and len(items[0]["context"]) == 422


def test_writer_writes_the_block_only(tmp_path):
    w = outputs.Writer(str(tmp_path / "out"), "score")
    path = w.write_item({"item_id": "x", "context": "1A"}, "ll_sum=-1.5\nll_mean=-0.5\n")
    assert (
        path.endswith(os.path.join("items", "x", "block.txt"))
        and open(path).read() == "ll_sum=-1.5\nll_mean=-0.5\n"
        and w.n_written == 1
    )
    assert sorted(os.listdir(tmp_path / "out")) == ["items"] and os.listdir(tmp_path / "out" / "items" / "x") == [
        "block.txt"
    ]
    for gone in ("read_rows", "ROWS_NAME"):
        assert not hasattr(outputs, gone), gone


def test_stock_sample_block_equals_the_serving_kits_grammar():
    stdout = "loading parameters took 1.00s\nsampling\n1\n\n0\n1MSEQ2\n\n1\n1MKV2\nsampling took 0.50s\ndone.\n"
    block = outputs.block_of_stdout("sample", stdout)
    context, truncations = "1", ["1MSEQ2", "1MKV2"]
    kit_block = f"{context}\n" + "".join(f"\n{i}\n{tr}\n" for i, tr in enumerate(truncations)) + "done.\n"
    assert block == kit_block
    ll = (
        "loading parameters\n"
        "loading parameters took 1.00s\n"
        "loading tokenizer\n"
        "loading tokenizer took 0.01s\n"
        "log-likelihood (left-to-right, right-to-left)\n"
        "ll_sum=-1.5\n"
        "ll_mean=-0.5\n"
        "log-likelihood (left-to-right, right-to-left) took 0.44s\n"
        "done.\n"
    )
    assert outputs.block_of_stdout("score", ll) == "ll_sum=-1.5\nll_mean=-0.5\n"
    sanity = (
        "loading parameters\n"
        "loading parameters took 1.00s\n"
        "loading tokenizer\n"
        "loading tokenizer took 0.01s\n"
        "sanity cross-entropy\n"
        "2.4 2.399 0.0004\n"
        "sanity cross-entropy took 0.10s\n"
        "sanity log-likelihood\n"
        "ll_0=-1.1\n"
        "ll_1=-1.1\n"
        "ll_2=-1.1\n"
        "sanity log-likelihood took 0.30s\n"
        "sanity model\n"
        "2ABC1\n"
        "2ABD1\n"
        "2XYZ1\n"
        "ll_x_data=-1.0\n"
        "ll_x_random=-3.0\n"
        "ll_x_perturb=-1.2\n"
        "sanity model took 0.70s\n"
    ) + ll.split("loading tokenizer took 0.01s\n")[1]
    assert (
        outputs.block_of_stdout("score", sanity) == "2.4 2.399 0.0004\n"
        "ll_0=-1.1\n"
        "ll_1=-1.1\n"
        "ll_2=-1.1\n"
        "2ABC1\n"
        "2ABD1\n"
        "2XYZ1\n"
        "ll_x_data=-1.0\n"
        "ll_x_random=-3.0\n"
        "ll_x_perturb=-1.2\n"
        "ll_sum=-1.5\n"
        "ll_mean=-0.5\n"
    )
    assert outputs.block_of_stdout("score", "loading parameters\nloading parameters took 1.00s\n") == ""
