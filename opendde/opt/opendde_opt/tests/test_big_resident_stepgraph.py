"""Test which optimizations `big` mode enables at each input size, including `stepgraph`."""

import json
import os

import pytest

import opt_core.mem
from opendde_opt import big, chunklift, modes, smalln, stepgraph
from opendde_opt.tests import _stubs

pytestmark = pytest.mark.skipif(
    not hasattr(opt_core.mem, "register"),
    reason=(
        "core_missing: opt_core.mem carries no lever registry (opt_core < 0.4.0) — every big line "
        "refuses by name on this core"
    ),
)

H100_ENV = {
    "MODEL_OPT_BIG_OFFLOAD_MIN_TOKENS": "1400",
    "MODEL_OPT_BIG_NO_DIT_HOIST_MIN_TOKENS": "2565",
    "MODEL_OPT_SMALL_INPUT_FLOOR_TOKENS": "300",
}
SIZES = (17, 200, 201, 256, 400, 401, 448, 512, 513, 600, 800, 1024, 1025, 1399, 1400, 2048, 2565, 4096)
GATE = 1400
WCAP, WWORD = stepgraph.WORD_ROWS["big"]


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for k in list(os.environ):
        if k.startswith(
            ("ODDE_", "PYTORCH_CUDA", "OPENDDE_BIG", "MODEL_OPT_BIG", "MODEL_OPT_SMALL", "MODEL_OPT_LEVERS_OFF")
        ):
            monkeypatch.delenv(k, raising=False)
    for k, v in H100_ENV.items():
        monkeypatch.setenv(k, v)
    big._reset()
    smalln._reset()
    chunklift._reset()
    stepgraph._reset()
    yield
    big._reset()
    smalln._reset()
    chunklift._reset()
    stepgraph._reset()


def _compose(word, n, tmp_path, sm="90"):
    """Return the mode config for one query of `n` residues, as `cli.cmd_pred` builds it."""
    big._reset()
    smalln._reset()
    chunklift._reset()
    stepgraph._reset()
    stepgraph._CARD.update(sm=sm, read=True)  # Set the compute capability after `_reset`, which clears it.
    q = tmp_path / f"q_{word}_{n}.json"
    q.write_text(
        json.dumps(
            [
                {
                    "name": f"n{n}",
                    "sequences": [{"proteinChain": {"sequence": "A" * n, "count": 1, "unpairedMsaPath": "/x.a3m"}}],
                }
            ]
        )
    )
    env = dict(os.environ)
    res0 = modes.resolve(word, _stubs.TREE, env)
    big.plan(res0, str(q), env)
    smalln.plan(res0, str(q), env)
    chunklift.plan(res0, str(q))
    stepgraph.plan(res0, str(q))
    return modes.resolve(word, _stubs.TREE, env).line


@pytest.mark.parametrize("n", SIZES)
def test_big_below_the_offload_gate_is_fasts_resident_set_with_the_step_graph(n, tmp_path):
    b = _compose("big", n, tmp_path)
    wb, gb = stepgraph.word(b), stepgraph.gated_off(b)
    f = _compose("fast", n, tmp_path)
    assert b.name == "BIG_F" and f.name == "LSTAR2A" and b.allocator == modes.EXPANDABLE
    assert not set(modes.BIG_DROP) & set(b.levers)
    assert not {sw for x in modes.BIG_DROP for sw in modes.LEVER_SWITCHES.get(x, ())} & set(b.exports)
    offload = [x for x in b.levers if x in modes._OFFLOAD_LEVERS]
    if n < GATE:
        assert not offload and "sample_chunk" not in b.levers and b.path_order == f.path_order == modes.KIT_PATH_ORDER
        assert "stepgraph" in f.levers
        if n <= WCAP:
            assert list(b.levers) == [x for x in f.levers if x not in modes.BIG_DROP], (n, b.levers, f.levers)
            assert "stepgraph" in b.levers and wb is None and gb == {}
        else:
            assert list(b.levers) == [x for x in f.levers if x not in modes.BIG_DROP + ("stepgraph",)], (
                n,
                b.levers,
                f.levers,
            )
            assert wb == f"word_gate:{WWORD}_above:{WCAP}" and gb == {"stepgraph": f"word_gate:{WWORD}_above:{WCAP}"}
        assert ("chunk_lift" in b.levers) == ("chunk_lift" in f.levers) and ("keep_pool" in b.levers) == (
            "keep_pool" in f.levers
        )
        want = {
            k: v for k, v in f.exports.items() if not any(k in modes.LEVER_SWITCHES.get(x, ()) for x in modes.BIG_DROP)
        }
        want.update({k: v for k, v in modes.BIG_WORD_SWITCHES.items() if k in want})
        assert {k: v for k, v in b.exports.items() if k != modes.ALLOCATOR} == want, n
    else:
        assert (
            set(offload) == set(modes._OFFLOAD_LEVERS)
            and "sample_chunk" in b.levers
            and b.path_order == modes.OFFLOAD_PATH_ORDER
        )
        assert (
            "stepgraph" not in b.levers
            and "chunk_lift" not in b.levers
            and "keep_pool" not in b.levers
            and "tmpl_dedup" not in b.levers
        )
        assert wb == "offload_line" and gb == {}
        assert b.exports["ODDE_OFFLOAD"] == "all"
        assert ("no_dit_hoist" in b.levers) == (n >= 2565) and ({"dit_hoist", "dit_align"} <= set(b.levers)) == (
            n < 2565
        )


@pytest.mark.parametrize("n", (200, 800, 1024, 1025, 1160, 1399))
def test_the_sm80_card_row_caps_the_graph_under_big_as_under_fast(n, tmp_path):
    cap, word = stepgraph.CARD_ROWS["80"]
    b = _compose("big", n, tmp_path, sm="80")
    wb = stepgraph.word(b)
    f = _compose("fast", n, tmp_path, sm="80")
    assert ("stepgraph" in f.levers) is (n <= cap) and ("stepgraph" in b.levers) is (n <= min(cap, WCAP)), (n, b.levers)
    if n > cap:
        assert wb == f"card_gate:{word}_above:{cap}" == stepgraph.word(f)
    elif n > WCAP:
        assert wb == f"word_gate:{WWORD}_above:{WCAP}" and stepgraph.word(f) is None
    else:
        assert wb is None and stepgraph.word(f) is None


def test_word_rows_and_policy_words(tmp_path, monkeypatch):
    assert (
        stepgraph.WORD_ROWS == {"big": (400, "big_graph_not_ahead")}
        and stepgraph.SAMPLER_WORD_SWITCH == "ODDE_DIT_ATTN"
        and modes.BIG_WORD_SWITCHES[stepgraph.SAMPLER_WORD_SWITCH] == modes.SAMPLER_BIG_WORD == "big"
    )
    fast, bigf, s1 = modes.LINES["LSTAR2A"], modes.LINES["BIG_F"], modes.LINES["S1"]
    assert stepgraph.word_row(fast) is None and stepgraph.word_row(s1) is None and stepgraph.word_row(None) is None
    assert stepgraph.word_row(bigf) == (400, "big_graph_not_ahead", "big") == stepgraph.word_row(modes.LINES["BIG_TP"])
    toks = lambda *cs: {f"i{i}": {"residue_tokens": c, "ligands_uncounted": 0} for i, c in enumerate(cs)}
    p = stepgraph.policy(toks(200, 400), stepgraph.word_row(bigf))
    assert (
        p["within"]
        and p["case"] == "within"
        and p["word_row"] == {"sampler_word": "big", "cap": 400, "word": "big_graph_not_ahead"}
        and "big mode limit <= 400" in p["reason"]
    )
    p = stepgraph.policy(toks(200, 401), stepgraph.word_row(bigf))
    assert (
        not p["within"] and p["case"] == "word_above" and "401 residue tokens > 400: big_graph_not_ahead" in p["reason"]
    )
    monkeypatch.setitem(stepgraph.WORD_ROWS, "big", (200, "a_measured_row"))
    assert (
        stepgraph.word_row(bigf) == (200, "a_measured_row", "big") == stepgraph.word_row(modes.LINES["BIG_TP"])
        and stepgraph.word_row(fast) is None
    )
    p = stepgraph.policy(toks(200, 180), stepgraph.word_row(bigf))
    assert (
        p["within"]
        and p["case"] == "within"
        and p["word_row"] == {"sampler_word": "big", "cap": 200, "word": "a_measured_row"}
        and "big mode limit <= 200" in p["reason"]
    )
    p = stepgraph.policy(toks(200, 201), stepgraph.word_row(bigf))
    assert not p["within"] and p["case"] == "word_above" and "201 residue tokens > 200: a_measured_row" in p["reason"]
    assert stepgraph.policy(toks(200, 201), None)["within"] and stepgraph.policy(toks(5000), None)["within"]
    assert stepgraph.policy(None, stepgraph.word_row(bigf))["within"]
    b = _compose("big", 201, tmp_path)
    assert (
        "stepgraph" not in b.levers
        and stepgraph.word(b) == "word_gate:a_measured_row_above:200"
        and stepgraph.gated_off(b) == {"stepgraph": "word_gate:a_measured_row_above:200"}
    )


def test_the_static_rows_and_the_row_sharded_line_carry_no_graph():
    assert (
        "stepgraph" not in modes.BIG_DROP
        and "stepgraph" in modes.BIG_KIT_ROWS_OFF["pair_offload"]
        and "stepgraph" in modes.BIG_TP_DROP
    )
    assert "stepgraph" not in modes.LINES["BIG_F"].levers
    assert "stepgraph" not in modes.LINES["BIG_TP"].levers
    assert (
        "stepgraph" in modes.big_line("BIG_F", ()).levers
        and "stepgraph" in modes.big_line("BIG_F", ("no_dit_hoist",)).levers
    )
    assert "stepgraph" not in modes.big_line("BIG_F", ("pair_offload", "sample_chunk")).levers
    assert "stepgraph" not in modes.big_line("BIG_TP", ("sample_chunk",)).levers
    assert modes.LEVER_SWITCHES["stepgraph"] == ()


@pytest.mark.parametrize("word", ("exact", "fast"))
@pytest.mark.parametrize("n", (200, 400, 1400))
def test_exact_and_fast_keep_the_graph_at_every_size_on_h100(word, n, tmp_path):
    ln = _compose(word, n, tmp_path)
    assert "stepgraph" in ln.levers and stepgraph.word(ln) is None and {"zprep_hoist", "alloc_auto"} <= set(ln.levers)
    assert ({"dit_fused", "dit_lowp"} <= set(ln.levers)) == (word == "fast")
