"""Test how the transition chunking hook counts calls that other transition kernels handled first."""

import types
import pytest


class _Ledger:
    def __init__(self):
        self.fb = {}

    def fallback(self, w):
        self.fb[w] = self.fb.get(w, 0) + 1


def test_note_upstream_counts_on_the_right_ledger(monkeypatch):
    torch = pytest.importorskip("torch")
    from atlasfold_opt.hooks import transition_chunk as TC

    conf, pair = {"ledger": _Ledger()}, {"ledger": _Ledger()}
    monkeypatch.setitem(TC._STATE, "conf", conf)
    monkeypatch.setitem(TC._STATE, "pair", pair)
    z = torch.zeros(1, 8, 8, 4)
    s = torch.zeros(1, 8, 4)
    TC.note_upstream(z, "upstream_transition_exact")
    TC.note_upstream(s, "upstream_transition_exact")
    TC.note_upstream(z, "bogus")
    TC._IN_HEAD.depth = getattr(TC._IN_HEAD, "depth", 0) + 1
    try:
        TC.note_upstream(z, "upstream_pair_transition")
    finally:
        TC._IN_HEAD.depth -= 1
    assert pair["ledger"].fb == {"upstream_transition_exact": 1} and conf["ledger"].fb == {
        "upstream_pair_transition": 1
    }
    monkeypatch.setitem(TC._STATE, "pair", None)
    TC.note_upstream(z, "upstream_transition_exact")
    TC.note_upstream(types.SimpleNamespace(), "upstream_transition_exact")


def test_expected_words_and_call_sites():
    import inspect
    from atlasfold_opt.hooks import transition_chunk as TC, transition_exact as TX, pair_transition_fused as PT

    assert set(TC.UPSTREAM_WORDS) == {"upstream_transition_exact", "upstream_pair_transition"}
    assert 'note_upstream(x, "upstream_transition_exact")' in inspect.getsource(TX)
    assert 'note_upstream(x, "upstream_pair_transition")' in inspect.getsource(PT)
    src = inspect.getsource(TC)
    assert '"not_pair") + UPSTREAM_WORDS' in src and '"disabled") + UPSTREAM_WORDS' in src
