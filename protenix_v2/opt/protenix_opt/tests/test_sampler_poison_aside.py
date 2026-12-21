"""Tests for the graphed sampler's eager fallback when its poison self-test cannot pass.

A non-finite reference output, as from `--dtype fp16` overflow, runs that input shape eagerly. A
failed self-test also falls back, and the failure is reported. CUDA graphs, streams and syncs are
stubbed on CPU.
"""

import contextlib
import os
import sys
import types

import pytest
import torch

from protenix_opt import cli, report, sampler_poison_aside as spa, stack
from protenix_opt.tests.test_cli_passthrough import CoreStub, fake_stock  # noqa: F401

SRC = os.path.join(os.path.abspath(stack.kit_home()), "src")


@pytest.fixture
def G(monkeypatch):
    """Bind the fallback subclass into the graphed module and stub CUDA syncs."""
    if SRC not in sys.path:
        monkeypatch.syspath_prepend(SRC)
    import infopt_graphs.protenix as pkg
    import infopt_graphs.protenix.graphed as graphed
    from infopt_graphs.protenix import sampler_prep as sp

    sealed = graphed.GraphedDenoiseLoop
    if getattr(sealed, spa.MARK, False):  # Unwrap a subclass bound earlier in this process.
        sealed = sealed.__mro__[1]
    monkeypatch.setattr(graphed, "GraphedDenoiseLoop", sealed)
    monkeypatch.setattr(pkg, "GraphedDenoiseLoop", pkg.GraphedDenoiseLoop)
    cls = spa.bind(graphed)
    assert (
        graphed.GraphedDenoiseLoop is cls
        and pkg.GraphedDenoiseLoop is cls
        and cls.__mro__[1] is sealed
        and getattr(cls, spa.MARK) is True
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    saved = dict(sp.POISON_STATUS)
    saved_stats = dict(sp.STATS)
    sp.POISON_STATUS.update(ran=False, unlisted=[], subsumed=[], squash=[], failed=False)
    yield graphed
    sp.POISON_STATUS.clear()
    sp.POISON_STATUS.update(saved)
    sp.STATS.clear()
    sp.STATS.update(saved_stats)


def _loop(G, *, hoist=True, poison_once=True, pool="private"):
    """Build a loop without a device, setting only the attributes the tests read."""
    from infopt_graphs.protenix import sampler_prep as sp

    cls = G.GraphedDenoiseLoop
    lp = cls.__new__(cls)
    lp.family = "protenix_sampler"
    lp.pool_mode = pool
    lp.max_entries = 1
    lp.entries = {}
    lp.order = []
    lp._prep_chain = None
    lp._prep_renewed = False
    lp.stats = {
        "captures": 0,
        "replays": 0,
        "warmup_steps": 0,
        "eager_steps": 0,
        "events": [],
        "record_steps": 0,
        "bc_verify_steps": 0,
        "poison": [],
        "bypass": 0,
        "evictions": 0,
        "evicted_bytes": 0,
    }
    lp.prep = sp.PrepConfig(True) if poison_once else sp.PrepConfig(False)
    lp.poison_check = True
    lp.biascache = _Hoist() if hoist else None
    return lp


class _Hoist:
    """Stub bias cache that records its poison and unpoison calls."""

    def __init__(self):
        self.poisoned = False
        self.calls = []
        self.modes = []
        self.mode = "hit"

    def poison(self, v):
        self.poisoned = True
        self.calls.append(("poison", v))
        return "backup"

    def unpoison(self, backup):
        assert backup == "backup"
        self.poisoned = False
        self.calls.append(("unpoison",))

    def bind(self, ent):
        self.calls.append(("bind",))

    def set_mode(self, m):
        self.mode = m
        self.modes.append(m)

    def summary(self):
        return {"stand_in": True}


class _Graph:
    """Stub CUDA graph whose replay writes a preset output into `x_l`."""

    def __init__(self, st, hoist, normal="finite", poisoned="moved"):
        self.st, self.hoist, self.normal, self.poisoned, self.replays = st, hoist, normal, poisoned, 0

    def replay(self):
        self.replays += 1
        x = self.st["x_l"]
        if self.hoist is not None and self.hoist.poisoned:
            if self.poisoned == "nan":
                x.fill_(float("nan"))
            elif self.poisoned == "moved":
                x.copy_(torch.full_like(x, 50.0))
            else:
                x.copy_(torch.ones_like(x) * 2.0)
        elif self.normal == "nan":
            x.fill_(float("nan"))
        elif self.normal == "inf":
            x.fill_(float("inf"))
        else:
            x.copy_(torch.ones_like(x) * 2.0)


def _entry(lp, G, key=("v1", (1,), 5, 3054, 400, "torch.float32"), **graph_kw):
    st = {"x_l": torch.ones(1, 5, 16, 3), "rot": torch.zeros(1, 5, 1, 3, 3), "eps": torch.zeros(1, 5, 16, 3)}
    ent = {
        "key": key,
        "st": st,
        "cond": {"s_inputs": torch.zeros(1, 400, 8), "input_feature_dict": {"ref_pos": torch.zeros(16, 3)}},
        "body": lambda: None,
    }
    ent["graph"] = _Graph(st, lp.biascache, **graph_kw)
    return key, ent


def test_install_binds_the_subclass_over_the_sealed_class_and_is_idempotent(G):
    sealed = G.GraphedDenoiseLoop.__mro__[1]
    assert (
        sealed.__module__ == "infopt_graphs.protenix.graphed"
        and sealed.__name__ == "GraphedDenoiseLoop"
        and not getattr(sealed, spa.MARK, False)
    )
    word = spa.install(G)
    assert (
        word.startswith(f"armed({spa.CLASS_NAME} over ")
        and word.endswith("graphed.py)")
        and G.GraphedDenoiseLoop.__mro__[1] is sealed
    )
    assert spa.loop_class(G) is G.GraphedDenoiseLoop and spa.state()["installed"] is True
    src = open(G.__file__, encoding="utf-8").read()
    assert (
        'raise RuntimeError(f"biascache poison test FAILED' in src
        and 'raise RuntimeError(f"poison test FAILED' in src
        and "ASIDE_NONFINITE" not in src
    )
    assert (
        G.GraphedDenoiseLoop.ASIDE_NONFINITE == "nonfinite_probe"
        and G.GraphedDenoiseLoop.ASIDE_MISMATCH == "poison_mismatch"
    )
    lp = G.GraphedDenoiseLoop.__new__(G.GraphedDenoiseLoop)
    lp.disable_capture = True
    assert lp.disable_capture is True
    lp.disable_capture = False
    assert lp.disable_capture is False


def test_install_names_an_import_failure_and_never_raises(monkeypatch, capsys):
    def refuse(name):
        raise ImportError("no infopt_graphs here")

    monkeypatch.setattr(spa, "importlib", types.SimpleNamespace(import_module=refuse))
    word = spa.install()
    assert word.startswith("unavailable(ImportError('no infopt_graphs here'") and spa.state()["installed"] is False
    assert "[protenix-opt] SAMPLER_ASIDE:unavailable(ImportError('no infopt_graphs here'" in capsys.readouterr().err


@pytest.mark.parametrize("normal", ["nan", "inf"])
def test_nonfinite_reference_replay_is_no_verdict_and_no_raise(G, normal):
    from infopt_graphs.protenix import sampler_prep as sp

    lp = _loop(G)
    key, ent = _entry(lp, G, normal=normal)
    rec = lp._poison_test(ent, 3054)
    assert rec["verdict"] == "nonfinite" and rec["reads_static_buffers"] is None and "non-finite" in rec["why"]
    assert lp.biascache.calls == [], "nothing is poisoned when there is nothing to compare against"
    assert lp.stats["poison"] == [rec] and ent["poison"] is rec and lp._poison_decided() is False, (
        "a non-finite probe decides nothing: poison_once stays armed"
    )
    assert sp.poison_status() == "not-run" and torch.equal(ent["st"]["x_l"], torch.ones(1, 5, 16, 3)), (
        "x_l restored from the snapshot"
    )
    assert ent["graph"].replays == 1, "one reference replay"


def test_finite_probe_verdicts_ok_failed_and_poisoned_nonfinite_reads(G):
    from infopt_graphs.protenix import sampler_prep as sp

    lp = _loop(G)
    key, ent = _entry(lp, G, poisoned="moved")
    rec = lp._poison_test(ent, 3054)
    assert (
        rec["verdict"] == "ok"
        and rec["reads_static_buffers"] is True
        and rec["poisoned_vs_normal_max"] == 48.0
        and rec["normal_vs_normal_max"] == 0.0
    )
    assert lp._poison_decided() is True and sp.poison_status() == "not-run", (
        "the magnitude probe's pass is not the per-class verdict's word"
    )
    assert lp.stats["poison"] == [rec] and torch.equal(ent["st"]["x_l"], torch.ones(1, 5, 16, 3))
    lp = _loop(G)
    key, ent = _entry(lp, G, poisoned="nan")
    rec = lp._poison_test(ent, 3054)
    assert (
        rec["verdict"] == "ok"
        and rec["poisoned_vs_normal_max"] == "nonfinite"
        and rec["reads_static_buffers"] is True
        and sp.poison_status() == "not-run"
    )
    lp = _loop(G)
    key, ent = _entry(lp, G, poisoned="same")
    rec = lp._poison_test(ent, 3054)
    assert rec["verdict"] == "failed" and rec["reads_static_buffers"] is False and lp.stats["poison"] == [rec]
    assert sp.poison_status() == "failed" and lp._poison_decided() is True
    lp = _loop(G, poison_once=False)
    key, ent = _entry(lp, G, poisoned="same")
    assert lp._poison_test(ent, 3054)["verdict"] == "failed"


def test_per_class_probe_on_a_nonfinite_reference_is_no_verdict_and_no_raise(G, capsys):
    from infopt_graphs.protenix import sampler_prep as sp

    lp = _loop(G, hoist=False)
    key, ent = _entry(lp, G, normal="nan")
    rec = lp._poison_test_classes(ent, 3054)
    assert rec["verdict"] == "nonfinite" and rec["reads_static_buffers"] is None and rec["classes"] == 4
    assert ent["poison_classes"] is rec and lp._poison_decided() is False and sp.poison_status() == "not-run"
    assert ent["graph"].replays == 1, "one reference replay, no class poisoned"
    assert "poison per-class probe" not in capsys.readouterr().out


def test_per_class_probe_missing_class_is_a_failed_verdict_not_a_raise(G, capsys):
    from infopt_graphs.protenix import sampler_prep as sp

    lp = _loop(G, hoist=False)
    key, ent = _entry(lp, G, normal="finite")
    rec = lp._poison_test_classes(ent, 3054)
    assert (
        rec["verdict"] == "failed"
        and rec["reads_static_buffers"] is False
        and set(rec["required_missing"]) == {"st.rot", "st.eps"}
    )
    assert sp.poison_status().startswith("failed") and lp._poison_decided() is True and lp.stats["poison"] == [rec]
    assert "[infopt_graphs] poison per-class probe: failed" in capsys.readouterr().out


def test_step_aside_drops_the_graph_counts_and_says_so_once(G, capsys):
    lp = _loop(G)
    key, ent = _entry(lp, G, normal="nan")
    out = lp._step_aside(
        ent, key, lp.ASIDE_NONFINITE, 3054, stage="selftest", detail="the reference replay produced non-finite output"
    )
    assert (
        out is ent
        and ent["graph"] is None
        and ent["aside"] == "nonfinite_probe"
        and ent["unsupported"].startswith("aside=nonfinite_probe (selftest): ")
    )
    assert (
        lp.entries[key] is ent
        and lp.order == [key]
        and lp.stats["aside"] == {"nonfinite_probe": 1}
        and lp._aside_token() == "nonfinite_probe:1"
    )
    assert lp.stats["events"][-1] == {
        "event": "sampler_aside",
        "reason": "nonfinite_probe",
        "stage": "selftest",
        "N_atom": 3054,
        "N_token": 400,
        "detail": "the reference replay produced non-finite output",
    }
    err = capsys.readouterr().err.splitlines()
    line = [l for l in err if l.startswith("[infopt_graphs] SAMPLER ")]
    assert len(line) == 1 and line[0].startswith(
        "[infopt_graphs] SAMPLER route=eager reason=nonfinite_probe stage=selftest N_token=400 N_atom=3054 "
        "aside=nonfinite_probe:1 ("
    )
    assert (
        "so a CUDA graph cannot be verified and sampling for this input shape runs without one" in line[0]
        and "FAILED" not in line[0]
    )
    key2 = ("v1", (1,), 5, 6000, 800, "torch.float32")
    _, ent2 = _entry(lp, G, key=key2, normal="nan")
    lp._step_aside(ent2, key2, lp.ASIDE_NONFINITE, 6000, stage="warmup")
    assert lp.stats["aside"] == {"nonfinite_probe": 2} and lp.order == [key, key2]
    assert (
        "aside=nonfinite_probe:2 "
        in [l for l in capsys.readouterr().err.splitlines() if l.startswith("[infopt_graphs] SAMPLER ")][0]
    )
    _, ent3 = _entry(lp, G, key=("v1", (1,), 5, 700, 90, "torch.float32"), poisoned="same")
    lp._step_aside(ent3, ent3["key"], lp.ASIDE_MISMATCH, 700, stage="selftest", detail="{'verdict': 'failed'}")
    l3 = [l for l in capsys.readouterr().err.splitlines() if l.startswith("[infopt_graphs] SAMPLER ")][0]
    assert l3.startswith(
        "[infopt_graphs] SAMPLER route=eager reason=poison_mismatch stage=selftest N_token=90 N_atom=700 "
        "aside=nonfinite_probe:2,poison_mismatch:1 (poison test FAILED: "
    )
    assert lp._aside_token() == "nonfinite_probe:2,poison_mismatch:1"


def test_shared_pool_share_is_released_like_an_eviction(G, monkeypatch):
    lp = _loop(G, pool="shared")
    key, ent = _entry(lp, G, normal="nan")
    released = []
    monkeypatch.setattr(G.POOLS, "release", lambda fam: released.append(fam))
    lp._step_aside(ent, key, lp.ASIDE_NONFINITE, 3054, stage="selftest")
    assert released == ["protenix_sampler"]
    _, ent2 = _entry(lp, G, key=("k2",) * 6, normal="nan")
    ent2["graph"] = None
    lp._step_aside(ent2, ent2["key"], lp.ASIDE_NONFINITE, 3054, stage="warmup")
    assert released == ["protenix_sampler"]
    lp = _loop(G, pool="private")
    key, ent = _entry(lp, G, normal="nan")
    released.clear()
    lp._step_aside(ent, key, lp.ASIDE_NONFINITE, 3054, stage="selftest")
    assert released == [], "a private pool goes with its graph"


def test_summary_carries_the_asides_last(G):
    lp = _loop(G)
    key, ent = _entry(lp, G, normal="nan")
    lp._step_aside(ent, key, lp.ASIDE_NONFINITE, 3054, stage="warmup")
    lp.max_pool_bytes = 0
    lp.max_tokens = 0
    lp.teacher_forced = []
    lp.ec_guard = types.SimpleNamespace(report=lambda: {})
    s = lp.summary()
    assert s["aside"] == {"nonfinite_probe": 1} and list(s)[-1] == "aside", (
        "appended last: a run with no aside prints the SUMMARY sampler= json as before"
    )
    assert s["captures"] == 0 and s["entries"] == 1
    lp2 = _loop(G)
    lp2.max_pool_bytes = 0
    lp2.max_tokens = 0
    lp2.teacher_forced = []
    lp2.ec_guard = types.SimpleNamespace(report=lambda: {})
    assert lp2.summary()["aside"] == {}, "a bf16 run: the key is there and empty"


class _Box:
    """CPU stubs for the streams, graphs, pools and other helpers that `_capture` uses."""

    def __init__(self, G, monkeypatch, lp, *, body_out="finite", replay="reads"):
        self.G, self.lp, self.body_out, self.replay_word = G, lp, body_out, replay
        self.graphs = []
        self.acquired = []
        self.released = []
        self.body_calls = 0
        box = self
        sealed = G.GraphedDenoiseLoop.__mro__[1]

        def body(denoise_net, st, *a, **k):
            box.body_calls += 1
            if box.body_out == "nan":
                st["x_l"].fill_(float("nan"))
            else:
                st["x_l"].copy_(torch.full_like(st["x_l"], 2.0))
            return st["x_l"]

        monkeypatch.setattr(sealed, "_step_body", staticmethod(body))

        class Graph:
            def __init__(self):
                self.replays = 0
                box.graphs.append(self)

            def capture_begin(self, *a, **k):
                pass

            def capture_end(self):
                pass

            def replay(self):
                self.replays += 1
                st = box.lp._captured_st
                hoist = box.lp.biascache
                x = st["x_l"]
                if callable(box.replay_word):
                    return box.replay_word(st, hoist)
                if box.replay_word == "nan":
                    x.fill_(float("nan"))
                    return
                if box.replay_word == "stale":
                    x.copy_(torch.full_like(x, 2.0))
                    return
                if hoist is not None and hoist.poisoned:
                    x.copy_(torch.full_like(x, 50.0))
                    return
                # 0 * NaN is NaN, so a poisoned input makes the output non-finite.
                dep = sum(v.sum() * 0 for kk, v in st.items() if kk != "x_l")
                x.copy_(torch.full_like(x, 2.0) + dep)

        class Stream:
            def wait_stream(self, other):
                pass

        class Guard:
            def __init__(self, *a, **k):
                self.consumed = []

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class Census:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def report(self):
                return {"total": 0}

        monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
        monkeypatch.setattr(torch.cuda, "Stream", Stream)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: Stream())
        monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: 0)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(G, "capture_call", lambda g, fn, pool=None, stream=None: fn())
        monkeypatch.setattr(G, "_autocast_nocache", lambda: contextlib.nullcontext())
        monkeypatch.setattr(G, "RNGGuard", Guard)
        monkeypatch.setattr(G, "SyncCensus", Census)
        monkeypatch.setattr(G.POOLS, "acquire", lambda fam: box.acquired.append(fam) or "pool")
        monkeypatch.setattr(G.POOLS, "release", lambda fam: box.released.append(fam))
        orig_step_body = G.GraphedDenoiseLoop._step_body

        def noting_body(self_, denoise_net, st, *a, **k):
            self_._captured_st = st
            return orig_step_body(self_, denoise_net, st, *a, **k)

        monkeypatch.setattr(G.GraphedDenoiseLoop, "_step_body", noting_body)

    def capture(self, key=("v1", (1,), 5, 3054, 400, "torch.float32"), n_atom=3054):
        cond = {
            "input_feature_dict": {"ref_pos": torch.zeros(16, 3)},
            "s_inputs": torch.zeros(1, 400, 8),
            "s_trunk": torch.zeros(1, 400, 8),
            "z_trunk": None,
            "pair_z": None,
            "p_lm": None,
            "c_l": None,
        }
        x0 = torch.ones(1, 5, 16, 3)
        step0 = (torch.tensor(3.0), torch.tensor(0.5), torch.tensor(-0.1))
        draw0 = (torch.zeros(1, 5, 1, 3, 3), torch.zeros(1, 5, 1, 3), torch.zeros(1, 5, 16, 3))
        return self.lp._capture(
            key, object(), cond, x0, torch.float32, (1,), 5, n_atom, step0, draw0, True, 1.003, 1.5, None, False, True
        )


def _live_loop(G, *, hoist=True, pool="shared", switch_off=False):
    lp = _loop(G, hoist=hoist, pool=pool)
    lp.rng_guard = True
    lp.sync_audit = True
    lp.max_pool_bytes = 0
    lp.max_tokens = 0
    lp.evict_empty_cache = False
    lp.teacher_forced_steps = ()
    lp.biascache_verify_steps = ()
    lp.nan_check_steps = ()
    lp.traj = None
    lp.teacher_forced = []
    lp.disable_capture = switch_off
    lp.ec_guard = types.SimpleNamespace(flush_if_safe=lambda: None, report=lambda: {})
    return lp


def _sampler_lines(capsys):
    return [l for l in capsys.readouterr().err.splitlines() if l.startswith("[infopt_graphs] SAMPLER ")]


def test_capture_of_a_nonfinite_warmup_captures_nothing_and_steps_aside_at_the_warmup(G, monkeypatch, capsys):
    from infopt_graphs.protenix import sampler_prep as sp

    lp = _live_loop(G)
    box = _Box(G, monkeypatch, lp, body_out="nan")
    ent = box.capture()
    assert (
        ent["graph"] is None
        and ent["aside"] == "nonfinite_probe"
        and ent["unsupported"].startswith("aside=nonfinite_probe (warmup): ")
    )
    assert "x_l non-finite after the eager warm-up step" in ent["unsupported"] and "warmup_s" in ent and "audit" in ent
    assert box.graphs == [] and box.acquired == [] and box.released == [] and box.body_calls == 1, (
        "one eager warm-up step, no capture, no pool"
    )
    assert (
        lp.stats["captures"] == 0
        and lp.stats["aside"] == {"nonfinite_probe": 1}
        and lp.stats["poison"] == []
        and sp.poison_status() == "not-run"
    )
    assert [e["event"] for e in lp.stats["events"]] == ["sampler_aside"] and lp.stats["events"][0]["stage"] == "warmup"
    assert (
        lp.entries[ent["key"]] is ent and lp.order == [ent["key"]] and lp._probe is None and lp.disable_capture is False
    ), "the switch itself is untouched"
    lines = _sampler_lines(capsys)
    assert lines == [lines[0]] and lines[0].startswith(
        "[infopt_graphs] SAMPLER route=eager reason=nonfinite_probe stage=warmup N_token=400 N_atom=3054 "
        "aside=nonfinite_probe:1 ("
    )
    assert lines[0].endswith("[x_l non-finite after the eager warm-up step]") and "FAILED" not in lines[0]


def test_capture_whose_graph_reads_the_buffers_is_kept_as_before(G, monkeypatch, capsys):
    from infopt_graphs.protenix import sampler_prep as sp

    lp = _live_loop(G)
    box = _Box(G, monkeypatch, lp, body_out="finite", replay="reads")
    ent = box.capture()
    assert ent["graph"] is box.graphs[0] and not ent.get("unsupported") and "aside" not in ent
    assert (
        lp.stats["captures"] == 1
        and lp.stats["aside"] == {}
        and [e["event"] for e in lp.stats["events"]] == ["sampler_captured"]
    )
    assert (
        [r["verdict"] for r in lp.stats["poison"]] == ["ok", "ok"]
        and sp.poison_status().startswith("ok")
        and lp._poison_decided() is True
    )
    assert (
        box.acquired == ["protenix_sampler"]
        and box.released == []
        and torch.equal(ent["st"]["x_l"], torch.full((1, 5, 16, 3), 2.0))
    ), "x_l == x_1 after the probes"
    assert _sampler_lines(capsys) == []
    lp.teacher_forced = []
    assert lp.summary()["aside"] == {}


def test_capture_whose_graph_fails_the_selftest_steps_aside_loudly_and_no_later_signature_is_captured(
    G, monkeypatch, capsys
):
    from infopt_graphs.protenix import sampler_prep as sp

    lp = _live_loop(G)
    box = _Box(G, monkeypatch, lp, body_out="finite", replay="stale")
    ent = box.capture()
    assert (
        ent["graph"] is None
        and ent["aside"] == "poison_mismatch"
        and ent["unsupported"].startswith("aside=poison_mismatch (selftest): ")
    )
    assert len(box.graphs) == 2 and box.acquired == ["protenix_sampler"] and box.released == ["protenix_sampler"], (
        "captured, judged, dropped, share released"
    )
    assert (
        lp.stats["captures"] == 0
        and lp._poison_failed is True
        and sp.poison_status() == "failed"
        and lp.stats["aside"] == {"poison_mismatch": 1}
    )
    assert [r["verdict"] for r in lp.stats["poison"]] == ["failed"] and "poison_classes" not in ent, (
        "the per-class probe runs only on a graph that passed the magnitude probe"
    )
    assert [e["event"] for e in lp.stats["events"]] == ["sampler_aside"] and torch.equal(
        ent["st"]["x_l"], torch.full((1, 5, 16, 3), 2.0)
    )
    out = capsys.readouterr()
    l1 = [l for l in out.err.splitlines() if l.startswith("[infopt_graphs] SAMPLER ")]
    assert len(l1) == 1 and l1[0].startswith(
        "[infopt_graphs] SAMPLER route=eager reason=poison_mismatch stage=selftest N_token=400 N_atom=3054 "
        "aside=poison_mismatch:1 (poison test FAILED: "
    )
    assert "poison per-class probe" not in out.out
    key2 = ("v1", (1,), 5, 6000, 800, "torch.float32")
    ent2 = box.capture(key=key2, n_atom=6000)
    assert (
        ent2["graph"] is None
        and ent2["unsupported"].startswith("aside=poison_mismatch (earlier_verdict): ")
        and len(box.graphs) == 2
    )
    assert lp.stats["aside"] == {"poison_mismatch": 2} and lp.order == [ent["key"], key2] and lp.stats["captures"] == 0
    l2 = _sampler_lines(capsys)
    assert len(l2) == 1 and " stage=earlier_verdict N_token=800 N_atom=6000 aside=poison_mismatch:2 " in l2[0]


def test_capture_with_a_nonfinite_selftest_steps_aside_and_keeps_the_test_armed_for_the_next_signature(
    G, monkeypatch, capsys
):
    from infopt_graphs.protenix import sampler_prep as sp

    lp = _live_loop(G)
    box = _Box(G, monkeypatch, lp, body_out="finite", replay="nan")
    ent = box.capture()
    assert (
        ent["graph"] is None
        and ent["unsupported"].startswith("aside=nonfinite_probe (selftest): ")
        and lp.stats["aside"] == {"nonfinite_probe": 1}
    )
    assert (
        [r["verdict"] for r in lp.stats["poison"]] == ["nonfinite"]
        and lp._poison_decided() is False
        and sp.poison_status() == "not-run"
    )
    assert (
        lp.biascache.calls.count(("poison", 8.0)) == 0
        and box.released == ["protenix_sampler"]
        and lp.stats["captures"] == 0
    )
    assert _sampler_lines(capsys)[0].startswith(
        "[infopt_graphs] SAMPLER route=eager reason=nonfinite_probe stage=selftest N_token=400 N_atom=3054 "
        "aside=nonfinite_probe:1 ("
    )
    box.replay_word = "reads"
    skipped0 = sp.STATS["poison_skipped"]
    key2 = ("v1", (1,), 5, 6000, 800, "torch.float32")
    ent2 = box.capture(key=key2, n_atom=6000)
    assert (
        ent2["graph"] is box.graphs[-2]
        and not ent2.get("unsupported")
        and lp.stats["captures"] == 1
        and sp.STATS["poison_skipped"] == skipped0
    )
    assert (
        [r["verdict"] for r in lp.stats["poison"]] == ["nonfinite", "ok", "ok"]
        and sp.poison_status().startswith("ok")
        and lp.stats["aside"] == {"nonfinite_probe": 1}
    )
    assert _sampler_lines(capsys) == []


def test_the_vendored_capture_switch_is_not_an_aside(G, monkeypatch, capsys):
    lp = _live_loop(G, switch_off=True)
    box = _Box(G, monkeypatch, lp, body_out="finite")
    ent = box.capture()
    assert (
        ent["graph"] is None
        and ent["unsupported"] == "capture disabled (INFOPT_GRAPHS_SAMPLER_CAPTURE=0)"
        and "aside" not in ent
    )
    assert (
        lp.stats["aside"] == {}
        and [e["event"] for e in lp.stats["events"]] == ["sampler_capture_disabled"]
        and box.graphs == []
    )
    assert _sampler_lines(capsys) == [] and lp.disable_capture is True


def test_rng_guard_refusal_comes_first_and_is_not_an_aside(G, monkeypatch, capsys):
    lp = _live_loop(G)
    box = _Box(G, monkeypatch, lp, body_out="nan")

    class Consumed:
        def __init__(self, *a, **k):
            self.consumed = ["torch.cuda"]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(G, "RNGGuard", Consumed)
    ent = box.capture()
    assert (
        ent["unsupported"].startswith("RNGGuard: step body consumed RNG")
        and lp.stats["aside"] == {}
        and _sampler_lines(capsys) == []
    )


def test_stack_apply_arms_the_aside_with_the_sampler_hook():
    src = open(stack.__file__, encoding="utf-8").read()
    i = src.index('applied.append("SAMPLER:hook")')
    block = src[i : i + 400]
    assert (
        'detail["sampler_poison_aside"] = _poison_aside.install()' in block
        and "from . import sampler_poison_aside as _poison_aside" in src
    )
    assert "SAMPLER_ASIDE" not in src, "no activation marker: the loop names an aside when one happens"


PREP = stack.SAMPLER_PREP_PARTS


def _record(aside=None, prep_poison="not-run", eager_steps=199):
    sampler = {
        "captures": 0,
        "replays": 0,
        "warmup_steps": 1,
        "eager_steps": eager_steps,
        "entries": 1,
        "bypass": 0,
        "evictions": 0,
        "poison": [],
        "aside": dict(aside if aside is not None else {"nonfinite_probe": 1}),
    }
    return {
        "requested": True,
        "installed": True,
        "det": False,
        "why": None,
        "graph": True,
        "hoist": True,
        "max_tokens": 1536,
        "sampler": sampler,
        "prep": PREP,
        "reach": "on(floor=1536; routes by fpf_clisampler.policy)",
        "prep_poison": prep_poison,
        "prep_stats": {
            "key_shape_miss": 1,
            "key_value_miss": 0,
            "pool_chained": 0,
            "pool_renewed": 0,
            "poison_skipped": 0,
            "rot_ring_waits": 0,
        },
        "policy": {
            "words": "admit=memory release=reach hoist_eager=1",
            "verdicts": {"graph": 1, "hoist_eager": 0, "stock": 0},
            "releases": 0,
            "admit_misses": 0,
        },
    }


def test_reconcile_records_the_nonfinite_aside_by_design_and_keeps_the_failed_verdict_a_fallback():
    rep = {
        "mode": "fast",
        "active": True,
        "levers_applied": ["sampler_graph", "sampler_prep", "sampler_reach", "sampler_admit", "t1_fused_transition"],
        "levers_fallback": [],
        "fallback_reasons": {},
    }
    r = stack.reconcile(dict(rep), {"clisampler": _record()})
    assert r["partial"] is False and r["levers_fallback"] == [] and r["reconciled"]["moves"] == {}
    assert r["asides"] == {"sampler_graph": {"nonfinite_probe": 1}} and r["gates"]["clisampler"]["sampler"][
        "aside"
    ] == {"nonfinite_probe": 1}
    assert r["gates"]["clisampler"]["prep_poison"] == "not-run"
    r = stack.reconcile(dict(rep), {"clisampler": _record(aside={})})
    assert "asides" not in r and r["partial"] is False
    r = stack.reconcile(dict(rep), {"clisampler": _record(aside={"poison_mismatch": 1}, prep_poison="failed")})
    assert (
        r["partial"] is True
        and r["levers_fallback"] == ["sampler_prep"]
        and r["reconciled"]["moves"] == {"sampler_prep": "applied -> fallback"}
    )
    assert (
        r["asides"] == {"sampler_graph": {"poison_mismatch": 1}}
        and "prep_poison=failed" in r["fallback_reasons"]["sampler_prep"]
    )


@pytest.mark.parametrize("mode", ["exact", "fast", "big"])
def test_verdict_replay_of_an_fp16_run_exits_0_with_partial_false(mode, monkeypatch, fake_stock, tmp_path, capsys):
    from protenix_opt import big

    applied = ["sampler_graph", "sampler_prep", "sampler_reach", "sampler_admit", "t1_fused_transition"]
    if mode == "big":
        monkeypatch.setattr(big, "_record", lambda: None)
        monkeypatch.setattr(big, "_STATE", dict(big._STATE, install_error=None, unit=None))
    stub = CoreStub(applied=applied)
    monkeypatch.setattr(cli, "activate", lambda core, m, dry_run=False, det_level=None: stub.enable(m))
    monkeypatch.setattr(cli, "check_mode", lambda core, m: m)
    monkeypatch.setattr(report, "register_exit_tally", lambda: True)
    monkeypatch.delenv("PTX_LEVER_REPORT", raising=False)
    m = types.ModuleType("fpf_clisampler.clisampler")
    m.report = lambda: _record()
    monkeypatch.setitem(sys.modules, "fpf_clisampler.clisampler", m)
    rc = cli.main(["pred", "--mode", mode, "--input", "x", "--out_dir", str(tmp_path / "o"), "--dtype", "fp16"])
    err = capsys.readouterr().err
    assert rc == 0, err[-3000:]
    assert fake_stock["pred"][-1]["dtype"] == "fp16", "the stock knob passes through verbatim"
    assert (
        f"[protenix-opt] FINAL mode={mode} n_gpu=1 sharding=none levers={','.join(applied)} fallbacks=none "
        "partial=false reconciled_with=clisampler" in err
    )
    assert "NOT ACTIVE" not in err and "[protenix-opt] OUTPUTS complete " in err
    prep_line = next(
        l for l in err.splitlines() if l.startswith("[protenix-opt] LEVER ") and l.endswith(" lever=sampler_prep")
    )
    assert f" parts={PREP} poison=not-run " in prep_line
    assert "poison=failed" not in err and "poison test FAILED" not in err and "prep_poison=failed" not in err


def test_verdict_replay_of_a_genuine_mismatch_exits_3_by_name(monkeypatch, fake_stock, tmp_path, capsys):
    stub = CoreStub(applied=["sampler_graph", "sampler_prep", "t1_fused_transition"])
    monkeypatch.setattr(cli, "activate", lambda core, m, dry_run=False, det_level=None: stub.enable(m))
    monkeypatch.setattr(cli, "check_mode", lambda core, m: m)
    monkeypatch.setattr(report, "register_exit_tally", lambda: True)
    monkeypatch.delenv("PTX_LEVER_REPORT", raising=False)
    m = types.ModuleType("fpf_clisampler.clisampler")
    m.report = lambda: _record(aside={"poison_mismatch": 1}, prep_poison="failed")
    monkeypatch.setitem(sys.modules, "fpf_clisampler.clisampler", m)
    rc = cli.main(["pred", "--mode", "fast", "--input", "x", "--out_dir", str(tmp_path / "o")])
    err = capsys.readouterr().err
    assert rc == cli.EXIT_NOT_ACTIVE == 3, err[-3000:]
    assert (
        "[protenix-opt] FINAL mode=fast n_gpu=1 sharding=none levers=sampler_graph,t1_fused_transition "
        "fallbacks=sampler_prep partial=true" in err
    )
    assert "prep_poison=failed" in err and "[protenix-opt] OUTPUTS complete " in err
