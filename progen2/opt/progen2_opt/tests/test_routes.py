"""Tests for the `sample` and `score` commands and the Python API, using stub kits on CPU."""

import inspect
import json
import re
import types

import pytest

from progen2_opt import api, cli, generate, report, stack
from progen2_opt import score as _score

PLANNED = ["oneread_mmap", "sampler_exact", "resident_rotary", "static_kv"]


def _active(monkeypatch, tmp_path, route):
    """Stub `stack.activate` to report exact mode active, and return the report."""
    rep = {
        "active": True,
        "mode": "exact",
        "variant": "small",
        "route": route,
        "kit_line": "sample=serving:sampling_pipeline",
        "logged": True,
        "optimizations": {"sample": list(PLANNED), "score": ["rotary_tables"]},
        "gpu": {"name": "stub"},
        "card_class": "h100",
        "package_home": stack.package_home(),
        "kit_dirs": {"serving": stack.kit_dir("serving"), "scoring": stack.kit_dir("scoring")},
    }
    monkeypatch.setattr(stack, "activate", lambda mode, variant=None, **kw: dict(rep))
    monkeypatch.setattr(stack, "pins", lambda: {})
    monkeypatch.setattr(stack, "workdir", lambda variant, create=True: str(tmp_path))
    monkeypatch.setattr(stack, "stock_dir", lambda: str(tmp_path))
    return rep


class _OutOfMemory(RuntimeError):
    def __init__(self, row):
        super().__init__(row["error"])
        self.row = row


_OutOfMemory.__name__ = "OutOfMemory"


class _FakeHandle:
    def __init__(self, log, levers, max_length, oom_batches=()):
        self.log, self.levers, self.load_s = log, tuple(levers), 1.5
        self.kit = types.SimpleNamespace(S=types.SimpleNamespace(max_slots=256 if max_length <= 256 else 512))
        self.held, self.oom_batches, self.units = [], set(oom_batches), 0

    def hold(self, shapes):
        self.log.append(("hold", [tuple(s) for s in shapes]))
        for B, L in shapes:
            if B not in self.held and B not in self.oom_batches:
                self.held.append(B)
        return {"allocated": list(self.held), "not_allocated": [], "held": list(self.held)}

    def held_batches(self):
        return sorted(self.held)

    def unit(self, context, max_length, num_samples, rng_seed, t, p, rng_deterministic=True):
        self.log.append(("unit", context, max_length, num_samples, rng_seed, t, p, rng_deterministic))
        if num_samples in self.oom_batches:
            raise _OutOfMemory(
                {
                    "error": (
                        f"OUT OF MEMORY with num_samples={num_samples} and max_length={max_length}: the key/value "
                        f"cache for {num_samples} samples does not fit; the call was not retried"
                    ),
                    "oom": True,
                }
            )
        self.units += 1
        block = f"{context}\n" + "".join(f"\n{i}\n{context}SEQ{rng_seed}\n" for i in range(num_samples)) + "done.\n"
        return {
            "block": block,
            "ids": [[1, 2]],
            "record": {"unit_s": 0.01, "sampler": {"tokens_sha256": "ab" * 32, "shadow_calls": 1, "sampler": "exact"}},
        }

    def peak_gib(self):
        return 12.345, 13.5

    def close(self):
        self.log.append(("close",))
        return {}


def _fake_kit(monkeypatch, log, levers=PLANNED, oom_batches=(), load_raises=None):
    """Replace the kit and upstream modules with stubs, and record kit calls in `log`."""

    def load(stock, up, workdir, **kw):
        log.append(("load", up, kw))
        if load_raises is not None:
            raise load_raises
        return _FakeHandle(log, levers, kw["max_length"], oom_batches)

    kit = types.SimpleNamespace(load=load, OutOfMemory=_OutOfMemory, AUTO_LEVERS=("oneread_mmap", "sampler_exact"))
    monkeypatch.setattr(generate, "kit_module", lambda: kit)
    monkeypatch.setattr(generate, "stock_module", lambda wd: types.SimpleNamespace(__name__="sample"))
    return kit


def _run(cap, argv):
    rc = cli.main(argv)
    out = cap.readouterr()
    return rc, out.err, out.out


def test_sample_single_call_prints_the_block_and_writes_nothing(tmp_path, monkeypatch, capsys):
    _active(monkeypatch, tmp_path, "sample")
    log = []
    _fake_kit(monkeypatch, log)
    monkeypatch.chdir(tmp_path)
    rc, err, out = _run(
        capsys,
        [
            "sample", "--model", "progen2-small", "--context", "1MK", "--num-samples", "2", "--max-length", "64",
            "--rng-seed", "7", "--t", "0.5", "--fp16", "false", "--rng-deterministic", "false",
        ],
    )
    assert rc == 0, err
    assert out == "1MK\n\n0\n1MKSEQ7\n\n1\n1MKSEQ7\ndone.\n"
    assert [e[0] for e in log] == ["load", "hold", "unit"]
    assert log[0][1] == "progen2-small" and log[0][2] == {
        "fp16": False,
        "device": "cuda:0",
        "rng_seed": 42,
        "rng_deterministic": False,
        "max_length": 64,
        "sanity": True,
    }
    assert log[1][1] == [(2, 64)] and log[2] == ("unit", "1MK", 64, 2, 7, 0.5, 0.95, False)
    lines = err.splitlines()
    active = (
        "[progen2-opt] ACTIVE mode=exact variant=small route=sample "
        f"kit=opt/serving/sampling_pipeline on={','.join(PLANNED)}"
    )
    assert active in lines, err
    i = lines.index(active)
    assert lines[i + 1] == "[progen2-opt] load variant=small t=1.50s slots=2 max_length=256" and re.match(
        r"^\[progen2-opt\] ready variant=small t=[0-9]+\.[0-9]{2}s$", lines[i + 2]
    ), lines
    assert lines[i + 3].startswith("[progen2-opt] item item0000 ") and "FAILED" not in lines[i + 3]
    assert lines[i + 4].startswith("[progen2-opt] PEAK item=item0000 alloc_gib=12.35 reserved_gib=13.50 pid=")
    assert sorted(p.name for p in tmp_path.iterdir()) == [], "a single call writes nothing"


def test_sample_job_is_one_load_with_its_batch_sizes_held_and_a_named_item_failure(tmp_path, monkeypatch, capsys):
    _active(monkeypatch, tmp_path, "sample")
    log = []
    _fake_kit(monkeypatch, log, oom_batches={16})
    items = tmp_path / "items.jsonl"
    items.write_text(
        '{"item_id": "a", "context": "1M2", "max_length": 128}\n'
        '{"item_id": "b", "context": "1MK2", "num_samples": 16, "rng_seed": 7}\n'
        '{"item_id": "c", "context": "1MKV2", "max_length": 512}\n'
    )
    rc, err, out = _run(
        capsys, ["sample", "--model", "progen2-small", "--input", str(items), "--out_dir", str(tmp_path / "o")]
    )
    assert rc == cli.EXIT_FAIL and out == "", err
    assert [e[0] for e in log] == ["load", "hold", "unit", "unit", "unit"]
    assert log[0][2]["max_length"] == 512
    assert log[1][1] == [(1, 128), (16, 256), (1, 512)]
    o = tmp_path / "o" / "items"
    assert (
        sorted(p.name for p in o.iterdir()) == ["a", "c"]
        and (o / "a" / "block.txt").read_text() == "1M2\n\n0\n1M2SEQ42\ndone.\n"
    )
    assert sorted(p.name for p in (o / "a").iterdir()) == ["block.txt"]
    lines = err.splitlines()
    failed = [l for l in lines if l.startswith("[progen2-opt] item b ")]
    assert (
        len(failed) == 1
        and " FAILED OUT OF MEMORY with num_samples=16 and max_length=256: " in failed[0]
        and "the call was not retried" in failed[0]
    ), failed
    assert any(l.startswith("[progen2-opt] load variant=small t=1.50s slots=1 max_length=512") for l in lines), lines
    assert sum(l.startswith("[progen2-opt] PEAK item=") for l in lines) == 2


def test_sample_refuses_by_name_when_the_load_did_not_install_a_lever(tmp_path, monkeypatch, capsys):
    _active(monkeypatch, tmp_path, "sample")
    log = []
    _fake_kit(monkeypatch, log, levers=["oneread_mmap", "sampler_exact"])
    rc, err, out = _run(capsys, ["sample", "--model", "progen2-small"])
    assert rc == cli.EXIT_NOT_ACTIVE and out == "", err
    assert (
        "[progen2-opt] NOT ACTIVE: resident_rotary cannot run: it was not set up when the model loaded; "
        "static_kv cannot run: it was not set up when the model loaded. Nothing was generated (mode=exact "
        "variant=small route=sample); " + report.REFUSED_ESCAPE in err.splitlines()
    )
    assert (
        "ACTIVE mode=" not in err.replace("NOT ACTIVE", "")
        and "[progen2-opt] load " not in err
        and [e[0] for e in log] == ["load", "close"]
    )


def test_a_load_that_runs_out_of_memory_is_named_and_exits_1(tmp_path, monkeypatch, capsys):
    _active(monkeypatch, tmp_path, "sample")
    log = []
    _fake_kit(
        monkeypatch,
        log,
        load_raises=_OutOfMemory(
            {
                "error": (
                    "OUT OF MEMORY with num_samples=64 and max_length=512, while allocating the key/value cache: "
                    "CUDA out of memory; the call was not retried"
                ),
                "oom": True,
            }
        ),
    )
    rc, err, out = _run(capsys, ["sample", "--model", "progen2-small"])
    assert (
        rc == cli.EXIT_FAIL
        and out == ""
        and "[progen2-opt] sample FAILED: OutOfMemory: OUT OF MEMORY with num_samples=64 and max_length=512, while "
        "allocating the key/value cache"
        in err
    ), err
    _fake_kit(monkeypatch, log, load_raises=KeyError("boom"))
    with pytest.raises(KeyError):
        cli.main(["sample", "--model", "progen2-small"])
    assert "[progen2-opt] sample FAILED: KeyError: 'boom'" in capsys.readouterr().err


def test_refused_activation_generates_nothing(tmp_path, monkeypatch, capsys):
    log = []
    _fake_kit(monkeypatch, log)
    monkeypatch.setattr(
        stack,
        "activate",
        lambda mode, variant=None, **kw: {
            "active": False,
            "mode": "exact",
            "variant": "small",
            "reason": "the original ProGen2 files are modified or missing (sample.py: 00000000 != 6451430c)",
            "logged": True,
        },
    )
    rc, err, out = _run(capsys, ["sample", "--model", "progen2-small", "--mode", "exact"])
    assert rc == cli.EXIT_NOT_ACTIVE and out == "" and log == []
    seen = {}
    monkeypatch.setattr(
        stack,
        "activate",
        lambda mode, variant=None, **kw: (
            seen.update(kw),
            {
                "active": False,
                "mode": "exact",
                "variant": "small",
                "reason": stack.DEVICE_CPU_REFUSAL.format(device="cpu"),
                "escape": stack.CPU_ESCAPE,
                "logged": True,
            },
        )[1],
    )
    rc, err, out = _run(capsys, ["sample", "--model", "progen2-small", "--device", "cpu"])
    assert rc == cli.EXIT_NOT_ACTIVE and seen["device"] == "cpu" and seen["outside_defaults"] == [] and log == []


def test_score_counted_path_contradiction_is_partial_and_kit_refused_is_3_by_name(tmp_path, monkeypatch, capsys):
    _active(monkeypatch, tmp_path, "score")
    seen = []

    def fake_run_items(units, variant, rep, emit, **kw):
        seen.append(kw)
        for it in units:
            emit(it, "ll_sum=-1.0\nll_mean=-0.5\n")
        return {
            "n_items": len(units),
            "n_complete": len(units),
            "rc": 0,
            "partial": ["internal error: unexpected number of forward passes"],
            "on": ["rotary_tables"],
            "notes": [],
        }

    monkeypatch.setattr(_score, "run_items", fake_run_items)
    rc, err, out = _run(
        capsys,
        [
            "score", "--model", "progen2-small", "--mode", "exact", "--context", "1MKV2", "--fp16", "false",
            "--rng-deterministic", "False", "--sanity", "true",
        ],
    )
    assert rc == cli.EXIT_NOT_ACTIVE and out == "ll_sum=-1.0\nll_mean=-0.5\n"
    assert seen[-1] == {"seed": 42, "fp16": False, "device": "cuda:0", "rng_deterministic": False, "sanity": True}
    assert (
        "[progen2-opt] NOT ACTIVE: a self-check failed (partial activation): internal error: unexpected "
        "number of forward passes; the results were kept, but may differ from the original's (mode=exact "
        "variant=small route=score)" in err
    )

    class KitRefused(RuntimeError):
        pass

    monkeypatch.setattr(
        _score,
        "run_items",
        lambda *a, **k: (_ for _ in ()).throw(KitRefused("cannot run ew:gelu: libew_progen2.so failed to load")),
    )
    rc, err, out = _run(capsys, ["score", "--model", "progen2-small", "--mode", "exact", "--context", "1MKV2"])
    assert (
        rc == cli.EXIT_NOT_ACTIVE and "[progen2-opt] NOT ACTIVE: the optimized code stopped: cannot run ew:gelu" in err
    ), err


def test_the_programmatic_surface_is_the_routes_own_functions():
    assert (
        api.sample is generate.sample
        and api.score is _score.score
        and api.__all__ == ["load", "sample", "score", "close", "Sampled", "Scored"]
    )
    p = inspect.signature(api.sample).parameters
    assert list(p) == ["h", "context", "max_length", "num_samples", "rng_seed", "t", "p", "rng_deterministic"]
    assert (
        p["context"].default,
        p["max_length"].default,
        p["num_samples"].default,
        p["rng_seed"].default,
        p["t"].default,
        p["p"].default,
        p["rng_deterministic"].default,
    ) == ("1", 256, 1, None, 0.2, 0.95, True)
    q = inspect.signature(api.load).parameters
    assert list(q)[:6] == ["model", "route", "fp16", "device", "rng_seed", "rng_deterministic"] and (
        q["route"].default,
        q["fp16"].default,
        q["device"].default,
    ) == ("sample", True, "cuda:0")
    g = inspect.signature(generate.load).parameters
    assert "shapes" in g and "max_length" in g and g["rng_seed"].default == 42 and "expect" not in g
    assert (
        list(inspect.signature(_score.score).parameters) == ["h", "context", "item_id"]
        and "sanity" in inspect.signature(_score.load).parameters
    )
    with pytest.raises(ValueError, match=r"unknown route 'other' \(choose from sample, score\)"):
        api.load("progen2-small", route="other")
    r = generate.Sampled("1\n\n0\nMK\ndone.\n", [[3, 4]], {"unit_s": 0.1})
    assert (r.block, r.ids, r.record) == ("1\n\n0\nMK\ndone.\n", [[3, 4]], {"unit_s": 0.1})
    assert (
        generate.OUT_OF_MEMORY == "OutOfMemory"
        and generate.outside_defaults(True, True, "cuda:0") == []
        and generate.outside_defaults(False, False, "cuda:1")
        == ["fp16=false", "rng_deterministic=false", "device=cuda:1"]
    )
