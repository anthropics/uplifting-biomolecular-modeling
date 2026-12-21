"""Tests for the trimul native kernel check: bounded device memory and cached results."""

import json
import os

import pytest

from opt_core.kernels.trimul import native as NV


def _vectors():
    try:
        return NV.vectors_module()
    except NV.Unavailable as e:
        pytest.skip("payload module not importable: %s" % e)


CASES = [
    {
        "id": "a",
        "c_z": 128,
        "c_hidden": 128,
        "n": 67,
        "batch": 1,
        "direction": "outgoing",
        "form": "bf16",
        "residual": True,
        "mask": "tail3",
        "variant": "fast",
    },
    {
        "id": "b",
        "c_z": 64,
        "c_hidden": 128,
        "n": 45,
        "batch": 1,
        "direction": "incoming",
        "form": "f32z",
        "residual": False,
        "mask": "none",
        "variant": "fast",
    },
    {
        "id": "c",
        "c_z": 32,
        "c_hidden": 64,
        "n": 21,
        "batch": 2,
        "direction": "outgoing",
        "form": "bf16",
        "residual": True,
        "mask": "tail3",
        "variant": "exact",
    },
    {
        "id": "d",
        "c_z": 384,
        "c_hidden": 64,
        "n": 19,
        "batch": 1,
        "direction": "outgoing",
        "form": "f32z",
        "residual": True,
        "mask": "tail3",
        "variant": "fast",
    },
]


def test_chunked_closed_form_inputs_are_byte_identical_and_slab_bounded(monkeypatch):
    torch = pytest.importorskip("torch")
    V = _vectors()
    chunk = 64 * 1024
    gen = NV.chunked_closed_form_inputs(V, chunk_bytes=chunk)
    monkeypatch.setitem(NV._GATE_MEM, "max_slab_bytes", 0)
    for case in CASES:
        for salt in (0, 2):
            z0, m0, w0 = V.closed_form_inputs(case, "cpu", weight_salt=salt)
            z1, m1, w1 = gen(case, "cpu", weight_salt=salt)
            assert z0.dtype == z1.dtype and z0.shape == z1.shape and torch.equal(z0, z1), case["id"]
            assert (m0 is None and m1 is None) or torch.equal(m0, m1)
            assert set(w0) == set(w1) and all(w0[k].dtype == w1[k].dtype and torch.equal(w0[k], w1[k]) for k in w0)
            assert V.input_digests(z0, m0, w0) == V.input_digests(z1, m1, w1)
    n_max = max(c["n"] * c["c_z"] for c in CASES)
    assert NV.gate_memory_stats()["max_slab_bytes"] <= max(chunk // 4, 8 * n_max) + 8 * n_max
    big = {
        "id": "big",
        "c_z": 384,
        "c_hidden": 384,
        "n": 403,
        "batch": 1,
        "direction": "outgoing",
        "form": "bf16",
        "residual": True,
        "mask": "tail3",
        "variant": "fast",
    }
    rows = max(1, NV.GATE_CHUNK_BYTES // (big["n"] * big["c_z"] * 8 * 4))
    assert rows * big["n"] * big["c_z"] * 8 <= NV.GATE_CHUNK_BYTES // 4 < 3 * big["n"] ** 2 * big["c_z"] * 8


class _FakeFace(object):
    class Refusal(Exception):
        def __init__(self, kind, detail=""):
            Exception.__init__(self, kind)
            self.kind = kind
            self.detail = detail

    def __init__(self, V, cls):
        self.V = V
        self.cls = cls
        self.calls = []
        self.seen = {}
        self.__name__ = V.__name__.rsplit(".", 1)[0] + ".face"

    def check(self, device=None, gate=True, binding=None, cases="gate", verbose=False):
        self.calls.append({"gate": gate, "cases": cases})
        V = self.V
        self.seen["chunked_during_check"] = bool(getattr(V.closed_form_inputs, "_chunked", False))
        if gate:
            cache = {}
            served = []
            orig = self.seen.setdefault("orig_serve", None)
            for case in CASES[:3]:
                z, m, w = V.closed_form_inputs(case, "cpu")
                for rep in range(3):
                    NV_SERVE(V, self, case, z, m, w, cache)
                    cache[("ws", case["id"], rep)] = z
                    served.append((case["id"], len(cache)))
            self.seen["served"] = served
        return {"device_class": self.cls, "arch": "sm_90a", "status": "ok"}


def NV_SERVE(V, F, case, z, m, w, cache):
    return V._serve_case(F, case, z, m, w, cache)


def test_install_runs_the_gate_inside_the_memory_scope_and_holds_nothing_afterwards(monkeypatch):
    pytest.importorskip("torch")
    V = _vectors()
    cls = (NV.device_classes() or ["h100"])[0]
    fake = _FakeFace(V, cls)
    orig_cfi, orig_serve = V.closed_form_inputs, V._serve_case
    # Stub out `_serve_case`, which needs a GPU.
    monkeypatch.setattr(V, "_serve_case", lambda F, case, z, m, w, cache: ("served", case["id"]))
    monkeypatch.setattr(NV, "face", lambda: fake)
    monkeypatch.setitem(NV._STATE, "report", {})
    monkeypatch.setattr(NV, "stamp_facts", lambda *a, **kw: None)
    s0 = NV.gate_memory_stats()
    rep = NV.install(device=None, gate=True, force_gate=True)
    s1 = NV.gate_memory_stats()
    assert (
        fake.calls == [{"gate": True, "cases": "gate"}]
        and rep["gate_ran"] is True
        and rep["verdict_stamp"] == "disabled:no_device_facts"
    )
    assert fake.seen["chunked_during_check"] is True
    assert V.closed_form_inputs is orig_cfi and not getattr(V.closed_form_inputs, "_chunked", False)
    assert s1["scopes"] == s0["scopes"] + 1 and s1["released"] == s0["released"] + 1
    served = fake.seen["served"]
    assert s1["cache_evictions"] - s0["cache_evictions"] == 3 + 3
    assert [n for cid, n in served if cid == "a"] == [1, 2, 3] and [n for cid, n in served if cid == "c"] == [1, 2, 3]
    assert "gate_mem" in rep and rep["gate_mem"]["scopes"] == s1["scopes"]


def test_a_verification_stamp_for_this_stack_device_and_digest_skips_the_replay(monkeypatch, tmp_path):
    """Check that a saved verification result for the same setup skips the self-test."""
    pytest.importorskip("torch")
    V = _vectors()
    cls = (NV.device_classes() or ["h100"])[0]
    facts = {
        "schema": NV.STAMP_SCHEMA,
        "sums_sha256": "ab" * 32,
        "pkg": "/x",
        "active_pkg": NV.ACTIVE_PKG,
        "payload_version": "9.9.9",
        "cc": "9.0",
        "device_name": "TEST H100",
        "driver_version": 1,
        "cuda_version": "13.0",
        "torch": "2.13.0",
        "binding": "auto",
        "cases": "gate",
        "python": "3.11",
    }
    monkeypatch.setattr(
        NV, "stamp_facts", lambda device=None, binding=None, cases="gate", digests=None: dict(facts, cases=str(cases))
    )
    monkeypatch.setattr(NV, "stamp_dirs", lambda: [("test", str(tmp_path))])
    monkeypatch.delenv(NV.STAMP_ENV, raising=False)
    monkeypatch.setattr(V, "_serve_case", lambda F, case, z, m, w, cache: ("served", case["id"]))
    fake = _FakeFace(V, cls)
    monkeypatch.setattr(NV, "face", lambda: fake)
    monkeypatch.setitem(NV._STATE, "report", {})
    rep1 = NV.install(device=None, gate=True)
    assert (
        fake.calls[-1]["gate"] is True
        and rep1["verdict_stamp"] == "written"
        and os.path.isfile(rep1["verdict_stamp_path"])
    )
    assert NV.install(device=None, gate=True) is rep1 and len(fake.calls) == 1
    NV._STATE["report"].clear()
    rep2 = NV.install(device=None, gate=True)
    assert fake.calls[-1]["gate"] is False and rep2["verdict_stamp"] == "hit" and rep2["gate_ran"] is False
    NV._STATE["report"].clear()
    monkeypatch.setattr(
        NV,
        "stamp_facts",
        lambda device=None, binding=None, cases="gate", digests=None: dict(
            facts, sums_sha256="cd" * 32, cases=str(cases)
        ),
    )
    rep3 = NV.install(device=None, gate=True)
    assert (
        fake.calls[-1]["gate"] is True
        and rep3["verdict_stamp"] == "written"
        and rep3["verdict_stamp_path"] != rep1["verdict_stamp_path"]
    )


def test_gate_peak_on_a_device_is_bounded_and_nothing_is_held_afterwards():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    resident = torch.empty(4 << 30, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    base_res = torch.cuda.memory_reserved()
    NV._STATE["report"].clear()
    rep = NV.install(gate=True, force_gate=True)
    peak = torch.cuda.max_memory_allocated() - base_alloc
    held = torch.cuda.memory_reserved() - base_res
    assert rep["gate_ran"] is True
    assert peak < (1280 << 20), peak
    assert held <= (64 << 20), held
    del resident


def test_stamp_directory_resolution_order_prefers_the_image_state_dir_and_uses_tmp_last(monkeypatch, tmp_path):
    state = tmp_path / "image_state"
    jit = tmp_path / "jit"
    xdg = tmp_path / "xdg"
    home = tmp_path / "home"
    for d in (state, jit, xdg, home):
        d.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    monkeypatch.setenv("MODEL_OPT_JIT_ROOT", str(jit))
    monkeypatch.setenv("MODEL_OPT_STACK_KEY", "stackA")
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.setenv(NV.STAMP_ENV, str(state))
    assert NV.stamp_dirs() == [("env", os.path.join(str(state), "trimul_native"))] and NV.stamp_dir() == os.path.join(
        str(state), "trimul_native"
    )
    monkeypatch.setenv(NV.STAMP_ENV, "0")
    assert NV.stamp_dirs() == [] and NV.stamp_dir() is None
    monkeypatch.delenv(NV.STAMP_ENV, raising=False)
    kinds = [k for k, _d in NV.stamp_dirs()]
    assert kinds[0] == "triattn_root" and NV.stamp_dirs()[0][1] == os.path.join(str(jit), "stackA", "trimul_native"), (
        NV.stamp_dirs()
    )
    assert (
        kinds.index("xdg") < kinds.index("home")
        and kinds[-1] in ("tmp", "home")
        and (kinds[-1] == "tmp" or "tmp" not in kinds)
    )
    assert NV.stamp_dir() == os.path.join(str(jit), "stackA", "trimul_native")


def test_a_bake_with_OPT_CORE_VERDICT_DIR_ships_a_stamp_that_a_fresh_process_on_the_image_honours(
    monkeypatch, tmp_path
):
    pytest.importorskip("torch")
    V = _vectors()
    cls = (NV.device_classes() or ["h100"])[0]
    state = tmp_path / "opt_core_state"
    monkeypatch.setenv(NV.STAMP_ENV, str(state))
    facts = {
        "schema": NV.STAMP_SCHEMA,
        "sums_sha256": "ef" * 32,
        "pkg": "/img/opt_core",
        "active_pkg": NV.ACTIVE_PKG,
        "payload_version": "9.9.9",
        "cc": "9.0",
        "device_name": "TEST H100",
        "driver_version": 1,
        "cuda_version": "13.0",
        "torch": "2.13.0",
        "binding": "auto",
        "cases": "gate",
        "python": "3.11",
    }
    monkeypatch.setattr(
        NV, "stamp_facts", lambda device=None, binding=None, cases="gate", digests=None: dict(facts, cases=str(cases))
    )
    monkeypatch.setattr(V, "_serve_case", lambda F, case, z, m, w, cache: ("served", case["id"]))
    fake = _FakeFace(V, cls)
    monkeypatch.setattr(NV, "face", lambda: fake)
    monkeypatch.setitem(NV._STATE, "report", {})
    bake = NV.install(device=None, gate=True)
    assert (
        fake.calls[-1]["gate"] is True
        and bake["verdict_stamp"] == "written"
        and bake["verdict_stamp_dir_kind"] == "env"
    )
    assert bake["verdict_stamp_path"].startswith(os.path.join(str(state), "trimul_native") + os.sep) and os.path.isfile(
        bake["verdict_stamp_path"]
    )
    NV._STATE["report"].clear()
    run = NV.install(device=None, gate=True)
    assert (
        fake.calls[-1]["gate"] is False
        and run["verdict_stamp"] == "hit"
        and run["gate_ran"] is False
        and run["verdict_stamp_path"] == bake["verdict_stamp_path"]
    )
