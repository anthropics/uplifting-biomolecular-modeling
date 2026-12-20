"""GPU-free tests for the Flashzoi v1.25 kit."""

import ast
import numpy as np
import importlib
import inspect
import re
import os, sys
import tempfile

import pytest
import torch

v25 = importlib.import_module("flashzoi_engines.flashzoi.kits.v1_25")
W = importlib.import_module("flashzoi_engines.flashzoi.kits.v1_25._wrap")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_numerics_class_read_back_from_torch_switches(monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    torch.set_float32_matmul_precision("highest")
    d = W.read_numerics_class()
    assert d["class"] == "torch-default" and d["cudnn_allow_tf32"] and not d["matmul_allow_tf32"]
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    assert W.read_numerics_class()["class"] == "tf32-off"
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    assert W.read_numerics_class()["class"] == "tf32-on"
    with torch.autocast("cpu", dtype=torch.bfloat16):
        c = W.read_numerics_class()["class"]
    assert c.startswith("tf32-on") and "autocast" in c
    assert "match the original" in d["kit_decision"]


class _Runner:
    """Stub runner with the fields read by `compose_apply_line` and the graph dispatcher."""

    def __init__(self):
        self.arm = "v1.25"
        self.device_name = "NVIDIA H100 80GB HBM3"
        self.levers = frozenset({"graph", "pinned", "stage1", "sites", "precast"})
        self.numerics = {
            "class": "torch-default",
            "cudnn_allow_tf32": True,
            "matmul_allow_tf32": False,
            "float32_matmul_precision": "highest",
        }
        self.capture_s_by_batch = {}
        self.capture_refused = {}
        self.batch = 1
        self.capture = {}
        self.stack = None
        self.graph_keys = {}
        self.graph = None
        self._pkg = "flashzoi_engines.flashzoi.kits.v1_25"
        self.apply_s = {
            "pool_slots": 4,
            "pool_s": 0.0,
            "pool_lazy": True,
            "jit_cache": "stub",
            "warmup_total_s": 0.61,
            "patch_s": 0.3,
            "warmup_forward_s": 0.31,
            "warmup_batch": 1,
            "capture_s": 0.0,
            "flags_at_rest": "unchanged",
        }
        self.graphs = {}
        self.counts = {
            "graph_replays": 0,
            "eager_fused_calls": 0,
            "lazy_captures": 0,
            "stage1_calls": 0,
            "predict_calls": 0,
        }
        self.model = torch.nn.Module()
        self.model.human_head = torch.nn.Conv1d(8, 5, 1)
        self._graph_pool = None
        self._eager_fn = lambda xt: ("eager", int(xt.shape[0]))


class _FakeGraph:
    def __init__(self, b):
        self.x = torch.zeros((b, 4, 8))
        self.replays = 0

    def __call__(self, x):
        self.replays += 1
        return ("graph", int(x.shape[0]))


def test_the_documented_apply_signature():
    sig = inspect.signature(v25.KitRunner.__init__)
    assert list(sig.parameters) == ["self", "model", "levers", "device", "batch", "pool_size", "numerics"]
    assert (
        sig.parameters["numerics"].default == "tf32"
        and sig.parameters["batch"].default == 1
        and sig.parameters["pool_size"].default is None
    )


def test_apply_line_is_one_line_with_every_field():
    r = _Runner()
    line = W.compose_apply_line(r)
    assert "\n" not in line and line.startswith(
        "[flashzoi-opt] GPU NVIDIA H100 80GB HBM3 (architecture: tested) | precision: torch-default"
    )
    for field in (
        "optimizations: graph, pinned, precast, sites, stage1",
        "| activations: float16 |",
        "startup 0.61 s = setup 0.30 + warm-up (batch size 1) 0.31",
        "CUDA graphs: batch size 1 and up to two others | output buffers: 4",
        "up to 15 sequences at a time",
        "kernels: stub",
        "compile(): 0 calls",
        "PyTorch settings: unchanged",
        "predict_tracks: not optimized",
        "skipped: none",
    ):
        assert field in line, field
    r.capture_refused[8] = (
        "capture failed at batch size 8 (RuntimeError: x), so the same kernels run without a CUDA graph"
    )
    r.apply_s["warmup_skipped"] = "already done for model 1"
    line2 = W.compose_apply_line(r)
    assert (
        "graph for batch size 8: capture failed" in line2
        and "skipped: warm-up forward: already done for model 1" in line2
    )
    r.device_class = {"device_name": r.device_name, "pinned": False, "record": "/kit/class_records/a100.json"}
    assert "(architecture: listed in a100.json) | precision:" in W.compose_apply_line(r)


def test_dispatcher_captures_at_the_first_call_replays_after_rekeys_on_a_new_head_refused_stays_eager_and_oom_propagates(
    monkeypatch,
):
    r = _Runner()
    monkeypatch.setattr(W, "graph_cache_pins", lambda m: {})
    monkeypatch.setattr(W, "graph_pin_refs", lambda rr: None)
    calls = []

    def fake_capture(runner, fz, b, device):
        calls.append(b)
        runner.counts["stage1_calls"] += 4
        if b == 16:
            # OOM during capture propagates instead of falling back to eager.
            raise RuntimeError("CUDA out of memory (fake)")
        if b >= 8:
            raise RuntimeError("capture failed (fake, not a memory error)")
        return _FakeGraph(b)

    monkeypatch.setattr(W, "_capture_graph", fake_capture)
    d = W._GraphDispatch(r, fz=None, device="cpu")
    x1 = torch.zeros((1, 4, 8))
    assert d(x1) == ("graph", 1) and calls == [1] and r.counts["lazy_captures"] == 1 and r.counts["graph_replays"] == 1
    assert r.counts["stage1_calls"] == 0 and r.capture["stage1_calls"] == 4 and r.capture["captures"] == 1
    assert (
        d(x1) == ("graph", 1)
        and r.counts["graph_replays"] == 2
        and r.graph is r.graphs[1]
        and calls == [1]
        and r.counts["eager_fused_calls"] == 0
    )
    g_old = r.graphs[1]
    # set_track_subset installs a new head, so the old graph must not replay.
    r.model.human_head = torch.nn.Conv1d(8, 3, 1)
    assert (
        d(x1) == ("graph", 1)
        and calls == [1, 1]
        and r.graphs[1] is not g_old
        and r.counts["lazy_captures"] == 2
        and r.graph_keys[1] == W.graph_head_key(r.model)
    )
    assert d(x1) == ("graph", 1) and calls == [1, 1]
    x8 = torch.zeros((8, 4, 8))
    for _ in range(3):
        assert d(x8) == ("eager", 8)
    assert (
        calls == [1, 1, 8]
        and "capture failed at batch size 8" in r.capture_refused[8]
        and r.counts["eager_fused_calls"] == 3
    )
    x16 = torch.zeros((16, 4, 8))
    with pytest.raises(RuntimeError, match="out of memory"):
        d(x16)
    assert 16 not in r.capture_refused and 16 not in r.graphs and calls == [1, 1, 8, 16]
    st = d.status()
    assert (
        set(st) == {"graph_replays", "graph_shapes", "capture_s", "capture_refused"}
        and st["capture_refused"]
        and d.replays == r.graphs[1].replays
    )


def test_settings_and_first_call_capture():
    assert set(v25.PINS) == {
        "device_names", "device_classes", "act_dtype", "stage1", "stage1_order", "crop", "bias_fold", "head", "stack",
        "tower", "precast", "graph", "pinned_lease_pool", "stack_kwargs", "pre_stack",
    }
    assert "first call" in inspect.getsource(W._GraphDispatch).lower()


def test_every_documented_surface_is_served_nothing_refused():
    import types

    src = inspect.getsource(W)
    assert (
        "refuse_unsupported_surfaces" not in src
        and "REFUSED_SURFACES" not in src
        and "is not supported through the kit" not in src
    )
    seen = {}
    runner = types.SimpleNamespace(
        forward_any=lambda x, **kw: ("forward_any", kw),
        embs_after_crop=lambda x: ("embs", tuple(x.shape)),
        detach=lambda reason: seen.setdefault("detach", reason),
        close=lambda: {},
    )
    m = torch.nn.Module()
    m.human_head = torch.nn.Conv1d(8, 5, 1)
    served = W.serve_surfaces(m, runner)
    assert (
        served[:2] == ["forward", "get_embs_after_crop"] and "to() -> detach" in served and "half() -> detach" in served
    )
    x = torch.zeros((2, 4, 8))
    assert m(x, is_human=False, return_embeddings=True) == (
        "forward_any",
        {"is_human": False, "data_parallel_training": False, "return_embeddings": True},
    )
    assert m.get_embs_after_crop(x) == ("embs", (2, 4, 8)) and m._flashzoi_kit_runner is runner
    assert "set_track_subset" not in m.__dict__
    m.float()
    assert seen["detach"] == "model.float() was called"


def test_apply_items_from_bytes():
    src = ast.unparse(ast.parse(inspect.getsource(W))).replace("'", '"')
    assert "_PROCESS_WARMED" in src and "already done for model " in src
    assert (
        "def route_documented_helper" in src
        and "stock.__code__ = new_code" in src
        and 'self.apply_s["helper_route"]' in src
    )
    assert 'numerics: str="tf32"' in src
    assert v25.IMPORT_WALL["import_s"] > 0 and "jit_started_at" in v25.IMPORT_WALL
    assert "os.environ" not in re.sub(r'os\.environ(\.get\(|\[)"(TRITON_CACHE_DIR|MODEL_OPT_VERBOSE)"', "", src)


def test_class_record_resolves_from_the_kit_dir(tmp_path, monkeypatch):
    pins = {"device_names": ["NVIDIA H100 80GB HBM3"]}
    assert W.assert_device_class(pins, "NVIDIA H100 80GB HBM3")["pinned"] is True
    dc = W.assert_device_class(pins, "NVIDIA A100 80GB PCIe", (8, 0), 81920)
    assert dc["pinned"] is False and dc["record"].endswith("a100.json")
    src = inspect.getsource(W.assert_device_class)
    assert "class_records" in src and "os.environ" not in src


def test_helper_route_is_the_direct_landing_with_the_staging_fallback():
    from flashzoi_engines.flashzoi import predict_tracks_fast as PF

    sig = inspect.signature(PF.predict_tracks_fast)
    assert (
        list(sig.parameters) == ["models", "sequence_one_hot", "slices", "copy_threads", "host_order"]
        and sig.parameters["host_order"].default == "stock"
        and PF.HOST_ORDERS == ("stock", "C")
    )
    assert hasattr(PF, "LAST_CALL") and PF.DIRECT_POOL_KIND == "registered"
    src = open(os.path.join(HERE, "_wrap.py")).read()
    assert "return PF.predict_tracks_fast(models, sequence_one_hot, slices)" in src
    with pytest.raises(ValueError):
        PF.predict_tracks_fast([], torch.zeros(4, 8), slice(None), host_order="F")
    n = 7611
    kind, idx = PF._device_index([5, -1, 7000], n)
    assert kind == "gather" and list(idx) == [5, n - 1, 7000]
    assert (
        PF._device_index(slice(0, 89), n) == ("slice", slice(0, 89))
        and PF._device_index(3, n)[0] == "host"
        and PF._device_index(slice(None, None, -1), n)[0] == "host"
    )


def test_effective_flags_of_the_graph_lever():
    eff = W.effective_flags_from(
        {"graph"}, {"predict_calls": 2, "graph_replays": 0, "eager_fused_calls": 2}, {"graph": 1}, {"graph": 1}
    )
    assert eff["graph"] is True
    assert (
        W.effective_flags_from(
            {"graph"}, {"predict_calls": 2, "graph_replays": 0, "eager_fused_calls": 1}, {"graph": 1}, {"graph": 1}
        )["graph"]
        is False
    )


def test_batch_check_accepts_other_batches_under_the_dispatcher_and_refuses_empty():
    r = _Runner()
    r.graph = object()
    assert W._predict_tensor_checks(r, torch.zeros((3, 4, W.lane.SEQ_LEN), dtype=torch.float32))
    with pytest.raises(W.lane.PinDrift):
        W._predict_tensor_checks(r, torch.zeros((0, 4, W.lane.SEQ_LEN), dtype=torch.float32))
    with pytest.raises(W.lane.PinDrift):
        W._predict_tensor_checks(r, torch.zeros((1, 4, 10), dtype=torch.float32))


def test_no_flag_residue_is_read_back_and_refused(monkeypatch):
    snap = W.numerics_flags_snapshot()
    assert set(snap) == set(W.NUMERICS_FLAGS)
    W.assert_no_flag_residue(snap, "apply()")
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", not snap["cudnn_allow_tf32"])
    with pytest.raises(W.lane.PinDrift, match="settings changed unexpectedly"):
        W.assert_no_flag_residue(snap, "predict_tensor()")


def test_kit_bytes_write_no_global_numerics_flag_at_rest():
    import re

    for f in ("__init__.py",):
        src = open(os.path.join(HERE, f)).read()
        assert not re.search(r"torch\.backends\.[a-z.]*(allow_tf32|benchmark|deterministic)\s*=[^=]", src), f
        assert "set_float32_matmul_precision(" not in src and "use_deterministic_algorithms(" not in src, f
    src = open(os.path.join(HERE, "_wrap.py")).read()
    writes = [
        m.start() for m in re.finditer(r"torch\.backends\.[a-z.]*(allow_tf32|benchmark|deterministic)\s*=[^=]", src)
    ]
    assert not writes
    assert "set_float32_matmul_precision(" not in src and "use_deterministic_algorithms(" not in src
    fz = open(os.path.join(HERE, "fz_exact.py")).read()
    assert "set_det" not in fz and "allow_tf32 =" not in fz and "use_deterministic_algorithms" not in fz
    assert not re.search(r"^\s*set_det\(\)", fz, re.M)


def test_no_env_write_at_import(monkeypatch):
    src = open(os.path.join(HERE, "__init__.py")).read() + open(os.path.join(HERE, "_wrap.py")).read()
    import re

    assert not re.search(r"os\.environ\.setdefault\(\s*[\"']", src) and not re.search(
        r"os\.environ\[[\"'][A-Z_]+[\"']\]\s*=", src
    )
    r = _Runner()
    line = W.compose_apply_line(r)
    assert "activations: float16" in line


def test_per_call_flag_read_back_is_after_vs_before_the_call(monkeypatch):
    """Check that predict_tensor compares flags with a snapshot from the start of the call."""
    src = inspect.getsource(W)
    body = src[
        src.index("        def predict_tensor(self, xt):") : src.index(
            "        def ", src.index("        def predict_tensor(self, xt):") + 10
        )
    ]
    assert (
        "_flags_before = numerics_flags_snapshot()" in body
        and 'assert_no_flag_residue(_flags_before, "predict_tensor()")' in body
    )
    assert 'assert_no_flag_residue(self._flags_at_entry, "predict_tensor()")' not in body
    with torch.autocast("cpu", dtype=torch.bfloat16):
        snap = W.numerics_flags_snapshot()
        W.assert_no_flag_residue(snap, "inside a caller's autocast")


def test_every_lever_effective_on_the_pure_eager_path_no_capture_at_all():
    counts = {
        "predict_calls": 106,
        "graph_replays": 0,
        "eager_fused_calls": 106,
        "stage1_calls": 106,
        "leases": 106,
        "releases": 106,
        "predict_host_calls": 106,
        "lazy_captures": 0,
    }
    for p in (
        "fz_forwards", "fz_decoder_fused", "fz_ln_fused", "fz_transformer_fused", "fz_skip_fused", "fz_decoder_fused2",
        "fz_relu_epilogue", "fz_stage1_mma", "fz_tower_nhwc", "fz_crop_aligned", "fz_head_baddbmm", "fz_bias_fold",
        "fz_batch_units", "site_fused_site_nhwc", "site_bias_to_nchw", "site_bn_gelu_nchw", "site_ln_fused_add",
        "site_relu_epilogue", "site_up2_add", "site_head_gemm_softplus",
    ):
        counts[p] = 106
    tags = {
        "graph": 1,
        "pinned": 2,
        "precast": 48,
        "stage1": 3,
        "sites": (True, "nhwc"),
        "crop": "aligned",
        "head": "baddbmm",
        "decoder_fused": 4,
        "transformer_fused": 5,
        "ln_fused": 6,
        "relu_epilogue": 7,
        "skip_fused": 8,
        "decoder_fused2": 9,
    }
    eff = W.effective_flags_from(set(v25.LEVERS), counts, tags, dict(tags))
    assert eff["stage1"] is True and eff["graph"] is True, eff
    assert all(eff[lv] for lv in v25.LEVERS), {k: v for k, v in eff.items() if not v}


def test_helper_router_code_swap_reaches_a_name_bound_before_apply(monkeypatch):
    """Check that patching `predict_tracks` reroutes existing references for kit models."""
    import types, sys as _s

    fake = types.ModuleType("borzoi_pytorch.pytorch_borzoi_helpers")
    fake.__dict__["calls"] = []
    exec(
        "def predict_tracks(models, sequence_one_hot, slices):\n    calls.append('stock'); return 'stock'\n",
        fake.__dict__,
    )
    stock = fake.predict_tracks
    pkg = types.ModuleType("borzoi_pytorch")
    pkg.pytorch_borzoi_helpers = fake
    monkeypatch.setitem(_s.modules, "borzoi_pytorch", pkg)
    monkeypatch.setitem(_s.modules, "borzoi_pytorch.pytorch_borzoi_helpers", fake)
    W._HELPER_STOCK.clear()
    bound_before = stock
    line = W.route_documented_helper()
    assert "predict_tracks -> helper: optimized" in line and fake.predict_tracks is stock
    m_stock = types.SimpleNamespace()
    assert bound_before([m_stock], None, None) == "stock" and fake.calls == ["stock"]
    m_kit = types.SimpleNamespace(_flashzoi_kit_runner=object())
    monkeypatch.setattr(W, "predict_tracks", lambda models, x, s, **kw: "kit")
    fake.__dict__["_flashzoi_kit_predict_tracks"] = W.predict_tracks
    assert bound_before([m_kit], None, None) == "kit"
    assert W.route_documented_helper().endswith("(already applied in this process)")
    assert (
        W.unroute_documented_helper()
        and stock.__code__ is W._HELPER_STOCK["code"]
        and bound_before([m_kit], None, None) == "stock"
    )


def test_user_path_imports_nothing_outside_the_kit():
    import subprocess, sys as _s, re as _re, os

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proj = os.path.abspath(os.path.join(here, "..", "..", "..", ".."))
    assert os.path.isdir(os.path.join(proj, "flashzoi_engines", "flashzoi", "kits")), proj
    env = dict(os.environ, KMP_AFFINITY="disabled", OMP_PROC_BIND="false")
    env.pop("PYTHONPATH", None)
    r = subprocess.run(
        [
            _s.executable,
            "-X",
            "importtime",
            "-c",
            "import sys; sys.path.insert(0, %r); import numpy, torch; import flashzoi_engines.flashzoi.kits.v1_25" % proj,
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr[-1500:]
    mods = [m.group(1) for m in _re.finditer(r"import time:\s+\d+ \|\s+\d+ \|\s*(\S+)", r.stderr)]
    bad = [m for m in mods if _re.match(r"flashzoi_engines\.(?!flashzoi)", m)]
    assert bad == [], bad
    from flashzoi_engines.flashzoi.kits.v1_25 import _pins as P

    assert (P.SEQ_LEN, P.OUTPUT_SHAPE, P.AUTOCAST_DTYPE) == (524288, (7611, 6144), "float16")


def test_ensure_pool_allocates_lazily_at_the_first_lease():
    src = open(os.path.join(HERE, "_wrap.py")).read()
    i = src.index("        def _ensure_pool(self) -> None:")
    body = src[i : src.index("\n        def ", i + 10)]
    assert body.count("OutputLeasePool(") == 1 and 'self.apply_s["pool_first_lease"] = True' in body
    made = []

    class _FZ:
        @staticmethod
        def OutputLeasePool(template, n):
            made.append((tuple(template.shape), str(template.dtype), n))
            return ("pool", n)

    ns = {"torch": torch, "time": __import__("time"), "sys": sys, "lane": W.lane}
    exec("class _R:\n" + "\n".join("    " + l[4:] if l.startswith("        ") else l for l in body.splitlines()), ns)
    r = ns["_R"]()
    r.pool = None
    r._pool_n = 4
    r.apply_s = {}
    r.applied = {}
    r.attach_tags = {}
    r.device = "cpu"
    r.fz = _FZ
    r._ensure_pool()
    assert (
        made == [(tuple(W.lane.OUTPUT_SHAPE), "torch.float32", 4)]
        and r.pool == ("pool", 4)
        and r.applied["pinned_slots"] == 4
        and r.apply_s["pool_first_lease"] is True
    )
    init_src = open(os.path.join(HERE, "__init__.py")).read()
    assert set(re.findall(r"\w*(?:_pool|pool_)\w*", init_src)) == {"pinned_lease_pool"}


def test_remove_restores_the_model_and_the_helper_code(monkeypatch):
    import types, sys as _s

    class _Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner_cross_attn = torch.nn.Identity()

    class _Tr(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = torch.nn.LayerNorm(1536)
            self.blk = _Attn()
            self.lin = torch.nn.Linear(4, 4)

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(4, 4, 3)
            self.transformer = _Tr()
            self.human_head = torch.nn.Linear(4, 4)

    m = _M()
    w0, b0, lin0, ln0, attn0 = (
        m.conv.weight.data,
        m.conv.bias.data,
        m.transformer.lin.weight.data,
        m.transformer.ln,
        m.transformer.blk.inner_cross_attn,
    )
    r = types.SimpleNamespace(
        model=m,
        _orig={
            "params": {
                "conv": (m.conv, w0, b0),
                "transformer.lin": (m.transformer.lin, lin0, m.transformer.lin.bias.data),
            },
            "layernorms": {("transformer", "ln"): (m.transformer, ln0)},
        },
        stack=object(),
        fn=object(),
        graphs={1: object()},
        _graph_pool=None,
        pool=object(),
        leased={},
        _flags_at_entry=W.numerics_flags_snapshot(),
    )
    m.conv.weight.data = w0.to(torch.float16)
    m.conv.bias.data = b0.to(torch.float16)
    m.transformer.lin.weight.data = lin0.to(torch.float16)
    r._model_dict_before = dict(m.__dict__)
    m.transformer.ln = torch.nn.Identity()
    m.forward = types.MethodType(lambda self, x: x, m)
    m._flashzoi_kit_runner = r
    m.get_embs_after_crop = types.MethodType(lambda self, x: x, m)
    m.human_head_bak = torch.nn.Linear(4, 4)
    out = v25.KitRunner.close(r)
    assert (
        out["forward_restored"]
        and out["layernorms_restored"]
        and out["params_restored"]
        and out["stack_graphs_pool_released"]
        and out["flags_at_rest"] == "unchanged"
    ), out
    assert (
        "get_embs_after_crop" not in m.__dict__
        and "_flashzoi_kit_runner" not in m.__dict__
        and not out["instance_attrs_added_by_kit_remaining"]
        and "human_head_bak" in m._modules
    )
    assert (
        m.conv.weight.data.data_ptr() == w0.data_ptr()
        and m.conv.weight.dtype == torch.float32
        and m.transformer.ln is ln0
        and "forward" not in m.__dict__
    )
    fake = types.ModuleType("borzoi_pytorch.pytorch_borzoi_helpers")
    fake.__dict__["calls"] = []
    exec(
        "def predict_tracks(models, sequence_one_hot, slices):\n    calls.append('stock'); return 'stock'\n",
        fake.__dict__,
    )
    stock = fake.predict_tracks
    pkg = types.ModuleType("borzoi_pytorch")
    pkg.pytorch_borzoi_helpers = fake
    monkeypatch.setitem(_s.modules, "borzoi_pytorch", pkg)
    monkeypatch.setitem(_s.modules, "borzoi_pytorch.pytorch_borzoi_helpers", fake)
    W._HELPER_STOCK.clear()
    W.route_documented_helper()
    assert getattr(stock, "_flashzoi_kit_code_swapped", False)
    r.close = lambda: v25.KitRunner.close(r)
    res = W.remove([r], quiet=True)
    assert (
        not res["fail"]
        and "FAIL" not in res["line"]
        and res["checks"]["helper_restored"]
        and stock.__code__ is W._HELPER_STOCK["code"]
    ), res["line"]
    assert stock([types.SimpleNamespace()], None, None) == "stock"
    res2 = W.remove([r], quiet=True)
    assert not res2["fail"]
    assert callable(getattr(v25, "remove", None)) and hasattr(v25, "_unhook_triton_compile")


def test_v1_25_batch_bound_from_the_constants_and_the_chunked_dispatch():
    """Check the 15-window batch bound and chunked dispatch of larger batches."""
    from flashzoi_engines.flashzoi.kits.v1_25 import _pins as lane

    assert (lane.STEM_CHANNELS, lane.TOWER1_CHANNELS, lane.STOCK_MAX_BATCH) == (512, 608, 15)
    assert W.kit_max_batch() == 15 and W.KIT_MAX_BATCH == 15 and W.kit_max_batch(524288, 512, 15) == 15
    assert W.kit_max_batch(524288, 512, 64) == 16
    fz = open(os.path.join(HERE, "fz_exact.py")).read()
    site = fz[fz.index("def k_pool_bn_gelu_nhwc(") : fz.index("@triton.jit", fz.index("def k_pool_bn_gelu_nhwc("))]
    assert (
        "tl.program_id(1).to(tl.int64)" in site and "Xn = X + n64 * n_win * 2" in site and "tl.store(Yn + offs" in site
    )
    assert "k_pool_bn_gelu_nhwc[(triton.cdiv(n_win, 1024), N)]" in fz
    src = ast.unparse(ast.parse(inspect.getsource(W)))
    body = src[src.index("        def predict_tensor(self, xt):") : src.index("        def predict(")]
    assert (
        "if xt.shape[0] > KIT_MAX_BATCH:" in body
        and "torch.split(xt, KIT_MAX_BATCH, dim=0)" in body
        and "torch.cat(outs, dim=0)" in body
    )
    assert body.index("if xt.shape[0] > KIT_MAX_BATCH:") < body.index("self.counts['predict_calls'] += 1")
    assert "up to {KIT_MAX_BATCH} sequences at a time" in src.split("def compose_apply_line")[1]
    seen = []

    class R:
        counts = {"predict_calls": 0}
        device = "cpu"
        numerics_knob = "tf32"
        hook_ns = 0.0
        hook_n = 0

        def fn(self, xt):
            seen.append(int(xt.shape[0]))
            return torch.zeros(xt.shape[0], *lane.OUTPUT_SHAPE, dtype=torch.float32)

    ns = {
        "KIT_MAX_BATCH": 13,
        "torch": torch,
        "assert_no_flag_residue": lambda a, b: None,
        "numerics_flags_snapshot": lambda: {},
        "_predict_tensor_checks": lambda r, x: True,
        "assert_graph_cache_pins": lambda r: None,
        "time": __import__("time"),
        "sys": sys,
        "pkg": __name__,
        "lane": lane,
        "getattr": getattr,
    }
    # Rebuild only the chunking branch of predict_tensor, since the rest needs CUDA.
    lines = body.splitlines()
    i0 = next(i for i, l in enumerate(lines) if "if xt.shape[0] > KIT_MAX_BATCH:" in l)
    i1 = next(i for i, l in enumerate(lines) if "self.counts['predict_calls'] += 1" in l and i > i0)
    chunk_src = (
        "def pt(self, xt):\n    _flags_before = {}\n"
        + "\n".join("    " + l[12:] for l in lines[i0:i1])
        + "\n    self.counts['predict_calls'] += 1\n    return self.fn(xt)\n"
    )
    chunk_src = chunk_src.replace("self.predict_tensor(piece)", "pt(self, piece)")
    exec(chunk_src, ns)
    pt = ns["pt"]
    r = R()
    out = pt(r, torch.zeros(32, 4, lane.SEQ_LEN, dtype=torch.uint8))
    assert (
        seen == [13, 13, 6]
        and out.shape[0] == 32
        and r.counts["chunked_calls"] == 1
        and r.counts["chunks_dispatched"] == 3
        and r.counts["predict_calls"] == 3
    )
    seen.clear()
    r = R()
    r.counts = {"predict_calls": 0}
    out = pt(r, torch.zeros(16, 4, lane.SEQ_LEN, dtype=torch.uint8))
    assert seen == [13, 3] and out.shape[0] == 16
    seen.clear()
    r = R()
    r.counts = {"predict_calls": 0}
    out = pt(r, torch.zeros(14, 4, lane.SEQ_LEN, dtype=torch.uint8))
    assert seen == [13, 1] and out.shape[0] == 14
    seen.clear()
    r = R()
    r.counts = {"predict_calls": 0}
    out = pt(r, torch.zeros(13, 4, lane.SEQ_LEN, dtype=torch.uint8))
    assert seen == [13] and "chunked_calls" not in r.counts
    seen.clear()
    r = R()
    r.counts = {"predict_calls": 0}
    r.fn = lambda xt: torch.full((xt.shape[0], 1, 1), float(xt.shape[0]) + float(xt[0, 0, 0]))
    x = torch.zeros(20, 4, lane.SEQ_LEN, dtype=torch.float32)
    x[13:, 0, 0] = 100.0
    out = pt(r, x)
    assert out.shape[0] == 20 and float(out[0, 0, 0]) == 13.0 and float(out[19, 0, 0]) == 107.0
    from types import SimpleNamespace as NS

    fake = lambda stem, t1: NS(
        conv_dna=NS(conv_layer=NS(out_channels=stem)), res_tower=[NS(conv_layer=NS(out_channels=t1))]
    )
    assert W.assert_batch_bound_dims(object()) == {"checked": False}
    assert W.assert_batch_bound_dims(fake(512, 608)) == {
        "checked": True,
        "stem_channels": 512,
        "tower1_channels": 608,
        "max_batch": 15,
    }
    for dims in ((512, 736), (256, 608)):
        try:
            W.assert_batch_bound_dims(fake(*dims))
            raise AssertionError(f"dims {dims} not refused")
        except lane.PinDrift as e:
            assert "up to 15 sequences at a time, only support those sizes" in str(e)
    assert "self.bound_assertion = assert_batch_bound_dims(model)" in src


def test_v1_25_predict_tensor_counts_device_side_outputs():
    src = ast.unparse(ast.parse(inspect.getsource(W)))
    body = src[src.index("        def predict_tensor(self, xt):") : src.index("        def predict(")]
    assert "self.counts['predict_device_calls'] = self.counts.get('predict_device_calls', 0) + 1" in body


def test_import_starts_nothing_and_the_first_runner_starts_jit_accounting(monkeypatch, tmp_path):
    src = open(os.path.join(HERE, "__init__.py")).read()
    tree = ast.parse(src)
    names = {
        n.func.id
        for n in ast.walk(
            ast.Module(
                body=[st for st in tree.body if not isinstance(st, (ast.FunctionDef, ast.ClassDef))], type_ignores=[]
            )
        )
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "jit_start" not in names and "_hook_triton_compile" not in names and "Thread" not in src, names
    monkeypatch.setitem(v25._JIT, "started", False)
    monkeypatch.setattr(v25, "JIT_CACHE_STATUS", "not started: test")
    monkeypatch.setattr(v25, "JIT_CACHE_DIR", None)
    (tmp_path / "k1").mkdir()
    (tmp_path / "k1" / "a.cubin").write_bytes(b"x")
    (tmp_path / "k1" / "a.json").write_text("{}")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    assert v25.triton_cache_dir() == str(tmp_path)
    assert v25.jit_start("test") is True and v25.jit_start("again") is False
    assert v25.JIT_CACHE_DIR == str(tmp_path) and v25.IMPORT_WALL["jit_started_at"] == "test"
    assert (
        v25.JIT_CACHE_STATUS.startswith(f"Triton cache {tmp_path} (2 files at startup); ")
        and "timing compilation" in v25.JIT_CACHE_STATUS
    )
    assert v25._unhook_triton_compile() is True
    monkeypatch.delenv("TRITON_CACHE_DIR")
    assert v25.triton_cache_dir() == os.path.join(os.path.expanduser("~"), ".triton", "cache")


def test_the_kit_ships_no_compiled_artefact_and_writes_no_cache_of_its_own():
    kit = os.path.dirname(HERE.rstrip("/"))
    bad = [
        os.path.join(r, f)
        for r, _, fs in os.walk(kit)
        for f in fs
        if f.endswith((".cubin", ".so", ".ptx", ".hsaco")) or "__grp__" in f
    ]
    bad += [name for name in os.listdir(HERE) if name.endswith("cache") and not name.startswith(".")]
    assert bad == [], bad
    init = open(os.path.join(HERE, "__init__.py")).read()
    wrap = open(os.path.join(HERE, "_wrap.py")).read()
    assert (
        "TRITON_CACHE_DIR" in init
        and 'os.environ["TRITON_CACHE_DIR"] =' not in init + wrap
        and "putenv" not in init + wrap
    )
