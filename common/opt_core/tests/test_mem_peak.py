"""Tests for opt_core.mem.peak, the allocator peak-memory probe, using stub torch and jax modules."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import types

import pytest

from opt_core.mem import peak


@pytest.fixture(autouse=True)
def _clean_xla_env(monkeypatch):
    """Remove XLA, JAX and TF variables that other test modules may have exported."""
    for k in list(os.environ):
        if k in peak.XLA_NAMES or k.startswith(peak.XLA_PREFIXES) or k.startswith("TF_"):
            monkeypatch.delenv(k, raising=False)
    yield


# Stub backends.
def fake_torch(alloc_seq, reserved=5_000_000_000, initialized=True, name="GPU-X"):
    calls = {"device_count": 0}
    seq = list(alloc_seq)
    cuda = types.SimpleNamespace()
    cuda.is_initialized = lambda: initialized

    def device_count():
        calls["device_count"] += 1
        return 1

    cuda.device_count = device_count
    cuda.get_device_name = lambda i: name
    cuda.max_memory_allocated = lambda i: seq.pop(0) if len(seq) > 1 else seq[0]
    cuda.max_memory_reserved = lambda i: reserved
    m = types.ModuleType("torch")
    m.cuda = cuda
    m._calls = calls
    return m


class FakeDev:
    def __init__(self, stats_seq, ident="cuda:0", kind="GPU-X"):
        self.seq = list(stats_seq)
        self.ident = ident
        self.device_kind = kind

    def memory_stats(self):
        return self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]

    def __str__(self):
        return self.ident


def fake_jax(devices, ready=True):
    calls = {"local_devices": 0}
    m = types.ModuleType("jax")

    def local_devices():
        calls["local_devices"] += 1
        return devices

    m.local_devices = local_devices
    m._calls = calls
    xb = types.ModuleType("jax._src.xla_bridge")
    xb.backends_are_initialized = lambda: ready
    return m, xb


def test_module_level_imports_no_backend():
    src = open(peak.__file__, encoding="utf-8").read()
    assert "import torch" not in src and "import jax" not in src and "from opt_core" not in src


def test_xla_env_verbatim_and_effective():
    e = {
        "XLA_PYTHON_CLIENT_PREALLOCATE": "true",
        "XLA_CLIENT_MEM_FRACTION": "0.95",
        "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false",
        "JAX_TRACEBACK_FILTERING": "off",
        "HOME": "/x",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    v = peak.xla_env(e)
    assert v == {
        "JAX_TRACEBACK_FILTERING": "off",
        "XLA_CLIENT_MEM_FRACTION": "0.95",
        "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "true",
    }
    assert peak.torch_env(e) == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    eff = peak.xla_effective(v)
    assert (eff["preallocate"], eff["mem_fraction"], eff["allocator"], eff["pool"]) == (True, 0.95, "default", True)
    assert (
        eff["source"] == {"preallocate": "env", "mem_fraction": "XLA_CLIENT_MEM_FRACTION", "allocator": "default"}
        and "pool" in eff["note"]
    )
    d = peak.xla_effective({})
    assert (d["preallocate"], d["mem_fraction"], d["allocator"], d["pool"], d["source"]["preallocate"]) == (
        True,
        0.75,
        "default",
        True,
        "default",
    )
    n = peak.xla_effective({"XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
    assert n["pool"] is False and "no preallocated pool" in n["note"]
    assert (
        peak.xla_effective({"XLA_PYTHON_CLIENT_ALLOCATOR": "bfc"})["pool"] is True
        and peak.xla_effective({"XLA_PYTHON_CLIENT_ALLOCATOR": "cuda_async"})["pool"] is False
    )
    p = peak.xla_effective({"XLA_PYTHON_CLIENT_ALLOCATOR": "platform", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.5"})
    assert (p["allocator"], p["pool"], p["mem_fraction"], p["source"]["mem_fraction"]) == (
        "platform",
        False,
        0.5,
        "XLA_PYTHON_CLIENT_MEM_FRACTION",
    )
    both = peak.xla_effective({"XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.5"})
    assert (both["mem_fraction"], both["source"]["mem_fraction"]) == (
        0.95,
        "XLA_CLIENT_MEM_FRACTION",
    ) and peak.MEM_FRACTION_PRECEDENCE[0] == "XLA_CLIENT_MEM_FRACTION"


def test_expectation_is_checked_never_applied(tmp_path, monkeypatch):
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    monkeypatch.delenv("XLA_CLIENT_MEM_FRACTION", raising=False)
    assert peak.check_xla_env({"XLA_PYTHON_CLIENT_PREALLOCATE": "true"}) == []
    c = peak.check_xla_env({"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "XLA_CLIENT_MEM_FRACTION": "0.95"})
    assert c == [
        "XLA_CLIENT_MEM_FRACTION: process=None expected='0.95'",
        "XLA_PYTHON_CLIENT_PREALLOCATE: process='true' expected='false'",
    ]
    monkeypatch.setattr(peak, "_PROBE", None)
    with pytest.raises(peak.PeakRefusal) as ei:
        peak.start(str(tmp_path / "peak_mem.json"), xla_env_expected={"XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
    assert (
        "does not match the expected values" in str(ei.value)
        and os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"
        and peak.probe() is None
    )
    assert not (tmp_path / "peak_mem.json").exists()
    monkeypatch.delenv(peak.ENV_PATH, raising=False)
    with pytest.raises(peak.PeakRefusal):
        peak.start()


def test_probe_samples_both_families_and_keeps_maxima(tmp_path, monkeypatch):
    t = fake_torch([1_000, 3_000_000_000, 2_000_000_000])
    dev = FakeDev(
        [
            {"peak_bytes_in_use": 10, "bytes_in_use": 5, "bytes_limit": 80_000_000_000},
            {"peak_bytes_in_use": 40_000_000_000, "bytes_in_use": 30_000_000_000, "bytes_limit": 80_000_000_000},
            {"peak_bytes_in_use": 40_000_000_000, "bytes_in_use": 1_000, "bytes_limit": 80_000_000_000},
        ]
    )
    j, xb = fake_jax([dev])
    monkeypatch.setitem(sys.modules, "torch", t)
    monkeypatch.setitem(sys.modules, "jax", j)
    monkeypatch.setitem(sys.modules, "jax._src.xla_bridge", xb)
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    monkeypatch.setenv("XLA_CLIENT_MEM_FRACTION", "0.95")
    p = peak.Probe(str(tmp_path / "peak_mem.json"), hz=1.0, flush_s=0.2, series=100)
    assert p.hz == peak.HZ_FLOOR
    p.start()
    time.sleep(1.6)
    rec = p.stop()
    assert (
        rec["schema"] == peak.SCHEMA
        and rec["samples"] >= 3
        and rec["stopped"] is True
        and rec["error"] is None
        and rec["n_errors"] == 0
    )
    assert (
        rec["torch_max_allocated_bytes"] == 3_000_000_000
        and rec["torch_max_allocated_gb"] == 3.0
        and rec["torch_max_reserved_gb"] == 5.0
    )
    assert (
        rec["jax_peak_bytes_in_use"] == 40_000_000_000
        and rec["jax_peak_bytes_in_use_gb"] == 40.0
        and rec["jax_bytes_in_use_max"] == 30_000_000_000
        and rec["jax_bytes_limit_gb"] == 80.0
    )
    assert (rec["peak_alloc_gb"], rec["peak_alloc_kind"], rec["device"], rec["device_name"]) == (
        40.0,
        "jax_peak_bytes_in_use",
        "cuda:0",
        "GPU-X",
    )
    assert rec["window"][0] <= rec["window"][1] and rec["xla_env"]["XLA_CLIENT_MEM_FRACTION"] == "0.95"
    assert rec["xla_effective"]["applies"] is True and rec["xla_effective"]["pool"] is True
    assert rec["backend"] == {
        "torch_loaded": True,
        "torch_cuda_ready_at": rec["backend"]["torch_cuda_ready_at"],
        "jax_loaded": True,
        "jax_backend_ready_at": rec["backend"]["jax_backend_ready_at"],
    }
    assert (
        rec["backend"]["torch_cuda_ready_at"] >= rec["window"][0] - 0.001
        and rec["instrument"]["sha256"] == hashlib.sha256(open(peak.__file__, "rb").read()).hexdigest()
    )
    assert (rec["executable"], rec["prefix"], rec["forked_from"]) == (sys.executable, sys.prefix, None)
    assert (
        rec["loader"],
        rec["env_source"],
        rec["env_changed_before_backend"],
        rec["xla_env_at_start"] == rec["xla_env"],
    ) == ("api", "backend_ready", False, True)
    assert rec["hz_effective"] is not None and 1.0 <= rec["hz_effective"] <= 2 * peak.HZ_FLOOR + 1
    kinds = sorted(d["kind"] for d in rec["devices"])
    assert kinds == ["jax", "torch"]
    on_disk = json.load(open(tmp_path / "peak_mem.json"))
    assert on_disk["peak_alloc_gb"] == 40.0 and on_disk["stopped"] is True
    rows = open(tmp_path / "peak_mem.samples.csv").read().splitlines()
    assert rows[0] == "epoch,jax_bytes_in_use,torch_allocated_bytes" and len(rows) >= 4
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".tmp")]


def test_a_torch_only_process_records_no_pool_verdict(tmp_path, monkeypatch):
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    monkeypatch.setenv("XLA_CLIENT_MEM_FRACTION", "0.95")
    t = fake_torch([3_000_000_000])
    monkeypatch.setitem(sys.modules, "torch", t)
    monkeypatch.delitem(sys.modules, "jax", raising=False)
    monkeypatch.delitem(sys.modules, "jax._src.xla_bridge", raising=False)
    p = peak.Probe(str(tmp_path / "peak_mem.json"), hz=4.0)
    p.start()
    time.sleep(0.5)
    rec = p.stop()
    assert rec["peak_alloc_kind"] == "torch_max_allocated" and rec["backend"]["jax_backend_ready_at"] is None
    assert (
        rec["xla_effective"] == peak.NO_JAX_EFFECTIVE
        and rec["xla_effective"]["pool"] is False
        and rec["xla_effective"]["applies"] is False
    )
    assert rec["xla_env"] == {"XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}
    assert peak.xla_effective({}, jax_backend=False)["pool"] is False and peak.xla_effective({})["pool"] is True
    torch_rec = {
        **_rec(1, 0, 1, torch_alloc=3_000_000_000, xla={"XLA_PYTHON_CLIENT_PREALLOCATE": "true"}),
        "xla_effective": peak.NO_JAX_EFFECTIVE,
        "backend": {"jax_backend_ready_at": None},
    }
    d = peak.reduce([torch_rec])
    assert (d["xla_effective"]["applies"], d["xla_effective"]["pool"], d["jax_records"]) == (False, False, 0)
    jax_rec = {
        **_rec(2, 0, 1, jax_peak=50_000_000_000, xla={"XLA_CLIENT_MEM_FRACTION": "0.95"}),
        "backend": {"jax_backend_ready_at": 0.5},
    }
    m = peak.reduce([torch_rec, jax_rec])
    assert (
        m["peak_alloc_kind"],
        m["xla_effective"]["applies"],
        m["xla_effective"]["pool"],
        m["xla_effective"]["mem_fraction"],
        m["jax_records"],
        m["xla_env"],
    ) == ("jax_peak_bytes_in_use", True, True, 0.95, 1, {"XLA_CLIENT_MEM_FRACTION": "0.95"})


def test_env_is_resnapshotted_when_the_backend_comes_up(tmp_path, monkeypatch):
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    state = {"ready": False}
    t = fake_torch([7_000_000_000])
    t.cuda.is_initialized = lambda: state["ready"]
    monkeypatch.setitem(sys.modules, "torch", t)
    monkeypatch.delitem(sys.modules, "jax", raising=False)
    p = peak.Probe(str(tmp_path / "peak_mem.json"), hz=4.0)
    p.start()
    time.sleep(0.4)
    assert p.record()["env_source"] == "start" and p.record()["xla_effective"]["applies"] is False
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    state["ready"] = True
    time.sleep(0.6)
    rec = p.stop()
    assert (rec["env_source"], rec["env_changed_before_backend"], rec["xla_env"], rec["xla_env_at_start"]) == (
        "backend_ready",
        True,
        {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
        {"XLA_PYTHON_CLIENT_PREALLOCATE": "true"},
    )
    assert (
        rec["xla_effective"]["applies"] is False
        and rec["xla_effective"]["pool"] is False
        and rec["torch_env"] == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        and rec["torch_env_at_start"] == {}
        and rec["env_ready_at"] >= rec["window"][0]
    )
    assert rec["torch_max_allocated_gb"] == 7.0


def test_a_backend_that_is_not_ready_is_never_touched(tmp_path, monkeypatch):
    t = fake_torch([1], initialized=False)
    j, xb = fake_jax([FakeDev([{"peak_bytes_in_use": 1}])], ready=False)
    monkeypatch.setitem(sys.modules, "torch", t)
    monkeypatch.setitem(sys.modules, "jax", j)
    monkeypatch.setitem(sys.modules, "jax._src.xla_bridge", xb)
    p = peak.Probe(str(tmp_path / "peak_mem.json"), hz=4.0)
    p.start()
    time.sleep(0.6)
    rec = p.stop()
    assert t._calls["device_count"] == 0 and j._calls["local_devices"] == 0
    assert (
        rec["peak_alloc_gb"] is None
        and rec["peak_alloc_kind"] is None
        and rec["devices"] == []
        and rec["samples"] >= 2
        and rec["n_errors"] == 0
    )
    assert (
        rec["backend"]["torch_cuda_ready_at"] is None
        and rec["backend"]["jax_backend_ready_at"] is None
        and rec["env_source"] == "start"
    )


def test_a_failing_counter_is_recorded_never_raised(tmp_path, monkeypatch):
    t = fake_torch([1])
    t.cuda.max_memory_allocated = lambda i: (_ for _ in ()).throw(RuntimeError("boom"))
    monkeypatch.setitem(sys.modules, "torch", t)
    p = peak.Probe(str(tmp_path / "peak_mem.json"), hz=4.0)
    p.start()
    time.sleep(0.5)
    rec = p.stop()
    assert rec["n_errors"] >= 1 and "boom" in rec["error"] and rec["stopped"] is True


def test_start_is_one_probe_per_process(tmp_path, monkeypatch):
    monkeypatch.setattr(peak, "_PROBE", None)
    monkeypatch.delenv(peak.ENV_PER_PROCESS, raising=False)
    a = peak.start(str(tmp_path / "peak_mem.json"), hz=4.0)
    b = peak.start(str(tmp_path / "other.json"))
    assert a is b and a.path == str(tmp_path / "peak_mem.json") and (tmp_path / "peak_mem.json").exists()
    rec = peak.stop()
    assert rec["stopped"] is True and peak.stop()["stopped"] is True
    monkeypatch.setattr(peak, "_PROBE", None)
    monkeypatch.setenv(peak.ENV_PATH, str(tmp_path / "hook" / "peak_mem.json"))
    c = peak.start()
    peak.stop()
    assert (
        os.path.basename(c.path).startswith(f"peak_mem.{os.getpid()}-")
        and c.path.endswith(".json")
        and os.path.dirname(c.path) == str(tmp_path / "hook")
    )
    assert peak.per_process_path("/x/peak_mem.json", pid=5, t_start=1234.5678) == "/x/peak_mem.5-1234567.json"
    monkeypatch.setattr(peak, "_PROBE", None)


def _rec(pid, t0, t1, torch_alloc=None, jax_peak=None, xla=None):
    r = {
        "schema": peak.SCHEMA,
        "pid": pid,
        "window": [t0, t1],
        "samples": 3,
        "hz": 2.0,
        "hz_effective": 1.9,
        "loader": "pth",
        "env_source": "backend_ready",
        "env_changed_before_backend": False,
        "stopped": True,
        "xla_env": xla or {},
        "torch_env": {},
        "devices": [],
        "instrument": {"file": "peak.py", "sha256": "abc"},
        "error": None,
        "n_errors": 0,
        "device": "cuda:0",
        "device_name": "G",
    }
    if torch_alloc is not None:
        r.update(
            {
                "torch_max_allocated_bytes": torch_alloc,
                "torch_max_reserved_bytes": torch_alloc + 1,
                "devices": [{"device": "cuda:0", "kind": "torch"}],
            }
        )
    if jax_peak is not None:
        r.update(
            {
                "jax_peak_bytes_in_use": jax_peak,
                "jax_bytes_in_use_max": jax_peak - 1,
                "jax_bytes_limit": 80_000_000_000,
                "devices": [{"device": "cuda:0", "kind": "jax"}],
                "backend": {"jax_backend_ready_at": t0 + 0.5},
            }
        )
    return r


def test_reduce_max_union_window():
    recs = [
        _rec(1, 100.0, 110.0, torch_alloc=2_000_000_000, xla={"XLA_FLAGS": "a"}),
        _rec(2, 105.0, 130.0, torch_alloc=7_000_000_000, xla={"XLA_FLAGS": "a"}),
    ]
    d = peak.reduce(recs)
    assert (d["window"], d["records"], d["pids"], d["samples"]) == ([100.0, 130.0], 2, [1, 2], 6)
    assert (d["peak_alloc_gb"], d["peak_alloc_kind"], d["torch_max_allocated_bytes"], d["torch_max_reserved_gb"]) == (
        7.0,
        "torch_max_allocated",
        7_000_000_000,
        7.0,
    )
    assert (
        d["xla_env_conflict"] is None
        and d["instruments"] == ["abc"]
        and d["unstopped"] == []
        and len(d["devices"]) == 2
        and d["devices"][1]["pid"] == 2
    )
    assert (d["loaders"], d["env_source"], d["hz_effective"]) == (["pth"], "backend_ready", 1.9)
    m = peak.reduce([_rec(1, 0, 1, torch_alloc=1, xla={"XLA_FLAGS": "a"}), _rec(2, 0, 1, jax_peak=50, xla={})])
    assert (m["peak_alloc_kind"], m["peak_alloc_gb"], m["jax_bytes_limit_gb"]) == (
        "jax_peak_bytes_in_use",
        0.0,
        80.0,
    ) and m["xla_env_conflict"] == ['{"XLA_FLAGS": "a"}', "{}"]
    assert (
        (m["xla_env"], m["xla_effective"]["applies"], m["jax_records"]) == ({}, True, 1)
        and d["xla_effective"]["applies"] is False
        and d["jax_records"] == 0
    )
    with pytest.raises(peak.PeakRefusal):
        peak.reduce([])


def test_reduce_dir_and_cli(tmp_path, capsys):
    for r in (_rec(11, 10.0, 20.0, jax_peak=30_000_000_000), _rec(12, 15.0, 25.0, jax_peak=45_000_000_000)):
        peak._write_atomic(str(tmp_path / f"peak_mem.{r['pid']}-{int(r['window'][0] * 1000)}.json"), r)
    (tmp_path / "peak_mem.12-15000.samples.csv").write_text("epoch,jax_bytes_in_use,torch_allocated_bytes\n15.5,1,\n")
    with pytest.raises(peak.PeakRefusal):
        peak.reduce_dir(str(tmp_path), stem="nothing")
    assert peak.main(["reduce", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "peak_alloc_gb=45.0 (jax_peak_bytes_in_use)" in out
    d = json.load(open(tmp_path / "peak_mem.json"))
    assert d["files"] == ["peak_mem.11-10000.json", "peak_mem.12-15000.json"] and d["window"] == [10.0, 25.0]
    os.makedirs(tmp_path / "no_records")
    assert peak.main(["reduce", str(tmp_path / "no_records")]) == 2 and "[peak] ERROR" in capsys.readouterr().err


CHILD = (
    "import sys, time, json; time.sleep(0.4); pr = sys.modules['peak'].probe() if 'peak' in sys.modules else None; "
    "print(json.dumps({'peak': 'peak' in sys.modules, 'opt_core': [m for m in sys.modules if m == 'opt_core' or "
    "m.startswith('opt_core.')], 'path': pr.path if pr else None, 'file': sys.modules['peak'].__file__ if 'peak' in "
    "sys.modules else None}))"
)


def _child(env_extra, tmp_path, pythonpath):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSAFEPATH", "PYTHONUSERBASE", "PYTHONNOUSERSITE")
    }
    env.update({"PYTHONPATH": pythonpath, peak.ENV_HZ: "4", "XLA_PYTHON_CLIENT_PREALLOCATE": "false", **env_extra})
    r = subprocess.run(
        [sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=60, cwd=str(tmp_path)
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1]), r.stderr


def test_hook_carries_this_file_and_a_process_started_through_it_writes_its_record_at_exit(tmp_path):
    hook = tmp_path / "hook"
    out = tmp_path / "out"
    h = peak.write_hook(str(hook))
    src = open(peak.__file__, "rb").read()
    assert open(hook / "peak.py", "rb").read() == src and h["sha256"] == hashlib.sha256(src).hexdigest()
    assert (
        (hook / "peak.sha256").read_text().split()[0] == h["sha256"]
        and (hook / "sitecustomize.py").read_text() == peak.SITECUSTOMIZE
        and (hook / peak.PTH_NAME).read_text() == peak.PTH
    )
    empty = tmp_path / "empty"
    os.makedirs(empty)
    # opt_core modules this interpreter imports at startup without the hook.
    baseline, _ = _child({}, tmp_path, str(empty))
    got, err = _child({peak.ENV_PATH: str(out / "peak_mem.json")}, tmp_path, str(hook))
    assert got["peak"] is True and got["file"] == str(hook / "peak.py") and "Falling back to" not in err
    # The hook imports no opt_core modules of its own.
    assert set(got["opt_core"]) <= set(baseline["opt_core"]), sorted(set(got["opt_core"]) - set(baseline["opt_core"]))
    rec = json.load(open(got["path"]))
    assert (
        rec["stopped"] is True
        and rec["samples"] >= 1
        and rec["xla_env"] == {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
        and rec["xla_effective"]["pool"] is False
        and rec["loader"] == "sitecustomize"
    )
    assert (
        rec["instrument"] == {"file": str(hook / "peak.py"), "sha256": h["sha256"]}
        and rec["peak_alloc_gb"] is None
        and rec["backend"]["torch_loaded"] is False
    )
    assert (
        os.path.basename(got["path"]).startswith(f"peak_mem.")
        and got["path"].endswith(".json")
        and got["path"] != str(out / "peak_mem.json")
    )
    p, d = peak.reduce_dir(str(out))
    assert (
        d["records"] == 1
        and d["files"] == [os.path.basename(got["path"])]
        and os.path.exists(p)
        and d["loaders"] == ["sitecustomize"]
    )
    got2, _ = _child({}, tmp_path, str(hook))
    assert got2["peak"] is True and got2["path"] is None


def test_the_pth_loader_form_and_the_sha_gate(tmp_path):
    probe = subprocess.run(
        [sys.executable, "-c", "import site; print(site.ENABLE_USER_SITE)"],
        capture_output=True,
        text=True,
        timeout=60,
        env={k: v for k, v in os.environ.items() if k not in ("PYTHONNOUSERSITE", "PYTHONUSERBASE")},
    )
    if probe.stdout.strip() != "True":
        pytest.skip(
            "this interpreter does not process user-site .pth files (site.ENABLE_USER_SITE=%s: a venv, -s, or "
            "PYTHONNOUSERSITE). The .pth loader test needs an interpreter with a user site directory."
            % probe.stdout.strip()
        )
    hook = tmp_path / "hook"
    out = tmp_path / "out"
    h = peak.write_hook(str(hook))
    os.remove(hook / "sitecustomize.py")
    base = tmp_path / "userbase"
    site_dir = base / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "site-packages"
    os.makedirs(site_dir)
    shutil.copy(hook / peak.PTH_NAME, site_dir / peak.PTH_NAME)
    got, err = _child({peak.ENV_PATH: str(out / "peak_mem.json"), "PYTHONUSERBASE": str(base)}, tmp_path, str(hook))
    assert got["peak"] is True and got["path"] is not None and "Falling back to" not in err, err
    rec = json.load(open(got["path"]))
    assert rec["loader"] == "pth" and rec["stopped"] is True and rec["instrument"]["sha256"] == h["sha256"]
    r = subprocess.run(
        [sys.executable, "-I", "-c", "import sys; print('ran', 'peak' in sys.modules)"],
        env={
            **os.environ,
            "PYTHONUSERBASE": str(base),
            "PYTHONPATH": str(hook),
            peak.ENV_PATH: str(out / "isolated" / "peak_mem.json"),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    # `python -I` ignores the user site and PYTHONPATH, so the loader never runs.
    assert r.returncode == 0 and "ran False" in r.stdout and not (out / "isolated").exists()
    with open(hook / "peak.py", "a", encoding="utf-8") as fh:
        fh.write("# a byte the sha does not name\n")
    got3, err3 = _child(
        {peak.ENV_PATH: str(out / "again" / "peak_mem.json"), "PYTHONUSERBASE": str(base)}, tmp_path, str(hook)
    )
    assert "[peak] Checksum of" in err3 and "sha256" in err3 and got3["path"] is None and not (out / "again").exists()


def test_reduce_names_a_pass_whose_records_never_saw_a_backend():
    d = _rec(1, 0.0, 300.0)
    d.update(
        {
            "argv": ["/kit/opt/kit_opt/__main__.py", "pred"],
            "executable": "/venv/bin/python",
            "backend": {
                "torch_loaded": False,
                "torch_cuda_ready_at": None,
                "jax_loaded": False,
                "jax_backend_ready_at": None,
            },
        }
    )
    e = _rec(2, 1.0, 3.0)
    e.update(
        {
            "argv": ["/kit/stock/check_pins.py"],
            "executable": "/venv/bin/python",
            "backend": {
                "torch_loaded": False,
                "torch_cuda_ready_at": None,
                "jax_loaded": False,
                "jax_backend_ready_at": None,
            },
        }
    )
    doc = peak.reduce([d, e])
    assert doc["peak_alloc_gb"] is None and doc["backend_records"] == 0 and doc["executables"] == ["/venv/bin/python"]
    assert (
        doc["error"].startswith(
            "no recorded process loaded torch or jax. The probe ran in __main__.py, "
            "check_pins.py under /venv/bin/python"
        )
        and "install" in doc["error"]
    )
    f = _rec(3, 0.0, 1.0, torch_alloc=5)
    f["backend"] = {"torch_loaded": True, "torch_cuda_ready_at": 0.5, "jax_loaded": False, "jax_backend_ready_at": None}
    ok = peak.reduce([d, f])
    assert ok["error"] is None and ok["backend_records"] == 1


def test_reduce_verb_exits_3_on_a_refused_pass_and_still_writes_the_document(tmp_path, capsys):
    d = _rec(1, 0.0, 300.0)
    d.update(
        {
            "argv": ["driver.py"],
            "executable": "/h/bin/python",
            "backend": {
                "torch_loaded": False,
                "torch_cuda_ready_at": None,
                "jax_loaded": False,
                "jax_backend_ready_at": None,
            },
        }
    )
    peak._write_atomic(str(tmp_path / "peak_mem.1-1.json"), d)
    assert peak.main(["reduce", str(tmp_path)]) == 3
    out, err = capsys.readouterr()
    assert (
        "[peak] ERROR" in err
        and "The probe ran in driver.py under /h/bin/python" in err
        and "peak_alloc_gb=None" in out
    )
    doc = json.load(open(tmp_path / "peak_mem.json"))
    assert doc["backend_records"] == 0 and doc["error"]


def _venv(path):
    subprocess.run(
        [sys.executable, "-m", "venv", "--system-site-packages", str(path)],
        check=True,
        capture_output=True,
        timeout=180,
    )
    return str(path / "bin" / "python")


def test_install_puts_the_pth_into_each_model_interpreter_and_proves_it(tmp_path):
    hook = tmp_path / "hook"
    h = peak.write_hook(str(hook))
    launcher_py, model_py = _venv(tmp_path / "venv_launcher"), _venv(tmp_path / "venv_model")
    rows = peak.install_pth(str(hook), [launcher_py], prove=True)
    assert (
        rows[0]["error"] is None
        and rows[0]["proved"] is True
        and rows[0]["loader"] == "pth"
        and rows[0]["executable"] == launcher_py
    ), rows
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSAFEPATH")}
    env.update({"PYTHONPATH": str(hook), peak.ENV_PATH: str(tmp_path / "out" / "peak_mem.json")})
    # Remove sitecustomize so that only the .pth loader can start the probe.
    os.remove(hook / "sitecustomize.py")
    r = subprocess.run(
        [model_py, "-c", "import sys; print('peak' in sys.modules)"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0 and r.stdout.strip() == "False" and not (tmp_path / "out").exists()
    rows = peak.install_pth(str(hook), [model_py, str(tmp_path / "nowhere" / "python")], prove=True)
    assert (
        rows[0]["proved"] is True
        and rows[0]["loader"] == "pth"
        and rows[0]["executable"] == model_py
        and rows[0]["pth"].startswith(str(tmp_path / "venv_model"))
    )
    assert (
        rows[1]["proved"] is None
        and rows[1]["error"]
        and "failed to query purelib" in rows[1]["error"]
        or "No such file" in (rows[1]["error"] or "")
    )
    r = subprocess.run(
        [model_py, "-c", "import sys; print('peak' in sys.modules)"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0 and r.stdout.strip() == "True" and peak.per_process_files(str(tmp_path / "out"))
    rec = peak.read(os.path.join(tmp_path / "out", peak.per_process_files(str(tmp_path / "out"))[0]))
    assert rec["executable"] == model_py and rec["loader"] == "pth"
    assert (
        peak.main(["install", str(hook), launcher_py]) == 0
        and peak.main(["install", str(hook), str(tmp_path / "nowhere" / "python")]) == 3
    )


def test_a_forked_child_restarts_the_sampling_with_its_own_record(tmp_path, monkeypatch):
    monkeypatch.setattr(peak, "_PROBE", None)
    monkeypatch.setattr(peak, "_FORK_HOOKED", False)
    code = f"""
import os, sys, time, json
sys.path.insert(0, {os.path.dirname(peak.__file__)!r})
import peak, types
t = types.ModuleType("torch"); cu = types.SimpleNamespace(_init=False, _peak=0)
cu.is_initialized = lambda: cu._init; cu.device_count = lambda: 1; cu.get_device_name = lambda i: "STANDIN"
cu.max_memory_allocated = lambda i: cu._peak; cu.max_memory_reserved = lambda i: cu._peak + 7; t.cuda = cu; sys.modules["torch"] = t
os.environ["{peak.ENV_PATH}"] = {str(tmp_path / "out" / "peak_mem.json")!r}; os.environ["{peak.ENV_HZ}"] = "8"; os.environ["{peak.ENV_FLUSH}"] = "0.3"
p = peak.start()
pid = os.fork()
if pid == 0:
    cu._init = True; cu._peak = 4_000_000_000; time.sleep(1.0); os._exit(0)  # The worker exits through os._exit, so its record comes from the periodic write.
os.waitpid(pid, 0); time.sleep(0.3)
print(json.dumps({{"parent": os.getpid(), "child": pid, "parent_path": p.path}}))
"""
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)},
    )
    assert r.returncode == 0, r.stderr[-800:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    out = tmp_path / "out"
    files = peak.per_process_files(str(out))
    recs = {peak.read(str(out / f))["pid"]: peak.read(str(out / f)) for f in files}
    assert set(recs) == {got["parent"], got["child"]}, files
    par, ch = recs[got["parent"]], recs[got["child"]]
    assert par["forked_from"] is None and par["peak_alloc_gb"] is None and par["stopped"] is True
    assert (
        ch["forked_from"] == got["parent"]
        and ch["peak_alloc_gb"] == 4.0
        and ch["peak_alloc_kind"] == "torch_max_allocated"
        and ch["samples"] >= 2
    )
    # The child exits through os._exit, so its record comes from periodic writes.
    assert ch["stopped"] is False and ch["window"][0] >= par["window"][0]
    doc = peak.reduce(list(recs.values()))
    assert doc["peak_alloc_gb"] == 4.0 and doc["backend_records"] == 1 and doc["unstopped"] == [got["child"]]


def test_a_failed_fork_restart_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(peak, "_PROBE", None)
    monkeypatch.setattr(peak, "_FORK_HOOKED", False)
    code = f"""
import os, sys, time, shutil
sys.path.insert(0, {os.path.dirname(peak.__file__)!r})
import peak
os.environ["{peak.ENV_PATH}"] = {str(tmp_path / "gone" / "peak_mem.json")!r}; os.environ["{peak.ENV_HZ}"] = "8"
p = peak.start()
shutil.rmtree({str(tmp_path / "gone")!r}); open({str(tmp_path / "gone")!r}, "w").close()  # Replace the directory with a file so that the child cannot write.
pid = os.fork()
if pid == 0:
    time.sleep(0.2); os._exit(0)
os.waitpid(pid, 0); print("parent done")
"""
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)},
    )
    assert r.returncode == 0 and "parent done" in r.stdout, r.stderr[-500:]
    assert (
        "[peak] Failed to restart memory sampling in forked pid" in r.stderr
        and "running this child process without a memory record" in r.stderr
    ), r.stderr[-500:]


def test_a_failed_final_write_at_exit_says_so(tmp_path):
    code = f"""
import os, sys, time, shutil
sys.path.insert(0, {os.path.dirname(peak.__file__)!r})
import peak
os.environ["{peak.ENV_PATH}"] = {str(tmp_path / "gone" / "peak_mem.json")!r}; os.environ["{peak.ENV_HZ}"] = "8"
p = peak.start(); time.sleep(0.3)
shutil.rmtree({str(tmp_path / "gone")!r}); open({str(tmp_path / "gone")!r}, "w").close()
print("done")
"""
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)},
    )
    assert (
        r.returncode == 0
        and "done" in r.stdout
        and "[peak] Failed to write" in r.stderr
        and "Falling back to the last periodically saved record" in r.stderr
    ), r.stderr[-500:]


def _record(pid, t0, t1, alloc=None, reserved=None, samples=1):
    """Build a per-process record, with a torch device if `alloc` is given."""
    dev = (
        [
            {
                "device": "cuda:0",
                "kind": "torch",
                "max_allocated_bytes": alloc,
                "max_reserved_bytes": reserved,
                "name": "GPU-X",
                "samples": samples,
            }
        ]
        if alloc is not None
        else []
    )
    ready = t0 + 8.0 if dev else None
    return {
        "schema": peak.SCHEMA,
        "pid": pid,
        "argv": ["-c"],
        "executable": "/usr/local/bin/python",
        "prefix": "/usr/local",
        "loader": "pth",
        "forked_from": None,
        "window": [t0, t1],
        "samples": samples,
        "hz": 2.0,
        "hz_effective": round((samples - 1) / (t1 - t0), 3) if samples > 1 else None,
        "device": "cuda:0" if dev else None,
        "device_name": "GPU-X" if dev else None,
        "devices": dev,
        "peak_alloc_gb": peak._gb(alloc),
        "peak_alloc_kind": "torch_max_allocated" if dev else None,
        "torch_max_allocated_bytes": alloc,
        "torch_max_allocated_gb": peak._gb(alloc),
        "torch_max_reserved_bytes": reserved,
        "torch_max_reserved_gb": peak._gb(reserved),
        "jax_peak_bytes_in_use": None,
        "jax_peak_bytes_in_use_gb": None,
        "jax_bytes_in_use_max": None,
        "jax_bytes_in_use_max_gb": None,
        "jax_bytes_limit": None,
        "jax_bytes_limit_gb": None,
        "xla_env": {},
        "xla_env_at_start": {},
        "xla_effective": peak.xla_effective({}, jax_backend=False),
        "torch_env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"} if dev else {},
        "torch_env_at_start": {},
        "env_source": "backend_ready" if dev else "start",
        "env_ready_at": ready,
        "env_changed_before_backend": bool(dev),
        "backend": {
            "torch_loaded": bool(dev),
            "torch_cuda_ready_at": ready,
            "jax_loaded": False,
            "jax_backend_ready_at": None,
        },
        "instrument": {"file": "hook/peak.py", "sha256": "0" * 64},
        "error": None,
        "n_errors": 0,
        "stopped": True,
    }


PASS_RECORDS = [_record(101, 1000.0, 1460.0, alloc=75_872_761_344, reserved=79_601_598_464, samples=908)] + [
    _record(102 + i, 999.5 + 0.1 * i, 999.55 + 0.1 * i) for i in range(4)
]


def _records_dir(tmp_path):
    d = tmp_path / "records"
    d.mkdir()
    for r in PASS_RECORDS:
        peak._write_atomic(str(d / f"peak_mem.{r['pid']}-{int(r['window'][0] * 1000)}.json"), r)
    return d


def test_reduce_names_unreadable_and_malformed_records_and_reduces_the_rest(tmp_path, capsys):
    d = _records_dir(tmp_path)
    (d / "peak_mem.999-1.json").write_text("{not json")  # Truncated JSON record.
    peak._write_atomic(str(d / "peak_mem.998-1.json"), {"schema": peak.SCHEMA, "pid": 998})
    assert peak.main(["reduce", str(d)]) == 0
    out, _ = capsys.readouterr()
    assert "unreadable=['peak_mem.999-1.json']" in out and "malformed=['peak_mem.998-1.json']" in out
    doc = json.load(open(d / "peak_mem.json"))
    assert (
        doc["records"] == 5
        and doc["peak_alloc_gb"] == 75.873
        and [u["file"] for u in doc["unreadable"]] == ["peak_mem.999-1.json"]
        and [m["file"] for m in doc["malformed"]] == ["peak_mem.998-1.json"]
    )
    for f in os.listdir(d):
        if f.startswith("peak_mem.") and f not in ("peak_mem.999-1.json", "peak_mem.998-1.json", "peak_mem.json"):
            os.remove(d / f)
    assert peak.main(["reduce", str(d)]) == 2
    assert "none could be read" in capsys.readouterr().err


def test_xla_effective_names_the_two_mem_fraction_names_conflict():
    from opt_core.mem import peak

    e = peak.xla_effective({"XLA_CLIENT_MEM_FRACTION": "0.9", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.5"})
    assert (
        e["conflict"] is True
        and e["pool"] is False
        and "both set" in e["note"]
        and e["source"]["mem_fraction"] == "XLA_CLIENT_MEM_FRACTION"
    )
    one = peak.xla_effective({"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.5"})
    assert one["conflict"] is False and one["mem_fraction"] == 0.5 and one["pool"] is True
    assert peak.xla_effective({}, jax_backend=False)["conflict"] is False
