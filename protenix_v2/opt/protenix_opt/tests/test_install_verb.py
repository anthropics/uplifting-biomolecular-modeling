"""Tests for `run.sh install`, the weights download step and the environment definition."""

import hashlib
import json
import os
import re
import subprocess
import sys
import types

import pytest

from protenix_opt import _frozen, manifest, weights

OPT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TREE = os.path.dirname(os.path.dirname(OPT))
PINS = json.load(open(os.path.join(TREE, "stock", "PINS.json"), encoding="utf-8"))


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fake_pins(payloads):
    """Return a PINS-like dict with the hashes of `payloads` {relpath: bytes}."""
    files = {
        rel: {"sha256": _sha(b), "bytes": len(b)} for rel, b in payloads.items() if rel != manifest.CHECKPOINT_RELPATH
    }
    return {
        "checkpoint": {
            "file": manifest.CHECKPOINT_RELPATH,
            "sha256": _sha(payloads[manifest.CHECKPOINT_RELPATH]),
            "root_env": "PROTENIX_ROOT_DIR",
        },
        "data_caches": {"files": files},
    }


PAYLOADS = {
    manifest.CHECKPOINT_RELPATH: b"ckpt-bytes",
    "common/components.cif": b"ccd",
    "common/release_date_cache.json": b"{}",
}


def writer(root, payloads):
    """Return a stub of upstream's downloader that writes missing payloads under root."""
    calls = []

    def route():
        calls.append(1)
        for rel, b in payloads.items():
            p = os.path.join(root, rel)
            if not os.path.isfile(p):
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "wb") as fh:
                    fh.write(b)

    return route, calls


@pytest.fixture()
def memo(tmp_path, monkeypatch):
    monkeypatch.setenv(manifest.CACHE_DIR_ENV, str(tmp_path / "memo"))  # Keep the hash cache out of ~/.cache.
    return tmp_path


def test_wanted_is_every_file_the_stock_cli_downloads():
    assert set(weights.wanted(PINS)) == set(_frozen.relpaths(manifest.CHECKPOINT_NAME, use_template=True))
    assert weights.wanted(PINS)[0] == PINS["checkpoint"]["file"] == manifest.CHECKPOINT_RELPATH
    assert len(weights.wanted(PINS)) == 7 and all(
        len(e["sha256"]) == 64 and e["bytes"] > 0 for e in PINS["data_caches"]["files"].values()
    )


def test_empty_dir_fetched_then_ok(memo):
    root = str(memo / "w")
    pins = fake_pins(PAYLOADS)
    route, calls = writer(root, PAYLOADS)
    lines = []
    assert weights.main([root], route=route, log=lines.append) == weights.EXIT_OK
    assert calls == [1] and all(os.path.isfile(os.path.join(root, r)) for r in weights.wanted(pins) if r in PAYLOADS)
    assert any(l.endswith(f"export PROTENIX_ROOT_DIR={root}") and "WEIGHTS OK: 3/3" in l for l in lines), lines
    assert any("WEIGHTS pinned" in l for l in lines)


def test_present_files_are_kept_and_upstream_is_not_called(memo):
    root = str(memo / "w")
    route, calls = writer(root, PAYLOADS)
    route()
    calls.clear()

    def refuse():
        raise AssertionError("upstream must not run when nothing is absent")

    lines = []
    assert weights.main([root], route=refuse, log=lines.append) == weights.EXIT_OK
    assert sum("already exists, will be kept" in l for l in lines) == 3


def test_a_file_off_its_pin_is_refused_by_name_and_left_in_place(memo):
    root = str(memo / "w")
    route, _ = writer(root, {**PAYLOADS, "common/components.cif": b"tampered"})
    lines = []
    assert weights.main([root], route=route, log=lines.append) == weights.EXIT_FAIL
    assert any("common/components.cif: checksum mismatch, expected sha256 " in l and ", got " in l for l in lines), (
        lines
    )
    assert any(l.startswith(f"{weights.PREFIX} ERROR: 1 of 3") for l in lines)
    assert open(os.path.join(root, "common/components.cif"), "rb").read() == b"tampered"


def test_checkpoint_off_its_pin_is_refused(memo):
    root = str(memo / "w")
    route, _ = writer(root, {**PAYLOADS, manifest.CHECKPOINT_RELPATH: b"other-model"})
    lines = []
    assert weights.main([root], route=route, log=lines.append) == weights.EXIT_FAIL
    assert any("WEIGHTS unknown" in l for l in lines) and any(
        "ERROR: 1 of 3" in l and manifest.CHECKPOINT_RELPATH in l for l in lines
    ), lines


def test_a_failed_transfer_names_what_is_absent(memo):
    root = str(memo / "w")
    lines = []

    def broken():
        raise OSError("connection reset")

    assert weights.main([root], route=broken, log=lines.append) == weights.EXIT_FAIL
    assert any("Failed to download the Protenix data caches: OSError: connection reset" in l for l in lines)
    assert any("FAILED: 3 of 3 files not found" in l for l in lines)


def test_a_partial_transfer_checks_what_arrived_and_names_the_rest(memo):
    root = str(memo / "w")
    lines = []
    caches = {rel: b for rel, b in PAYLOADS.items() if rel != manifest.CHECKPOINT_RELPATH}
    write_caches, _ = writer(root, caches)

    def partial():
        write_caches()
        raise OSError("HTTP Error 403: Forbidden")

    assert weights.main([root], route=partial, log=lines.append) == weights.EXIT_FAIL
    assert any("Data caches verified: 2/2" in l for l in lines), lines
    assert any("FAILED: 1 of 3 files not found" in l and manifest.CHECKPOINT_RELPATH in l for l in lines), lines
    assert not any(l.startswith(weights.PREFIX + " ERROR") for l in lines)
    os.makedirs(os.path.join(root, os.path.dirname(manifest.CHECKPOINT_RELPATH)), exist_ok=True)
    with open(os.path.join(root, manifest.CHECKPOINT_RELPATH), "wb") as fh:
        fh.write(PAYLOADS[manifest.CHECKPOINT_RELPATH])
    lines2 = []

    def refuse():
        raise AssertionError("upstream must not be called when every file is present")

    assert weights.main([root], route=refuse, log=lines2.append) == weights.EXIT_OK
    assert any("WEIGHTS OK: 3/3" in l for l in lines2)


def test_an_absent_checkpoint_is_asked_for_and_never_downloaded(memo):
    root = str(memo / "w")
    lines = []
    writer(root, {rel: b for rel, b in PAYLOADS.items() if rel != manifest.CHECKPOINT_RELPATH})[0]()
    assert weights.main([root], route=lambda: pytest.fail("upstream was called"), log=lines.append) == weights.EXIT_FAIL
    assert any(l.endswith("save them as " + os.path.join(root, manifest.CHECKPOINT_RELPATH)) for l in lines), lines


def test_upstreams_routine_is_handed_a_stand_in_checkpoint_directory():
    import inspect

    src = inspect.getsource(weights.upstream_route)
    assert (
        'tempfile.mkdtemp(prefix="protenix-opt-ckptdir-")' in src
        and 'CHECKPOINT_NAME + ".pt"' in src
        and '"load_checkpoint_dir": standin' in src
    )
    assert 'inference_configs["load_checkpoint_dir"]' not in src


def test_usage():
    assert (
        weights.main([]) == weights.EXIT_USAGE
        and weights.main(["--weights"]) == weights.EXIT_USAGE
        and weights.main(["a", "b"]) == weights.EXIT_USAGE
    )


@pytest.fixture(autouse=True)
def _pins(monkeypatch, request):
    if "memo" in request.fixturenames:
        from protenix_opt import stack

        monkeypatch.setattr(stack, "pins", lambda: fake_pins(PAYLOADS))


def test_upstream_route_binds_after_the_root_and_refuses_a_stale_import(tmp_path, monkeypatch):
    rec = {}

    def install(root_seen):
        cd = types.ModuleType("configs.configs_data")
        cd.PROTENIX_ROOT_DIR = root_seen
        cd.data_configs = {"ccd_components_file": os.path.join(root_seen, "common/components.cif"), "template": {}}
        ci = types.ModuleType("configs.configs_inference")
        ci.PROTENIX_ROOT_DIR = root_seen
        ci.inference_configs = {"load_checkpoint_dir": os.path.join(root_seen, "checkpoint")}
        pkg = types.ModuleType("configs")
        pkg.configs_data = cd
        pkg.configs_inference = ci
        ri = types.ModuleType("runner.inference")
        ri.download_inference_cache = lambda configs: rec.setdefault("configs", configs)
        rpkg = types.ModuleType("runner")
        rpkg.inference = ri
        for name, mod in {
            "configs": pkg,
            "configs.configs_data": cd,
            "configs.configs_inference": ci,
            "runner": rpkg,
            "runner.inference": ri,
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)

    pytest.importorskip("ml_collections")
    root = str(tmp_path / "w")
    monkeypatch.delenv("PROTENIX_ROOT_DIR", raising=False)
    install("/elsewhere")
    with pytest.raises(RuntimeError, match="was already imported with PROTENIX_ROOT_DIR='/elsewhere'"):
        weights.upstream_route(root)
    install(root)
    weights.upstream_route(root)()
    assert os.environ["PROTENIX_ROOT_DIR"] == root
    c = rec["configs"]
    assert (
        c.model_name == manifest.CHECKPOINT_NAME
        and c.use_template is True
        and c["data"]["ccd_components_file"].startswith(root)
    )
    assert c.load_checkpoint_dir != os.path.join(root, "checkpoint") and os.path.isfile(
        os.path.join(c.load_checkpoint_dir, manifest.CHECKPOINT_NAME + ".pt")
    )
    assert os.path.getsize(
        os.path.join(c.load_checkpoint_dir, manifest.CHECKPOINT_NAME + ".pt")
    ) == 0 and not os.path.exists(os.path.join(root, "checkpoint", manifest.CHECKPOINT_NAME + ".pt"))


def _run_sh(*args, env=None):
    return subprocess.run(
        ["bash", os.path.join(TREE, "run.sh"), *args], capture_output=True, text=True, cwd=TREE, env=env, timeout=120
    )


def test_run_sh_install_usage_errors():
    r = _run_sh("install", "--weights")
    assert r.returncode == 2 and "install --weights takes a directory" in r.stderr
    r = _run_sh("install", "--weights", "--verbose")
    assert r.returncode == 2
    r = _run_sh("install", "--weights=")
    assert r.returncode == 2 and "takes a directory" in r.stderr
    r = _run_sh("install", "--config", "h100")
    assert r.returncode == 2 and "install does not accept --config or --mode" in r.stderr


def test_run_sh_install_is_pip_then_pins_then_weights():
    text = open(os.path.join(TREE, "run.sh"), encoding="utf-8").read()
    block = text[text.index('if [ "$CMD" = install ]') : text.index("\nfi\n", text.index('if [ "$CMD" = install ]'))]
    i_pip, i_pins, i_w = (
        block.index('python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt"'),
        block.index('python -I "$HERE/stock/check_pins.py"'),
        block.index("python -m protenix_opt.weights"),
    )
    assert i_pip < i_pins < i_w
    assert '${PIPARGS[@]+"${PIPARGS[@]}"}' in block
    assert re.search(r"(?m)^case \"\$CMD\" in pred\|check\|warm\|install\) ;; \*\) usage ;; esac$", text)


def test_check_pins_is_stdlib_and_reads_the_pinned_wheel():
    import importlib.util

    spec = importlib.util.spec_from_file_location("ptx_check_pins", os.path.join(TREE, "stock", "check_pins.py"))
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    src = open(os.path.join(TREE, "stock", "check_pins.py"), encoding="utf-8").read()
    assert not re.search(r"(?m)^(from|import) (torch|protenix|opt_core|protenix_opt)\b", src)
    rec = cp.wheel_record(os.path.join(TREE, PINS["wheel"]["file"]))
    assert (
        len(rec) > 100
        and all(k.endswith(".py") and len(v) == 64 for k, v in rec.items())
        and "runner/inference.py" in rec
    )
    assert cp.stack_line([]) is None and cp.stack_line([("torch", "2.9.0+cu128", "2.13.0+cu130")]).startswith(
        "STACK differs from the expected versions: torch 2.9.0+cu128, expected 2.13.0+cu130"
    )
    assert set(cp.STACK_DISTS) <= set(PINS["pinned_stack"])


def _lock():
    """Parse requirements.lock into {name: version}."""
    from urllib.parse import unquote

    lock = {}
    for line in open(os.path.join(TREE, "environment", "requirements.lock"), encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if " @ " in line:
            k, url = line.split(" @ ", 1)
            assert re.search(r"#sha256=[0-9a-f]{64}$", url), line
            lock[k.lower().replace("_", "-")] = unquote(url.rsplit("/", 1)[1]).split("-")[1]
        elif "==" in line:
            k, v = line.split("==", 1)
            lock[k.lower().replace("_", "-")] = v
    return lock


def test_lock_restates_the_pinned_stack():
    lock, st = _lock(), PINS["pinned_stack"]
    for k in ("torch", "triton", "cuequivariance-torch", "cuequivariance-ops-torch-cu13"):
        assert lock[k] == st[k], k
    assert st["torch"].endswith("+cu" + st["cuda"].replace(".", "")) and lock["nvidia-cuda-runtime"].startswith(
        st["cuda"] + "."
    )
    assert lock["protenix"] == PINS["protenix_version"] and st["python"] == PINS["python"]
    assert "protenix-opt" not in lock and "opt-core" not in lock
    assert not [
        l for l in open(os.path.join(TREE, "environment", "requirements.lock"), encoding="utf-8") if l.startswith("-")
    ]
    urls = [
        l.split(" @ ", 1)
        for l in open(os.path.join(TREE, "environment", "requirements.lock"), encoding="utf-8")
        if " @ " in l and not l.startswith("#")
    ]
    assert sorted(k for k, _ in urls) == ["torch", "torchvision", "triton"] and all(
        u.startswith("https://download.pytorch.org/whl/") for _, u in urls
    )


def test_environment_dockerfile_builds_the_pinned_stack():
    df = open(os.path.join(TREE, "environment", "Dockerfile"), encoding="utf-8").read()
    st = PINS["pinned_stack"]
    m = re.search(r"^FROM (\S+)$", df, re.M)
    assert m and m.group(1).startswith(f"nvidia/cuda:{st['cuda']}.") and "-devel-ubuntu24.04" in m.group(1), (
        m and m.group(1)
    )
    assert f"cpython-{PINS['python']}+" in df
    assert (
        "COPY protenix_v2/environment/requirements.lock " in df and f"COPY protenix_v2/{PINS['wheel']['file']} " in df
    )
    assert (
        "grep -E '^pip==' /tmp/requirements.lock | xargs python -m pip install" in df
        and "pip install --no-cache-dir --no-deps -r /tmp/stack.txt" in df
        and "index-url" not in df
        and 'python -c "import protenix.model.layer_norm"' in df
    )
    assert (
        "RUN bash run.sh install" in df
        and not re.search(r"(?m)^ENV .*PROTENIX_ROOT_DIR", df)
        and "NUM_THREADS" not in df
    )
    assert re.search(
        r"(?m)^From: protenix_v2-kit:",
        open(os.path.join(TREE, "environment", "apptainer.def"), encoding="utf-8").read(),
    )
