"""Tests for the pinned upstream source, its patches, `check_pins.py` and `unpack_src.sh`."""

import json
import os
import importlib.util
import subprocess
import sys

import pytest

from .conftest import TREE

STOCK = os.path.join(TREE, "stock")


def _archive_or_skip(pins):
    """Return the upstream source archive, or skip if this kit does not bundle it."""
    archive = os.path.join(STOCK, pins["upstream"]["archive"]["file"])
    if not os.path.isfile(archive):
        pytest.skip(
            f"stock/{pins['upstream']['archive']['file']} is not in this tree: the install clones upstream.repo at "
            "upstream.commit instead (stock/unpack_src.sh)"
        )
    return archive


def _without_change_note(path):
    """Return a file's bytes without our change note, which the patch doesn't add."""
    blocks = open(path, "rb").read().split(b"\n\n")
    return b"\n\n".join(block for block in blocks if not block.startswith(b"# Modified by Anthropic PBC"))


def test_pins_names_the_present_files():
    pins = json.load(open(os.path.join(STOCK, "PINS.json")))
    assert os.path.isfile(os.path.join(STOCK, "unpack_src.sh")) and os.path.isfile(os.path.join(STOCK, "check_pins.py"))
    assert os.path.isfile(os.path.join(os.path.dirname(STOCK), pins["freeze"]["file"]))
    assert pins["upstream"]["commit"] == "bc32b22ff5902e3daffd5d1f7203d7f2ab6cb997"
    for rel in pins["stock_files"]:
        assert os.path.isfile(os.path.join(STOCK, "src", rel)), rel
    assert list(pins["variants"]) == ["p2"]
    spec = pins["variants"]["p2"]
    assert set(spec["checkpoint"]) >= {"file", "url", "sha256", "bytes"} and len(spec["checkpoint"]["sha256"]) == 64
    assert spec["converted"]["file"] == "of3_ported_weights.bin.zst" and len(spec["converted"]["sha256"]) == 64
    assert pins["stock_proof"]["must_be_absent_prefixes"] == [
        "AF3_JAX_",
        "AF3P_",
        "AF3_FLASHPAIRFORMER",
        "AF3_DIFFUSION_HOIST",
    ]
    assert set(pins["stock_proof"]["prefix_owners"]) == set(pins["stock_proof"]["must_be_absent_prefixes"])


def test_src_tree_is_the_archive_minus_test_data():
    assert not os.path.exists(os.path.join(STOCK, "src", "src", "alphafold3", "test_data"))
    assert os.path.isfile(os.path.join(STOCK, "src", "run_alphafold.py")) and os.path.isfile(
        os.path.join(STOCK, "src", "uv.lock")
    )


def test_check_pins_reports_on_a_box_without_the_stack():
    p = subprocess.run(
        [sys.executable, "-I", os.path.join(STOCK, "check_pins.py"), "--py", "/nonexistent/python", "--json"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p.returncode == 3, p.stderr
    rep = json.loads(p.stdout)
    assert rep["files"]["ok"] is True and rep["interpreter"]["ok"] is False and rep["ok"] is False


def _pins_env(**overrides):
    pins = json.load(open(os.path.join(STOCK, "PINS.json")))
    env = dict(os.environ)
    env.update(pins["image"]["env"])
    env.update(overrides)
    return env


def _check_pins(env, *extra):
    return subprocess.run(
        [sys.executable, "-I", os.path.join(STOCK, "check_pins.py"), "--py", "/nonexistent/python", *extra],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


def test_env_pins_note_or_drift_never_refuse():
    rep = json.loads(_check_pins(_pins_env(XLA_PYTHON_CLIENT_PREALLOCATE="false"), "--json").stdout)
    assert rep["env"]["met"] is True and rep["env"]["drift"] == []
    var = rep["env"]["vars"]["XLA_PYTHON_CLIENT_PREALLOCATE"]
    assert (var["expected"], var["actual"], var["met"]) == ("true", "false", True) and var["note"].startswith(
        "XLA_PYTHON_CLIENT_PREALLOCATE=false "
    )
    assert rep["env"]["notes"] == [var["note"]]

    p = _check_pins(_pins_env(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_CLIENT_MEM_FRACTION="0.5"), "--quiet")
    notes = [ln for ln in p.stderr.splitlines() if ln.startswith("[af3-jax-opt] NOTE XLA_")]
    assert (
        len(notes) == 2
        and "XLA_PYTHON_CLIENT_PREALLOCATE=false" in notes[0]
        and "XLA_CLIENT_MEM_FRACTION=0.5" in notes[1]
    )
    assert "NOTE XLA_" not in p.stdout and "PINS drift" not in p.stderr

    rep = json.loads(_check_pins(_pins_env(), "--json").stdout)
    assert (
        rep["env"]["met"] is True
        and rep["env"]["notes"] == []
        and rep["env"]["drift"] == []
        and all("note" not in v for v in rep["env"]["vars"].values())
    )

    rep = json.loads(_check_pins(_pins_env(XLA_FLAGS="--xla_gpu_enable_triton_gemm=true"), "--json").stdout)
    assert rep["env"]["met"] is False and rep["env"]["vars"]["XLA_FLAGS"]["met"] is False and rep["env"]["notes"] == []
    assert (
        rep["env"]["drift"]
        == ["XLA_FLAGS='--xla_gpu_enable_triton_gemm=true' (pinned '--xla_gpu_enable_triton_gemm=false')"]
        and rep["drift"] == rep["env"]["drift"]
    )
    p = _check_pins(_pins_env(XLA_FLAGS="--xla_gpu_enable_triton_gemm=true"), "--quiet")
    drift = [ln for ln in p.stderr.splitlines() if ln.startswith("[af3-jax-opt] PINS drift ")]
    assert drift == [
        (
            "[af3-jax-opt] PINS drift XLA_FLAGS='--xla_gpu_enable_triton_gemm=true' (pinned "
            "'--xla_gpu_enable_triton_gemm=false') differs from the tested setup. Continuing anyway."
        )
    ], p.stderr
    assert "env=drift" in p.stdout

    env_unset = _pins_env()
    env_unset.pop("XLA_CLIENT_MEM_FRACTION")
    rep = json.loads(_check_pins(env_unset, "--json").stdout)
    assert rep["env"]["met"] is False and rep["env"]["vars"]["XLA_CLIENT_MEM_FRACTION"] == {
        "expected": "0.95",
        "actual": None,
        "met": False,
        "drift": "XLA_CLIENT_MEM_FRACTION=unset (pinned '0.95')",
    }


def test_stock_patches_are_present_and_named_in_the_declared_exception():
    pins = json.load(open(os.path.join(STOCK, "PINS.json")))
    patches = pins["upstream"]["patches"]
    assert [p["file"] for p in patches] == ["patches/04_of3_empty_template_restype_gap.diff"]
    for p in patches:
        assert os.path.isfile(os.path.join(STOCK, p["file"])), p["file"]
        body = open(os.path.join(STOCK, p["file"]), encoding="utf-8").read()
        for rel in p["touches"]:
            assert f"--- a/{rel}" in body and f"+++ b/{rel}" in body, rel
            assert rel in pins["stock_files"], rel
    assert (
        "id" not in pins["image"]
        and "base" not in pins["image"]
        and isinstance(pins["image"]["tested_on"], str)
        and "docker/Dockerfile" in pins["image"]["tested_on"]
    )


def test_stock_src_differs_from_upstream_in_exactly_the_declared_exception(tmp_path):
    """Check that stock/src/src matches upstream except for the declared patch."""
    import tarfile

    pins = json.load(open(os.path.join(STOCK, "PINS.json")))
    archive = _archive_or_skip(pins)
    prefix = "alphafold3-bc32b22f/"  # Matches the git-archive --prefix in PINS.json.
    excludes = tuple(pins["upstream"]["src_dir"]["excludes"])
    with tarfile.open(archive) as tf:
        tf.extractall(tmp_path, filter="data")
    pristine_root = os.path.join(tmp_path, prefix.rstrip("/"), "src")
    stock_root = os.path.join(STOCK, "src", "src")

    pristine_files = {}
    for dirpath, _dirs, files in os.walk(pristine_root):
        rel_dir = os.path.relpath(dirpath, pristine_root)
        for fn in files:
            rel = os.path.normpath(os.path.join(rel_dir, fn))
            if any(rel.replace(os.sep, "/").startswith(ex[len("src/") :].rstrip("/")) for ex in excludes):
                continue
            pristine_files[rel] = os.path.join(dirpath, fn)

    differing = []
    missing = []
    for rel, pristine_path in pristine_files.items():
        stock_path = os.path.join(stock_root, rel)
        if not os.path.isfile(stock_path):
            missing.append(rel)
            continue
        if open(pristine_path, "rb").read() != open(stock_path, "rb").read():
            differing.append(rel.replace(os.sep, "/"))
    assert not missing, f"present upstream, missing from stock/src: {missing}"

    declared = {p["touches"][0] for p in pins["upstream"]["patches"]}
    for rel in pins["upstream"]["patches"][0]["touches"]:
        assert rel.startswith("src/")
    declared_rel = {d[len("src/") :] for d in declared}
    assert set(differing) == declared_rel, (
        f"stock/src diverges from upstream outside the declared exception: {set(differing) - declared_rel}"
    )

    rel = next(iter(declared_rel))
    pristine_bytes = open(pristine_files[rel], "rb").read()
    patched_copy = tmp_path / "patched_copy.py"
    patched_copy.write_bytes(pristine_bytes)
    patch_path = os.path.join(STOCK, pins["upstream"]["patches"][0]["file"])
    r = subprocess.run(
        ["patch", "-p0", str(patched_copy)], stdin=open(patch_path, "rb"), capture_output=True, timeout=30
    )
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert patched_copy.read_bytes() == _without_change_note(os.path.join(stock_root, rel))


def _load_check_pins():
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_pins_under_test", os.path.join(STOCK, "check_pins.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _interpreter_shim(tmp_path, version, packages):
    """Write a fake interpreter that reports the given Python and package versions."""
    shim = tmp_path / f"python-{version}"
    shim.write_text("#!/bin/sh\ncat <<'EOF'\n" + json.dumps({"python": version, "packages": packages}) + "\nEOF\n")
    shim.chmod(0o755)
    return str(shim)


def test_python_pin_accepts_patch_level_differences_only(tmp_path):
    cp = _load_check_pins()
    pins = json.load(open(os.path.join(STOCK, "PINS.json")))
    assert pins["image"]["python_version"] == "3.12.1"
    want = cp.freeze_versions(pins)
    good = {n: want[n.lower().replace("_", "-")] for n in pins["check_packages"]}
    assert all(good.values())

    rep = cp.interpreter_report(_interpreter_shim(tmp_path, "3.12.1", good), pins)
    assert (
        rep["ok"] is True
        and rep["met"] is True
        and rep["drift"] == []
        and "python_note" not in rep
        and "python_version_expected" not in rep
    )

    rep = cp.interpreter_report(_interpreter_shim(tmp_path, "3.12.3", good), pins)
    assert rep["ok"] is True and rep["met"] is True and rep["python_version_expected"] == "3.12.1"
    assert rep["python_note"] == "python 3.12.3 differs from the pinned 3.12.1 in patch level only. Continuing."
    assert all(d["met"] for d in rep["packages"].values())

    for other in ("3.11.9", "3.13.0"):
        rep = cp.interpreter_report(_interpreter_shim(tmp_path, other, good), pins)
        assert (
            rep["ok"] is True
            and rep["met"] is False
            and rep["drift"] == [f"python={other} (pinned 3.12.1)"]
            and "python_note" not in rep
        ), other

    bad = dict(good)
    bad[pins["check_packages"][0]] = "0.0.0"
    rep = cp.interpreter_report(_interpreter_shim(tmp_path, "3.12.3", bad), pins)
    n0 = pins["check_packages"][0]
    assert (
        rep["ok"] is True
        and rep["met"] is False
        and rep["packages"][n0]["met"] is False
        and rep["drift"] == [f"{n0}=0.0.0 (pinned {good[n0]})"]
    )

    def run(version, *extra):
        return subprocess.run(
            [
                sys.executable,
                "-I",
                os.path.join(STOCK, "check_pins.py"),
                "--py",
                _interpreter_shim(tmp_path, version, good),
                *extra,
            ],
            capture_output=True,
            text=True,
            timeout=120,
            env=_pins_env(),
        )

    p = run("3.12.3", "--quiet")
    notes = [l for l in p.stderr.splitlines() if l.startswith("[af3-jax-opt] NOTE")]
    assert notes == [
        "[af3-jax-opt] NOTE python 3.12.3 differs from the pinned 3.12.1 in patch level only. Continuing."
    ], p.stderr
    assert "NOTE" not in p.stdout and "interpreter=ok" in p.stdout
    p = run("3.12.1", "--quiet")
    assert "NOTE" not in p.stderr and "interpreter=ok" in p.stdout
    p = run("3.13.0", "--quiet")
    assert (
        "NOTE" not in p.stderr
        and "[af3-jax-opt] PINS drift python=3.13.0 (pinned 3.12.1) differs from the tested setup. Continuing anyway."
        in p.stderr
        and "interpreter=drift" in p.stdout
    )
    rep = json.loads(run("3.12.3", "--json").stdout)
    assert rep["interpreter"]["ok"] is True and rep["interpreter"]["python_note"].startswith("python 3.12.3 differs")


def test_torch_is_held_to_the_locks_release_not_its_build():
    spec = importlib.util.spec_from_file_location("check_pins", os.path.join(STOCK, "check_pins.py"))
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    e = cp.package_entry("torch", "2.7.1+cpu", "2.7.1+cu126")
    assert (
        e["met"] is True
        and "drift" not in e
        and e["note"].startswith("torch=2.7.1+cu126 is a different build of the pinned version (2.7.1+cpu)")
    )
    assert cp.package_entry("torch", "2.7.1+cpu", "2.7.1+cpu") == {
        "expected": "2.7.1+cpu",
        "actual": "2.7.1+cpu",
        "met": True,
    }
    assert cp.package_entry("torch", "2.7.1+cpu", "2.7.1")["met"] is True
    assert cp.package_entry("torch", "2.7.1+cpu", "2.8.0+cpu") == {
        "expected": "2.7.1+cpu",
        "actual": "2.8.0+cpu",
        "met": False,
        "drift": "torch=2.8.0+cpu (pinned 2.7.1+cpu)",
    }
    assert cp.package_entry("torch", "2.7.1+cpu", None) == {
        "expected": "2.7.1+cpu",
        "actual": None,
        "met": False,
        "drift": "torch=absent (pinned 2.7.1+cpu)",
    }
    assert cp.package_entry("jax", "0.10.2", "0.10.2+local")["drift"] == "jax=0.10.2+local (pinned 0.10.2)"
    assert cp.LOCAL_TAG_FREE == ("torch",)


def test_unpack_src_lays_out_the_archive_with_the_patches_applied(tmp_path):
    pins = json.load(open(os.path.join(STOCK, "PINS.json")))
    _archive_or_skip(pins)
    dest = tmp_path / "af3src"
    r = subprocess.run(["bash", os.path.join(STOCK, "unpack_src.sh"), str(dest)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = [l for l in r.stdout.splitlines() if l.startswith("[af3-jax-opt] STOCK SOURCE")]
    assert (
        lines[0].startswith(
            "[af3-jax-opt] STOCK SOURCE route=archive file=stock/" + pins["upstream"]["archive"]["file"]
        )
        and lines[1]
        == f"[af3-jax-opt] STOCK SOURCE patches={len(pins['upstream']['patches'])} applied "
        "(stock/PINS.json upstream.patches)"
    )
    assert (dest / "run_alphafold.py").is_file() and (dest / "convert_of3_weights.py").is_file()
    for p in pins["upstream"]["patches"]:
        for rel in p["touches"]:
            assert (dest / rel).read_bytes() == _without_change_note(os.path.join(STOCK, "src", rel)), rel
    again = subprocess.run(["bash", os.path.join(STOCK, "unpack_src.sh"), str(dest)], capture_output=True, text=True)
    assert again.returncode == 2 and "not empty" in again.stderr
