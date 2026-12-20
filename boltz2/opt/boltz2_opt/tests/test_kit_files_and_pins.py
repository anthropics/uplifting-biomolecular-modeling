import hashlib

"""Tests for bundled kit files, the boltz version pin check, and the config and run.sh."""
import importlib.util
import os
import re
import shutil
import subprocess
import sys

import pytest

from .. import modes, stack
from . import _stubs


def test_every_carried_kit_file_is_present():
    problems, shas = stack.check_kit_files()
    assert problems == [] and len(shas) == len(stack.read_sums())
    assert sum(rel.endswith(".py") for rel in shas) >= 30, (
        "the trunk / hoist add-ons plus the lever sources under opt/forward"
    )
    for rel in (
        "forward/trunk_levers/boltz_trunk_levers.py",
        "forward/trunk_levers/boltz_flash_triattn_patch.py",
        "forward/trunk_levers/src/bz_worker_lev.py",
        "forward/trunk_levers/src/bz_worker_levf2.py",
        "forward/dit_hoist/src/boltz_dit_hoist.py",
        "forward/dit_hoist/src/boltz_graph_patch.py",
        "forward/dit_hoist/src/make_worker_variant.py",
    ):
        assert rel in shas


def test_kit_files_checked_before_staging(tmp_path, monkeypatch):
    target = os.path.join(stack.opt_dir(), "forward/trunk_levers/boltz_trunk_levers.py")
    real_isfile = os.path.isfile
    monkeypatch.setattr(stack.os.path, "isfile", lambda p: False if p == target else real_isfile(p))
    with pytest.raises(RuntimeError) as e:
        stack.stage("exact", str(tmp_path / "w"))
    assert "missing" in str(e.value) and "boltz_trunk_levers.py" in str(e.value)
    plan = stack.gate("exact", need_gpu=False, need_cache=False, check_pins=False)
    assert plan["kit_ok"] is False and any("boltz_trunk_levers.py" in r for r in plan["reasons"])


def test_stage_derives_the_variant_with_the_kit_script(tmp_path):
    st = stack.stage("exact", str(tmp_path / "w"))
    assert (
        os.path.isfile(st["worker"])
        and "worker variant written" in st["variant_line"]
        and "sampler code inserted" in st["variant_line"]
    )
    txt = open(st["worker"]).read()
    assert (
        "import boltz_trunk_levers as _LEV" in txt
        and "import boltz_dit_hoist as _DH" in txt
        and "import boltz_graph_patch as _BGP" in txt
    )
    assert set(st["files"]) >= {
        "boltz_trunk_levers.py",
        "boltz_graph_patch.py",
        "boltz_dit_hoist.py",
        "make_worker_variant.py",
        "bz_worker_lev.py",
    }
    assert "boltz_flash_triattn_patch.py" not in st["files"]
    st2 = stack.stage("fast", str(tmp_path / "w2"))
    assert (
        "boltz_flash_triattn_patch.py" in st2["files"]
        and "import boltz_flash_triattn_patch as F2P" in open(st2["worker"]).read()
    )
    assert (
        stack.worker_name("exact") == "bz_worker_lev.py+bz2dit"
        and stack.worker_name("fast") == "bz_worker_levf2.py+bz2dit"
    )


def _check_pins_module():
    p = os.path.join(stack.tree_dir(), "stock", "check_pins.py")
    spec = importlib.util.spec_from_file_location("cp", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_check_pins_accepts_the_pinned_tree_and_refuses_a_modified_one(tmp_path):
    site = _stubs.unpack_wheel(str(tmp_path / "site"))
    code = (
        "import sys, importlib.util; sys.path.insert(0, %r); spec = importlib.util.spec_from_file_location('cp', "
        "%r); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); bad, d = m.check(m.pins()); "
        "print(bad, d['pinned'], d['n_py_files'])"
    )
    cp = os.path.join(stack.tree_dir(), "stock", "check_pins.py")
    r = subprocess.run([sys.executable, "-c", code % (site, cp)], capture_output=True, text=True)
    assert r.stdout.strip() == "[] True 107", r.stdout + r.stderr
    with open(os.path.join(site, "boltz", "main.py"), "a") as fh:
        fh.write("\n# modified\n")
    r = subprocess.run([sys.executable, "-c", code % (site, cp)], capture_output=True, text=True)
    assert "expected 107 .py files" in r.stdout and "False" in r.stdout
    r = subprocess.run(
        [sys.executable, cp, "--quiet"],
        capture_output=True,
        text=True,
        env={"PATH": os.environ["PATH"], "PYTHONPATH": site},
    )
    assert r.returncode == 3 and "expected 107 .py files" in r.stderr


def test_check_pins_refuses_another_distribution_version(tmp_path):
    site = _stubs.unpack_wheel(str(tmp_path / "site"))
    info = os.path.join(site, "boltz-2.2.1.dist-info")
    meta = open(os.path.join(info, "METADATA")).read()
    assert "Version: 2.2.1" in meta
    open(os.path.join(info, "METADATA"), "w").write(meta.replace("Version: 2.2.1", "Version: 2.2.0"))
    os.rename(info, os.path.join(site, "boltz-2.2.0.dist-info"))
    cp = os.path.join(stack.tree_dir(), "stock", "check_pins.py")
    r = subprocess.run(
        [sys.executable, cp], capture_output=True, text=True, env={"PATH": os.environ["PATH"], "PYTHONPATH": site}
    )
    assert (
        r.returncode == 3
        and "check_pins: boltz: expected version 2.2.1, got 2.2.0" in r.stderr
        and "expected 107 .py files" not in r.stderr
    ), r.stdout + r.stderr
    m = _check_pins_module()
    bad, d = m.check(m.pins(), environ={})
    assert isinstance(bad, list) and "pinned" in d


def _python_shim(tmp_path, site):
    """Return a PATH directory whose `python` imports packages from `site`."""
    d = tmp_path / "bin"
    d.mkdir()
    shim = d / "python"
    shim.write_text(
        "#!/bin/bash\nARGS=(); for a in \"$@\"; do [ \"$a\" == -I ] || ARGS+=(\"$a\"); done\n"
        f"PYTHONPATH={site} exec {sys.executable} -s \"${{ARGS[@]}}\"\n"
    )
    shim.chmod(0o755)
    return str(d)


def test_run_sh_pin_gate_refuses_a_box_whose_boltz_is_not_the_pin(tmp_path):
    site = _stubs.unpack_wheel(str(tmp_path / "site"))
    with open(os.path.join(site, "boltz", "main.py"), "a") as fh:
        fh.write("\n# modified\n")
    env = {k: v for k, v in os.environ.items() if k != "BOLTZ2_OPT"}
    env["PATH"] = _python_shim(tmp_path, site) + os.pathsep + env["PATH"]
    run = os.path.join(stack.tree_dir(), "run.sh")
    for args in (
        ["check", "--mode", "exact"],
        ["pred", "--mode", "off", "--input", "x.yaml", "--out_dir", str(tmp_path / "o")],
        ["warm", "--mode", "fast", "--out", str(tmp_path / "v")],
    ):
        r = subprocess.run(["bash", run] + args, capture_output=True, text=True, env=env)
        assert (
            r.returncode == 3
            and "run.sh: boltz is not installed at the required version" in r.stderr
            and "check_pins: boltz installation" in r.stderr
        ), (args, r.stdout, r.stderr)
        assert "[boltz2-opt]" not in r.stdout, "nothing from the package should have run"


def test_run_sh_refuses_mode_disagreement_and_off_without_pred(tmp_path):
    run = os.path.join(stack.tree_dir(), "run.sh")
    env = dict(os.environ, BOLTZ2_OPT="fast")
    r = subprocess.run(["bash", run, "check", "--mode", "exact"], capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "disagrees with BOLTZ2_OPT=fast" in r.stderr
    r = subprocess.run(["bash", run, "nonsense"], capture_output=True, text=True)
    assert r.returncode == 2
    env = {k: v for k, v in os.environ.items() if k != "BOLTZ2_OPT"}
    pinned = (
        subprocess.run(
            [sys.executable, "-I", os.path.join(stack.tree_dir(), "stock", "check_pins.py"), "--quiet"],
            capture_output=True,
        ).returncode
        == 0
    )
    if not pinned:
        r = subprocess.run(["bash", run, "check", "--mode", "off"], capture_output=True, text=True, env=env)
        assert r.returncode == 3 and "not installed at the required version" in r.stderr
        pytest.skip(
            "boltz 2.2.1 is not installed at the pin on this box (pip install --no-deps "
            "stock/boltz-2.2.1-py3-none-any.whl): the pinned-route checks need it"
        )
    r = subprocess.run(
        ["bash", run, "warm", "--mode", "off", "--out", str(tmp_path)], capture_output=True, text=True, env=env
    )
    assert r.returncode == 2 and "--mode off supports only the pred command" in r.stderr, r.stderr
    r = subprocess.run(["bash", run, "check", "--mode", "exact"], capture_output=True, text=True, env=env)
    assert r.returncode in (0, 3) and "[boltz2-opt] DRY-RUN mode=exact route=worker" in r.stdout, r.stdout + r.stderr


def test_config_fills_only_unset_deployment_parameters(tmp_path):
    cfg = os.path.join(stack.tree_dir(), "configs", "h100.env")
    base = {
        k: v
        for k, v in os.environ.items()
        if k
        not in ("BOLTZ_CACHE", "TRITON_CACHE_DIR", "MODEL_OPT_JIT_ROOT", "MODEL_OPT_STACK_KEY", "MODEL_OPT_TARGET_GPU")
    }
    echo = (
        f"source {cfg} && echo "
        "\"$MODEL_OPT|$MODEL_OPT_TARGET_GPU|${BOLTZ_CACHE:-}|$MODEL_OPT_STACK_KEY|${TRITON_CACHE_DIR:-}\""
    )
    r = subprocess.run(["bash", "-c", echo], capture_output=True, text=True, env=base)
    parts = r.stdout.strip().split("|")
    assert (
        r.returncode == 0
        and parts[0] == stack.tree_dir()
        and parts[1] == "H100"
        and parts[2] == ""
        and parts[3]
        and parts[4] == ""
    ), r.stdout + r.stderr
    key = parts[3]
    # MODEL_OPT_JIT_ROOT puts the Triton cache under a MODEL_OPT_STACK_KEY subdirectory.
    r = subprocess.run(
        ["bash", "-c", "export BOLTZ_CACHE=/mine MODEL_OPT_JIT_ROOT=/jc; " + echo],
        capture_output=True,
        text=True,
        env=base,
    )
    parts = r.stdout.strip().split("|")
    assert r.returncode == 0 and parts[2] == "/mine" and parts[4] == f"/jc/{key}/triton", r.stdout + r.stderr
    r = subprocess.run(
        ["bash", "-c", "export TRITON_CACHE_DIR=/pre/set MODEL_OPT_JIT_ROOT=/jc; " + echo],
        capture_output=True,
        text=True,
        env=base,
    )
    assert r.returncode == 0 and r.stdout.strip().split("|")[4] == "/pre/set", r.stdout + r.stderr


def test_unknown_checkpoint_is_named_and_proceeds(tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cache"
    cache.mkdir()
    for f in stack.CACHE_FILES:
        (cache / f).mkdir() if f == "mols" else (cache / f).write_bytes(b"x")
    monkeypatch.setenv("BOLTZ_CACHE", str(cache))
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.delenv(stack.WEIGHTS_DIGEST_DIR_ENV, raising=False)
    w = stack.weights_status()
    assert (
        w["status"] == "unknown"
        and w["cached_utc"] is None
        and w["sha256"] == hashlib.sha256(b"x").hexdigest()
        and w["pinned_sha256"] == stack.load_pins()["weights"]["files"][stack.WEIGHTS_FILE]["sha256"]
    )
    line = stack.weights_line(w)
    assert (
        line.startswith("[boltz2-opt] WEIGHTS unknown sha256=")
        and "(expected sha256 " in line
        and "WARNING: checkpoint checksum does not match, continuing" in line
    )
    plan = stack.gate("exact", need_gpu=False, need_cache=True, check_pins=False)
    assert plan["weights"]["status"] == "unknown" and not any(
        "weights" in r.lower() or "cache" in r.lower() for r in plan["reasons"]
    ), plan["reasons"]
    out = capsys.readouterr().out
    assert (
        "[boltz2-opt] WEIGHTS unknown (checksum cached at " in out
        and "WARNING: checkpoint checksum does not match, continuing" in out
    ), "the second check of the same file must use the cached checksum and say so; status still by checksum"
    assert stack.weights_status(pinned=hashlib.sha256(b"x").hexdigest())[
        "status"
    ] == "pinned" and "(expected checkpoint)" in stack.weights_line(
        stack.weights_status(pinned=hashlib.sha256(b"x").hexdigest())
    )
    (cache / stack.WEIGHTS_FILE).unlink()
    assert stack.weights_status()["status"] == "absent" and stack.cache_check(), (
        "a missing checkpoint must fail as missing weights (no download), not as a checksum mismatch"
    )


def test_every_switch_a_mode_row_sets_is_stripped_from_the_stock_process():
    from .. import pairblock, transition, trimul

    prefixes = tuple(stack.load_pins()["stock_environment"]["must_be_absent_prefixes"])
    names = set()
    for m in modes.MODE_NAMES:
        names |= set(modes.env_row(m))
    names |= {
        pairblock.SWITCH,
        transition.SWITCH,
        trimul.SWITCH,
        pairblock.IMPL_ENV,
        "BOLTZ_TRANSITION_IMPL",
        "BOLTZ_PAIRBLOCK_MIN_TOKENS",
    }
    names.discard("PYTORCH_CUDA_ALLOC_CONF")  # The `big` mode sets this torch variable on purpose.
    uncovered = sorted(n for n in names if not n.startswith(prefixes))
    assert not uncovered, uncovered
    assert stack.stripped_env(
        {"BOLTZ_PAIRBLOCK_IMPL": "lnl", "BOLTZ_TRANSITION_IMPL": "torch", "BOLTZ_PAIRBLOCK": "k2b", "BOLTZ_CACHE": "/c"}
    ) == {"BOLTZ_CACHE": "/c"}


def test_check_hashes_afresh_and_the_run_verbs_take_a_memo_hit(tmp_path, monkeypatch, capsys):
    from .. import cli, digest_memo

    cache = tmp_path / "cache"
    cache.mkdir()
    for f in stack.CACHE_FILES:
        (cache / f).mkdir() if f == "mols" else (cache / f).write_bytes(b"x")
    monkeypatch.setenv("BOLTZ_CACHE", str(cache))
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.delenv(stack.WEIGHTS_DIGEST_DIR_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert stack.weights_memo_dir() == str(tmp_path / "boltz2_opt")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "jit" / "key" / "triton"))
    assert stack.weights_memo_dir() == str(tmp_path / "jit" / "key" / "triton")
    monkeypatch.setenv(stack.WEIGHTS_DIGEST_DIR_ENV, str(tmp_path / "elsewhere"))
    assert stack.WEIGHTS_DIGEST_DIR_ENV == "MODEL_OPT_WEIGHTS_DIGEST_DIR" and stack.weights_memo_dir() == str(
        tmp_path / "elsewhere"
    )
    w0 = stack.weights_status()
    assert w0["memo"] == os.path.join(str(tmp_path / "elsewhere"), digest_memo.MEMO_NAME) and os.path.isfile(w0["memo"])
    monkeypatch.delenv(stack.WEIGHTS_DIGEST_DIR_ENV)
    calls = []
    real = digest_memo.digest

    def spy(path, memo_dir, refresh=False, hasher=digest_memo.sha256_file):
        calls.append((os.path.basename(path), memo_dir, refresh))
        return real(path, memo_dir, refresh=refresh, hasher=hasher)

    monkeypatch.setattr(digest_memo, "digest", spy)
    w1 = stack.weights_status()
    assert (
        w1["cached_utc"] is None
        and w1["sha256"] == hashlib.sha256(b"x").hexdigest()
        and os.path.isfile(os.path.join(str(tmp_path / "jit" / "key" / "triton"), digest_memo.MEMO_NAME))
    )
    w2 = stack.weights_status()
    assert (
        w2["cached_utc"] is not None
        and w2["sha256"] == w1["sha256"]
        and "(checksum cached at " in stack.weights_line(w2)
    )
    stack.gate("exact", need_gpu=False, need_cache=True, check_pins=False)
    stack.gate("exact", need_gpu=False, need_cache=True, check_pins=False, refresh_weights=True)
    assert [c[2] for c in calls] == [False, False, False, True] and all(
        c[1] == str(tmp_path / "jit" / "key" / "triton") for c in calls
    )
    seen = {}
    monkeypatch.setattr(
        stack,
        "gate",
        lambda mode, **kw: seen.setdefault("kw", kw)
        and {"gpu": None, "n_gpu": None, "reasons": ["test box"], "cache": str(cache)},
    )
    cli.main(["check", "--mode", "exact"])
    assert seen["kw"].get("refresh_weights") is True, seen


def test_an_unwritable_memo_dir_is_named_and_the_digest_computed_afresh_stands(tmp_path, monkeypatch, capsys):
    import errno
    from .. import digest_memo

    cache = tmp_path / "cache"
    cache.mkdir()
    for f in stack.CACHE_FILES:
        (cache / f).mkdir() if f == "mols" else (cache / f).write_bytes(b"x")
    ro = tmp_path / "ro" / "key"
    ro.mkdir(parents=True)
    os.chmod(ro, 0o555)
    monkeypatch.setenv("BOLTZ_CACHE", str(cache))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(ro / "triton"))
    monkeypatch.delenv(stack.WEIGHTS_DIGEST_DIR_ENV, raising=False)
    if os.access(ro, os.W_OK):  # Root ignores mode 0o555, so make `_store` raise EROFS instead.

        def erofs(memo_path, table):
            raise OSError(errno.EROFS, os.strerror(errno.EROFS), memo_path)

        monkeypatch.setattr(digest_memo, "_store", erofs)
    hashed = []
    real = digest_memo.sha256_file
    monkeypatch.setattr(
        digest_memo, "sha256_file", lambda p, chunk=digest_memo.CHUNK: hashed.append(p) or real(p, chunk)
    )
    for refresh in (False, True):
        w = stack.weights_status(refresh=refresh)
        assert w["status"] == "unknown" and w["sha256"] == hashlib.sha256(b"x").hexdigest() and w["cached_utc"] is None
        assert (
            w["memo_note"].startswith("failed to write the checksum cache (")
            and "weights_digests.json" in w["memo_note"]
            and w["memo_note"].endswith("computed the checksum directly")
        )
        line = stack.weights_line(w)
        assert (
            line.startswith("[boltz2-opt] WEIGHTS unknown sha256=") and "; failed to write the checksum cache (" in line
        )
    assert len(hashed) == 2, "one full sha256 per call; an unwritable cache directory must not cause a second pass"
    plan = stack.gate("exact", need_gpu=False, need_cache=True, check_pins=False, refresh_weights=True)
    assert plan["weights"]["memo_note"] and not any(
        "checksum cache" in r or "weights" in r.lower() for r in plan["reasons"]
    ), plan["reasons"]
    assert "failed to write the checksum cache" in capsys.readouterr().out
    os.chmod(ro, 0o755)


def test_the_config_names_the_memo_override_and_exports_nothing_under_the_policed_prefix():
    from .. import _autoload

    cfg = open(os.path.join(stack.tree_dir(), "configs", "h100.env")).read()
    names = set(re.findall(r"^\s*export\s+([A-Z0-9_]+)=", cfg, re.M))
    # The config sets no default for BOLTZ_CACHE.
    assert {
        "MODEL_OPT",
        "MODEL_OPT_TARGET_GPU",
        "TRITON_CACHE_DIR",
        "MODEL_OPT_STACK_KEY",
    } <= names and "BOLTZ_CACHE" not in names, names
    assert _autoload.undeclared_names({n: "x" for n in names}) == [], (
        "no exported name falls under the policed BOLTZ2_OPT prefix"
    )
    assert stack.WEIGHTS_DIGEST_DIR_ENV in cfg and not any(
        stack.WEIGHTS_DIGEST_DIR_ENV.startswith(p)
        for p in stack.load_pins()["stock_environment"]["must_be_absent_prefixes"]
    )


def test_the_config_probe_passes_the_imports_own_refusal_through(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    py = fake / "python"
    py.write_text(
        "#!/bin/bash\n"
        "case \"$FAKE\" in\n"
        "  absent)  echo \"Traceback (most recent call last):\" >&2; echo \"ModuleNotFoundError: No module named "
        "'boltz2_opt'\" >&2; exit 1 ;;\n"
        "  refuse)  echo \"[boltz2-opt] NOT ACTIVE: undeclared BOLTZ2_OPT_MODE in the environment\" >&2; exit 3 ;;\n"
        "  broken)  echo \"Traceback (most recent call last):\" >&2; echo \"ModuleNotFoundError: No module named "
        "'opt_core'\" >&2; exit 1 ;;\n"
        "  ok)      exit 0 ;;\n"
        "esac\n"
    )
    py.chmod(0o755)
    cfg = os.path.join(stack.tree_dir(), "configs", "h100.env")

    def run(mode):
        env = {
            "PATH": f"{fake}:{os.environ['PATH']}",
            "FAKE": mode,
            "MODEL_OPT_STACK_KEY": "torch2.12.0-cu130-sm90",
            "HOME": str(tmp_path),
        }
        return subprocess.run(
            ["bash", "-c", f"source {cfg}; echo SOURCED rc=$?"], capture_output=True, text=True, env=env
        )

    r = run("absent")
    assert "SOURCED rc=2" in r.stdout and "NOT ACTIVE: boltz2_opt is not installed" in r.stderr, (r.stdout, r.stderr)
    r = run("refuse")
    assert (
        "SOURCED rc=3" in r.stdout and "undeclared BOLTZ2_OPT_MODE" in r.stderr and "not installed" not in r.stderr
    ), (r.stdout, r.stderr)
    r = run("broken")
    assert (
        "SOURCED rc=1" in r.stdout and "No module named 'opt_core'" in r.stderr and "not installed" not in r.stderr
    ), (r.stdout, r.stderr)
    r = run("ok")
    assert "SOURCED rc=0" in r.stdout and r.stderr == "", (r.stdout, r.stderr)
    rs = open(os.path.join(stack.tree_dir(), "run.sh")).read()
    assert (
        'if [ "$PROBE_RC" = 5 ]; then echo "run.sh: boltz2_opt is not installed' in rs and 'exit "$PROBE_RC"' in rs
    ), "run.sh's own probe: absent -> not installed, anything else passes through"
