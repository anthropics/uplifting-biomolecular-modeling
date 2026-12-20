"""Tests for the config, weights and upstream checkout checks in check_pins."""

import json
import os
import subprocess

from complexa_opt import stack

TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def test_pinned_configs_are_present_in_the_carried_checkout():
    cp = stack.check_pins()
    bad, detail = cp.check_configs(stack.pins(), checkout=os.path.join(TREE, "stock", "src"))
    assert bad == [] and detail["pinned"] is True and len(detail["files"]) == 4
    assert all(v == "present" for v in detail["files"].values()), detail["files"]


def test_weights_gate_counts_bytes_then_hashes(tmp_path):
    cp = stack.check_pins()
    d = tmp_path / "w"
    d.mkdir()
    bad, _ = cp.check_weights(stack.pins(), str(d))
    assert len(bad) == 2 and all("not found" in b for b in bad)
    (d / "complexa.ckpt").write_bytes(b"x" * 10)
    (d / "complexa_ae.ckpt").write_bytes(b"y" * 10)
    bad, detail = cp.check_weights(stack.pins(), str(d))
    assert (
        len(bad) == 2
        and all("has the wrong size" in b for b in bad)
        and detail["files"]["complexa.ckpt"]["bytes_ok"] is False
    )
    assert "UNPINNED" in cp.weights_line(stack.pins(), str(d), pinned=False)
    assert cp.weights_line(stack.pins(), "/weights").endswith(
        "complexa.ckpt=589db1741f29 complexa_ae.ckpt=35f8865efd26 (pinned)"
    )


def test_upstream_gate_reports_on_this_box():
    cp = stack.check_pins()
    bad, detail = cp.check_upstream(stack.pins())
    if detail.get("version") is None:
        assert bad and "not installed" in bad[0] and detail["pinned"] is False
    else:
        assert bad == [] and detail["pinned"] is True and detail["generate_py_present"] is True
    rep = cp.stack_report(stack.pins(), import_torch=False)
    assert "image" not in rep and "torch" in rep["record"]


def test_git_head_reports_zero_dirty_with_no_git_checkout(tmp_path):
    cp = stack.check_pins()
    commit, note, dirty = cp.git_head(str(tmp_path))
    assert commit is None and dirty == 0 and "no .git" in note


def _git(*args, cwd):
    subprocess.run(["git", "-C", str(cwd)] + list(args), check=True, capture_output=True, text=True)


def _init_repo(root):
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.txt").write_text("a\n")
    _git("init", "-q", cwd=root)
    _git("config", "user.email", "t@example.com", cwd=root)
    _git("config", "user.name", "t", cwd=root)
    _git("add", "-A", cwd=root)
    _git("commit", "-q", "-m", "x", cwd=root)
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def test_git_head_detects_a_real_dirty_file_under_src(tmp_path):
    cp = stack.check_pins()
    root = tmp_path / "checkout"
    head = _init_repo(root)
    commit, note, dirty = cp.git_head(str(root))
    assert commit == head and dirty == 0 and "no changes" in note
    (root / "src" / "a.txt").write_text("edited\n")
    commit, note, dirty = cp.git_head(str(root))
    assert commit == head and dirty == 1 and "modified" in note


def test_check_upstream_refuses_a_pinned_commit_that_is_locally_dirty(tmp_path, monkeypatch):
    cp = stack.check_pins()
    root = tmp_path / "checkout"
    head = _init_repo(root)
    # Otherwise checkout_dir() reads $LOCAL_CODE_PATH instead of using pkg_dir.
    monkeypatch.delenv(cp.ENV_UPSTREAM, raising=False)
    # checkout_dir() treats two levels above pkg_dir as the checkout root.
    real_pkg_dir = root / "pkg" / "proteinfoundation"
    real_pkg_dir.mkdir(parents=True)
    (real_pkg_dir / "generate.py").write_text("x = 1\n")
    monkeypatch.setattr(cp, "installed_upstream", lambda: ("9.9.9", str(real_pkg_dir), {}))
    pins = json.loads(json.dumps(stack.pins()))  # Deep copy so the nested edit below leaves the shared pins unchanged.
    pins["upstream"]["proteinfoundation"] = dict(pins["upstream"]["proteinfoundation"], version="9.9.9", commit=head)

    bad, detail = cp.check_upstream(pins)
    assert bad == [] and detail["pinned"] is True and detail["dirty"] == 0

    (root / "src" / "a.txt").write_text("edited after the commit\n")
    bad, detail = cp.check_upstream(pins)
    assert len(bad) == 1 and "Revert those changes" in bad[0] and detail["pinned"] is False and detail["dirty"] == 1


def test_check_upstream_refuses_when_git_status_itself_fails(tmp_path, monkeypatch):
    cp = stack.check_pins()
    root = tmp_path / "checkout"
    head = _init_repo(root)
    monkeypatch.delenv(cp.ENV_UPSTREAM, raising=False)
    real_pkg_dir = root / "pkg" / "proteinfoundation"
    real_pkg_dir.mkdir(parents=True)
    (real_pkg_dir / "generate.py").write_text("x = 1\n")
    monkeypatch.setattr(cp, "installed_upstream", lambda: ("9.9.9", str(real_pkg_dir), {}))
    pins = json.loads(json.dumps(stack.pins()))
    pins["upstream"]["proteinfoundation"] = dict(pins["upstream"]["proteinfoundation"], version="9.9.9", commit=head)

    real_run = subprocess.run

    def _fake_run(args, **kwargs):
        if len(args) >= 3 and args[1:3] == ["-C", str(root)] and "status" in args:

            class _R:
                returncode = 128
                stdout = ""
                stderr = "fatal: injected failure"

            return _R()
        return real_run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _fake_run)
    bad, detail = cp.check_upstream(pins)
    assert len(bad) == 1 and "for local changes" in bad[0] and detail["pinned"] is False and detail["dirty"] is None
