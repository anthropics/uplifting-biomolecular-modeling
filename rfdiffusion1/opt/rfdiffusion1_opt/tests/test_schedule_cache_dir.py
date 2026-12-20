"""Tests for the fallback schedule cache directory passed to upstream."""

import os
import stat

import pytest

from .. import cli, schedules

KEY = schedules.KEY


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    root = tmp_path / "rfd"
    root.mkdir()
    monkeypatch.setenv("RFD_ROOT", str(root))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    registered = []
    monkeypatch.setattr(schedules.atexit, "register", lambda fn, *a, **k: registered.append((fn, a, k)))
    return root, registered


def _per_user(tmp_path):
    return tmp_path / "tmp" / (schedules.NAME % os.getuid())


def _lock(root, monkeypatch):
    """Make the checkout's schedules directory look unwritable to `schedules`, even as root."""
    d = root / "schedules"
    d.mkdir(exist_ok=True)
    os.chmod(d, 0o555)
    if os.getuid() == 0:
        monkeypatch.setattr(schedules, "writable", lambda _d: False)
    return d


def _lines(capsys):
    return [l for l in capsys.readouterr().err.splitlines() if l.strip()]


def test_nothing_when_typed_absent_or_writable(checkout, tmp_path, monkeypatch, capsys):
    root, registered = checkout
    assert schedules.override([f"{KEY}=/x", "inference.num_designs=1"]) == []
    assert schedules.override([f"++{KEY}=/x"]) == []
    assert schedules.override(["inference.num_designs=1"]) == []
    (root / "schedules").mkdir()
    os.chmod(root / "schedules", 0o755)
    assert schedules.override([]) == []
    os.chmod(root / "schedules", 0o775)
    assert schedules.override([]) == []
    monkeypatch.setenv("RFD_ROOT", str(tmp_path / "no_such_checkout"))
    assert schedules.override([]) == []
    assert _lines(capsys) == [] and not _per_user(tmp_path).exists() and registered == []


def test_an_unwritable_checkout_directory_gets_the_per_user_directory(checkout, tmp_path, monkeypatch, capsys):
    root, registered = checkout
    d = _lock(root, monkeypatch)
    t = _per_user(tmp_path)
    try:
        assert schedules.override(["inference.num_designs=1"]) == [f"{KEY}={t}"]
        st = os.lstat(t)
        assert stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o700 and st.st_uid == os.getuid()
        lines = _lines(capsys)
        assert (
            len(lines) == 1
            and f"using {KEY}={t}" in lines[0]
            and f"{d} is not writable" in lines[0]
            and "WARNING" not in lines[0]
        )
        (t / "T_50_cached.pkl").write_bytes(b"x")
        assert schedules.override([]) == [f"{KEY}={t}"]
        assert os.listdir(t) == ["T_50_cached.pkl"] and registered == []
    finally:
        os.chmod(d, 0o755)


@pytest.mark.parametrize("mode", [0o777, 0o1777, 0o757])
def test_a_checkout_directory_every_user_can_write_is_refused_by_name(checkout, tmp_path, capsys, mode):
    root, _ = checkout
    d = root / "schedules"
    d.mkdir()
    os.chmod(d, mode)
    (d / "T_planted.pkl").write_bytes(b"not read")
    t = _per_user(tmp_path)
    assert schedules.override(["inference.num_designs=1"]) == [f"{KEY}={t}"]
    lines = _lines(capsys)
    assert len(lines) == 1, lines
    assert f"{d} is writable by all users (mode {mode & 0o7777:04o})" in lines[0]
    assert f"chmod o-w {d}" in lines[0] and f"WARNING: using {KEY}={t}" in lines[0]
    assert os.listdir(t) == []


@pytest.mark.parametrize("plant", ["symlink", "file", "group-writable", "other-writable", "foreign"])
def test_a_planted_per_user_path_is_refused_on_one_line_and_the_run_gets_a_private_directory(
    checkout, tmp_path, monkeypatch, capsys, plant
):
    root, registered = checkout
    d = _lock(root, monkeypatch)
    t = _per_user(tmp_path)
    bait = tmp_path / "bait"
    bait.mkdir()
    (bait / "T_planted.pkl").write_bytes(b"not read")
    if plant == "symlink":
        os.symlink(bait, t)
    elif plant == "file":
        t.write_text("")
    elif plant in ("group-writable", "other-writable"):
        t.mkdir()
        os.chmod(t, 0o720 if plant == "group-writable" else 0o702)
    else:
        t.mkdir(mode=0o700)
        real = os.lstat
        monkeypatch.setattr(schedules.os, "lstat", lambda p: _Foreign(real(p)) if str(p) == str(t) else real(p))
    try:
        got = schedules.override(["inference.num_designs=1"])
        lines = _lines(capsys)
        assert len(lines) == 1, lines
        assert f"WARNING: not using {t}" in lines[0] and "will recompute" in lines[0]
        assert (
            f"Remove {t}" in lines[0]
            and f"pass {KEY}=<your directory>" in lines[0]
            and f"{d} is not writable" in lines[0]
        )
        assert len(got) == 1 and got[0].startswith(f"{KEY}=")
        tmp = got[0].split("=", 1)[1]
        assert tmp != str(t) and os.path.dirname(tmp) == str(tmp_path / "tmp") and tmp in lines[0]
        st = os.lstat(tmp)
        assert stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o700 and os.listdir(tmp) == []
        assert [(fn, a) for fn, a, _ in registered] == [(schedules.shutil.rmtree, (tmp,))]
        assert os.listdir(bait) == ["T_planted.pkl"]
    finally:
        os.chmod(d, 0o755)


class _Foreign:
    """Wrap an lstat result so that another uid owns it."""

    def __init__(self, st):
        self.st_mode, self.st_uid = st.st_mode, st.st_uid + 1


def test_root_refuses_another_owner_and_an_open_directory(checkout, tmp_path, monkeypatch):
    t = tmp_path / "tmp" / "d"
    t.mkdir(mode=0o700)
    owner = os.lstat(t).st_uid
    monkeypatch.setattr(schedules.os, "getuid", lambda: 0)
    real = os.lstat
    # Make every path appear owned by another uid.
    monkeypatch.setattr(schedules.os, "lstat", lambda p: _Foreign(real(p)))
    assert owner + 1 != 0 and "belongs to another user" in schedules.refusal(str(t))
    monkeypatch.setattr(schedules.os, "getuid", lambda: owner + 1)
    os.chmod(t, 0o770)
    assert "writable by group or others (mode 0770)" in schedules.refusal(str(t))
    os.chmod(t, 0o707)
    assert "writable by group or others (mode 0707)" in schedules.refusal(str(t))


def test_a_dry_run_makes_nothing(checkout, tmp_path, monkeypatch, capsys):
    root, registered = checkout
    d = _lock(root, monkeypatch)
    t = _per_user(tmp_path)
    try:
        assert schedules.override([], dry_run=True) == [f"{KEY}={t}"] and not t.exists()
        t.mkdir()
        os.chmod(t, 0o777)
        assert schedules.override([], dry_run=True) == []
        lines = _lines(capsys)
        assert (
            len(lines) == 2
            and f"not using {t} for the schedule cache because it is writable by group or others (mode 0777)"
            in lines[1]
            and "Every run will recompute the schedule" in lines[1]
        )
        assert sorted(os.listdir(tmp_path / "tmp")) == [t.name] and registered == []
    finally:
        os.chmod(d, 0o755)


def test_cli_appends_the_token_for_design_and_warm_only(checkout, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        schedules,
        "override",
        lambda ov, dry_run=False: seen.__setitem__("dry_run", dry_run)
        or ([f"{KEY}=/per/user"] if KEY not in " ".join(ov) else []),
    )
    monkeypatch.setattr(cli, "cmd_design", lambda a: seen.__setitem__("design", list(a.overrides)) or 0)
    monkeypatch.setattr(cli, "cmd_warm", lambda a: seen.__setitem__("warm", list(a.overrides)) or 0)
    monkeypatch.setattr(cli, "cmd_check", lambda a: seen.__setitem__("check", list(a.overrides)) or 0)
    assert cli.main(["design", "--mode", "exact", "inference.input_pdb=t.pdb", "inference.output_prefix=o/d"]) == 0
    assert (
        seen["design"] == ["inference.input_pdb=t.pdb", "inference.output_prefix=o/d", f"{KEY}=/per/user"]
        and seen["dry_run"] is False
    )
    assert (
        cli.main(["design", "--mode", "exact", "--dry-run", "inference.input_pdb=t.pdb"]) == 0
        and seen["dry_run"] is True
    )
    assert cli.main(["design", "--mode", "off", f"{KEY}=/mine", "inference.input_pdb=t.pdb"]) == 0
    assert seen["design"] == [f"{KEY}=/mine", "inference.input_pdb=t.pdb"]
    assert cli.main(["warm", "--mode", "exact", "--out_dir", "w"]) == 0 and seen["warm"] == [f"{KEY}=/per/user"]
    assert cli.main(["check", "--mode", "exact"]) == 0 and seen["check"] == []
