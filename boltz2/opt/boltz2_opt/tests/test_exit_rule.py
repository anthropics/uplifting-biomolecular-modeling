"""Tests for the exit code when optimizations are only partly active."""

import os
import subprocess
import sys

import pytest

from .. import cli, modes, report as rep, stack


@pytest.fixture(autouse=True)
def _tally():
    rep.reset_tally()
    yield
    rep.reset_tally()


def test_the_family_line_literal_parts():
    assert rep.EXIT_NOT_ACTIVE == 3
    assert (
        rep.PARTIAL_REFUSED_FMT == "{prefix} NOT ACTIVE: mode only partly applied: {detail}; exit {code}. Use "
        "--allow-partial to continue anyway."
    )
    assert rep.PARTIAL_ALLOWED_FMT == "{prefix} PARTIAL allowed: {detail} (--allow-partial, recorded)"
    assert (
        rep.partial_line(["mask2: x"], False)
        == "[boltz2-opt] NOT ACTIVE: mode only partly applied: mask2: x; exit 3. Use "
        "--allow-partial to continue anyway."
    )
    assert (
        rep.partial_line(["mask2: x", "f2: y"], True)
        == "[boltz2-opt] PARTIAL allowed: mask2: x; f2: y (--allow-partial, recorded)"
    )
    assert rep.partial_lines({"levers_fallback": ["mask2: x"], "gates": {"f2": "size gate"}}) == [
        rep.partial_line(["mask2: x"], True),
        "[boltz2-opt] GATE f2: size gate",
    ]
    assert rep.partial_lines({"levers_fallback": [], "gates": {}}) == []


def test_the_stock_route_refuses_the_flag_and_the_worker_route_refuses_stock_arguments(tmp_path, capsys):
    assert cli.main(["check", "--mode", "off", "--allow-partial"]) == rep.EXIT_USAGE
    assert "--allow-partial cannot be used with --mode off" in capsys.readouterr().err
    y = str(tmp_path / "a.yaml")
    open(y, "w").write("version: 1\n")
    assert (
        cli.main(["pred", "--mode", "exact", "--input", y, "--out_dir", str(tmp_path / "o"), "--", "--use_potentials"])
        == rep.EXIT_USAGE
    )
    err = capsys.readouterr().err
    assert "can only be used with --mode off" in err and "--mode exact" in err, err
    assert (
        cli.main(["pred", "--mode", "exact", "--input", y, "--out_dir", str(tmp_path / "o"), "--det", "1"])
        == rep.EXIT_USAGE
    )
    assert "--det can only be used with --mode off" in capsys.readouterr().err
    for gone in (["--no_such_option"],):
        with pytest.raises(SystemExit) as ex:
            cli.main(["pred", "--mode", "exact", "--input", y, "--out_dir", str(tmp_path / "o")] + gone)
        assert ex.value.code == 2
    capsys.readouterr()
    assert not os.path.exists(tmp_path / "o")


def test_the_command_line_end_to_end(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "BOLTZ2_OPT"}
    env["BOLTZ_CACHE"] = str(tmp_path / "nocache")
    r = subprocess.run(
        [sys.executable, "-m", "boltz2_opt", "check", "--mode", "exact"], capture_output=True, text=True, env=env
    )
    assert r.returncode in (0, 3), r.stdout + r.stderr
    if r.returncode == 3:
        assert "[boltz2-opt] NOT ACTIVE:" in r.stdout and "DRY-RUN ok" not in r.stdout


def test_a_mask_scope_error_is_a_partial_activation():
    assert "mask2" in modes.levers("exact") and "mask2" in modes.levers("fast")
    base = {"levers": ["resid", "mask2"], "graph": "graph", "hoist_level": 2}
    assert stack.partial_activation("exact", dict(base, mask_scope_errors=0)) == ([], {})
    fb, gates = stack.partial_activation("exact", dict(base, mask_scope_errors=3))
    assert (
        fb
        == ["mask2: 3 calls could not classify the pair mask (mask_scope_error) and used the original mask computation"]
        and gates == {}
    )
    fb, _ = stack.partial_activation("fast", dict(base, mask_scope_errors=1))
    assert len(fb) == 1 and fb[0].startswith("mask2: 1 calls")
    src = open(stack.__file__).read()
    assert 'ev["mask_scope_errors"] = int(st.get("mask_scope_error") or 0)' in src, (
        "evidence() reads the worker's stats.mask_scope_error"
    )
