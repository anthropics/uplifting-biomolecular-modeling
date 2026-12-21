"""Tests for `e1-opt check`, a dry run that applies nothing."""

import json
import os
import subprocess
import sys

from e1_opt import cli, report, stack
from e1_opt.tests import _stubs


def test_check_subprocess_with_a_mocked_gpu(monkeypatch, tmp_path):
    box = _stubs.setup_box(monkeypatch, tmp_path)
    env = _stubs.child_env(box)
    p = subprocess.run(
        [sys.executable, "-m", "e1_opt", "check", "--variant", box["variant"]],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    lines = p.stdout.splitlines()
    m = report.RE_DRY_RUN.match(lines[0])
    assert m and m.group("mode") == "exact" and m.group("variant") == box["variant"], p.stdout + p.stderr
    assert (
        f"gpu={box['gpu'][0]} " in lines[0] and " gpu_type=h100 " in lines[0] and f" mib={box['gpu'][1]} " in lines[0]
    )
    # The stub kernel's hash mismatch is reported as a note, not an error.
    assert m.group("would_refuse") == "none" and p.returncode == 0, lines[0]
    assert (
        ' pins=drift ' in lines[0]
        and ' notes="RMSNorm kernel ' in lines[0]
        and "layer_norm.py has an unexpected checksum" in lines[0]
    ), lines[0]
    assert len(lines) == 1, lines
    assert " stack=torch" in lines[0] and "-sm90 " in lines[0], lines[0]


def test_check_in_process_green_and_another_target(monkeypatch, tmp_path, capsys):
    box = _stubs.setup_box(monkeypatch, tmp_path)
    _stubs.patch_pins_for_stub(monkeypatch, box["pins"], box["variant"], box["caches"])
    rc = cli.main(["check", "--variant", box["variant"]])
    line = capsys.readouterr().out.splitlines()[0]
    assert rc == 0 and report.RE_DRY_RUN.match(line).group("would_refuse") == "none", line
    assert stack.status()["active"] is False and "has not run" in stack.status()["reason"]
    rc = cli.main(["check", "--variant", box["variant"], "--mode", "off"])
    line = capsys.readouterr().out.splitlines()[0]
    assert rc == 0 and "mode=off" in line and line.endswith("error=none")
    assert " notes=" not in line and " pins=ok " in line
    monkeypatch.setenv(stack.ENV_TARGET_GPU, "H200")
    rc = cli.main(["check", "--variant", box["variant"]])
    line = capsys.readouterr().out.splitlines()[0]
    assert (
        rc == 0
        and line.endswith("error=none")
        and ' notes="using the config for h200 (MODEL_OPT_TARGET_GPU) on a GPU of type h100' in line
    ), line


def test_api_check_and_enable_report_shape(monkeypatch, tmp_path):
    import e1_opt

    box = _stubs.setup_box(monkeypatch, tmp_path)
    _stubs.patch_pins_for_stub(monkeypatch, box["pins"], box["variant"], box["caches"])
    rep = e1_opt.check("exact", box["variant"])
    for k in (
        "active", "mode", "variant", "kit", "kit_mode", "gpu", "stack_key", "package_version", "reason",
        "would_refuse", "dry_run",
    ):
        assert k in rep
    assert rep["would_refuse"] is None and rep["package_version"] == e1_opt.__version__ and rep["kit_mode"] == "eager"
    rep = e1_opt.enable("off", box["variant"])
    assert rep["active"] is False and rep["reason"] == report.OFF_REASON and e1_opt.status()["mode"] == "off"
    rep2 = e1_opt.enable("exact", box["variant"])
    assert rep2["active"] is False and "already activated" in rep2["reason"]
