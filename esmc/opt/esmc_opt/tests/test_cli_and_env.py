"""Tests for the command line, environment handling and partial activation."""

import os
import re
import subprocess
import sys

import pytest

from esmc_opt import cli, report, stack

from ._paths import OPT, TREE

PY = [sys.executable, "-s", "-m", "esmc_opt"]
LINE = re.compile(r"^\[esmc-opt\] (ACTIVE|DRY-RUN|NOT ACTIVE:|APPLIED)")


def _run(args, env=None, py=PY):
    e = {k: v for k, v in os.environ.items() if not k.startswith("ESMC_")}
    e.update({"PYTHONPATH": OPT, "PYTHONDONTWRITEBYTECODE": "1"})
    e.update(env or {})
    return subprocess.run(py + args, capture_output=True, text=True, env=e)


def test_check_dry_run_line():
    # Run with -S to hide installed packages.
    out = _run(["check", "--variant", "6b", "--mode", "exact"], py=[sys.executable, "-S", "-m", "esmc_opt"])
    assert out.returncode == 3, out.stderr[-600:]
    lines = [l for l in out.stdout.splitlines() if l.startswith("[esmc-opt] DRY-RUN")]
    assert lines, out.stdout
    assert "mode=exact variant=6b regime=b1 optimizations=pipe,fused unavailable=none" in lines[0]
    assert "cannot_run=" in lines[0]


def test_unknown_mode_word_refused():
    out = _run(["check", "--variant", "6b", "--mode", "turbo"])
    assert out.returncode == 3 and "is not one of off|exact" in out.stdout, (out.stdout, out.stderr[-200:])


def test_env_mode_disagreement():
    out = _run(["check", "--variant", "6b", "--mode", "exact"], env={"ESMC_OPT": "off"})
    assert out.returncode == 3
    assert "disagrees" in out.stdout


def test_activation_line_grammar():
    rep = {
        "active": True,
        "mode": "exact",
        "variant": "6b",
        "regime": "b1",
        "levers": ("pipe", "fused"),
        "levers_out": {"fused": "x"},
        "upstream": {},
        "gpu": {"name": "NVIDIA H100 80GB HBM3", "mem_mib": 81559},
        "package_version": "0.1.0",
    }
    assert LINE.match(report.activation_line(rep))
    rep["active"] = False
    rep["reason"] = "no visible GPU"
    line = report.activation_line(rep)
    assert line.startswith("[esmc-opt] NOT ACTIVE: no visible GPU")
    assert LINE.match(report.activation_line(None))


def test_drift_is_named_on_the_line_never_refused(monkeypatch):
    """Check that `version_gate` reports dependency version mismatches and rejects only a missing esm."""
    p = {
        "pins": {"torch": "2.11.0", "triton": "3.6.0", "flash_attn": "2.7.4.post1", "transformer_engine": "2.15.0"},
        "upstream": {"esm": {"version": "3.4.0"}},
    }
    at_pins = {
        "esm": "3.4.0",
        "torch": "2.11.0",
        "triton": "3.6.0",
        "flash_attn": "2.7.4.post1",
        "transformer_engine": "2.15.0",
    }
    monkeypatch.setattr(stack, "upstream_versions", lambda: dict(at_pins))
    ok, have, why, drift = stack.version_gate(p, ["pipe", "fused"])
    assert (ok, why, drift) == (True, None, {})
    monkeypatch.setattr(
        stack, "upstream_versions", lambda: dict(at_pins, triton="3.5.1", transformer_engine=None, torch="2.11.0+cu130")
    )
    ok, have, why, drift = stack.version_gate(p, ["pipe", "fused"])
    assert (
        ok
        and why is None
        and drift
        == {
            "torch": "2.11.0+cu130(pin_2.11.0)",
            "triton": "3.5.1(pin_3.6.0)",
            "transformer_engine": "absent(pin_2.15.0)",
        }
    )
    rep = {
        "active": True,
        "mode": "exact",
        "variant": "6b",
        "regime": "b1",
        "levers": ["pipe", "fused"],
        "levers_out": ["fused"],
        "upstream": have,
        "gpu": {"name": "NVIDIA H100", "sm": "sm90"},
        "package_version": "0",
        "drift": drift,
    }
    line = report.activation_line(rep)
    assert line.endswith(
        " drift=torch:2.11.0+cu130(pin_2.11.0),triton:3.5.1(pin_3.6.0),transformer_engine:absent(pin_2.15.0)"
    ) and LINE.match(line)
    assert " drift=" not in report.activation_line(dict(rep, drift={}))
    assert report.activation_line(dict(rep, active=None, dry_run=True)).endswith("(pin_2.15.0)")
    monkeypatch.setattr(stack, "upstream_versions", lambda: dict(at_pins, esm=None))
    ok, have, why, drift = stack.version_gate(p, ["pipe"])
    assert not ok and why.startswith("the esm package is not installed") and drift == {}


def test_kit_switch_refused_by_name():
    out = _run(["check", "--variant", "6b", "--mode", "exact"], env={"ESMC_KIT": "x"})
    assert out.returncode == 3, (out.stdout, out.stderr[-300:])
    assert "is reserved for esmc_opt" in out.stdout and "ESMC_KIT" in out.stdout
    out = _run(["check", "--variant", "6b", "--mode", "exact"], env={"KIT_OTHER": "X", "ESMC_OPT_OTHER": "/x"})
    assert "is reserved for esmc_opt" not in out.stdout


def test_mode_off_reaches_every_verb():
    out = _run(["check", "--variant", "300m", "--mode", "off"])
    assert out.returncode == 0 and "NOT ACTIVE: mode off" in out.stdout, (out.stdout, out.stderr[-300:])


def _rec(applied, fallback, kits):
    return {
        "model_index": 1,
        "trigger": "explicit",
        "levers_applied": list(applied),
        "levers_fallback": list(fallback),
        "kits": kits,
    }


def test_partial_levers_is_the_kits_own_record():
    assert (
        stack.partial_levers(_rec(["pipe", "fused"], [], {"pipe": {"applied": True}, "fused": {"applied": True}})) == []
    )
    assert stack.partial_levers(
        _rec(["pipe"], ["fused"], {"pipe": {"applied": True}, "fused": {"applied": False, "refused": "KitRefused: x"}})
    ) == ["fused"]
    assert stack.partial_levers(
        _rec(
            ["pipe", "fused"],
            [],
            {"pipe": {"applied": True, "fallback": "one part was skipped"}, "fused": {"applied": True}},
        )
    ) == ["pipe"]


def test_applied_line_names_the_partial_state():
    rep = {"variant": "6b", "regime": "b1"}
    rec = dict(_rec(["pipe"], ["fused"], {}), t_apply_s=0.1, partial=["fused"])
    line = report.applied_line(rep, rec)
    assert line.startswith(
        "[esmc-opt] APPLIED model#1 variant=6b regime=b1 levers_applied=pipe levers_fallback=fused t_apply=0.10"
    ) and line.endswith(" partial=fused")
    assert "partial=" not in report.applied_line(rep, dict(rec, partial=[]))


def test_apply_to_refuses_a_partial_model_by_name(monkeypatch, capsys):
    """Check that a partially applied mode raises PartialActivation with `strict=True`."""
    monkeypatch.setenv("MODEL_OPT_VERBOSE", "1")
    rep = stack._base_report("exact", "6b", "b1", "test")
    rep.update({"active": True, "levers": ("pipe", "fused")})
    monkeypatch.setitem(stack._STATE, "report", rep)
    monkeypatch.setitem(stack._STATE, "pipe", {"applied": True})
    monkeypatch.setitem(stack._STATE, "model_index", 0)
    monkeypatch.setitem(stack._STATE, "strict", True)
    monkeypatch.setattr(
        stack,
        "_apply_model_lever",
        lambda name, client, rep: {"applied": False, "refused": "KitRefused: cannot build here"},
    )
    with pytest.raises(stack.PartialActivation) as ei:
        stack.apply_to(object(), trigger="from_pretrained")
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith(
        "[esmc-opt] APPLIED model#1 variant=6b regime=b1 levers_applied=pipe levers_fallback=fused "
    ) and out[0].endswith(" partial=fused")
    assert (
        out[1]
        == "[esmc-opt] NOT ACTIVE: could not apply every optimization (fused: KitRefused: cannot build here), so "
        "loading was stopped; set ESMC_OPT=off to run the original ESM C"
    )
    assert ei.value.partial == ["fused"] and stack.status()["partial"] == ["fused"]
    monkeypatch.setattr(stack, "_apply_model_lever", lambda name, client, rep: {"applied": True})
    rec = stack.apply_to(object(), trigger="from_pretrained")
    assert rec["partial"] == [] and rec["levers_applied"] == ["pipe", "fused"]
    assert "partial=" not in capsys.readouterr().out.splitlines()[-1]


def test_every_model_built_gets_the_levers_and_its_own_applied_line(monkeypatch, capsys):
    monkeypatch.setenv("MODEL_OPT_VERBOSE", "1")
    rep = stack._base_report("exact", "6b", "b1", "test")
    rep.update({"active": True, "levers": ("pipe", "fused")})
    monkeypatch.setitem(stack._STATE, "report", rep)
    monkeypatch.setitem(stack._STATE, "pipe", {"applied": True})
    monkeypatch.setitem(stack._STATE, "model_index", 0)
    monkeypatch.setattr(stack, "_apply_model_lever", lambda name, client, rep: {"applied": True})
    stack.apply_to(object(), trigger="from_pretrained", model_name="esmc_6b")
    rec2 = stack.apply_to(object(), trigger="from_pretrained", model_name="esmc_300m")
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith(
        "[esmc-opt] APPLIED model#1 variant=6b regime=b1 levers_applied=pipe,fused levers_fallback=none "
    )
    assert out[1].startswith(
        "[esmc-opt] APPLIED model#2 variant=300m regime=b1 levers_applied=pipe,fused levers_fallback=none "
    )
    assert (
        rec2["model_index"] == 2
        and rec2["variant"] == "300m"
        and [m["variant"] for m in stack.status()["models"]] == ["6b", "300m"]
    )
    rec3 = stack.apply_to(object(), trigger="explicit")
    assert rec3["variant"] == "6b" and capsys.readouterr().out.startswith("[esmc-opt] APPLIED model#3 variant=6b ")
    real = stack.modes.resolve
    monkeypatch.setattr(
        stack.modes,
        "resolve",
        lambda mode, variant, regime=None: {**real(mode, variant, regime), "levers": ("pipe",)}
        if variant == "600m"
        else real(mode, variant, regime),
    )
    with pytest.raises(stack.ActivationError) as ei:
        stack.apply_to(object(), trigger="from_pretrained", model_name="esmc_600m")
    assert "Load it in a separate process" in str(ei.value) and "model#4" in str(ei.value)


def test_partial_refused_line_is_the_family_grammar():
    recs = {
        "fused": {"applied": False, "refused": "KitRefused: fixture"},
        "pipe": {"applied": True, "fallback": "one part was skipped"},
    }
    detail = report.partial_detail(["fused", "pipe"], recs)
    assert detail == "fused: KitRefused: fixture, pipe: one part was skipped"
    line = report.partial_refused_line(detail)
    assert (
        line == f"{report.PREFIX} NOT ACTIVE: could not apply every optimization ({detail}), so loading was stopped; "
        f"{report.MODE_OFF_ESCAPE}"
    )
    assert LINE.match(line) and "allow" not in line and not hasattr(report, "partial_line")
    assert report.partial_detail(["fused"], None) == "fused" and report.partial_detail([], None) == "none"
    with pytest.raises(stack.PartialActivation) as ei:
        stack.refuse_partial(["fused"], recs)
    assert (
        ei.value.partial == ["fused"]
        and isinstance(ei.value, stack.ActivationError)
        and str(ei.value) == "Could not apply every optimization (fused: KitRefused: fixture)"
    )


def test_exit_is_quiet_unless_a_call_used_the_original_forward_pass(monkeypatch, capsys):
    from esmc_opt.kits.fused import _patch

    monkeypatch.delenv("MODEL_OPT_VERBOSE", raising=False)
    monkeypatch.setitem(_patch._state, "reasons", {})
    report._print_exit_tally()
    assert tuple(capsys.readouterr()) == ("", "")
    _patch._state["reasons"]["gradients are enabled"] = 2
    report._print_exit_tally()
    assert tuple(capsys.readouterr()) == (
        "",
        "[esmc-opt] WARNING: 2 call(s) used the slower original forward pass (gradients are enabled).\n",
    )


def test_check_has_no_partial_state_and_no_flag():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["check", "--variant", "6b", "--allow-partial"])
    a = cli.build_parser().parse_args(["check", "--variant", "6b", "--mode", "exact"])
    assert not hasattr(a, "allow_partial")
    assert (cli.EXIT_OK, cli.EXIT_USAGE, cli.EXIT_NOT_ACTIVE) == (0, 2, 3)
