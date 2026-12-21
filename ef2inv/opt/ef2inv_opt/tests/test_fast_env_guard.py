"""Tests that the fast-environment guard logs one warning and rejects no mode."""

import inspect
import json
import os
import subprocess
import sys

from .. import attention as AT, cli as C, modes as MD, report as R, stock_design as SD
from . import _paths as P


def test_the_ruling_words_every_mode_once_and_refuses_none():
    ss = ["esmc_attn=sdpa (the pinned stack's is xformers)", "flash-attn is not installed"]
    for m in ("off", "exact", "fast", "big"):
        line = AT.guard_ruling(ss, m)
        assert (
            line
            == R.fast_env_line(m, ss)
            == f"WARNING: mode {m} may be slower and give a different design, because some fast kernels are not in "
            "use: esmc_attn=sdpa (the "
            "pinned stack's is xformers); flash-attn is not installed"
        )
        assert AT.guard_ruling([], m) is None


def test_check_facts_per_mode_on_a_box_without_the_fast_environment(monkeypatch):
    monkeypatch.setattr(AT, "te_version", lambda: None)
    monkeypatch.setenv(AT.REQUIRE_VAR, "1")
    for m in ("off", "exact", "fast", "big"):
        rep = C._check_facts(MD.MODES[m], P.ROOT, P.PINS, cb=P.STOCK_FILE, require_gpu=False, weights=False)
        sentences = AT.require_problems(rep["attention"], rope_pin=None)
        assert sentences, "a CPU box without flash-attn / transformer_engine yields the guard's sentences"
        assert rep["attention"]["fast_env_report_only"] == sentences and rep["attention"][
            "fast_env_line"
        ] == R.fast_env_line(MD.MODES[m].name, sentences), m
        assert not [p for p in rep["problems"] if p in sentences], m
    monkeypatch.setenv(AT.REQUIRE_VAR, "0")
    rep = C._check_facts(MD.MODES["exact"], P.ROOT, P.PINS, cb=P.STOCK_FILE, require_gpu=False, weights=False)
    assert rep["attention"]["fast_env_report_only"] == [] and "fast_env_line" not in rep["attention"]


def test_check_verb_prints_the_one_line_on_every_mode():
    core = os.path.normpath(os.path.join(P.ROOT, "..", "common", "opt_core"))
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        MODEL_OPT=P.ROOT,
        PYTHONPATH=os.pathsep.join([P.OPT, core]),
        **{AT.REQUIRE_VAR: "1"},
    )
    for m in ("off", "exact"):
        out = subprocess.run(
            [sys.executable, "-m", "ef2inv_opt", "check", "--mode", m],
            capture_output=True,
            text=True,
            env=env,
            cwd=P.OPT,
        )
        lines = out.stdout.splitlines()
        info = [l for l in lines if l.startswith(f"WARNING: mode {m} may be slower")]
        assert len(info) == 1, out.stdout[-600:]
        verdict = [l for l in lines if l.startswith(("ACTIVE ", "REFUSED "))][-1]
        assert "Install flash_attn" not in verdict.split("problems=", 1)[1]
    js = json.loads(
        subprocess.run(
            [sys.executable, "-m", "ef2inv_opt", "check", "--mode", "exact", "--json"],
            capture_output=True,
            text=True,
            env=env,
            cwd=P.OPT,
        ).stdout
    )
    assert js["attention"]["fast_env_report_only"] and js["attention"]["fast_env_line"].startswith(
        "WARNING: mode exact may be slower"
    )


def test_the_arm_routes_its_guard_pass_through_the_ruling():
    src = inspect.getsource(SD.main)
    assert src.count("AT.guard_ruling(") == 1
    after = src.split("AT.guard_ruling(", 1)[1]
    assert (
        after.startswith("sentences, a.arm)")
        and 'R.log(info_line); attn_rec["fast_env_report_only"] = sentences' in after[:700]
    )
    assert "not_active_line(problem)" not in src
