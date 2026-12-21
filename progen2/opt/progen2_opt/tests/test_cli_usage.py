"""Tests for the command-line interface."""

import os
import re
import subprocess
import sys

import pytest

from progen2_opt import cli
from .conftest import run_package, subprocess_env


def _run(*args, **env):
    r = subprocess.run(
        [sys.executable, "-m", "progen2_opt", *args], env=subprocess_env(env), capture_output=True, text=True
    )
    return r.returncode, r.stdout + r.stderr


def test_help_and_unknown():
    rc, out = _run("--help")
    assert rc == 0 and out.startswith("usage: python -m progen2_opt")
    assert (
        "--model progen2-large" in out
        and "--input FILE --out_dir DIR" in out
        and "progen2-bfd90 is accepted for progen2-BFD90" in out
    )
    assert "--variant" not in out and "--det" not in out and "PROGEN2_OPT" not in out
    assert _run()[0] == cli.EXIT_USAGE and _run("bogus")[0] == cli.EXIT_USAGE
    rc, out = _run("sample", "--help")
    assert rc == 0 and out.startswith("usage: python -m progen2_opt")


def test_check_lines():
    rc, out = _run("check", "--mode", "exact", "--model", "progen2-small")
    assert (
        "[progen2-opt] DRY-RUN mode=exact variant=small kit=sample=serving:sampling_pipeline "
        "score=forward:fast_scoring+fused_ops" in out
    )
    assert (
        "on=sample:oneread_mmap+sampler_exact+resident_rotary+static_kv,score:rotary_tables+one_forward_per_direction+host_pipeline+ew:gelu"
        in out
    )
    from progen2_opt import stack

    if stack.gpu_info().get("name"):
        assert "would_refuse=" not in out, out
    else:
        assert f"would_refuse={stack.NO_CUDA_REFUSAL!r}" in out, out
    rc, out = _run("check", "--mode", "off", "--model", "progen2-small")
    m = re.search(r"check_pins rc=(\d+)", out)
    assert m, out
    assert int(m.group(1)) != 2, (
        "check_pins exited 2 (argparse: unrecognized/missing arguments): cmd_check() is sending it a "
        "flag it doesn't accept:\n" + out
    )
    assert "DRY-RUN mode=off variant=small kit=stock" in out and rc == (0 if m.group(1) == "0" else cli.EXIT_FAIL), out
    rc, out = _run("check", "--mode", "exact", "--model", "progen2-bfd90")  # Lowercase alias of progen2-BFD90.
    assert "DRY-RUN mode=exact variant=bfd90 " in out, out


def test_check_pins_argv_is_accepted_and_healthy_tree_exits_0():
    from progen2_opt import stack

    script = os.path.join(stack.tree_home(), "stock", "check_pins.py")
    cmd = [stack.python(), "-I", script] + stack.check_pins_argv() + ["--skip", "interpreter", "--skip", "packages"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, (r.returncode, cmd, r.stdout, r.stderr)


def test_refusals_by_name(tmp_path):
    rc, out = _run("sample", "--mode", "turbo", "--model", "progen2-small")
    assert rc == cli.EXIT_USAGE and "unknown mode 'turbo' (choose from exact, off)" in out, out
    for word in ("fast", "big"):
        rc, out = _run("score", "--mode", word, "--model", "progen2-small")
        assert rc == cli.EXIT_USAGE and f"--mode {word} is not available for ProGen2 (modes: exact | off)" in out, out
    rc, out = _run("sample", "--model", "progen2-huge")
    assert (
        rc == cli.EXIT_USAGE
        and "invalid choice 'progen2-huge'" in out
        and "progen2-BFD90" in out
        and "progen2-xlarge" in out
    ), out
    for verb in ("sample", "score"):
        rc, out = _run(verb, "--model", "progen2-small", "--allow-partial")
        assert rc == cli.EXIT_USAGE and "unrecognized arguments: --allow-partial" in out, (verb, out)
    for flags, named in (
        ("--fp16", "false"),
        ("--rng-deterministic", "False"),
        ("--device", "cuda:1"),
        ("--sanity", "true"),
    ):
        rc, out = _run(
            "score", "--mode", "exact", "--model", "progen2-small", flags, named, PROGEN2_WEIGHTS=str(tmp_path / "none")
        )
        assert f"NOT ACTIVE: {flags}" not in out, out
    rc, out = _run(
        "score",
        "--mode",
        "exact",
        "--model",
        "progen2-small",
        "--device",
        "cpu",
        PROGEN2_WEIGHTS=str(tmp_path / "none"),
    )
    assert (
        rc == cli.EXIT_NOT_ACTIVE
        and "[progen2-opt] NOT ACTIVE: --device cpu: the optimizations need an NVIDIA GPU" in out
        and "use --mode off --device cpu to run the original code on the CPU" in out
    ), out


def test_input_is_the_one_kit_extension(tmp_path):
    items = tmp_path / "items.jsonl"
    items.write_text('{"item_id": "a"}\n')
    rc, out = _run(
        "sample", "--mode", "off", "--model", "progen2-small", "--input", str(items), "--out_dir", str(tmp_path / "o"),
        "--t", "0.5", "--context", "1M",
    )
    assert (
        rc == cli.EXIT_USAGE
        and "ERROR: --t --context cannot be used with --input; set the values for each item in the input file" in out
    ), out
    rc, out = _run(
        "score", "--mode", "off", "--model", "progen2-small", "--input", str(items),
        "--out_dir", str(tmp_path / "o"), "--context", "1M2",
    )
    assert rc == cli.EXIT_USAGE and "ERROR: --context cannot be used with --input" in out, out
    rc, out = _run("sample", "--mode", "off", "--input", str(items))
    assert rc == cli.EXIT_USAGE and "--out_dir" in out, out
    rc, out = _run("score", "--mode", "off", "--out_dir", str(tmp_path / "o"))
    assert rc == cli.EXIT_USAGE and "score --out_dir also needs --input" in out, out
    rc, out = _run("sample", "--mode", "exact", "--model", "progen2-small", "--out_dir", str(tmp_path / "o"))
    assert rc == cli.EXIT_USAGE and "sample --out_dir also needs --input" in out, out
    rc, out = _run("sample", "--mode", "off", "--input", str(tmp_path / "none.jsonl"), "--out_dir", str(tmp_path / "o"))
    assert rc == cli.EXIT_USAGE and "no such file" in out, out
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"item_id": "a", "seed": 7}\n')
    rc, out = _run("sample", "--mode", "off", "--input", str(bad), "--out_dir", str(tmp_path / "o"))
    assert rc == cli.EXIT_USAGE and "'seed' is not supported" in out and "rng_seed" in out, out


def test_kit_side_names_are_no_switch():
    rc, out, _ = run_package(
        ["check", "--mode", "exact", "--model", "progen2-small"], {"PROGEN2_EXAMPLE": "1"}, gate_ok=True
    )
    assert "DRY-RUN mode=exact variant=small" in out and "PROGEN2_EXAMPLE" not in out, out


def test_no_environment_variable_selects_a_mode_or_a_size():
    rc, out, _ = run_package(
        ["check", "--mode", "off"], {"PROGEN2_OPT": "exact", "PROGEN2_VARIANT": "small"}, gate_ok=True
    )
    assert "DRY-RUN mode=off variant=None kit=stock" in out, out
    rc, out, _ = run_package(["check"], {"PROGEN2_OPT": "off"}, gate_ok=True)
    assert "DRY-RUN mode=exact variant=None" in out, out


# Upstream flags, as in sample.py main() L112-122.
SAMPLE_PY = {
    "--model", "--device", "--rng-seed", "--rng-deterministic", "--p", "--t", "--max-length", "--num-samples", "--fp16",
    "--context", "--sanity",
}
# Upstream flags, as in likelihood.py main() L122-128.
LIKELIHOOD_PY = {"--model", "--device", "--rng-seed", "--rng-deterministic", "--fp16", "--context", "--sanity"}
SURFACE = {
    "sample": SAMPLE_PY | {"--mode", "--input", "--out_dir"},
    "score": LIKELIHOOD_PY | {"--mode", "--input", "--out_dir"},
    "check": {"--mode", "--model"},
}
# Flags that every command rejects.
REMOVED = ("variant", "det", "batch", "no-pins", "python", "timeout", "route", "allow-partial", "config", "json")
_ARGV = {
    "sample": ["--model", "progen2-small"],
    "score": ["--model", "progen2-small"],
    "check": ["--model", "progen2-small"],
}


def test_stock_flag_sets_are_the_scripts_own(tree):
    for script, want in (("sample.py", SAMPLE_PY), ("likelihood.py", LIKELIHOOD_PY)):
        src = open(os.path.join(tree, "stock", "src", "progen2", script)).read()
        assert set(re.findall(r"add_argument\('(--[a-z0-9-]+)'", src)) == want, script


def _options(command):
    import argparse

    seen = {}
    real = argparse.ArgumentParser.parse_args

    def grab(self, args=None, namespace=None):
        seen["opts"] = {o for a in self._actions for o in a.option_strings if o.startswith("--")} - {"--help"}
        raise SystemExit(0)

    argparse.ArgumentParser.parse_args = grab
    try:
        try:
            cli.COMMANDS[command](_ARGV[command])
        except SystemExit:
            pass
    finally:
        argparse.ArgumentParser.parse_args = real
    return seen["opts"]


@pytest.mark.parametrize("command", sorted(SURFACE))
def test_surface_is_exactly_the_documented_options(command):
    assert _options(command) == SURFACE[command], command


@pytest.mark.parametrize("name", REMOVED)
def test_removed_switches_are_refused(name):
    for command, argv in _ARGV.items():
        rc, out = _run(command, *argv, "--" + name, "5")
        assert rc == 2 and ("unrecognized arguments" in out or "invalid choice" in out), (command, name, out[-300:])


def test_unknown_command():
    rc, out = _run("other")
    assert rc == cli.EXIT_USAGE and "unknown command 'other'" in out, out


def test_commands_take_no_config_flag():
    assert set(cli.COMMANDS) == {"sample", "score", "check"}
    for command, argv in _ARGV.items():
        rc, out = _run(command, "--config", "h100", *argv)
        assert rc == cli.EXIT_USAGE and "unrecognized arguments: --config" in out, (command, out[-300:])


def test_run_sh_exit_codes_by_name(tmp_path):
    import stat
    from .conftest import TREE

    bare = tmp_path / "bare_python.sh"  # Same interpreter without site-packages, so the package is not importable.
    bare.write_text(f"#!/bin/sh\nexec {sys.executable} -S \"$@\"\n")
    bare.chmod(bare.stat().st_mode | stat.S_IEXEC)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PROGEN2_", "PYTHON"))}
    env["PROGEN2_PYTHON"] = str(bare)
    p = subprocess.run(
        ["bash", os.path.join(TREE, "run.sh"), "check"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
        timeout=120,
    )
    assert (
        p.returncode == cli.EXIT_NOT_ACTIVE == 3
        and "[progen2-opt] NOT ACTIVE: progen2_opt is not installed" in p.stderr
        and "pip install -e" in p.stderr
    ), (p.returncode, p.stderr[-400:])
    env2 = dict(subprocess_env(), PROGEN2_PYTHON=sys.executable)
    q = subprocess.run(
        ["bash", os.path.join(TREE, "run.sh"), "check", "--config", "h100", "--model", "progen2-small"],
        capture_output=True,
        text=True,
        env=env2,
        cwd=str(tmp_path),
        timeout=120,
    )
    assert q.returncode == cli.EXIT_USAGE == 2 and "unrecognized arguments: --config" in q.stderr, (
        q.returncode,
        q.stderr[-300:],
    )
    import glob

    assert glob.glob(os.path.join(TREE, "configs", "*.env")) == []
