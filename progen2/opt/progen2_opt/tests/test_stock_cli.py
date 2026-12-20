"""Tests for launching upstream ProGen2 scripts in a clean environment."""

import os
import subprocess
import sys

import pytest

from progen2_opt import outputs, stock_cli
from .conftest import subprocess_env

STOCK_SAMPLE_STDOUT = (
    "loading parameters\n"
    "loading parameters took 3.21s\n"
    "loading tokenizer\n"
    "loading tokenizer took 0.02s\n"
    "sanity\n"
    "sanity took 0.5s\n"
    "sampling\n"
    "1\n\n"
    "0\n"
    "MKV\n"
    "sampling took 1.2s\n"
    "done.\n"
)
STOCK_LL_STDOUT = (
    "loading parameters\n"
    "loading parameters took 3.21s\n"
    "loading tokenizer\n"
    "loading tokenizer took 0.02s\n"
    "log-likelihood (left-to-right, right-to-left)\n"
    "ll_sum=-1.55\n"
    "ll_mean=-0.105\n"
    "log-likelihood (left-to-right, right-to-left) took 0.61s\n"
    "done.\n"
)


def test_env_proof_clean_and_dirty():
    # Environment variables without the `PROGEN2_` prefix are allowed.
    proof = stock_cli.env_proof(
        ["PROGEN2_"],
        environ={"PATH": "/bin", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
        modules={"os": os},
        path=["/usr/lib"],
    )
    assert proof["forbidden_present"] == [] and proof["kit_modules"] == [] and proof["kit_dirs"] == []
    with pytest.raises(RuntimeError, match="environment variables must be unset"):
        stock_cli.env_proof(["PROGEN2_"], environ={"PROGEN2_EXAMPLE": "1"}, modules={}, path=[])
    with pytest.raises(RuntimeError, match="kit modules loaded"):
        stock_cli.env_proof(["PROGEN2_"], environ={}, modules={"progen2_engines.progen2.kits.fused_ops": object()}, path=[])


def test_kit_dir_on_path_is_refused():
    from progen2_opt import stack

    with pytest.raises(RuntimeError, match="kit directories on sys.path"):
        stock_cli.env_proof(["PROGEN2_"], environ={}, modules={}, path=[stack.kit_dir("serving")])


def test_child_command_and_argv(monkeypatch):
    item = {"item_id": "a", "context": "1", "max_length": 256, "num_samples": 1, "t": 0.2, "p": 0.95, "rng_seed": 42}
    monkeypatch.setenv("PROGEN2_PYTHON", "/opt/venv/bin/python")
    cmd = stock_cli.child_command(
        "sample", stock_cli.item_argv("sample", item, "progen2-small", ["--fp16", "true"]), ["PROGEN2_"]
    )
    assert (
        cmd[:4] == ["/opt/venv/bin/python", "-s", "-m", "progen2_opt.stock_cli"] and "--" in cmd and "--det" not in cmd
    )
    tail = cmd[cmd.index("--") + 1 :]
    assert tail == [
        "--model", "progen2-small", "--fp16", "true", "--context", "1", "--max-length", "256", "--num-samples", "1",
        "--t", "0.2", "--p", "0.95", "--rng-seed", "42",
    ]
    assert stock_cli.item_argv("score", {"item_id": "b", "context": "1ABC"}, "progen2-base", []) == [
        "--model",
        "progen2-base",
        "--context",
        "1ABC",
    ]
    assert stock_cli.child_command("score", ["--model", "progen2-base", "--sanity", "TRUE"], ["PROGEN2_"])[-4:] == [
        "--model",
        "progen2-base",
        "--sanity",
        "TRUE",
    ]


def test_block_and_load_extraction():
    assert outputs.block_of_stdout("sample", STOCK_SAMPLE_STDOUT) == "1\n\n0\nMKV\ndone.\n"
    assert outputs.block_of_stdout("score", STOCK_LL_STDOUT) == "ll_sum=-1.55\nll_mean=-0.105\n"
    assert stock_cli.load_wall_of_stdout(STOCK_SAMPLE_STDOUT) == 3.21
    assert outputs.block_of_stdout("sample", "no marker\n") == ""


def test_child_runs_script_as_main_after_proof(fake_stock):
    (fake_stock / "likelihood.py").write_text('import sys\nprint("ARGV", sys.argv)\n')
    r = subprocess.run(
        [
            sys.executable, "-s", "-m", "progen2_opt.stock_cli", "--script", "likelihood.py",
            "--env-absent", "PROGEN2_", "--env-allowed", "PROGEN2_PYTHON", "--",
            "--model", "progen2-small", "--context", "1ABC",
        ],
        cwd=str(fake_stock),
        env=subprocess_env(),
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert (
        "[progen2-opt stock] ENV-CLEAN ok" in r.stderr
        and "autoload=" not in r.stderr
        and "ARGV ['likelihood.py', '--model', 'progen2-small', '--context', '1ABC']" in r.stdout
    )
    r2 = subprocess.run(
        [
            sys.executable, "-s", "-m", "progen2_opt.stock_cli", "--script", "likelihood.py",
            "--env-absent", "PROGEN2_", "--env-allowed", "PROGEN2_PYTHON", "--", "--model", "x",
        ],
        cwd=str(fake_stock),
        env=subprocess_env({"PROGEN2_EXAMPLE": "1"}),
        capture_output=True,
        text=True,
    )
    assert r2.returncode != 0 and "environment variables must be unset: ['PROGEN2_EXAMPLE']" in r2.stderr
    r3 = subprocess.run(
        [
            sys.executable, "-s", "-m", "progen2_opt.stock_cli", "--script", "likelihood.py",
            "--det", "0", "--", "--model", "x",
        ],
        cwd=str(fake_stock),
        env=subprocess_env(),
        capture_output=True,
        text=True,
    )
    assert r3.returncode == 2 and "unrecognized arguments" in r3.stderr  # The child process does not accept --det.
