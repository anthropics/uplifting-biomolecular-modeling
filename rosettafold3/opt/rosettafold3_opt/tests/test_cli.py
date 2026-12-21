"""Tests for the rosettafold3-opt command-line interface."""

import json
import os
import subprocess
import sys

import pytest

from .. import cli, fold, modes, stack, stock_fold, tree
from . import _stubs


def test_mode_of_rules(monkeypatch):
    assert cli.mode_of(None) == "fast" == modes.DEFAULT_MODE
    assert cli.mode_of("off") == "off" and cli.mode_of("exact") == "exact"
    monkeypatch.setenv("ROSETTAFOLD3_OPT", "exact")
    assert cli.mode_of(None) == "exact" and cli.mode_of("exact") == "exact"
    with pytest.raises(cli.CliError, match="disagrees"):
        cli.mode_of("off")
    monkeypatch.delenv("ROSETTAFOLD3_OPT")
    with pytest.raises(cli.CliError, match="unknown mode"):
        cli.mode_of("faster")
    monkeypatch.setenv("ROSETTAFOLD3_OPT", "bogus")
    with pytest.raises(cli.CliError, match="unknown mode"):
        cli.mode_of(None)


def test_usage_and_unknown_command(capsys):
    assert cli.main([]) == cli.EXIT_USAGE
    assert cli.main(["--help"]) == cli.EXIT_OK
    assert cli.main(["nope"]) == cli.EXIT_USAGE
    out = capsys.readouterr()
    assert "pred " in out.out and "install" in out.out


def test_check_on_two_stub_interpreters(tmp_path, monkeypatch, capsys):
    stock = _stubs.make_tree(str(tmp_path / "stock_sp"), "stock")
    opt = _stubs.make_tree(str(tmp_path / "opt_sp"), "patched")
    _stubs.make_dist(stock, route="vcs")
    _stubs.make_dist(opt, route="vcs")
    spy = _stubs.make_interpreter(str(tmp_path / "sbin"), stock)
    opy = _stubs.make_interpreter(str(tmp_path / "obin"), opt)
    monkeypatch.setenv(stack.ENV_STOCK_PYTHON, spy)
    monkeypatch.setenv(stack.ENV_PYTHON, opy)
    monkeypatch.setattr(stack, "gpu_info", lambda: None)
    # Exit code depends on whether this interpreter has patched rf3 installed.
    import importlib.util

    rc = cli.main(["check", "--mode", "exact"])
    out = capsys.readouterr().out
    here = (
        tree.classify(tree.this_site_packages(), stack.tree_digests()).state
        if importlib.util.find_spec("rf3")
        else None
    )
    assert rc == (cli.EXIT_OK if here == "patched" else cli.EXIT_NOT_ACTIVE), (rc, here)
    assert "[rosettafold3-opt] DRY-RUN mode=exact row=RF3_CUDAGRAPH=1,RF3_HOIST=1" in out
    assert "interpreter stock:" in out and "tree=stock(5/5)" in out and "pins=vcs:ok" in out
    assert "interpreter opt:" in out and "tree=patched(5/5)" in out
    rc = cli.main(["check", "--mode", "off"])
    out = capsys.readouterr().out
    assert (
        rc == cli.EXIT_OK
        and "DRY-RUN mode=off" in out
        and "tree=stock(5/5)" in out
        and "pins=ok" in out
        and " cueq=" in out
    )
    # If cuequivariance_torch fails to import, `check` reports it without a GPU and fails with one.
    monkeypatch.setattr(
        stack,
        "cueq_probe",
        lambda py, timeout=180: {
            "ok": False,
            "version": None,
            "error": "ModuleNotFoundError: No module named 'cuequivariance_torch'",
        },
    )
    rc = cli.main(["check", "--mode", "off"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK and "cueq=ABSENT(ModuleNotFoundError)" in out, out
    monkeypatch.setattr(
        stack, "gpu_info", lambda: {"name": "NVIDIA H100 80GB HBM3", "cc": "9.0", "sm": "sm_90", "memory_mib": 81559}
    )
    rc = cli.main(["check", "--mode", "off"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_NOT_ACTIVE and "check FAIL: cuequivariance_torch does not import on" in out, out
    monkeypatch.setattr(stack, "cueq_probe", lambda py, timeout=180: {"ok": True, "version": "0.11.1", "error": None})
    rc = cli.main(["check", "--mode", "off"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK and "cueq=0.11.1" in out, out


def test_check_off_refuses_a_patched_stock_interpreter(tmp_path, monkeypatch, capsys):
    opt = _stubs.make_tree(str(tmp_path / "opt_sp"), "patched")
    _stubs.make_dist(opt, route="vcs")
    py = _stubs.make_interpreter(str(tmp_path / "bin"), opt)
    monkeypatch.setenv(stack.ENV_STOCK_PYTHON, py)
    monkeypatch.setenv(stack.ENV_PYTHON, py)
    monkeypatch.setattr(stack, "gpu_info", lambda: None)
    assert cli.main(["check", "--mode", "off"]) == cli.EXIT_NOT_ACTIVE
    assert "tree=patched(5/5)" in capsys.readouterr().out


def test_pred_refuses_before_any_work(tmp_path, monkeypatch, capsys):
    inp = tmp_path / "in.json"
    inp.write_text(json.dumps([{"name": "x", "components": [{"seq": "AAAA", "chain_id": "A"}]}]))
    monkeypatch.delenv(stack.ENV_CKPT, raising=False)
    rc = cli.main(["pred", "--input", str(inp), "--out_dir", str(tmp_path / "o"), "--mode", "off"])
    assert rc == cli.EXIT_FAIL and "no checkpoint" in capsys.readouterr().err
    rc = cli.main(
        [
            "pred", "--input", str(inp), "--out_dir", str(tmp_path / "o"), "--mode", "off",
            "--ckpt", str(tmp_path / "none.ckpt"),
        ]
    )
    assert rc == cli.EXIT_FAIL and "checkpoint not found" in capsys.readouterr().err
    rc = cli.main(["pred", "--input", str(tmp_path / "missing.json"), "--out_dir", str(tmp_path / "o")])
    assert rc == cli.EXIT_USAGE and "no such file or directory" in capsys.readouterr().err
    rc = cli.main(
        ["pred", "--input", str(inp), "--out_dir", str(tmp_path / "o"), "--ckpt", str(inp), "--seeds", "5", "seed=5"]
    )
    # Passing seed= together with --seeds would set the seed twice.
    assert rc == cli.EXIT_USAGE and "cannot be used with --seeds" in capsys.readouterr().err


def test_pred_off_with_a_stub_cli(tmp_path, monkeypatch, capsys):
    stock = _stubs.make_tree(str(tmp_path / "stock_sp"), "stock")
    _stubs.make_dist(stock, route="vcs")
    (tmp_path / "stock_sp" / "rf3" / "cli.py").write_text(
        "import os, sys, json\n"
        "assert sys.argv[1] == 'fold'\n"
        "kv = dict(a.split('=', 1) for a in sys.argv[2:])\n"
        "assert 'RF3_HOIST' not in os.environ and 'ROSETTAFOLD3_OPT' not in os.environ\n"
        "os.makedirs(kv['out_dir'], exist_ok=True)\n"
        "json.dump(kv, open(os.path.join(kv['out_dir'], 'args.json'), 'w'))\n"
    )
    spy = _stubs.make_interpreter(str(tmp_path / "sbin"), stock)
    monkeypatch.setenv(stack.ENV_STOCK_PYTHON, spy)
    monkeypatch.setenv("ROSETTAFOLD3_OPT_DIGEST_DIR", str(tmp_path / "digests"))
    monkeypatch.setattr(stock_fold, "kit_dirs_on_path", lambda *a, **k: [])
    monkeypatch.setenv("RF3_HOIST", "1")
    inp = tmp_path / "in.json"
    inp.write_text(json.dumps([{"name": "x", "components": [{"seq": "AAAA", "chain_id": "A"}]}]))
    ck = tmp_path / "w.ckpt"
    ck.write_bytes(b"0")
    out = tmp_path / "o"
    rc = cli.main(
        ["pred", "--input", str(inp), "--out_dir", str(out), "--mode", "off", "--ckpt", str(ck), "--seeds", "42,43"]
    )
    cap = capsys.readouterr()
    assert rc == cli.EXIT_OK, cap
    assert "WEIGHTS checkpoint=unknown" in cap.err and "Continuing" in cap.err
    args = json.load(open(out / "seed-43" / "args.json"))
    assert args == {"inputs": str(inp), "out_dir": str(out / "seed-43"), "ckpt_path": str(ck), "seed": "43"}
    assert (
        not os.path.exists(out / "input")
        and os.path.exists(out / "pred.log")
        and not os.path.exists(out / "opt_manifest.json")
    )


def test_pred_exact_route_with_a_stub_cli(tmp_path, monkeypatch, capsys):
    opt = _stubs.make_tree(str(tmp_path / "opt_sp"), "patched")
    _stubs.make_dist(opt, route="vcs")
    (tmp_path / "opt_sp" / "rf3" / "cli.py").write_text(
        "import os, sys, json\n"
        "kv = dict(a.split('=', 1) for a in sys.argv[2:])\n"
        "os.makedirs(kv['out_dir'], exist_ok=True)\n"
        "json.dump({k: os.environ.get(k) for k in ('RF3_CUDAGRAPH', 'RF3_HOIST', 'ROSETTAFOLD3_OPT')}, "
        "open(os.path.join(kv['out_dir'], 'env.json'), 'w'))\n"
        "import rf3.graph_flags as gf\n"
        "assert gf.describe()['RF3_HOIST'] is (os.environ['RF3_HOIST'] == '1')\n"
    )
    opy = _stubs.make_interpreter(str(tmp_path / "obin"), opt, hook=True)
    _stubs.fake_nvidia_smi(str(tmp_path / "obin"))
    monkeypatch.setenv(stack.ENV_PYTHON, opy)
    monkeypatch.setattr(stack, "gpu_info", lambda: dict(_stubs.FAKE_GPU))
    inp = tmp_path / "in.json"
    inp.write_text(json.dumps({"name": "x", "components": [{"seq": "AAAA", "chain_id": "A"}]}))
    ck = tmp_path / "w.ckpt"
    ck.write_bytes(b"0")
    out = tmp_path / "o"
    rc = cli.main(
        ["pred", "--input", str(inp), "--out_dir", str(out), "--mode", "exact", "--ckpt", str(ck), "--seeds", "7"]
    )
    cap = capsys.readouterr()
    assert rc == cli.EXIT_FAIL, cap  # The stub fold runs none of the mode's kernels, so `exact` fails.
    line = [l for l in cap.out.splitlines() if " pred FAIL row=exact " in l]
    assert (
        line
        and "failures=seed 7: FPF fpf_rf3_adapter never imported" in line[0]
        and "seed 7: xtr not installed" in line[0]
        and fold.FAIL_ESCAPE in line[0]
    ), cap.out
    env = json.load(open(out / "seed-7" / "env.json"))
    assert env == {"RF3_CUDAGRAPH": "1", "RF3_HOIST": "1", "ROSETTAFOLD3_OPT": "exact"}
    log = open(out / "pred.log").read()
    assert (
        "[rosettafold3-opt] ACTIVE mode=exact row=RF3_CUDAGRAPH=1,RF3_HOIST=1 "
        "fpf=tg+sapb+xatt+xmul.eager+xln+smsa@L1.warm tree=patched(5/5)" in log
    )
    assert (
        "[rosettafold3-opt] APPLIED rf3.graph_flags RF3_CUDAGRAPH=1 RF3_GRAPH_SAFE_OPS=True" in log
        and "RF3_HOIST=True" in log
    )
    assert (
        "[rosettafold3-opt] EXIT mode=exact rollouts=0" in log
        and "sharding=none" in log.split("EXIT mode=exact")[1].splitlines()[0]
    )


def test_kit_env_is_the_row_plus_the_callers_environment(monkeypatch):
    from .. import fold, modes

    res = modes.resolve("exact", stack.kit_home())
    env = fold.kit_env(res, environ={"PATH": "/usr/bin", "PYTHONPATH": "/x"}, tally_file="/t.json")
    assert env == {
        "PATH": "/usr/bin",
        "PYTHONPATH": "/x",
        "RF3_CUDAGRAPH": "1",
        "RF3_HOIST": "1",
        "ROSETTAFOLD3_OPT": "exact",
        "PYTHONDONTWRITEBYTECODE": "1",
        stack.ENV_TALLY_FILE: "/t.json",
        stack.ENV_N_GPU: "1",
    }
    env = fold.kit_env(res, environ={"PYTHONPATH": os.pathsep.join(["/w", "/x"]), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    assert env["PYTHONPATH"] == os.pathsep.join(["/w", "/x"]) and env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    with pytest.raises(RuntimeError, match="conflict with mode exact"):
        fold.kit_env(res, environ={"RF3_HOIST": "0"})
    pins = stack.pins()
    clean, stripped = stock_fold.clean_env(
        pins,
        environ={
            "RF3_HOIST": "1",
            "ROSETTAFOLD3_OPT": "exact",
            "HOME": "/h",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTHONPATH": os.pathsep.join(["/w", "/x"]),
        },
    )
    assert stripped == ["RF3_HOIST", "ROSETTAFOLD3_OPT"]
    assert clean == {
        "HOME": "/h",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "PYTHONPATH": os.pathsep.join(["/w", "/x"]),
    }


def test_pred_exact_refuses_a_stock_patched_interpreter(tmp_path, monkeypatch, capsys):
    stock = _stubs.make_tree(str(tmp_path / "sp"), "stock")
    py = _stubs.make_interpreter(str(tmp_path / "bin"), stock)
    monkeypatch.setenv(stack.ENV_PYTHON, py)
    inp = tmp_path / "in.json"
    inp.write_text(json.dumps({"name": "x", "components": [{"seq": "AAAA", "chain_id": "A"}]}))
    ck = tmp_path / "w.ckpt"
    ck.write_bytes(b"0")
    rc = cli.main(["pred", "--input", str(inp), "--out_dir", str(tmp_path / "o"), "--mode", "exact", "--ckpt", str(ck)])
    assert rc == cli.EXIT_FAIL and "got 'stock', expected patched" in capsys.readouterr().err


def test_console_entry_points():
    env = dict(os.environ, PYTHONPATH=stack.opt_root() + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-m", "rosettafold3_opt", "--help"], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "Usage: rosettafold3-opt" in r.stdout


def test_pred_hands_input_to_rf3_verbatim(tmp_path, monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr(
        fold, "run", lambda mode, **k: (seen.update(k), {"status": "PASS", "runs": [], "mode": mode})[1]
    )
    monkeypatch.setattr(fold, "summary_line", lambda rec: "ok")
    d = tmp_path / "structs"
    d.mkdir()
    assert (
        cli.main(["pred", "--input", str(d), "--out_dir", str(tmp_path / "o"), "--mode", "off", "--seeds", "1"])
        == cli.EXIT_OK
    )
    assert seen["inputs"] == str(d) and not os.path.exists(tmp_path / "o" / "input")
    assert (
        cli.main(["pred", "--input", str(tmp_path / "nope.cif"), "--out_dir", str(tmp_path / "o2"), "--mode", "off"])
        == cli.EXIT_USAGE
    )
    assert "no such file or directory" in capsys.readouterr().err


def test_pred_without_seeds_runs_one_unseeded_fold_into_out_dir(tmp_path, monkeypatch):
    assert cli._seeds(None) == [None] and cli._seeds("7,8") == [7, 8]
    assert (
        fold.seed_dir("/o", None) == "/o"
        and fold.seed_dir("/o", 7) == "/o/seed-7"
        and fold.seed_label(None) == "unseeded"
    )
    cmd = stock_fold.command("py", "/i.json", fold.seed_dir("/o", None), "/w.ckpt", ["diffusion_batch_size=1"], None)
    assert cmd[-3:] == ["out_dir=/o", "ckpt_path=/w.ckpt", "diffusion_batch_size=1"] and not any(
        t.startswith("seed=") for t in cmd
    )
    cmd7 = stock_fold.command("py", "/i.json", fold.seed_dir("/o", 7), "/w.ckpt", [], 7)
    assert "out_dir=/o/seed-7" in cmd7 and cmd7[-1] == "seed=7"
    seen = {}
    monkeypatch.setattr(
        fold, "run", lambda mode, **k: (seen.update(k), {"status": "PASS", "runs": [], "mode": mode})[1]
    )
    monkeypatch.setattr(fold, "summary_line", lambda rec: "ok")
    inp = tmp_path / "in.json"
    inp.write_text("[]")
    assert cli.main(
        ["pred", "--input", str(inp), "--out_dir", str(tmp_path / "o"), "--mode", "off"]
    ) == cli.EXIT_OK and seen["seeds"] == [None]


def test_the_unseeded_fold_has_no_seed_token_and_a_seed_override_is_read():
    cmd = stock_fold.command("py", "/i.json", "/o", "/w.ckpt", [], None)
    assert fold.cmd_seed(cmd) is None and fold.cmd_seed(cmd + ["seed=5"]) == 5
    assert stock_fold.command("py", "/i.json", "/o", "/w.ckpt", ["seed=9"], None)[-1] == "seed=9"
