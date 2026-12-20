"""Tests that the mode `off` runner checks its environment before importing torch."""

import json
import os
import subprocess
import sys
import types

import pytest

import pxdesign_opt
from pxdesign_opt import options, stock_infer

CORE = pxdesign_opt.core_gate()["installed"]["root"]
# Kit modules that the mode `off` runner must not load at startup.
KIT_MODULES = ("pxd_hoisting", "pxd_hoisting.hoist", "pxdesign_opt.stack", "opt_core.gates")
CLEAN = {
    "env": [],
    "modules": [],
    "sys_path": [],
    "autoload_finder": False,
    "torch_loaded": False,
    "kit_sitecustomize": None,
    "det_exception": [],
}


@pytest.fixture
def pins(tree):
    return options.read_pins(os.path.join(tree, "stock", "PINS.json"))


def _clean(monkeypatch):
    for k in list(os.environ):
        if k.startswith(("PXD_", "PXDESIGN_", "TORCH_ALLOW_TF32", "CUDA_MPS_", "CUBLAS_WORKSPACE_CONFIG")):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LAYERNORM_TYPE", "fast_layernorm")
    for m in list(sys.modules):
        if (
            m in KIT_MODULES
            or m == "torch"
            or m.startswith(("torch.", "pxd_hoisting"))
            or (m.startswith("opt_core.") and m != "opt_core.stock_proof")
        ):
            monkeypatch.delitem(sys.modules, m, raising=False)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if "opt/forward" not in p])
    monkeypatch.setattr(sys, "meta_path", [f for f in sys.meta_path if type(f).__module__ != "opt_core.autoload"])


def test_one_list_is_pins(pins):
    assert pins["stock_environment"]["must_be_absent_prefixes"] == ["PXD_", "PXDESIGN_HOIST", "PXDESIGN_OPT"]
    assert pins["stock_environment"]["allowed_exceptions"] == ["CUBLAS_WORKSPACE_CONFIG"]


def test_clean_passes(monkeypatch, pins, tree):
    _clean(monkeypatch)
    import pxdesign_opt._autoload  # noqa: F401

    p = stock_infer.env_proof(tree, pins, 0)
    assert p["clean"] and p["violations"] == CLEAN


@pytest.mark.parametrize("var", ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE"])
def test_torch_tf32_variables_pass_through_to_stock(monkeypatch, pins, tree, var):
    from pxdesign_opt import cli, stack  # noqa: F401  # Import `stack` before _clean, since it imports opt_core.

    _clean(monkeypatch)
    monkeypatch.setenv(var, "1")
    assert cli._clean_env(pins, det=0)[var] == "1"
    p = stock_infer.env_proof(tree, pins, 0)
    assert p["clean"] and p["violations"] == CLEAN and p["env"][var] == "1"


@pytest.mark.parametrize("var", ["PXD_HOIST", "PXD_HOIST_MODE", "PXDESIGN_HOIST", "PXDESIGN_OPT"])
def test_forbidden_variable_refused(monkeypatch, pins, tree, var, tmp_path):
    _clean(monkeypatch)
    monkeypatch.setenv(var, "1")
    pj = str(tmp_path / "stock_env_proof.json")
    with pytest.raises(SystemExit) as e:
        stock_infer.env_proof(tree, pins, 0, proof_path=pj)
    assert e.value.code == 3
    p = json.load(open(pj))
    assert p["clean"] is False and p["exit_code"] == 3 and var in p["violations"]["env"]


def test_cublas_only_under_det(monkeypatch, pins, tree):
    _clean(monkeypatch)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with pytest.raises(SystemExit):
        stock_infer.env_proof(tree, pins, 0)
    assert stock_infer.env_proof(tree, pins, 1)["violations"]["env"] == []
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    with pytest.raises(SystemExit):
        stock_infer.env_proof(tree, pins, 1)


def test_kit_module_or_path_refused(monkeypatch, pins, tree):
    _clean(monkeypatch)
    monkeypatch.setitem(sys.modules, "pxd_hoisting", types.ModuleType("pxd_hoisting"))
    with pytest.raises(SystemExit):
        stock_infer.env_proof(tree, pins, 0)
    monkeypatch.delitem(sys.modules, "pxd_hoisting")
    monkeypatch.setattr(sys, "path", sys.path + [os.path.join(os.path.abspath(tree), "opt", "forward", "hoist")])
    with pytest.raises(SystemExit):
        stock_infer.env_proof(tree, pins, 0)


def test_layernorm_type_is_recorded_never_required(monkeypatch, pins, tree):
    _clean(monkeypatch)
    for value, recorded in (("fast_layernorm", "fast_layernorm"), ("torch", "torch"), ("", "absent"), (None, "absent")):
        if value is None:
            monkeypatch.delenv("LAYERNORM_TYPE", raising=False)
        else:
            monkeypatch.setenv("LAYERNORM_TYPE", value)
        p = stock_infer.env_proof(tree, pins, 0)
        assert (
            p["clean"]
            and p["violations"] == CLEAN
            and p["layernorm_env"] == recorded
            and "layernorm_env_expected" not in p
        ), (value, p.get("violations"))
    flags = {a.option_strings[0] for a in stock_infer._parser()._actions if a.option_strings}
    assert (
        not any("layernorm" in f for f in flags)
        and not hasattr(stock_infer, "REQUIRED_ENV")
        and not hasattr(options, "LAYERNORM_ENVS")
    )
    kind, cls, env = __import__("pxdesign_opt.stamps", fromlist=["x"]).layernorm_of_env({"LAYERNORM_TYPE": ""})
    assert (kind, env) == ("plain", None)


def test_stock_command_and_child_environment(pins):
    from pxdesign_opt import cli, det, infer_loop

    base = [
        "/py", *["-s"] * sys.flags.no_user_site, "-m", "pxdesign_opt.stock_infer", "--tree", "/t", "--tasks", "t.json",
        "--out_dir", "o", "--det", "0", "--seeds", "101,102",
    ]
    opts = options.resolve(seeds="101,102", pins=pins)
    cmd = cli.stock_command(
        "/t",
        "t.json",
        "o",
        opts=opts,
        det=0,
        ckpt_dir="/ckpt",
        extra=["--sample_diffusion_chunk_size", "5"],
        python="/py",
    )
    assert cmd == base + ["--ckpt_dir", "/ckpt", "--extra", "--sample_diffusion_chunk_size", "5"]
    assert cli.stock_command("/t", "t.json", "o", opts=opts, det=1, python="/py") == base[:-3] + ["1"] + base[-2:]
    with pytest.raises(TypeError):
        cli.stock_command("/t", "t.json", "o", opts=opts, det=0, route="cli")
    given = cli.stock_command(
        "/t",
        "t.json",
        "o",
        opts=options.resolve(N_sample=2, num_workers=0, use_fast_ln="true", seeds="101,102", pins=pins),
        det=0,
        python="/py",
    )
    assert given == base + ["--N_sample", "2", "--num_workers", "0", "--use_fast_ln", "true"]
    assert cli.stock_command("/t", "t.json", "o", opts=options.resolve(pins=pins), det=0, python="/py") == base[:-2]
    environ = {
        "PATH": "/bin",
        "LAYERNORM_TYPE": "fast_layernorm",
        "PXDESIGN_OPT": "exact",
        "PXD_HOIST": "1",
        "HOME": "/h",
    }
    assert cli._clean_env(pins, det=0, environ=environ) == {
        "PATH": "/bin",
        "LAYERNORM_TYPE": "fast_layernorm",
        "HOME": "/h",
    }
    assert cli._clean_env(pins, det=0, environ={k: v for k, v in environ.items() if k != "LAYERNORM_TYPE"}) == {
        "PATH": "/bin",
        "HOME": "/h",
    }
    assert cli._clean_env(pins, det=0, environ=dict(environ, LAYERNORM_TYPE="")) == {
        "PATH": "/bin",
        "LAYERNORM_TYPE": "",
        "HOME": "/h",
    }
    argv = infer_loop.upstream_argv(
        "t.json", "o", "/ckpt", opts.argv(), opts.seeds_arg(), ["--sample_diffusion_chunk_size", "5"]
    )
    assert argv == [
        "-i", "t.json", "-o", "o", *options.resolve(pins=pins).argv(), "--seeds", "101,102",
        "--load_checkpoint_dir", "/ckpt", "--sample_diffusion_chunk_size", "5",
    ]
    env0 = {"PATH": "/bin", "LAYERNORM_TYPE": "fast_layernorm"}
    assert stock_infer.cli_child_command(argv, exe="/usr/bin/pxdesign") == ["/usr/bin/pxdesign", "infer", *argv]
    assert stock_infer.cli_child_env(env0) == env0 and stock_infer.cli_child_env(env0) is not env0
    assert stock_infer.ROUTES == {0: "cli", 1: "inprocess"} and det.RECIPE_ENV == {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    assert not hasattr(stock_infer, "CLI_DET_PREAMBLE")


def test_det1_route_accepted_and_no_route_selector(monkeypatch, tree, tmp_path, capsys):
    _clean(monkeypatch)
    flags = sorted(
        a.option_strings[-1]
        for a in stock_infer._parser()._actions
        if a.option_strings and a.option_strings[-1] != "--help"
    )
    assert flags == sorted(
        ["--tree", "--tasks", "--out_dir", "--ckpt_dir", "--det", "--proof-json", "--extra", "--seeds"]
        + [f"--{k}" for k in options.OPTION_ORDER]
    ), flags
    a = stock_infer.parse_args(
        [
            "--tree", tree, "--tasks", str(tmp_path / "t.json"), "--out_dir", str(tmp_path / "o"), "--det", "1",
            "--ckpt_dir", str(tmp_path / "none"),
        ]
    )
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        rc = stock_infer.run(a)
    except SystemExit as e:
        rc = e.code
    assert rc != 2 and "refused: the upstream CLI" not in capsys.readouterr().err


# These run in a fresh interpreter because this test session already imports kit modules.


def _stock_process_env(tree, pins):
    from pxdesign_opt import cli

    env = cli._clean_env(pins)
    env["LAYERNORM_TYPE"] = "fast_layernorm"
    env.update(PYTHONPATH=os.pathsep.join([CORE, os.path.join(tree, "opt")]), PYTHONDONTWRITEBYTECODE="1")
    return env


def test_stock_caller_process_is_clean(tree, pins):
    code = (
        "import json, sys\n"
        # Simulate the import that the package's .pth file runs in every process.
        "import pxdesign_opt._autoload\n"
        "from pxdesign_opt import options, stock_infer\n"
        f"loaded = [m for m in {list(KIT_MODULES)!r} if m in sys.modules]\n"
        f"proof = stock_infer.env_proof({tree!r}, options.read_pins({os.path.join(tree, 'stock', 'PINS.json')!r}), 0)\n"
        "print(json.dumps({'loaded': loaded, 'clean': proof['clean'], 'violations': proof['violations']}))\n"
    )
    r = subprocess.run(
        [sys.executable, "-s", "-c", code],
        env=_stock_process_env(tree, pins),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["loaded"] == []
    assert out["clean"] is True and out["violations"] == CLEAN


def test_stock_caller_command_passes_the_proof(tree, pins, tmp_path):
    cmd = [
        sys.executable, "-s", "-m", "pxdesign_opt.stock_infer", "--tree", tree, "--tasks", str(tmp_path / "t.json"),
        "--out_dir", str(tmp_path / "o"), "--det", "0", "--ckpt_dir", str(tmp_path / "no_ckpt"),
    ]
    r = subprocess.run(cmd, env=_stock_process_env(tree, pins), capture_output=True, text=True, timeout=300)
    assert "environment not clean" not in r.stderr and r.returncode == 1, r.stderr
    assert "stock pins" not in r.stderr and "[pxdesign-opt] Checkpoint not found" in r.stderr, (r.returncode, r.stderr)
