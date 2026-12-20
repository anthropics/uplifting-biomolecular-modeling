"""Tests for the autoload hook, deterministic settings, configs and run.sh."""

import glob
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import pytest

from chrombpnet_opt import det
from . import _stubs

ARGS = ["-cm", "m.h5", "-r", "r.bed", "-g", "g.fa", "-c", "c.sizes", "-op", "out/p"]
# Mimic the upstream console script, importing the autoload hook and recording subprocess launches.
DRIVER = """
import json, os, subprocess, sys
sys.argv = json.loads(os.environ["DRIVER_ARGV"])
import chrombpnet_opt._autoload as a
def rec(argv, env=None, **kw):
    heavy = sorted(m for m in sys.modules if m.split(".")[0] in ("torch", "tensorflow", "triton", "bpnetlite", "_stub_probe_marker"))
    print("LAUNCH " + json.dumps({"path": argv[0], "argv": argv, "heavy_modules": heavy, "env": {k: v for k, v in env.items() if k.startswith(("CHROMBPNET", "PYTHONPATH", "TF_", "CUBLAS"))}}), flush=True)
    return subprocess.run(argv, env=env, **kw)
a.RUN = rec
import chrombpnet
from chrombpnet.CHROMBPNET import main
print("MODULES " + json.dumps(sorted(m for m in sys.modules if m.startswith("chrombpnet_opt"))), flush=True)
print("FINDER " + json.dumps({"installed": a.FINDER is not None, "fired": getattr(a.FINDER, "fired", None)}), flush=True)
main()
"""


def run_driver(kit, site, argv, extra=None, cwd=None):
    env = _stubs.base_env(kit, extra)
    env["PYTHONPATH"] = _stubs.OPT_DIR + os.pathsep + site
    env["DRIVER_ARGV"] = json.dumps(argv)
    # Run outside the repository so a relative -op cannot write into it.
    return subprocess.run(
        [sys.executable, "-c", DRIVER],
        env=env,
        cwd=cwd or tempfile.mkdtemp(prefix="cbp_opt_test_"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def launch(p):
    """Return the LAUNCH record printed by the injected runner."""
    return json.loads([l for l in p.stdout.splitlines() if l.startswith("LAUNCH ")][0][len("LAUNCH ") :])


def test_finder_runs_documented_line_and_owns_the_exit(tmp_path):
    from chrombpnet_opt import manifest

    kit = _stubs.make_tree(str(tmp_path / "tree"))
    site = _stubs.make_stock_package(str(tmp_path / "site"))
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    p = run_driver(
        kit,
        site,
        ["/usr/local/bin/chrombpnet", "pred_bw"] + ARGS,
        {"CHROMBPNET_OPT": "fast", "STUB_GPU_CLASS": "H100", "HOME_X": "1"},
        cwd=str(cwd),
    )
    assert p.returncode == 0, p.stdout + p.stderr
    lines = p.stdout.splitlines()
    assert lines[0] == "[chrombpnet-opt] ACTIVE mode=fast route=k1 kit=0.0.0-stub gpu=H100 det=0 precision=tf32"
    ex = launch(p)
    assert (
        ex["path"] == sys.executable
        and ex["argv"] == [sys.executable, os.path.join(_stubs.fast_kit(kit), "tf", "pred_bw_fast.py")] + ARGS
    )
    assert not [k for k in ex["env"] if k.startswith("CHROMBPNET_OPT")] and [
        k for k in ex["env"] if k.startswith(("CHROMBPNET_FASTKIT_", "K1_"))
    ] == ["CHROMBPNET_FASTKIT_RECORD"]
    assert not ex["env"]["CHROMBPNET_FASTKIT_RECORD"].startswith(str(cwd))
    assert ex["heavy_modules"] == []
    assert "[stub kit] ran" in lines and "[stub stock main] ran" not in p.stdout and "MODULES " not in p.stdout
    man = manifest.read(str(cwd / "out"))
    assert (
        man["partial"] == []
        and man["levers_applied"] == ["forward_route"]
        and man["exit_code"] == 0
        and man["job_rc"] == 0
        and "allow_partial" not in man
    )
    assert man["argv"] == ["/usr/local/bin/chrombpnet", "pred_bw"] + ARGS and man["arm_argv"] == ex["argv"]
    assert "[chrombpnet-opt] EXIT " in p.stderr and "partial=none gated=" in p.stderr


def test_finder_partial_exit_rule(tmp_path):
    from chrombpnet_opt import manifest

    kit = _stubs.make_tree(str(tmp_path / "tree"))
    site = _stubs.make_stock_package(str(tmp_path / "site"))
    partial = {
        "CHROMBPNET_OPT": "fast",
        "STUB_GPU_CLASS": "H100",
        "STUB_STAMP_FORWARD": "tf_function",
        "STUB_STAMP_SKIPPED": "the custom kernels cannot start (stub)",
    }
    cwd = tmp_path / "c1"
    cwd.mkdir()
    p = run_driver(kit, site, ["chrombpnet", "pred_bw"] + ARGS, partial, cwd=str(cwd))
    assert p.returncode == 0, p.stdout + p.stderr
    assert (
        "WARNING: the run finished, but not with the expected speed-ups: forward_route: p: ran with tf_function "
        "instead of k1: the custom kernels cannot start (stub)" in p.stderr
    )
    man = manifest.read(str(cwd / "out"))
    assert (
        man["partial"] == ["forward_route"]
        and "allow_partial" not in man
        and man["exit_code"] == 0
        and man["job_rc"] == 0
        and "[stub stock main] ran" not in p.stdout
    )
    cwd = tmp_path / "c3"
    cwd.mkdir()
    p = run_driver(kit, site, ["chrombpnet", "pred_bw"] + ARGS, dict(partial, STUB_RC="5"), cwd=str(cwd))
    assert p.returncode == 5 and manifest.read(str(cwd / "out"))["job_rc"] == 5
    cwd = tmp_path / "c4"
    cwd.mkdir()
    p = run_driver(
        kit,
        site,
        ["chrombpnet", "pred_bw"] + ARGS,
        {
            "CHROMBPNET_OPT": "fast",
            "STUB_GPU_CLASS": "H100",
            "STUB_REFUSED": "the custom Triton kernels did not start (stub)",
        },
        cwd=str(cwd),
    )
    assert p.returncode == 3 and p.stdout.splitlines()[-1].startswith(
        "[chrombpnet-opt] NOT ACTIVE mode=fast reason=the custom Triton kernels did not start (stub)"
    ), p.stdout + p.stderr
    assert (
        manifest.read(str(cwd / "out"))["refused"] == "the custom Triton kernels did not start (stub)"
        and "[stub stock main] ran" not in p.stdout
    )


def test_wrapper_route_is_the_table_not_the_probe(tmp_path):
    kit = _stubs.make_tree(str(tmp_path / "tree"))
    code = (
        "import sys, json\n"
        "from chrombpnet_opt import stack\n"
        "r = stack.activate('fast', route_label='cli', quiet=True)\n"
        "probe_after_activate = '_stub_probe_marker' in sys.modules\n"
        "c = stack.activate('fast', dry_run=True, quiet=True)\n"
        "probe_after_check = '_stub_probe_marker' in sys.modules\n"
        "print(json.dumps([r['route'], r['route_source'], r['kit_integrity']['scope'], probe_after_activate, "
        "c['route'], c['route_source'], c['kit_integrity']['scope'], probe_after_check, sorted(m for m in "
        "sys.modules if m.split('.')[0] in ('torch', 'tensorflow', 'triton'))]))\n"
    )
    p = subprocess.run(
        [sys.executable, "-c", code],
        env=_stubs.base_env(kit, {"STUB_GPU_CLASS": "H100"}),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert p.returncode == 0, p.stderr
    r_route, r_src, r_scope, probe1, c_route, c_src, c_scope, probe2, heavy = json.loads(
        p.stdout.strip().splitlines()[-1]
    )
    assert r_route == "k1" and r_src == "class_route" and r_scope == "route" and probe1 is False
    assert c_route == "k1" and c_src.startswith("resolve") and c_scope == "full" and probe2 is True and heavy == []


def test_kit_integrity_scopes(tmp_path):
    from chrombpnet_opt import stack

    kit = _stubs.fast_kit(_stubs.make_tree(str(tmp_path / "tree")))
    full = stack.kit_integrity(kit, scope="full")
    route = stack.kit_integrity(kit, scope="route")
    assert full["scope"] == "full" and full["missing"] == [] and full["n_present"] > 0
    assert route["scope"] == "route" and route["missing"] == [] and 0 < route["n_present"] < full["n_present"]
    os.remove(os.path.join(kit, "tf", "det_subprocess", "sitecustomize.py"))
    assert "kit_host/tf/det_subprocess/sitecustomize.py" in stack.kit_integrity(kit, scope="route")["missing"]
    assert "kit_host/tf/det_subprocess/sitecustomize.py" in stack.kit_integrity(kit, scope="full")["missing"]
    with pytest.raises(ValueError):
        stack.kit_integrity(kit, scope="all")


def test_finder_det_env_route(tmp_path):
    kit = _stubs.make_tree(str(tmp_path / "tree"))
    site = _stubs.make_stock_package(str(tmp_path / "site"))
    p = run_driver(kit, site, ["chrombpnet", "pred_bw"] + ARGS, {"CHROMBPNET_OPT": "exact", "STUB_GPU_CLASS": "H100"})
    assert p.returncode == 0, p.stdout + p.stderr
    assert (
        p.stdout.splitlines()[0]
        == "[chrombpnet-opt] ACTIVE mode=exact route=k1 kit=0.0.0-stub gpu=H100 det=1 precision=fp32"
    )
    env = launch(p)["env"]
    assert (
        env["PYTHONPATH"].split(os.pathsep)[0] == os.path.join(_stubs.fast_kit(kit), "tf", "det_subprocess")
        and env["CHROMBPNET_DET_SUBPROCESS"] == "1"
        and env["TF_DETERMINISTIC_OPS"] == "1"
    )


def test_finder_other_subcommand_stock_proceeds(tmp_path):
    kit = _stubs.make_tree(str(tmp_path / "tree"))
    site = _stubs.make_stock_package(str(tmp_path / "site"))
    p = run_driver(
        kit,
        site,
        ["/usr/local/bin/chrombpnet", "contribs_bw", "-m", "x"],
        {"CHROMBPNET_OPT": "fast", "STUB_GPU_CLASS": "H100"},
    )
    assert p.returncode == 0, p.stderr
    lines = p.stdout.splitlines()
    assert (
        lines[0]
        == "[chrombpnet-opt] NOT ACTIVE mode=fast reason=contribs_bw has no speed-ups, so the original ChromBPNet runs"
    )
    assert "LAUNCH" not in p.stdout and lines[-1] == "[stub stock main] ran"
    assert json.loads([l for l in lines if l.startswith("FINDER ")][0][7:]) == {
        "installed": True,
        "fired": "chrombpnet",
    }
    p = run_driver(kit, site, ["/x/somescript.py", "pred_bw"] + ARGS, {"CHROMBPNET_OPT": "fast"})
    assert (
        p.returncode == 0
        and p.stdout.splitlines()[0]
        == "[chrombpnet-opt] NOT ACTIVE mode=fast reason=somescript.py is not the chrombpnet command, "
        "so it runs without speed-ups"
    )


def test_finder_unset_imports_nothing(tmp_path):
    kit = _stubs.make_tree(str(tmp_path / "tree"))
    site = _stubs.make_stock_package(str(tmp_path / "site"))
    for extra in ({}, {"CHROMBPNET_OPT": "off"}):
        p = run_driver(kit, site, ["/usr/local/bin/chrombpnet", "pred_bw"] + ARGS, extra)
        assert p.returncode == 0, p.stderr
        assert not p.stdout.startswith("[chrombpnet-opt]")
        assert json.loads([l for l in p.stdout.splitlines() if l.startswith("MODULES ")][0][8:]) == [
            "chrombpnet_opt",
            "chrombpnet_opt._autoload",
        ]
        assert json.loads([l for l in p.stdout.splitlines() if l.startswith("FINDER ")][0][7:]) == {
            "installed": False,
            "fired": None,
        }
        assert p.stdout.splitlines()[-1] == "[stub stock main] ran"


def test_finder_refusals_exit_3(tmp_path):
    kit = _stubs.make_tree(str(tmp_path / "tree"))
    site = _stubs.make_stock_package(str(tmp_path / "site"))
    p = run_driver(
        str(tmp_path / "nokit" / "opt" / "kit"), site, ["chrombpnet", "pred_bw"] + ARGS, {"CHROMBPNET_OPT": "fast"}
    )
    assert p.returncode == 3 and p.stdout.startswith(
        "[chrombpnet-opt] NOT ACTIVE mode=fast reason=incomplete installation"
    )
    for name in ("CHROMBPNET_FASTKIT_TAIL", "K1_PREIMPORT", "CHROMBPNET_DET_SEED"):
        cwd = tmp_path / ("ign_" + name)
        cwd.mkdir()
        p = run_driver(
            kit,
            site,
            ["chrombpnet", "pred_bw"] + ARGS,
            {"CHROMBPNET_OPT": "fast", "STUB_GPU_CLASS": "H100", name: "1"},
            cwd=str(cwd),
        )
        assert p.returncode == 0 and p.stdout.splitlines()[0].startswith(
            "[chrombpnet-opt] ACTIVE mode=fast route=k1 "
        ), (name, p.stdout + p.stderr)
        assert (
            "[chrombpnet-opt] NOTE: ignoring {} (set in the environment, but reserved for chrombpnet-opt).".format(name)
            in p.stderr.splitlines()
        ), (name, p.stderr)
        assert name not in launch(p)["env"], name
    p = run_driver(
        kit,
        site,
        ["chrombpnet", "pred_bw"] + ARGS,
        {"CHROMBPNET_OPT": "exact", "CHROMBPNET_OPT_DET": "1", "CHROMBPNET_DET_SEED": "0", "STUB_GPU_CLASS": "H100"},
    )
    assert (
        p.returncode == 0
        and p.stdout.splitlines()[0].startswith("[chrombpnet-opt] ACTIVE mode=exact ")
        and p.stdout.splitlines()[0].endswith("det=1 precision=fp32")
    ), p.stdout + p.stderr
    p = run_driver(kit, site, ["chrombpnet", "pred_bw"] + ARGS, {"CHROMBPNET_OPT": "fast", "CHROMBPNET_OPT_DET": "1"})
    assert p.returncode == 3 and p.stdout.startswith(
        "[chrombpnet-opt] NOT ACTIVE mode=fast reason=CHROMBPNET_OPT_DET=1 cannot be used with --mode fast"
    ), p.stdout + p.stderr
    shaped = {"CHROMBPNET_OPT": "fast", "CHROMBPNET_USER_DIR": kit, "K1_BOOKKEEPING": "1"}
    p = run_driver(kit, site, ["chrombpnet", "pred_bw"] + ARGS, shaped)
    assert p.returncode == 0 and p.stdout.splitlines()[0].startswith("[chrombpnet-opt] ACTIVE mode=fast"), (
        p.stdout + p.stderr
    )
    for value in ("turbo", "EXACT2"):
        p = run_driver(kit, site, ["chrombpnet", "pred_bw"] + ARGS, {"CHROMBPNET_OPT": value})
        assert p.returncode == 3 and p.stdout.splitlines() == [
            "[chrombpnet-opt] NOT ACTIVE mode={} reason=unknown CHROMBPNET_OPT={!r} (expected off|exact|fast)".format(
                value.lower(), value.lower()
            )
        ], p.stdout
        assert "[stub stock main] ran" not in p.stdout
    p = run_driver(kit, site, ["chrombpnet", "contribs_bw"], {"CHROMBPNET_OPT": "turbo"})
    assert p.returncode == 3 and "[stub stock main] ran" not in p.stdout


def test_pth_and_pyproject():
    opt = _stubs.OPT_DIR
    import importlib.util

    spec = importlib.util.spec_from_file_location("_kit_build_backend", os.path.join(opt, "_build_backend.py"))
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    text = open(os.path.join(opt, "chrombpnet_opt_autoload.pth")).read()
    assert text == backend.pth_text("chrombpnet_opt", "CHROMBPNET_OPT", "chrombpnet-opt", 3)
    assert (
        backend.pth_fields(text) == ("chrombpnet_opt", "CHROMBPNET_OPT", "chrombpnet-opt", 3)
        and "import chrombpnet_opt._autoload" in text
    )
    assert len(glob.glob(os.path.join(opt, "*_autoload.pth"))) == 1
    py = open(os.path.join(opt, "pyproject.toml")).read()
    assert (
        'name = "chrombpnet_opt"' in py
        and 'chrombpnet-opt = "chrombpnet_opt.__main__:main"' in py
        and 'build-backend = "_build_backend"' in py
    )
    assert 'requires-python = ">=3.8"' in py and 'requires = ["setuptools==75.3.2"]' in py


def test_det_composition(tmp_path):
    kit = _stubs.make_tree(str(tmp_path / "tree"))
    env = det.env(
        _stubs.fast_kit(kit),
        {"PYTHONPATH": "/a" + os.pathsep + os.path.join(_stubs.fast_kit(kit), "tf", "det_subprocess"), "HOME": "/h"},
        route="k1",
    )
    assert env["PYTHONPATH"] == os.path.join(_stubs.fast_kit(kit), "tf", "det_subprocess") + os.pathsep + "/a"
    assert env["CHROMBPNET_DET_SUBPROCESS"] == "1" and env["CHROMBPNET_DET_SEED"] == "0" and env["HOME"] == "/h"
    assert all(env[k] == v for k, v in det.TF_ENV.items()) and env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert "CUBLAS_WORKSPACE_CONFIG" not in det.env(_stubs.fast_kit(kit), {}, route="tf_function")
    assert (
        det.requested({"CHROMBPNET_OPT_DET": "1"})
        and not det.requested({"CHROMBPNET_OPT_DET": "0"})
        and not det.requested({})
    )
    with pytest.raises(FileNotFoundError):
        det.env(str(tmp_path / "nokit"), {})
    d = det.describe(env, True, route="k1")
    assert (
        d["on"]
        and d["seed_hook"] == "tf/det_subprocess/sitecustomize.py"
        and set(d["env"]) >= {"PYTHONPATH", "CHROMBPNET_DET_SEED", "TF_DETERMINISTIC_OPS"}
    )


def test_det_names_match_the_kit_hook():
    kit = _stubs.real_kit("kit_host")
    if not kit:
        pytest.skip("opt/kit_host is missing")
    reads = det.kit_hook_reads(kit)
    assert reads["gate"] == det.ENV_SUBPROCESS and reads["seed"] == det.ENV_SEED
    assert reads["applies_tf_seed"] and reads["enables_op_determinism"] and reads["tf32_off"]


def test_real_kit_resolves_on_this_box():
    kit = _stubs.real_kit()
    if not kit:
        pytest.skip("opt/kit is missing")
    p = subprocess.run(
        [sys.executable, "-m", "chrombpnet_opt", "check", "--mode", "fast", "--json"],
        env=_stubs.base_env(kit),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert p.returncode == 0, p.stderr
    first, rest = p.stdout.split("\n", 1)
    m = re.match(r"\[chrombpnet-opt\] ACTIVE mode=fast route=(\S+) kit=(\S+) gpu=(\S+) det=0 precision=tf32$", first)
    assert m and m.group(1) in _stubs.ROUTES, first
    rep = json.loads(rest)
    assert rep["kit_version"] == m.group(2) and rep["kit_integrity"]["missing"] == [] and rep["documented_form"]


def test_kit_tree_route_files_present():
    kit = _stubs.real_kit("kit_host")
    if not kit or not _stubs.real_kit():
        pytest.skip("opt/kit or opt/kit_host is missing")
    from chrombpnet_opt import stack

    integ = stack.kit_integrity(kit)
    assert integ["missing"] == [] and integ["n_present"] > 0 and stack.kit_tables_root(kit) == _stubs.real_kit()
    assert os.path.isfile(os.path.join(kit, "tf", "det_subprocess", "sitecustomize.py"))


def _config_exports(path):
    out = {}
    for line in open(path):
        m = re.match(r"export ([A-Z_]+)=\$\{\1:-(.*?)\}\s*(#.*)?$", line.rstrip("\n"))
        if m:
            out[m.group(1)] = m.group(2)
    return out


@pytest.mark.parametrize("name", ["a100", "h100", "h200"])
def test_configs(name):
    assert sorted(os.listdir(os.path.join(_stubs.TREE_DIR, "configs"))) == ["a100.env", "h100.env", "h200.env"]
    path = os.path.join(_stubs.TREE_DIR, "configs", name + ".env")
    ex = _config_exports(path)
    assert ex["MODEL_OPT_TARGET_GPU"] == name.upper() and "CHROMBPNET_OPT" not in ex
    assert "CHROMBPNET_OPT_WEIGHTS" not in ex and "CHROMBPNET_OPT_DATA" not in ex
    assert ex["CHROMBPNET_OPT_MODEL"] == "$CHROMBPNET_OPT_WEIGHTS/GM12878_ATAC/fold_0/chrombpnet_recompiled.h5"
    for k in ("CHROMBPNET_OPT_GENOME", "CHROMBPNET_OPT_CHROM_SIZES", "CHROMBPNET_OPT_REGIONS", "CHROMBPNET_OPT_BIGWIG"):
        assert ex[k].startswith("$CHROMBPNET_OPT_DATA/")
    text = open(path).read()
    for forbidden in (
        "CHROMBPNET_FASTKIT_", "K1_", "CUDA_CACHE_PATH", "CUDA_CACHE_MAXSIZE", "TF_CPP_MIN_LOG_LEVEL",
        "PYTHONUNBUFFERED", "export CHROMBPNET_OPT=", ":-/", "/weights/", "/inputs/",
    ):
        assert forbidden not in text, forbidden
    import shutil

    bash = shutil.which("bash")
    roots = {"CHROMBPNET_OPT_WEIGHTS": "/w/chrombpnet", "CHROMBPNET_OPT_DATA": "/d/chrombpnet"}

    def source(env_extra, path_env=None):
        env = {k: v for k, v in os.environ.items() if k not in roots}
        env.update(env_extra)
        if path_env is not None:
            env["PATH"] = path_env
        return subprocess.run(
            [bash, "-c", "source {} ; echo rc=$? genome=$CHROMBPNET_OPT_GENOME".format(path)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    p = source({})
    assert (
        "rc=2" in p.stdout
        and "NOT ACTIVE" in p.stderr
        and "reason=CHROMBPNET_OPT_WEIGHTS is not set (set it to the folder that contains" in p.stderr
    ), (p.stdout, p.stderr)
    p = source({"CHROMBPNET_OPT_WEIGHTS": "/w/chrombpnet"})
    assert (
        "rc=2" in p.stdout and "reason=CHROMBPNET_OPT_DATA is not set (set it to the folder that contains" in p.stderr
    ), (p.stdout, p.stderr)
    p = source(roots)
    assert "genome=/d/chrombpnet/hg38.genome.fa" in p.stdout, (p.stdout, p.stderr)
    p = source(roots, path_env="/nonexistent")
    assert "rc=2" in p.stdout and "pip install -e" in p.stderr


def _run_sh(args, env_extra=None, path_dirs=(), tree=None):
    env = dict(os.environ)
    env.update(env_extra or {})
    env["PATH"] = os.pathsep.join(list(path_dirs) + [env.get("PATH", "")])
    cwd = tempfile.mkdtemp(prefix="cbp_opt_test_")  # Run outside the repository so a relative -op cannot write into it.
    return subprocess.run(
        ["bash", os.path.join(tree or _stubs.TREE_DIR, "run.sh")] + args,
        env=env,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_run_sh_pins_gate(tmp_path):
    kit = _stubs.make_tree(str(tmp_path / "kit_tree"))
    base = _stubs.base_env(kit)
    nostock = _stubs.make_run_tree(str(tmp_path / "nostock"))
    shutil.rmtree(os.path.join(nostock, "stock"))
    p = _run_sh(["check", "--mode", "fast"], base, tree=nostock)
    assert p.returncode == 3 and "stock/check_pins.py is missing" in p.stderr
    tree = _stubs.make_run_tree(str(tmp_path / "tree"))
    p = _run_sh(["check", "--mode", "fast"], dict(base, STUB_PINS_RC="3"), tree=tree)
    assert p.returncode == 3 and "is not the supported version" in p.stderr
    p = _run_sh(["check", "--mode", "fast"], base, tree=tree)
    assert p.returncode == 0 and p.stdout.splitlines()[0].startswith("[chrombpnet-opt] ACTIVE mode=fast"), p.stderr


def test_run_sh_refusals(tmp_path, monkeypatch):
    monkeypatch.delenv("CHROMBPNET_OPT_WEIGHTS", raising=False)
    monkeypatch.delenv("CHROMBPNET_OPT_DATA", raising=False)
    kit = _stubs.make_tree(str(tmp_path / "kit_tree"))
    base = {k: v for k, v in _stubs.base_env(kit).items()}
    tree = _stubs.make_run_tree(str(tmp_path / "tree"))

    def run(args, env_extra=None, path_dirs=()):
        return _run_sh(args, env_extra, path_dirs, tree=tree)

    assert run(["bogus"], base).returncode == 2
    p = run(["check", "--mode", "off"], dict(base, CHROMBPNET_OPT="fast"))
    assert p.returncode == 2 and "disagrees" in p.stderr
    p = run(["check", "--mode", "turbo"], base)
    assert p.returncode == 2 and "is not a mode (off|exact|fast)" in p.stderr
    p = run(["warm", "--mode", "off"], base)
    assert p.returncode == 2
    p = run(["check", "--config", "nope"], base)
    assert p.returncode == 2
    nopy = tmp_path / "nopy"
    nopy.mkdir()
    (nopy / "python").write_text(
        '#!/bin/bash\ncase "$*" in *chrombpnet_opt*) exit 1;; *) exec {} "$@";; esac\n'.format(sys.executable)
    )
    os.chmod(str(nopy / "python"), 0o755)
    p = run(["check", "--mode", "fast"], base, [str(nopy)])
    assert p.returncode == 3 and "pip install -e" in p.stderr
    smi = tmp_path / "smi"
    smi.mkdir()
    (smi / "nvidia-smi").write_text("#!/bin/sh\necho 'NVIDIA H200 STUB'\n")
    os.chmod(str(smi / "nvidia-smi"), 0o755)
    p = run(["check", "--mode", "fast"], dict(base, MODEL_OPT_TARGET_GPU="H100"), [str(smi)])
    assert p.returncode == 0 and "NOTE: expected GPU" in p.stderr and "wrong_card" not in p.stderr, p.stderr
    p = run(["check", "--mode", "off"], dict(base, MODEL_OPT_TARGET_GPU="H100"), [str(smi)])
    assert "NOTE: expected GPU" not in p.stderr, p.stderr
    p = run(["check", "--mode", "fast"], dict(base, MODEL_OPT_TARGET_GPU="H200"), [str(smi)])
    assert p.returncode == 0 and p.stdout.splitlines()[0].startswith(
        "[chrombpnet-opt] ACTIVE mode=fast route=keras_predict_fileorder kit=0.0.0-stub gpu=none"
    )
    p = run(
        ["check", "--config", "h100"],
        {k: v for k, v in base.items() if k not in ("CHROMBPNET_OPT_WEIGHTS", "CHROMBPNET_OPT_DATA")},
    )
    assert (
        p.returncode == 2 and "reason=CHROMBPNET_OPT_WEIGHTS is not set (set it to the folder that contains" in p.stderr
    ), p.stderr
    base = dict(base, CHROMBPNET_OPT_WEIGHTS=str(tmp_path / "weights"), CHROMBPNET_OPT_DATA=str(tmp_path / "data"))
    p = run(["check", "--config", "h100"], base)
    assert p.returncode == 0 and p.stdout.splitlines()[0].startswith("[chrombpnet-opt] ACTIVE mode=fast"), p.stderr
    p = run(
        ["pred_bw", "--config", "h100", "--mode", "exact", "-op", str(tmp_path / "o" / "p"), "-cm", "m.h5"],
        dict(base, STUB_GPU_CLASS="H100"),
    )
    assert (
        p.returncode == 0
        and p.stdout.splitlines()[0]
        == "[chrombpnet-opt] ACTIVE mode=exact route=k1 kit=0.0.0-stub gpu=H100 det=1 precision=fp32"
    ), p.stderr
    q = run(
        [
            "pred_bw", "--config", "h100", "--mode", "fast", "--det", "1",
            "-op", str(tmp_path / "o" / "q"), "-cm", "m.h5",
        ],
        dict(base, STUB_GPU_CLASS="H100"),
    )
    assert q.returncode == 2 and "--det is only for --mode off" in q.stderr, q.stderr
    assert json.load(open(str(tmp_path / "o" / "p_kit_call.json")))["argv"] == [
        "-op",
        str(tmp_path / "o" / "p"),
        "-cm",
        "m.h5",
    ]


def _probe_venv(base_dir, name):
    """Create a pip-less venv and return (bin_dir, site_packages).

    Tests plant .pth files here, never in the test interpreter's own site-packages.
    """
    venv_dir = pathlib.Path(base_dir) / name
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv_dir)], check=True, capture_output=True)
    bin_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    site_pkgs = next((venv_dir / "lib").glob("python*/site-packages"))
    return str(bin_dir), site_pkgs


def _plant_pkg(site_pkgs):
    """Install a minimal importable chrombpnet_opt package into site_pkgs."""
    pkg = site_pkgs / "chrombpnet_opt"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "_autoload.py").write_text("")
    return pkg


def test_run_sh_hook_live_env_route_only(tmp_path):
    """Check that run.sh requires a live hook only when CHROMBPNET_OPT sets the mode."""
    kit = _stubs.make_tree(str(tmp_path / "kit_tree"))
    base = _stubs.base_env(kit)
    tree = _stubs.make_run_tree(str(tmp_path / "tree"))

    def run(args, env_extra=None, path_dirs=()):
        return _run_sh(args, env_extra, path_dirs=path_dirs, tree=tree)

    p = run(["check", "--mode", "fast"], base)
    assert p.returncode == 0 and "has no effect in" not in p.stderr, p.stderr

    # Use a bare venv, since this Python may already have the hook installed.
    bin_bare, _ = _probe_venv(tmp_path, "venv_bare")
    p = run(["check"], dict(base, CHROMBPNET_OPT="fast"), path_dirs=(bin_bare,))
    assert (
        p.returncode == 3
        and "has no effect in" in p.stderr
        and "must be in site-packages, but is only on PYTHONPATH" in p.stderr
        and "pip install -e" in p.stderr
    ), p.stderr

    p = run(["check"], dict(base, CHROMBPNET_OPT="off"))
    assert p.returncode == 0, p.stderr

    # Plant the shipped .pth so run.sh can detect stale copies.
    shipped_bytes = (pathlib.Path(_stubs.OPT_DIR) / "chrombpnet_opt_autoload.pth").read_bytes().strip()
    (pathlib.Path(tree) / "opt").mkdir(exist_ok=True)
    (pathlib.Path(tree) / "opt" / "chrombpnet_opt_autoload.pth").write_bytes(shipped_bytes + b"\n")

    bin_live, site_live = _probe_venv(tmp_path, "venv_live")
    _plant_pkg(site_live)
    (site_live / "chrombpnet_opt_autoload.pth").write_bytes(shipped_bytes + b"\n")
    p = run(["check"], dict(base, CHROMBPNET_OPT="fast"), path_dirs=(bin_live,))
    assert p.returncode == 0 and "has no effect in" not in p.stderr, p.stderr

    bin_stale, site_stale = _probe_venv(tmp_path, "venv_stale")
    _plant_pkg(site_stale)
    (site_stale / "chrombpnet_opt_autoload.pth").write_text("import chrombpnet_opt._stale_module_name\n")
    p = run(["check"], dict(base, CHROMBPNET_OPT="fast"), path_dirs=(bin_stale,))
    assert (
        p.returncode == 3
        and "has no effect in" in p.stderr
        and "is out of date" in p.stderr
        and "pip install -e" in p.stderr
    ), p.stderr

    # The .pth matches, but its package is missing, so the hook does not load.
    bin_broken, site_broken = _probe_venv(tmp_path, "venv_broken")
    (site_broken / "chrombpnet_opt_autoload.pth").write_bytes(shipped_bytes + b"\n")
    p = run(["check"], dict(base, CHROMBPNET_OPT="fast"), path_dirs=(bin_broken,))
    assert (
        p.returncode == 3
        and "has no effect in" in p.stderr
        and "was not loaded at startup from" in p.stderr
        and "pip install -e" in p.stderr
    ), p.stderr

    bin_empty, site_empty = _probe_venv(tmp_path, "venv_empty")
    _plant_pkg(site_empty)
    # An empty string is needed to clear an inherited PYTHONPATH.
    no_pythonpath = dict(base, CHROMBPNET_OPT="fast", PYTHONPATH="")
    p = run(["check"], no_pythonpath, path_dirs=(bin_empty,))
    assert (
        p.returncode == 3
        and "has no effect in" in p.stderr
        and "was not found in" in p.stderr
        and "pip install -e" in p.stderr
    ), p.stderr


def test_run_sh_hook_live_gate_is_load_bearing(tmp_path):
    kit = _stubs.make_tree(str(tmp_path / "kit_tree"))
    base = _stubs.base_env(kit)
    tree = _stubs.make_run_tree(str(tmp_path / "excised_tree"))
    run_sh_path = pathlib.Path(tree) / "run.sh"
    original = run_sh_path.read_text()

    lines = original.splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if l.startswith('if [ -z "$MODE_FROM_CLI" ]'))
    end = next(i for i, l in enumerate(lines) if i > start and l.rstrip() == "fi")
    guard_block = "".join(lines[start : end + 1])
    assert "HOOKDIAG" in guard_block and "has no effect in" in guard_block, "the removed block is not the startup check"
    excised = "".join(lines[:start] + lines[end + 1 :])
    assert "HOOKDIAG" not in excised and "has no effect in" not in excised, "the startup check was not removed"
    run_sh_path.write_text(excised)

    bin_empty, _ = _probe_venv(tmp_path, "venv_excise_empty")
    p = _run_sh(["check"], dict(base, CHROMBPNET_OPT="fast"), path_dirs=(bin_empty,), tree=tree)
    assert "has no effect in" not in p.stderr, (
        "the script still runs the startup check after it was removed: " + p.stderr
    )
    assert p.returncode == 0 and p.stdout.splitlines() and p.stdout.splitlines()[0].startswith("[chrombpnet-opt]"), (
        f"the script should succeed without the startup check: rc={p.returncode} "
        f"stdout={p.stdout!r} stderr={p.stderr!r}"
    )
