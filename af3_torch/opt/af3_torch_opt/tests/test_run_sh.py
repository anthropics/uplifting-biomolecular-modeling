"""Tests for run.sh, using a fake `python` on PATH."""

import json
import os
import shutil
import stat
import subprocess
import sys

from opt_core import gates as cg

from .conftest import HOME

RUN = os.path.join(HOME, "run.sh")

FAKE_PY = r'''#!/usr/bin/env -S python3 -S
import json, os, sys
open(os.environ["FAKE_LOG"], "a").write(json.dumps([sys.argv[1:], os.environ.get("AF3_TORCH_OPT")]) + "\n")
a = sys.argv[1:]
if a[:2] == ["-c", "import af3_torch_opt"]:
    if os.environ.get("FAKE_NOPKG", "0") != "0": sys.stderr.write("Traceback (most recent call last):\n  File \"<string>\", line 1, in <module>\nModuleNotFoundError: No module named 'af3_torch_opt'\n"); sys.exit(1)
    if os.environ.get("FAKE_IMPORT_RC", "0") != "0": sys.stderr.write(os.environ.get("FAKE_IMPORT_ERR", "") + "\n"); sys.exit(int(os.environ["FAKE_IMPORT_RC"]))
    sys.exit(0)
if a[:1] == ["-I"] and a[1].endswith("check_pins.py"): sys.exit(int(os.environ.get("FAKE_PINS_RC", "0")))
if a[:3] == ["-m", "af3_torch_opt", "exports"]:
    if os.environ.get("FAKE_EXPORTS_ERR"): sys.stderr.write(os.environ["FAKE_EXPORTS_ERR"] + "\n")
    sys.exit(int(os.environ.get("FAKE_EXPORTS_RC", "0")))
if a[:2] == ["-m", "af3_torch_opt"]: print("EXEC " + " ".join(a[2:])); sys.exit(int(os.environ.get("FAKE_RC", "0")))
sys.exit(0)
'''


# The fake `python` runs with -S so the installed autoload hook is not imported.
def _sh(tmp_path, args, env=None):
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    py = b / "python"
    py.write_text(FAKE_PY)
    py.chmod(py.stat().st_mode | stat.S_IXUSR)
    e = {k: v for k, v in os.environ.items() if not k.startswith("AF3_TORCH")}
    e.update({"PATH": f"{b}:{os.environ['PATH']}", "FAKE_LOG": str(tmp_path / "fake.log")})
    e.update(env or {})
    p = subprocess.run(["bash", RUN, *args], env=e, capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout, p.stderr


def test_usage(tmp_path):
    rc, _, err = _sh(tmp_path, [])
    assert (
        rc == 2 and "run.sh pred" in err and "Exit codes: 0 success, 1 failure, 2 usage error, 3 setup problem" in err
    )
    assert _sh(tmp_path, ["fold"])[0] == 2


def test_mode_disagreement_refused(tmp_path):
    rc, _, err = _sh(tmp_path, ["check", "--mode", "off"], {"AF3_TORCH_OPT": "fast"})
    assert rc == 2 and "disagrees" in err


def test_install_and_pins_gates(tmp_path):
    rc, _, err = _sh(tmp_path, ["check"], {"FAKE_NOPKG": "1"})
    assert rc == 3 and "not installed" in err
    rc, _, err = _sh(tmp_path, ["check"], {"FAKE_PINS_RC": "3"})
    assert rc == 3 and "the version check failed" in err


def test_exec_line(tmp_path):
    rc, out, _ = _sh(tmp_path, ["pred", "--mode", "off", "--json_path", "in.json", "--output_dir", "o"])
    assert rc == 0 and out.strip() == "EXEC pred --mode off --json_path in.json --output_dir o"
    rc, out, _ = _sh(tmp_path, ["check", "--json"], {"AF3_TORCH_OPT": "fast"})
    assert out.strip() == "EXEC check --mode fast --json"
    rc, out, _ = _sh(tmp_path, ["check"], {"FAKE_RC": "3"})
    assert rc == 3


def test_config_sources_deployment_only(tmp_path):
    rc, out, err = _sh(tmp_path, ["check", "--config", "h100"])
    assert rc == 0 and out.strip() == "EXEC check", err
    assert _sh(tmp_path, ["check", "--config", "nope"])[0] == 2
    rc, out, err = _sh(tmp_path, ["check", "--config", "h100"], {"FAKE_EXPORTS_RC": "3"})
    assert rc == 3 and out.strip() == "" and "configs/h100.env: " in err and "with exit code 3" in err, (rc, out, err)
    cfg = open(os.path.join(HOME, "configs", "h100.env"), encoding="utf-8").read()
    assert "AF3_TORCH_OPT=" not in cfg and "--levers" not in cfg and "--dtk" not in cfg


def test_config_has_no_params_default():
    line = [
        l
        for l in open(os.path.join(HOME, "configs", "h100.env"), encoding="utf-8")
        if l.startswith("export AF3_TORCH_PARAMS_DIR=")
    ]
    assert (
        len(line) == 1 and line[0].split("#")[0].strip() == "export AF3_TORCH_PARAMS_DIR=${AF3_TORCH_PARAMS_DIR:-}"
    ), line


def test_configs_have_no_stock_interpreter_default():
    for card in ("h100", "a100", "h200"):
        line = [
            l
            for l in open(os.path.join(HOME, "configs", f"{card}.env"), encoding="utf-8")
            if l.startswith("export AF3_TORCH_STOCK_PY=")
        ]
        assert (
            len(line) == 1 and line[0].split("#")[0].strip() == "export AF3_TORCH_STOCK_PY=${AF3_TORCH_STOCK_PY:-}"
        ), (card, line)
        assert "/tmp" not in line[0].split("#")[0], (card, line)


def test_helper_probes_run_without_the_mode_variable(tmp_path):
    rc, out, err = _sh(tmp_path, ["check", "--config", "h100"], {"AF3_TORCH_OPT": "bogus"})
    calls = [json.loads(l) for l in open(tmp_path / "fake.log")]
    helpers = [
        c for c in calls if c[0][:1] in (["-c"], ["-I"], ["-"]) or c[0][:3] == ["-m", "af3_torch_opt", "exports"]
    ]
    assert len(helpers) == 4 and all(env is None for _, env in helpers), calls
    execs = [c for c in calls if c[0][:2] == ["-m", "af3_torch_opt"] and c[0][2:3] != ["exports"]]
    assert (
        execs == [[["-m", "af3_torch_opt", "check", "--mode", "bogus"], "bogus"]]
        and rc == 0
        and "not importable" not in err
        and "not installed" not in err
    )
    cfg = open(os.path.join(HOME, "configs", "h100.env"), encoding="utf-8").read()
    assert "pip install -e " in cfg and "/common/opt_core -e " in cfg


def _venv(path, opt_dir, autoload_pth, path_pth=True, stale=False):
    """Create a venv with optional .pth files for the package and the autoload hook."""
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(path)], check=True, capture_output=True)
    site_dir = subprocess.run(
        [str(path / "bin" / "python"), "-c", "import site; print(site.getsitepackages()[0])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if path_pth:
        open(os.path.join(site_dir, "af3_torch_opt.pth"), "w").write(opt_dir + "\n")
    if autoload_pth or stale:
        open(os.path.join(site_dir, "opt_core.pth"), "w").write(
            os.path.dirname(os.path.dirname(os.path.abspath(cg.__file__))) + "\n"
        )
    if autoload_pth:
        shutil.copy(
            os.path.join(opt_dir, "af3_torch_opt_autoload.pth"), os.path.join(site_dir, "af3_torch_opt_autoload.pth")
        )
    if stale:
        open(os.path.join(site_dir, "af3_torch_opt_autoload.pth"), "w").write("import af3_torch_opt._autoload_v0\n")
    return path


def test_env_route_needs_the_autoload_pth_in_site(box, tmp_path):
    """Check when run.sh requires an active autoload hook for a mode set by AF3_TORCH_OPT."""
    opt_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    core_dir = os.path.dirname(os.path.dirname(os.path.abspath(cg.__file__)))
    A = _venv(tmp_path / "venvA", opt_dir, True)
    B = _venv(tmp_path / "venvB", opt_dir, False)

    def sh(venv, args, script=RUN, env=None, extra_path=None):
        e = {k: v for k, v in os.environ.items() if k != "AF3_TORCH_OPT"}
        e.update(
            {
                "PATH": f"{venv / 'bin'}:{os.environ['PATH']}",
                "PYTHONPATH": os.pathsep.join([core_dir] + ([extra_path] if extra_path else [])),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        e.update(env or {})
        p = subprocess.run(["bash", script, *args], env=e, capture_output=True, text=True, timeout=120)
        return p.returncode, p.stderr

    GATE = "does not load the startup hook"
    rc, err = sh(B, ["check"], env={"AF3_TORCH_OPT": "fast"})
    assert (
        rc == 3
        and GATE in err
        and str(B / "bin" / "python") in err
        and "absent from the searched sites" in err
        and "pip install -e " in err
        and "[af3-torch-opt]" not in err
    ), err
    assert err.strip().splitlines()[-1].startswith("run.sh: AF3_TORCH_OPT=fast can't be used"), err
    beside = tmp_path / "beside"
    beside.mkdir()
    shutil.copy(os.path.join(opt_dir, "af3_torch_opt_autoload.pth"), beside / "af3_torch_opt_autoload.pth")
    rc, err = sh(B, ["check"], env={"AF3_TORCH_OPT": "fast"}, extra_path=str(beside))
    assert rc == 3 and GATE in err and "present but not processed" in err and str(beside) in err, err
    D = _venv(tmp_path / "venvD", opt_dir, False, stale=True)
    rc, err = sh(D, ["check"], env={"AF3_TORCH_OPT": "fast"})
    assert rc == 3 and GATE in err and "is a stale copy" in err and "[af3-torch-opt]" not in err, err
    E = _venv(tmp_path / "venvE", opt_dir, False, path_pth=False)
    rc, err = sh(E, ["check", "--mode", "fast"], extra_path=opt_dir)
    assert GATE not in err and "[af3-torch-opt]" in err, err
    rc, err = sh(B, ["check", "--mode", "fast"])
    assert GATE not in err and "[af3-torch-opt]" in err, err
    for args, env in (
        (["check"], {"AF3_TORCH_OPT": "off"}),
        (["stock", "--output_dir", str(tmp_path / "o")], {"AF3_TORCH_OPT": "fast"}),
    ):
        rc, err = sh(B, args, env=env)
        assert GATE not in err, (args, env, err)
    rc, err = sh(A, ["check"], env={"AF3_TORCH_OPT": "fast"})
    assert GATE not in err and "[af3-torch-opt]" in err, err
    src = open(RUN, encoding="utf-8").read()
    i0 = src.index("if [ -n \"$ENVMODE\" ] && [ \"$ENVMODE\" != off ] && [ -z \"$CLIMODE\" ]")
    i1 = src.index("\nfi\n", i0) + 4
    mutated = tmp_path / "run_nogate.sh"
    mutated.write_text(src[:i0] + src[i1:], encoding="utf-8")
    rc, err = sh(B, ["check"], script=str(mutated), env={"AF3_TORCH_OPT": "fast"})
    assert GATE not in err, err


def test_install_probe_passes_an_import_refusal_through(tmp_path):
    refusal = "[af3-torch-opt] NOT ACTIVE mode=none reason=unknown environment variable(s): AF3_TORCH_OPT_BOGUS"
    rc, out, err = _sh(tmp_path, ["check"], {"FAKE_IMPORT_RC": "5", "FAKE_IMPORT_ERR": refusal})
    assert (
        rc == 5 and refusal in err and "not installed" not in err and "EXEC" not in out and "with exit code 5." in err
    ), (rc, out, err)
    rc, out, err = _sh(tmp_path, ["check"], {"FAKE_IMPORT_RC": "3", "FAKE_IMPORT_ERR": refusal})
    assert rc == 3 and refusal in err and "not installed" not in err and "EXEC" not in out
    rc, out, err = _sh(tmp_path, ["check"], {"FAKE_NOPKG": "1"})
    assert rc == 3 and "not installed" in err
    rc, out, _ = _sh(tmp_path, ["check"])
    assert rc == 0 and out.strip() == "EXEC check"


def test_config_exports_probe_passes_a_refusal_through(tmp_path):
    refusal = (
        "[af3-torch-opt] NOT ACTIVE: reason=core_mismatch: opt_core pinned aaaa (v0.5.8) at x, "
        "installed bbbb (v0.5.9) at y"
    )
    rc, out, err = _sh(tmp_path, ["check", "--config", "h100"], {"FAKE_EXPORTS_RC": "7", "FAKE_EXPORTS_ERR": refusal})
    assert (
        rc == 7
        and refusal in err
        and "configs/h100.env: " in err
        and "with exit code 7" in err
        and "not installed" not in err
        and out.strip() == ""
    ), (rc, out, err)
    rc, out, err = _sh(
        tmp_path,
        ["check", "--config", "h100"],
        {"FAKE_EXPORTS_RC": "1", "FAKE_EXPORTS_ERR": "/venv/bin/python: No module named af3_torch_opt"},
    )
    assert rc == 3 and "configs/h100.env: af3_torch_opt is not installed" in err and out.strip() == "", (rc, out, err)
