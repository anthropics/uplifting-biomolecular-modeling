"""Tests for `--det 1`, which sets up deterministic runs."""

import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

import protenix_opt
from protenix_opt import cli, det, kits, stack, stock_pred
from protenix_opt.tests import _stock_stub
from protenix_opt.tests.conftest import needs_durable_install
from protenix_opt.tests.test_cli_passthrough import CoreStub, core, fake_stock  # noqa: F401

KIT = stack.kit_home()
STOCK_SCATTER = b"# stock scatter_utils (stand-in)\n"


def test_det_data_names_files_the_tree_carries():
    assert det.stock_pythonpath() == os.path.join(KIT, "src") and os.path.isfile(
        os.path.join(det.stock_pythonpath(), "sitecustomize.py")
    )
    sc = open(os.path.join(KIT, "src", "sitecustomize.py"), encoding="utf-8").read()
    assert (
        'os.environ.get("PTX_DET", "0") == "1"' in sc
        and "torch.use_deterministic_algorithms(True, warn_only=True)" in sc
    )
    for f in det.DETREF_FILES:
        assert os.path.isfile(os.path.join(det.detref_dir(), f)), f


@pytest.fixture
def fake_pkg(tmp_path, monkeypatch):
    """Create a fake installed protenix package."""
    pkg = tmp_path / "site" / "protenix"
    (pkg / "utils").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "utils" / "scatter_utils.py").write_bytes(STOCK_SCATTER)
    # `det.apply_env()` writes to os.environ directly, so restore DET_ENV by hand.
    saved = {k: os.environ.pop(k, None) for k in det.DET_ENV}
    yield pkg
    for k, v in saved.items():
        os.environ.pop(k, None)
        if v is not None:
            os.environ[k] = v


@pytest.mark.parametrize("on", ["1", "0"])
def test_the_scatter_is_imported_from_the_kit_and_no_installed_file_changes(fake_pkg, on):
    code = "from importlib.util import find_spec; print(find_spec('protenix.utils.scatter_utils').origin)"
    r = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env={"PYTHONPATH": f"{KIT}/src:{fake_pkg.parent}", "PTX_DET": on},
        capture_output=True,
        text=True,
    )
    assert r.stdout.strip() == os.path.join(det.detref_dir() if on == "1" else fake_pkg / "utils", "scatter_utils.py")
    assert [f.read_bytes() for f in (fake_pkg / "utils").iterdir()] == [STOCK_SCATTER]


def test_apply_env_exports_the_recipe_and_records_what_it_replaced(monkeypatch):
    env = {"PTX_DET": "0", "HOME": "/h"}
    assert det.apply_env(env) == {"CUBLAS_WORKSPACE_CONFIG": None, "PTX_DET": "0"}
    assert env == {"PTX_DET": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "HOME": "/h"}
    exc = det.stock_exception()
    assert exc == {
        "env": det.DET_ENV,
        "pythonpath": [os.path.join(KIT, "src")],
        "sitecustomize": os.path.join(KIT, "src", "sitecustomize.py"),
        "modules": ["sitecustomize"],
    }


def _proof(environ, path, modules, det_exception):
    return stock_pred.env_proof(
        stack.DEFAULT_STOCK_ENV_ABSENT,
        stack.kit_class_dirs(),
        environ=environ,
        modules=modules,
        path=path,
        meta_path=[],
        det_exception=det_exception,
    )


def test_env_proof_allows_exactly_the_det_exception():
    src = os.path.join(KIT, "src")
    exc = det.stock_exception()

    class M:
        def __init__(self, f):
            self.__file__ = f

    sc = M(os.path.join(src, "sitecustomize.py"))
    base_env = {"PATH": "/usr/bin", "PROTENIX_ROOT_DIR": "/weights", **det.DET_ENV}
    base_mods = {"sitecustomize": sc, "torch": M("/site/torch/__init__.py"), "os": os}
    base_path = ["", src, "/site"]
    p = _proof(base_env, base_path, base_mods, exc)
    assert p["ok"] is True and p["det_exception"]["deviations"] == [] and p["forbidden_present"] == ["PTX_DET"], (
        "CUBLAS_WORKSPACE_CONFIG is not a must-be-absent name"
    )
    assert p["det_exception"]["torch_loaded_by_sitecustomize"] is True and p["det_exception"]["modules"] == [
        "sitecustomize"
    ]
    p = _proof({**base_env, "PTX_BLK": "2"}, base_path, base_mods, exc)
    assert p["ok"] is False and any(
        "forbidden environment variables" in d and "PTX_BLK" in d for d in p["det_exception"]["deviations"]
    )
    p = _proof({**base_env, "PROTENIX_OPT": "exact"}, base_path, base_mods, exc)
    assert p["ok"] is False and any("PROTENIX_OPT" in d for d in p["det_exception"]["deviations"])
    p = _proof({**base_env, "PTX_DET": "0"}, base_path, base_mods, exc)
    assert p["ok"] is False and any(d.startswith("PTX_DET='0', expected '1'") for d in p["det_exception"]["deviations"])
    p = _proof({k: v for k, v in base_env.items() if k != "CUBLAS_WORKSPACE_CONFIG"}, base_path, base_mods, exc)
    assert p["ok"] is False and p["det_exception"]["deviations"] == ["CUBLAS_WORKSPACE_CONFIG=None, expected ':4096:8'"]
    p = _proof(base_env, base_path + [os.path.join(KIT, "third_party")], base_mods, exc)
    assert p["ok"] is False and any("kit directories on sys.path" in d for d in p["det_exception"]["deviations"])
    p = _proof(base_env, ["", "/site"], {"os": os}, exc)
    assert (
        p["ok"] is False
        and any("kit directories on sys.path [], expected" in d for d in p["det_exception"]["deviations"])
        and any("sitecustomize is none" in d for d in p["det_exception"]["deviations"])
    )
    p = _proof(
        base_env, base_path, {**base_mods, "ptx_trunk2_levers": M(os.path.join(src, "ptx_trunk2_levers.py"))}, exc
    )
    assert p["ok"] is False and any(
        "kit modules loaded ['ptx_trunk2_levers', 'sitecustomize'], expected ['sitecustomize']" in d
        for d in p["det_exception"]["deviations"]
    )
    p = _proof(base_env, base_path, {**base_mods, "sitecustomize": M("/site/sitecustomize.py")}, exc)
    assert p["ok"] is False and any(
        "sitecustomize is /site/sitecustomize.py" in d for d in p["det_exception"]["deviations"]
    )
    p = _proof(base_env, base_path, base_mods, None)
    assert (
        p["ok"] is False
        and p["det_exception"] is None
        and p["forbidden_present"] == ["PTX_DET"]
        and p["kit_sitecustomize"]
        and p["torch_loaded_before_proof"]
    )
    after = stock_pred.after_call_check(stack.kit_class_dirs(), exc, modules=base_mods)
    assert after == {"kit_modules_loaded_after": ["sitecustomize"], "lever_module_imported": False, "after_ok": True}
    after = stock_pred.after_call_check(
        stack.kit_class_dirs(), exc, modules={**base_mods, "ptx_trunk2_levers": M(os.path.join(src, "x.py"))}
    )
    assert after["after_ok"] is False and after["lever_module_imported"] is True
    assert stock_pred.after_call_check(stack.kit_class_dirs(), None, modules=base_mods)["after_ok"] is False, (
        "no exception: sitecustomize from the kit is a kit module"
    )


def test_pred_det_1_on_the_kit_arms(core, fake_stock, fake_pkg, tmp_path, monkeypatch):  # noqa: F811
    seen, real_enable = [], protenix_opt.enable
    monkeypatch.setattr(
        protenix_opt,
        "enable",
        lambda mode: seen.append({k: os.environ.pop(k) for k in det.DET_ENV}) or real_enable(mode),
    )
    for mode in ("exact", "fast"):
        assert (
            cli.main(["pred", "--mode", mode, "--det", "1", "--input", "in.json", "--out_dir", str(tmp_path / mode)])
            == 0
        )
    assert seen == [det.DET_ENV] * 2


@needs_durable_install
def test_pred_det_1_on_the_stock_arm(core, fake_pkg, tmp_path, monkeypatch, capsys):  # noqa: F811
    root = _stock_stub.write_stub_runner(str(tmp_path / "stub"))
    for m in [m for m in sys.modules if m == "runner" or m.startswith("runner.")]:
        monkeypatch.delitem(sys.modules, m)
    monkeypatch.syspath_prepend(root)
    monkeypatch.setenv("PYTHONPATH", root)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("PTX_BLK", "2")  # Must not reach the upstream subprocess.
    monkeypatch.setattr(stack, "_REPORT", None)
    monkeypatch.setattr(stack, "_kit_sitecustomize_present", lambda: None)
    monkeypatch.setattr(cli.tempfile, "tempdir", str(tmp_path))
    out = tmp_path / "o"
    rc = cli.main(["pred", "--mode", "off", "--det", "1", "--input", "x", "--out_dir", str(out)])
    err = capsys.readouterr().err
    assert rc == 0, rc
    rec = json.loads((out / _stock_stub.RUN_RECORD).read_text())
    assert rec["env_kit_names"] == ["PTX_DET"] and rec["sitecustomize"] == os.path.join(KIT, "src", "sitecustomize.py")
    assert rec["torch_loaded"] is (importlib.util.find_spec("torch") is not None)
    assert rec["pythonpath"].split(os.pathsep) == [os.path.join(KIT, "src"), root] and rec["modules_kit"] == []
    import glob

    proof = json.load(
        open(
            sorted(glob.glob(os.path.join(str(tmp_path), "protenix_opt_stock_*", cli.STOCK_PROOF_NAME)))[-1],
            encoding="utf-8",
        )
    )
    assert (
        proof["ok"] is True
        and proof["det_exception"]["deviations"] == []
        and proof["det_exception"]["env"] == det.DET_ENV
    )
    assert proof["det_exception"]["pythonpath"] == [os.path.join(KIT, "src")] and proof["det_exception"]["modules"] == [
        "sitecustomize"
    ]
    assert proof["forbidden_present"] == ["PTX_DET"] and proof["kit_dirs_on_path"] == [os.path.join(KIT, "src")]
    assert (
        proof["kit_modules_loaded_after"] == ["sitecustomize"]
        and proof["lever_module_imported"] is False
        and proof["after_ok"] is True
    )
    sub = [
        l for l in err.splitlines() if l.startswith("[protenix-opt] Running the original Protenix in a subprocess:")
    ][-1]
    assert (
        "(removed " in sub
        and "PTX_BLK" in sub.split("(removed ")[1].split(" from the environment")[0]
        and "PTX_DET" not in sub.split("(removed ")[1].split(" from the environment")[0]
    )
    assert "added for --det 1: CUBLAS_WORKSPACE_CONFIG=:4096:8 PTX_DET=1 PYTHONPATH+=" + os.path.join(KIT, "src") in sub
    # stock_pred rejects optimization variables other than those in DET_ENV.
    r = subprocess.run(
        [
            sys.executable, "-s", "-m", "protenix_opt.stock_pred", "--proof-json", str(tmp_path / "p.json"),
            "--env-absent", ",".join(stack.DEFAULT_STOCK_ENV_ABSENT),
            "--kit-dirs", os.pathsep.join(stack.kit_class_dirs()),
            "--det-env", "CUBLAS_WORKSPACE_CONFIG=:4096:8,PTX_DET=1", "--det-path", os.path.join(KIT, "src"),
            "--", "pred", "--input", "x", "--out_dir", str(tmp_path / "o2"),
        ],
        env={k: v for k, v in os.environ.items() if not k.startswith(stack.DEFAULT_STOCK_ENV_ABSENT)}
        | {"PYTHONPATH": f"{KIT}/src:{root}", **det.DET_ENV, "PTX_BLK": "2"},
        capture_output=True,
        text=True,
    )
    assert (
        r.returncode == stock_pred.EXIT_NOT_STOCK
        and "NOT STOCK (environment does not match the --det 1 settings): forbidden environment variables" in r.stderr
        and "PTX_BLK" in r.stderr
    )
    assert json.load(open(tmp_path / "p.json"))["ok"] is False


def test_check_det_1_prints_the_det_lines_and_refuses_on_problems(core, fake_pkg, monkeypatch, capsys):  # noqa: F811
    from protenix_opt import report

    monkeypatch.setattr(
        stack,
        "activate",
        lambda mode, strict=False, trigger=None, dry_run=False, det=None: (
            lambda rep: (report.log_activation(rep), rep)[1]
        )({"active": False, "dry_run": True, "mode": mode, "env": {}, "reason": "dry run"}),
    )
    rc = cli.main(["check", "--mode", "exact", "--det", "1", "--json"])
    cap = capsys.readouterr()
    det_lines = [l for l in cap.err.splitlines() if l.startswith("[protenix-opt] DET ")]
    assert rc == 0 and det_lines[-1].startswith("[protenix-opt] DET ok:") and len(det_lines) == 2
    assert cap.err.index("[protenix-opt] DET ") < cap.err.index("[protenix-opt] DRY-RUN")
    rep = json.loads(cap.out)
    assert rep["det"]["problems"] == []
    assert cli.main(["check", "--mode", "exact"]) == 0 and "[protenix-opt] DET " not in capsys.readouterr().err, (
        "--det 0 (the default): no DET lines"
    )
    monkeypatch.setattr(det, "DETREF_FILES", ("absent.py",))
    rc = cli.main(["check", "--mode", "off", "--det", "1"])
    err = capsys.readouterr().err
    assert rc == cli.EXIT_FAIL and "[protenix-opt] DET PROBLEMS 1" in err and "absent.py: missing" in err
    with pytest.raises(SystemExit) as e:
        cli.main(["check", "--det", "2"])
    assert e.value.code == cli.EXIT_USAGE
