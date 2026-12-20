"""Tests for the kit's opt_core integration and autoload hook."""

from __future__ import annotations

import ast
import re as _re
import json
import os
import subprocess
import sys

import pytest

from opt_core import __version__ as CORE_VERSION
from opt_core import gates as cg
from opt_core import kernels as ck
from opt_core import report as cr

from af3_torch_opt import _autoload, cli, modes, registry, report, stack

# Kit root directory.
HOME = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OPT = os.path.join(HOME, "opt")
CORE_BESIDE = os.path.join(HOME, "..", "common", "opt_core")


def _pin():
    return cg.core_pin(os.path.join(OPT, "pyproject.toml"))


def test_pin_names_the_imported_core():
    pin = _pin()
    core = cg.imported_core()
    assert core["version"] == CORE_VERSION and cg.version_tuple(core["version"]) >= cg.version_tuple(pin["version"]), (
        pin,
        core,
    )
    import af3_torch_opt
    from af3_torch_opt._core_gate import gate

    facts = gate(af3_torch_opt.__file__, tag="af3-torch-opt")
    assert facts["pinned"]["version"] == pin["version"] and facts["installed"]["version"] == CORE_VERSION, facts
    assert not [w for w in stack.gates(need_params=False) if "opt_core" in w]


def test_pin_path_is_the_tree_core():
    if not os.path.isdir(CORE_BESIDE):
        pytest.skip("no common/opt_core beside this kit: the pin's path is checked where the tree carries the core")
    pin = _pin()
    assert os.path.realpath(pin["abs_path"]) == os.path.realpath(CORE_BESIDE)


def test_build_backend_is_the_template():
    if not os.path.isdir(CORE_BESIDE):
        pytest.skip("no common/opt_core beside this kit: the template is read from the tree's core")
    tpl = os.path.join(CORE_BESIDE, "kit_template", "_build_backend.py")
    assert open(os.path.join(OPT, "_build_backend.py"), "rb").read() == open(tpl, "rb").read()


def test_pin_mismatch_is_the_first_gate(tmp_path):
    """Check that an opt_core older than the pinned version is rejected with exit code 3."""
    import io
    from af3_torch_opt._core_gate import gate, CoreGateRefused

    d = tmp_path / "tree" / "opt"
    d.mkdir(parents=True)
    src = (
        open(os.path.join(OPT, "pyproject.toml"), encoding="utf-8")
        .read()
        .replace('version = "%s"' % _pin()["version"], 'version = "99.0.0"')
    )
    (d / "pyproject.toml").write_text(src, encoding="utf-8")
    buf = io.StringIO()
    with pytest.raises(CoreGateRefused) as ei:
        gate(str(d), tag="af3-torch-opt", stream=buf)
    assert ei.value.code == 3 and ei.value.reason == "core_mismatch", (ei.value.code, ei.value.reason)
    line = buf.getvalue().strip()
    assert (
        line.startswith("[af3-torch-opt] NOT ACTIVE: reason=core_mismatch: requires opt_core >= v99.0.0 at ")
        and " found v" in line
        and "\n" not in line
    ), line
    assert not [w for w in stack.gates(need_params=False) if "opt_core " in w]


def test_exit_table_is_the_cores():
    assert (
        (cli.EXIT_OK, cli.EXIT_FAILED, cli.EXIT_USAGE, cli.EXIT_NOT_ACTIVE)
        == (cr.EXIT_OK, cr.EXIT_FAIL, cr.EXIT_USAGE, cr.EXIT_NOT_ACTIVE)
        == (0, 1, 2, 3)
    )
    assert report.PREFIX == cr.prefix(report.TAG) == "[af3-torch-opt]"


def _pth_run(tmp_path, extra_env, code):
    core_dir = os.path.dirname(os.path.dirname(os.path.abspath(cg.__file__)))
    env = {k: v for k, v in os.environ.items() if not k.startswith("AF3_TORCH_OPT")}
    env.update(
        {"PYTHONPATH": os.pathsep.join([OPT, core_dir, str(tmp_path)]), "PYTHONDONTWRITEBYTECODE": "1", **extra_env}
    )
    return subprocess.run([sys.executable, "-c", "import json; " + code], env=env, capture_output=True, text=True)


REFUSAL = (
    "[af3-torch-opt] NOT ACTIVE mode=fast reason=AF3_TORCH_OPT=fast cannot be applied when xfold or af3_torch_api is "
    "imported directly. Use 'run.sh pred' or 'af3-torch-opt pred', or unset AF3_TORCH_OPT.\n"
)


def test_autoload_is_the_kits_own_hook(tmp_path):
    """Check that importing the model with AF3_TORCH_OPT=fast is rejected, but not with `off`."""
    (tmp_path / "xfold.py").write_text("X = 1\n", encoding="utf-8")
    code = (
        "import sys; import af3_torch_opt._autoload as A; armed = A._STATE['armed']; import xfold; "
        "print(json.dumps({'armed': armed, 'fired': A._STATE['fired'], 'x': xfold.X}))"
    )
    r = _pth_run(tmp_path, {}, code)
    assert r.returncode == 0 and json.loads(r.stdout) == {"armed": False, "fired": False, "x": 1} and r.stderr == "", r
    r = _pth_run(tmp_path, {"AF3_TORCH_OPT": "off"}, code)
    assert r.returncode == 0 and json.loads(r.stdout) == {"armed": False, "fired": False, "x": 1} and r.stderr == "", r
    r = _pth_run(tmp_path, {"AF3_TORCH_OPT": "fast"}, code)
    assert r.returncode == cli.EXIT_NOT_ACTIVE == 3 and r.stdout == "" and r.stderr == REFUSAL, r


def test_autoload_fires_on_a_find_spec_probe_then_import(tmp_path):
    (tmp_path / "xfold.py").write_text("X = 2\n", encoding="utf-8")
    code = (
        "import sys, importlib.util; import af3_torch_opt._autoload as A; spec = importlib.util.find_spec('xfold'); "
        "import xfold; print('reached')"
    )
    r = _pth_run(tmp_path, {"AF3_TORCH_OPT": "fast"}, code)
    assert r.returncode == 3 and "reached" not in r.stdout and r.stderr == REFUSAL, r


def test_autoload_refuses_an_unknown_selection(tmp_path):
    r = _pth_run(tmp_path, {"AF3_TORCH_OPT": "turbo"}, "import af3_torch_opt._autoload; print('reached')")
    assert r.returncode == cli.EXIT_NOT_ACTIVE == 3 and "reached" not in r.stdout, r
    assert (
        r.stderr == "[af3-torch-opt] NOT ACTIVE mode=turbo reason=AF3_TORCH_OPT=turbo is not a valid mode (modes: "
        "off, exact, fast, big)\n"
    ), r.stderr
    r = _pth_run(tmp_path, {"AF3_TORCH_OPT": "exact"}, "import af3_torch_opt._autoload; print('reached')")
    assert r.returncode == 0 and "reached" in r.stdout and "NOT ACTIVE" not in r.stderr, r


def test_refusals_hold_under_a_site_pth_line(tmp_path):
    """Check that autoload errors raised from a site .pth file exit with code 3."""
    core_dir = os.path.dirname(os.path.dirname(os.path.abspath(cg.__file__)))
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "af3_torch_opt_autoload.pth").write_text("import af3_torch_opt._autoload\n", encoding="utf-8")
    (tmp_path / "xfold.py").write_text("X = 3\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("AF3_TORCH_OPT")}
    env.update({"PYTHONPATH": os.pathsep.join([OPT, core_dir, str(tmp_path)]), "PYTHONDONTWRITEBYTECODE": "1"})
    boot = f"import site; site.addsitedir({str(site_dir)!r}); "
    r = subprocess.run(
        [sys.executable, "-c", boot + "import xfold; print('reached', xfold.X)"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0 and r.stdout.strip() == "reached 3" and r.stderr == "", r
    r = subprocess.run(
        [sys.executable, "-c", boot + "import xfold; print('reached')"],
        env={**env, "AF3_TORCH_OPT": "fast"},
        capture_output=True,
        text=True,
    )
    assert r.returncode == 3 and "reached" not in r.stdout and r.stderr == REFUSAL, r
    r = subprocess.run(
        [sys.executable, "-c", boot + "print('reached')"],
        env={**env, "AF3_TORCH_OPT": "bogus"},
        capture_output=True,
        text=True,
    )
    assert (
        r.returncode == 3
        and "reached" not in r.stdout
        and "Error processing line" not in r.stderr
        and r.stderr.startswith("[af3-torch-opt] NOT ACTIVE mode=bogus ")
    ), r


def test_refusals_hold_on_the_real_startup_route(tmp_path):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("AF3_TORCH_OPT", "PYTHONPATH", "PYTHONUSERBASE", "PYTHONNOUSERSITE"))
    }
    probe = subprocess.run(
        [sys.executable, "-c", "import site; print(site.ENABLE_USER_SITE)"], env=env, capture_output=True, text=True
    )
    if probe.stdout.strip() != "True":
        pytest.skip(
            f"this interpreter disables the user site ({probe.stdout.strip() or probe.stderr.strip()[:80]}): the "
            "PYTHONUSERBASE route cannot be exercised here"
        )
    base = tmp_path / "userbase"
    usersite = base / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    usersite.mkdir(parents=True)
    (usersite / "af3_torch_opt_autoload.pth").write_text("import af3_torch_opt._autoload\n", encoding="utf-8")
    (usersite / "__af3_torch_opt_path.pth").write_text(
        OPT + "\n" + os.path.dirname(os.path.dirname(os.path.abspath(cg.__file__))) + "\n", encoding="utf-8"
    )
    (tmp_path / "xfold.py").write_text("X = 4\n", encoding="utf-8")
    env.update({"PYTHONUSERBASE": str(base), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(tmp_path)})
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            "import site, af3_torch_opt._autoload as A; assert site.ENABLE_USER_SITE and "
            "str(A.__file__).startswith(%r); import xfold; print('ok', xfold.X)" % OPT,
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0 and r.stdout.strip() == "ok 4" and r.stderr == "", r
    r = subprocess.run(
        [sys.executable, "-c", "pass"], env={**env, "AF3_TORCH_OPT": "bogus"}, capture_output=True, text=True
    )
    assert r.returncode == 3 and r.stdout == "" and "Traceback" not in r.stderr and r.stderr.count("\n") == 1, r
    assert (
        r.stderr == "[af3-torch-opt] NOT ACTIVE mode=bogus reason=AF3_TORCH_OPT=bogus is not a valid mode (modes: "
        "off, exact, fast, big)\n"
    ), r.stderr
    r = subprocess.run(
        [sys.executable, "-c", "import xfold; print('reached')"],
        env={**env, "AF3_TORCH_OPT": "fast"},
        capture_output=True,
        text=True,
    )
    assert r.returncode == 3 and "reached" not in r.stdout and "Traceback" not in r.stderr and r.stderr == REFUSAL, r
    b = tmp_path / "bin"
    b.mkdir()
    (b / "python").symlink_to(sys.executable)
    stubs = {}
    for which in ("torch_python", "jax_python"):
        stub = tmp_path / f"stub_{which}"
        stubs[which] = str(stub)
        stub.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "P = json.load(open(os.path.join(%r, 'stock', 'PINS.json')))\n"
            "print(json.dumps({'python': '3.12.0', **P['check_packages'][%r]}))\n" % (HOME, which),
            encoding="utf-8",
        )
        stub.chmod(stub.stat().st_mode | 0o111)
    e2 = {
        **env,
        "PATH": f"{b}:{env.get('PATH', os.environ.get('PATH', ''))}",
        "AF3_TORCH_PY": stubs["torch_python"],
        "AF3_TORCH_JAX_PY": stubs["jax_python"],
        "AF3_TORCH_JAX_REPO": str(tmp_path),
        "AF3_TORCH_OPT": "bogus",
    }
    r = subprocess.run(
        ["bash", os.path.join(HOME, "run.sh"), "check", "--config", "h100"],
        env=e2,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (
        r.returncode == 3
        and "not importable" not in r.stderr
        and "not installed" not in r.stderr
        and "version check failed" not in r.stderr
        and "Traceback" not in r.stderr
    ), r
    assert (
        r.stderr.strip().splitlines()[-1]
        == "[af3-torch-opt] NOT ACTIVE mode=bogus reason=AF3_TORCH_OPT=bogus is not a valid mode "
        "(modes: off, exact, fast, big)"
    ), r.stderr


def test_wrapper_chain_is_unaffected_by_the_hook(box, tmp_path, capsys):
    from .test_cli_manifest import _inputs

    os.environ["AF3_TORCH_OPT"] = "fast"
    try:
        out = tmp_path / "o"
        assert (
            cli.main(
                ["pred", "--mode", "fast", "--json_path", _inputs(box["tmp"], ("x",))[0], "--output_dir", str(out)]
            )
            == 0
        )
    finally:
        del os.environ["AF3_TORCH_OPT"]
    assert cli.last_run()["stock_proof"]["env_present"] == []
    capsys.readouterr()


def test_undeclared_package_variables_are_refused(box, monkeypatch, capsys):
    assert (
        stack.undeclared_env(
            {
                "AF3_TORCH_OPT": "fast",
                "AF3_TORCH_OPT_HOME": "/t",
                "AF3_TORCH_OPT_KIT": "/k",
                "AF3_TORCH_OPT_DTK": "/d",
                "AF3_TORCH_PY": "/p",
            }
        )
        == []
    )
    monkeypatch.setenv("AF3_TORCH_OPT_MODE", "fast")
    monkeypatch.setenv("AF3_TORCH_OPTIONS", "1")
    why = stack.gates(need_params=False)
    assert [
        w
        for w in why
        if w.startswith(
            "unknown environment variable(s): AF3_TORCH_OPTIONS, AF3_TORCH_OPT_MODE (supported: AF3_TORCH_OPT, "
            "AF3_TORCH_OPT_HOME, AF3_TORCH_OPT_KIT, AF3_TORCH_OPT_DTK)"
        )
    ], why
    assert cli.main(["check", "--mode", "fast"]) == 3 and "unknown environment variable(s)" in capsys.readouterr().err
    monkeypatch.delenv("AF3_TORCH_OPT_MODE")
    monkeypatch.delenv("AF3_TORCH_OPTIONS")
    assert not [w for w in stack.gates(need_params=False) if "unknown environment variable" in w]
    monkeypatch.setenv("AF3_TORCH_BIG_GRAPH_DROP", "0")
    assert stack.undeclared_env() == ["AF3_TORCH_BIG_GRAPH_DROP"]
    assert cli.main(["check", "--mode", "big"]) == 3 and "AF3_TORCH_BIG_GRAPH_DROP" in capsys.readouterr().err
    monkeypatch.delenv("AF3_TORCH_BIG_GRAPH_DROP")
    assert stack.undeclared_env() == []


def test_autoload_names_no_mode_itself():
    tree = ast.parse(open(_autoload.__file__, encoding="utf-8").read())
    assert not [
        n
        for n in tree.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODES" for t in n.targets)
    ]
    assert (
        _autoload.TARGETS == ("af3_torch_api", "xfold")
        and _autoload.ENV_MODE == modes.ENV_MODE
        and _autoload.EXIT_NOT_ACTIVE == cli.EXIT_NOT_ACTIVE
    )


def test_routed_kernels_are_byte_identical_to_the_kits_copies():
    """Check that routed kernels match the kit's copies, if any, except files in `KERNEL_PARITY`."""
    import filecmp

    for name, r in registry.KERNEL_ROUTES.items():
        doc = ck.sums(name)
        assert isinstance(doc["files"], list) and doc["files"] == sorted(doc["files"]) and doc["files"], (
            name,
            doc["files"],
        )
        assert ck.verify_carry(name) == [], (name, ck.verify_carry(name))
        for var, relf in r["exports"].items():
            assert os.path.isfile(os.path.join(stack.forward_dir(), relf)), (name, var, relf)
        if r["kit_copy"] is None:
            assert name not in registry.KERNEL_PARITY, name
            continue
        kit_copy = os.path.join(stack.forward_dir(), r["kit_copy"])
        assert os.path.exists(kit_copy), kit_copy
        core_copy = ck.carried_path(name)
        core_root = core_copy if doc["kind"] == "package" else os.path.dirname(core_copy)
        parity = registry.KERNEL_PARITY.get(name, {})
        compared = 0
        for rel in doc["files"]:
            if os.path.isfile(kit_copy):
                if rel != os.path.basename(kit_copy):
                    assert rel.endswith(("LICENSE", ".NOTICE")) or rel.startswith("tests/"), (name, rel)
                    continue
                p = kit_copy
            else:
                p = os.path.join(kit_copy, rel)
                if not os.path.isfile(p):
                    assert rel.startswith("tests/") or rel.endswith(("LICENSE", "NOTICE")), (name, rel)
                    continue
            same = filecmp.cmp(p, os.path.join(core_root, rel), shallow=False)
            compared += 1
            if rel in parity:
                assert not same and parity[rel], (name, rel)
            else:
                assert same, (name, rel, p, os.path.join(core_root, rel))
        assert compared >= 1, (name, kit_copy)
        assert set(parity) <= set(doc["files"]), (name, set(parity) - set(doc["files"]))
        required = {var for var, spec in doc.get("exports", {}).items() if spec.get("required")}
        assert required <= set(stack.kernel_exports()), (name, required)
        for param, rel in r.get("exports", {}).items():
            assert os.path.isfile(os.path.join(stack.forward_dir(), rel)), (name, param, rel)
    assert set(registry.KERNEL_PARITY) <= set(registry.KERNEL_ROUTES)
    for name, r in registry.KERNEL_ROUTES.items():
        for lever in r["levers"]:
            assert any(t.startswith(registry.CORE) for t in registry.LEVERS[lever]["touches"]), (name, lever)


def test_route_gate_passes_in_a_fresh_model_process(tmp_path):
    code = f"""
import json, os, sys
sys.path[:0] = {[os.path.join(OPT, 'af3_torch_opt')] + stack.kit_sys_path()!r}
import forward as F
recs, err = F.route_kernels({stack.kernel_routes()!r}, {stack.core_dir()!r})
print(json.dumps({{"recs": recs, "err": err, "from": F.imported_from({stack.kernel_routes()!r})}}))
"""
    env = {"PATH": os.environ.get("PATH", ""), **stack.kernel_exports()}
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert out.returncode == 0, out.stderr[-2000:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["err"] is None, got
    for name in stack.kernel_routes():
        rec = got["recs"][name]
        assert (
            rec["ok"]
            and rec["routed"]
            and not rec["already_imported"]
            and rec["differing"] == []
            and rec["missing"] == []
        ), (name, rec)
        assert rec["resolved"].startswith(os.path.realpath(stack.core_dir())) or rec["resolved"].startswith(
            stack.core_dir()
        ), (name, rec["resolved"])
        assert got["from"][name] is None
    assert not stack.kernel_exports()


def test_model_process_env_carries_the_kernel_exports(box):
    env = stack.model_process_env(jax=False)
    assert "FPF_TRIMUL_V4_CELLS" not in env and "FPF_TRIMUL_V4_CELLS" not in stack.model_process_env(jax=True)
    assert not stack.kernel_route_gate()


def test_a_missing_core_is_named_not_active(tmp_path):
    """Check that a missing opt_core gives one error line and exit code 3."""
    head = "[af3-torch-opt] NOT ACTIVE: reason=core_missing:opt_core (requires opt_core >= v"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AF3_TORCH", "PYTHON"))}
    env.update(PYTHONPATH=OPT, AF3_TORCH_OPT="fast")
    r = subprocess.run(
        [sys.executable, "-S", "-c", "import af3_torch_opt._autoload; print('reached')"],
        env=env,
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
    )
    assert (
        r.returncode == 3
        and r.stdout == ""
        and "Traceback" not in r.stderr
        and r.stderr.startswith(head)
        and len(r.stderr.strip().splitlines()) == 1
    ), r
    r = subprocess.run(
        [
            sys.executable, "-S", "-m", "af3_torch_opt", "pred", "--mode", "fast", "--json_path", "x.json",
            "--output_dir", str(tmp_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
    )
    assert r.returncode == 3 and r.stdout == "" and "Traceback" not in r.stderr, r
    assert r.stderr.startswith(head) and len(r.stderr.strip().splitlines()) == 1, r.stderr


def test_lever_names_are_canonical_strategy_ids():
    from af3_torch_opt import big

    assert (
        set(registry.STRATEGY)
        == set(registry.IMPL)
        == set(registry.LEVERS) | set(big.LEVER_ORDER) | set(registry.N_GPU_LEVER)
    )
    assert all(o in ("core", "kit") and i and " " not in i for i, o in registry.IMPL.values())
    assert all(
        _re.match(r"^(F[1-7]\.[a-z0-9_]+|LOCAL(\.af3_torch)?\.[a-z0-9_]+)$", s) for s in registry.STRATEGY.values()
    ), registry.STRATEGY
