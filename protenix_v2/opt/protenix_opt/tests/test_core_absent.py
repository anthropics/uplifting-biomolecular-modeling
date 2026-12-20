"""Test that entry points exit with code 3 when opt_core is missing or older than the pinned version."""

import os
import re
import shutil
import subprocess
import sys

import pytest

from protenix_opt import _autoload, _core

OPT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TREE = os.path.dirname(OPT)
WORDS_OLDER = "[protenix-opt] NOT ACTIVE: reason=core_mismatch: requires opt_core "
SHADOW_WORDS = "found v0.0.0-shadow at "
WORDS_ABSENT = "[protenix-opt] NOT ACTIVE: reason=core_missing:opt_core (requires opt_core >= v"


def _clean_env(pythonpath, **extra):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PROTENIX_OPT", "MODEL_OPT", "PTX_")) and k != "PYTHONPATH"
    }
    env.update(PYTHONPATH=os.pathsep.join(pythonpath), **extra)
    return env


@pytest.fixture
def shadow_core(tmp_path):
    fake = tmp_path / "shadow" / "opt_core"
    (fake / "mem").mkdir(parents=True)
    (fake / "__init__.py").write_text('__version__ = "0.0.0-shadow"\n')
    (fake / "mem" / "__init__.py").write_text("")
    return str(tmp_path / "shadow")


@pytest.fixture
def tree_without_core(tmp_path):
    """Copy the kit without a neighboring opt_core, so none is importable."""
    dst = tmp_path / "k" / "protenix_v2"
    shutil.copytree(TREE, dst, ignore=shutil.ignore_patterns("forward", "__pycache__", "*.egg-info", "stock", "tests"))
    os.symlink(os.path.join(OPT, "forward"), dst / "opt" / "forward")
    pp = dst / "opt" / "pyproject.toml"
    pp.write_text(
        re.sub(
            r'(\[tool\.opt_core\][^\[]*?path = )"[^"]*"',
            r'\1"../../common/opt_core"',
            pp.read_text(),
            count=1,
            flags=re.S,
        )
    )
    # Run `python -S` so that an installed opt_core is invisible.
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "python").write_text(f"#!/bin/sh\nexec {sys.executable} -S \"$@\"\n")
    (shim / "python").chmod(0o755)
    return str(dst)


def test_required_producers_are_importable_in_this_environment(tmp_path):
    assert _core.producer_refusal() is None
    import opt_core

    assert _autoload.missing_producers(os.path.dirname(opt_core.__file__)) == []
    (tmp_path / "opt_core" / "mem").mkdir(parents=True)
    (tmp_path / "opt_core" / "mem" / "ngpu.py").write_text("")
    assert _autoload.missing_producers(str(tmp_path / "opt_core")) == list(_autoload.REQUIRED_PRODUCERS[1:])
    assert _autoload.producer_refusal(str(tmp_path / "opt_core"), "0.0.1").startswith(
        "reason=producer_missing:opt_core.mem.rowpair,"
    )


@pytest.mark.parametrize(
    "argv",
    [
        ["check", "--mode", "exact"],
        ["pred", "--mode", "big", "--n_gpu", "2", "--input", "x"],
        ["pred", "--mode", "off", "--input", "x"],
    ],
)
def test_cli_route_refuses_an_older_core_by_name(shadow_core, argv):
    r = subprocess.run(
        [sys.executable, "-m", "protenix_opt", *argv],
        env=_clean_env([shadow_core, OPT]),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 3 and WORDS_OLDER in r.stderr and SHADOW_WORDS in r.stderr and "Traceback" not in r.stderr, (
        r.returncode,
        r.stderr[-700:],
    )


def test_cli_route_refuses_an_absent_core_by_name(tree_without_core):
    r = subprocess.run(
        [sys.executable, "-S", "-m", "protenix_opt", "check", "--mode", "fast"],
        env=_clean_env([os.path.join(tree_without_core, "opt")]),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 3 and WORDS_ABSENT in r.stderr and "Traceback" not in r.stderr, (
        r.returncode,
        r.stderr[-700:],
    )


@pytest.mark.parametrize(
    "verb", [["check", "--mode", "exact"], ["pred", "--mode", "fast", "--input", "x", "--out_dir", "o"]]
)
def test_run_sh_verbs_refuse_an_absent_core_by_name(tree_without_core, verb):
    env = _clean_env([os.path.join(tree_without_core, "opt")])
    env["PATH"] = os.pathsep.join(
        [os.path.join(os.path.dirname(os.path.dirname(tree_without_core)), "bin"), env.get("PATH", "")]
    )
    r = subprocess.run(
        ["bash", os.path.join(tree_without_core, "run.sh"), *verb],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tree_without_core,
    )
    assert r.returncode == 3 and WORDS_ABSENT in r.stderr and "Traceback" not in r.stderr, (
        verb,
        r.returncode,
        r.stdout[-300:],
        r.stderr[-700:],
    )


def test_run_sh_verbs_refuse_an_older_core_by_name(shadow_core, tmp_path):
    env = _clean_env([shadow_core, OPT])
    r = subprocess.run(
        ["bash", os.path.join(TREE, "run.sh"), "check", "--mode", "exact"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
    )
    assert r.returncode == 3 and WORDS_OLDER in r.stderr and "Traceback" not in r.stderr, (
        r.returncode,
        r.stdout[-300:],
        r.stderr[-700:],
    )


@pytest.mark.parametrize(
    "selection",
    [
        {"PROTENIX_OPT": "exact"},
        {"PROTENIX_OPT": "big", "PROTENIX_OPT_N_GPU": "2"},
        {"PROTENIX_OPT_TP_ROUTE": "rowpair"},
    ],
)
def test_pth_route_refuses_an_older_core_by_name_before_anything_resolves(shadow_core, selection):
    code = "import protenix_opt._autoload as a; a.install(); print('RESOLVED')"
    r = subprocess.run(
        [sys.executable, "-c", code],
        env=_clean_env([shadow_core, OPT], **selection),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (
        r.returncode == 3 and WORDS_OLDER in r.stderr and "RESOLVED" not in r.stdout and "Traceback" not in r.stderr
    ), (selection, r.returncode, r.stderr[-700:])


def test_pth_route_refuses_an_absent_core_by_name(tree_without_core):
    code = "import protenix_opt._autoload as a; a.install(); print('RESOLVED')"
    r = subprocess.run(
        [sys.executable, "-S", "-c", code],
        env=_clean_env([os.path.join(tree_without_core, "opt")], PROTENIX_OPT="fast"),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (
        r.returncode == 3 and WORDS_ABSENT in r.stderr and "RESOLVED" not in r.stdout and "Traceback" not in r.stderr
    ), (r.returncode, r.stderr[-700:])


def test_pth_route_of_a_stock_process_imports_nothing_of_the_core(shadow_core):
    """Check that with no mode set, autoload imports no opt_core module but `opt_core.servers`."""
    code = (
        "import sys, protenix_opt._autoload as a; assert a.install() is None; assert not [m for m in sys.modules if "
        "m.startswith('opt_core.') and m != 'opt_core.servers'], sorted(m for m in sys.modules if "
        "m.startswith('opt_core')); print('STOCK')"
    )
    r = subprocess.run(
        [sys.executable, "-c", code], env=_clean_env([shadow_core, OPT]), capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0 and "STOCK" in r.stdout, (r.returncode, r.stderr[-700:])


def test_config_env_probes_go_through_the_entry_and_refuse_an_older_core(shadow_core, tmp_path):
    r = subprocess.run(
        ["bash", "-c", f'source "{TREE}/configs/h100.env"; echo SOURCED rc=$?'],
        env=_clean_env([shadow_core, OPT]),
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
    )
    assert "SOURCED" not in r.stdout or "SOURCED rc=3" in r.stdout, r.stdout
    assert WORDS_OLDER in r.stderr and "Traceback" not in r.stderr, r.stderr[-700:]
    r = subprocess.run(
        ["bash", "-c", f'source "{TREE}/configs/h100.env" || exit $?; echo CONTINUED'],
        env=_clean_env([shadow_core, OPT]),
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
    )
    assert r.returncode == 3 and "CONTINUED" not in r.stdout, (r.returncode, r.stdout, r.stderr[-400:])


def test_stack_key_probe_prints_a_key_or_the_word_unknown_and_is_not_a_command():
    r = subprocess.run(
        [sys.executable, "-m", "protenix_opt._stackkey"],
        env=_clean_env([OPT] + [p for p in sys.path if p]),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0 and (r.stdout.strip() == "unknown" or r.stdout.strip().startswith("torch")), (
        r.returncode,
        r.stdout,
        r.stderr[-400:],
    )
    r = subprocess.run(
        [sys.executable, "-m", "protenix_opt", "jit-key"],
        env=_clean_env([OPT] + [p for p in sys.path if p]),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 2, "the CLI has three commands (pred, check, warm): anything else is a usage error"


@pytest.mark.parametrize(
    "call", ["protenix_opt.enable('fast')", "protenix_opt.status()", "protenix_opt.MODES", "protenix_opt.stack"]
)
def test_in_process_route_refuses_an_older_core_by_name(shadow_core, call):
    r = subprocess.run(
        [sys.executable, "-c", f"import protenix_opt; {call}; print('RESOLVED')"],
        env=_clean_env([shadow_core, OPT]),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (
        r.returncode == 3
        and WORDS_OLDER in r.stderr
        and SHADOW_WORDS in r.stderr
        and "RESOLVED" not in r.stdout
        and "Traceback" not in r.stderr
    ), (call, r.returncode, r.stderr[-700:])


def test_in_process_route_refuses_an_absent_core_by_name(tree_without_core):
    r = subprocess.run(
        [sys.executable, "-S", "-c", "import protenix_opt; protenix_opt.enable('exact'); print('RESOLVED')"],
        env=_clean_env([os.path.join(tree_without_core, "opt")]),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (
        r.returncode == 3 and WORDS_ABSENT in r.stderr and "RESOLVED" not in r.stdout and "Traceback" not in r.stderr
    ), (r.returncode, r.stderr[-700:])


def test_run_sh_with_config_refuses_an_older_core_by_name(shadow_core, tmp_path):
    r = subprocess.run(
        ["bash", os.path.join(TREE, "run.sh"), "check", "--config", "h100", "--mode", "exact"],
        env=_clean_env([shadow_core, OPT]),
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
    )
    assert r.returncode == 3 and WORDS_OLDER in r.stderr and "Traceback" not in r.stderr, (
        r.returncode,
        r.stdout[-300:],
        r.stderr[-700:],
    )


def test_console_script_entry_is_the_gated_module():
    txt = open(os.path.join(OPT, "pyproject.toml"), encoding="utf-8").read()
    assert re.search(r'^protenix-opt\s*=\s*"protenix_opt\.__main__:main"', txt, re.M), (
        "the console script must enter through the gated __main__"
    )
