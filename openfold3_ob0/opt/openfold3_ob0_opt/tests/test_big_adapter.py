"""Tests for the `big` mode adapter."""

import json
import os
import subprocess
import sys

import pytest

from openfold3_ob0_opt import ActivationError, big, modes
from openfold3_ob0_opt.tests import _stubs

HOME = _stubs.tree_home()


def test_every_mode_has_a_determinism_row():
    assert set(modes.DETERMINISM) == set(modes.MODES)
    for m, row in modes.DETERMINISM.items():
        assert set(row) == {"recipe", "graphs", "seed", "equality"}, m


def test_resolution_is_the_one_resolver():
    res = big.resolution(environ={}, home=HOME)
    below = {k: v for k, v in modes.LINES[("big", "resident")].env.items() if k not in modes.CONF_ENVS}
    assert (
        (res.mode, res.line) == ("big", "resident")
        and list(res.hooks)[:2] + list(res.hooks)[-1:] == ["confhead", "offload", "fast_inference"]
        and res.exports["OF3O_LAYER"] == "1"
    )
    assert {k: v for k, v in res.exports.items() if k in below} == below
    assert big.resolution(n_gpu=2, environ={}, home=HOME).line == "tp"


def test_apply_refuses_a_contradicting_preset(monkeypatch):
    monkeypatch.setenv("OF3O_LAYER", "9")
    with pytest.raises(ActivationError, match="OF3O_LAYER"):
        big.apply(home=HOME)


def test_apply_installs_the_chain_in_process():
    """Run apply() in a subprocess, as it mutates os.environ, sys.path and sys.meta_path."""
    # Isolated mode (-I) ignores PYTHONPATH, so put the package and core library on sys.path directly.
    code = (
        "import json, os, sys\n"
        f"sys.path[:0] = [{os.path.join(HOME, 'opt')!r}, {_stubs.core_dir()!r}]\n"
        "for k in [k for k in os.environ if k.startswith(('OF3', 'OPENFOLD3_OB0_OPT'))]: del os.environ[k]\n"
        "from openfold3_ob0_opt import big, hooks\n"
        f"out = big.apply('resident', home={HOME!r})\n"
        "print(json.dumps({'attach': out['attach'], 'line': out['line'], 'finders': out['finders'], "
        "'layer': os.environ.get('OF3O_LAYER'), 'graphs': os.environ.get('OF3_CUDA_GRAPHS'), 'known': "
        "[h['cls'] for h in hooks.installed("
        + repr(HOME)
        + ")], 'hook_dirs': out['hook_dirs'], 'entry': out['entry_hook'], 'confhead': "
        "os.environ.get('OPENFOLD3_OB0_OPT_CONFHEAD'), 'chain': "
        "os.environ.get('OPENFOLD3_OB0_OPT_CONFHEAD_CHAIN'), 'conf_mode': os.environ.get('OF3O_CONF_MODE')}))\n"
    )
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env={**os.environ})
    assert r.returncode == 0, r.stderr[-800:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["attach"] == "offload" and out["line"] == "resident" and out["layer"] == "1" and out["graphs"] is None
    assert out["known"], out["finders"]
    cells_dir, conf_dir = modes.hook_dir(HOME, "cells"), os.path.join(HOME, modes.PACKAGE_HOOKS["confhead"])
    assert (
        out["hook_dirs"][0] == conf_dir
        and out["hook_dirs"][2] == cells_dir
        and out["entry"] == os.path.join(conf_dir, modes.HOOK_FILE)
    )
    assert (
        out["chain"] == out["hook_dirs"][1] == modes.hook_dir(HOME, "offload")
        and out["confhead"] == "1"
        and out["conf_mode"] == "chunked"
    )
    assert out["finders"].count("_PostImportFinder") >= 2, out["finders"]


def test_report_shape():
    r = big.report()
    assert set(r) == {"census", "tp", "levers"}


def test_a_chain_without_a_port_is_refused_by_name(monkeypatch):
    import pytest
    from openfold3_ob0_opt import ActivationError, big, modes

    res = modes.resolve("big", HOME, environ={"OF3TP_RANK": "0", "OF3TP_WORLD": "2", "OPENFOLD3_OB0_OPT_N_GPU": "2"})
    import dataclasses

    broken = (
        res._replace(hooks=("fast_inference",), hook_dirs=res.hook_dirs[:1])
        if hasattr(res, "_replace")
        else dataclasses.replace(res, hooks=("fast_inference",), hook_dirs=res.hook_dirs[:1])
    )
    monkeypatch.setattr(big, "resolution", lambda *a, **k: broken)
    with pytest.raises(
        ActivationError, match="hook chain fast_inference must include one of the hooks in modes\\.PORTS"
    ):
        big.apply(n_gpu=2, environ={"OF3TP_RANK": "0", "OF3TP_WORLD": "2", "OPENFOLD3_OB0_OPT_N_GPU": "2"}, home=HOME)
