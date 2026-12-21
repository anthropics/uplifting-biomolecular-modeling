"""Check that mode resolution matches a saved record."""

import json
import os
import re
import subprocess
import sys

import pytest

from openfold3_ob0_opt import cli, modes
from openfold3_ob0_opt.tests._stubs import tree_home

HOME = tree_home()
RECORD = json.load(open(os.path.join(os.path.dirname(__file__), "data", "compositions_record.json")))

CASES = {
    "exact": ("exact", {}, 1),
    "fast": ("fast", {}, 1),
    "big": ("big", {}, 1),
    "big_tp2": ("big", {"OF3TP_RANK": "0", "OF3TP_WORLD": "2", "OPENFOLD3_OB0_OPT_N_GPU": "2"}, 2),
}


def _clean_env(extra):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("OF3", "OPENFOLD3_OB0_OPT", "PYTORCH_CUDA_ALLOC_CONF", "CUBLAS_WORKSPACE_CONFIG"))
    }
    env.update(extra)
    return env


_ENV_WORDS = (
    (re.compile(r" openfold3=\S+ gpu=.*? levers_requested="), " openfold3=* gpu=* levers_requested="),
    (re.compile(r" refused=.*$"), ""),
)


def _mask(line):
    for rx, rep in _ENV_WORDS:
        line = rx.sub(rep, line)
    return line


RECORDER = r"""
import json, os, sys
from openfold3_ob0_opt import modes, report, stack
mode, extra, p, n_tok, home = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
env = dict(os.environ, **extra)
res = modes.resolve(mode, home, environ=env, n_tokens=n_tok, n_gpu=p)
rel = lambda s: s.replace(home, "<HOME>") if isinstance(s, str) else s
rep = stack.activate(mode, dry_run=True, log=False, environ=env, home=home, n_tokens=n_tok, n_gpu=p)
print("RECORD_JSON " + json.dumps({
    "line": res.line, "tier": res.tier, "levers": res.levers, "hooks": res.hooks, "hook_dirs": [rel(d) for d in res.hook_dirs],
    "exports": {k: rel(v) for k, v in sorted(res.exports.items())}, "unsets": sorted(res.unsets), "precision": res.precision,
    "size_gate": res.size_gate, "gate_reason": res.gate_reason, "conf_gate": res.conf_gate, "conf_reason": res.conf_reason,
    "conflicts": res.conflicts, "describe": modes.describe_line(res),
    "dry_run_line": rel(report.activation_line(rep)), "lever_lines": [rel(l) for l in report.lever_lines(dict(rep, active=True))],
    "active_line": rel(report.activation_line(dict(rep, active=True, dry_run=False)))}))
"""


def _record(mode, extra, p, n_tok):
    """Resolve one case in a fresh interpreter so that this process's imports cannot affect it."""
    env = _clean_env(extra)
    env["PYTHONPATH"] = os.pathsep.join(
        [os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))] + [d for d in sys.path if d]
    )
    r = subprocess.run(
        [sys.executable, "-c", RECORDER, mode, json.dumps(extra), str(p), str(n_tok), HOME],
        capture_output=True,
        text=True,
        env=env,
        cwd=os.sep,
        timeout=600,
    )
    rows = [l for l in r.stdout.splitlines() if l.startswith("RECORD_JSON ")]
    assert r.returncode == 0 and len(rows) == 1, (r.returncode, r.stdout[-2000:], r.stderr[-3000:])
    return json.loads(rows[0][len("RECORD_JSON ") :])


@pytest.mark.parametrize("key", sorted(k for k in RECORD if not k.startswith("_")))
def test_composition_bytes_equal_the_record(key):
    name, n_tok = key.split("@")
    mode, extra, p = CASES[name]
    got = _record(mode, extra, p, int(n_tok))
    want = dict(RECORD[key])
    for field in ("dry_run_line", "active_line"):
        got[field], want[field] = _mask(got[field]), _mask(want[field])
        assert " openfold3=* gpu=* levers_requested=" in want[field], want[field]
    for field in want:
        assert got[field] == want[field], (key, field, got[field], want[field])
    assert got == want


def test_the_resource_decides_the_big_composition_and_nothing_else_does():
    assert (
        modes.line_for("big") == "resident"
        and modes.line_for("big", n_gpu=1) == "resident"
        and modes.line_for("big", n_gpu="2") == "tp"
    )
    assert modes.line_for("big", environ={"OPENFOLD3_OB0_OPT_N_GPU": "4"}) == "tp"
    assert (
        modes.line_for("exact") == modes.EXACT_LINE == "cueq"
        and modes.line_for("fast") is None
        and modes.line_for("off") is None
    )
    assert modes.BIG_LINES == ("resident", "tp") and set(modes.MODE_LINES) == {"exact", "big"}


def test_pass_through_arguments_are_refused():
    ap = cli.build_parser()
    with pytest.raises(SystemExit):
        ap.parse_args(
            ["pred", "--mode", "off", "--query-json", "q.json", "--output-dir", "/tmp/o", "--", "--num_recycles", "1"]
        )
