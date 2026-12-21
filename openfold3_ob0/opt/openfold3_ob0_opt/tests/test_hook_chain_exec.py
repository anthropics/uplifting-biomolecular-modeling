"""Check that each mode's hook chain runs every hook exactly once, without recursion."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

from openfold3_ob0_opt import modes
from openfold3_ob0_opt.tests import _stubs

HOME = _stubs.tree_home()
TP_ENV = {"OF3TP_RANK": "0", "OF3TP_WORLD": "2", "OPENFOLD3_OB0_OPT_N_GPU": "2"}

CHILD = textwrap.dedent('''
    import collections, json, os, runpy, sys
    hook_dirs = json.loads(os.environ["_CHAIN_TEST_HOOK_DIRS"])
    entry = os.environ["_CHAIN_TEST_ENTRY"]
    counts = collections.Counter()
    def _audit(ev, args):
        if ev == "exec" and args and getattr(args[0], "co_filename", "").endswith("sitecustomize.py"):
            counts[os.path.realpath(args[0].co_filename)] += 1
    sys.addaudithook(_audit)
    sys.setrecursionlimit(200)
    sys.path[:0] = hook_dirs
    runpy.run_path(entry, run_name="openfold3_ob0_opt_hook_chain_test")
    print("COUNTS " + json.dumps(counts))
''')


def _cases():
    out = []
    for (mode, el), ln in modes.LINES.items():
        if not ln.hooks:
            continue
        if el in modes.TP_LINES:
            out.append(pytest.param(mode, el, dict(TP_ENV), None, 2, id=f"{mode}/{el}"))
        elif mode == "big":
            out.append(pytest.param(mode, el, {}, 6000, None, id=f"{mode}/{el}@6000"))
            out.append(pytest.param(mode, el, {}, 300, None, id=f"{mode}/{el}@300"))
        else:
            out.append(pytest.param(mode, el, {}, None, None, id=f"{mode}/{el or '-'}"))
    return out


def test_the_tp_line_chains_cells_then_tp_rowpair_then_fast_inference():
    assert tuple(modes.LINES[("big", "tp")].hooks) == ("cells", "tp_rowpair", "fast_inference")


def test_off_has_no_hooks():
    assert tuple(modes.LINES[("off", None)].hooks) == ()


@pytest.mark.parametrize("mode,el,environ,n_tokens,n_gpu", _cases())
def test_every_lines_hook_chain_executes_once_through_without_recursion(mode, el, environ, n_tokens, n_gpu):
    res = modes.resolve(mode, HOME, environ=environ, n_tokens=n_tokens, n_gpu=n_gpu)
    assert res.hooks, (mode, el)
    hook_dirs = [os.path.realpath(d) for d in res.hook_dirs]
    assert len(hook_dirs) == len(res.hooks) and res.entry_hook and os.path.isfile(res.entry_hook)
    for d in hook_dirs:
        assert os.path.isfile(os.path.join(d, "sitecustomize.py")), d
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("OPENFOLD3_OB0_OPT", "OF3T_", "OF3O_", "OF3TP_", "OF3_", "MODEL_OPT_LEVERS_OFF"))
    }
    env.update({k: str(v) for k, v in res.exports.items()})
    env.update(environ)
    env.update(
        {
            "_CHAIN_TEST_HOOK_DIRS": json.dumps(res.hook_dirs),
            "_CHAIN_TEST_ENTRY": res.entry_hook,
            "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
        }
    )
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"{mode}/{el}: hooks {res.hooks} rc={r.returncode}\n{r.stderr[-3000:]}"
    assert "RecursionError" not in r.stderr, r.stderr[-3000:]
    line = [x for x in r.stdout.splitlines() if x.startswith("COUNTS ")]
    assert line, r.stdout[-2000:]
    counts = json.loads(line[-1][len("COUNTS ") :])
    twice = {f: n for f, n in counts.items() if n > 1}
    assert not twice, f"{mode}/{el}: a hook executed more than once (re-entrant chain): {twice}"
    for d in hook_dirs:
        assert counts.get(os.path.join(d, "sitecustomize.py")) == 1, (
            f"{mode}/{el}: hook {d} did not execute exactly once: {counts}"
        )
