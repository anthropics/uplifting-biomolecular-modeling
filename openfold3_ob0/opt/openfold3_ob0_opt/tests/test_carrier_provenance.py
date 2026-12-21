"""Check that `of3_fastinit` and `of3_graphs` load from the `fast_inference` hook directory.

Also checks that complete runs are not reported as partial. Runs each mode's hooks in a fresh
interpreter on CPU.
"""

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
    import json, os, runpy, sys
    hook_dirs = json.loads(os.environ["_PROV_TEST_HOOK_DIRS"])
    entry = os.environ["_PROV_TEST_ENTRY"]
    mode = os.environ["_PROV_TEST_MODE"]
    kw = json.loads(os.environ["_PROV_TEST_KW"])
    home = os.environ["_PROV_TEST_HOME"]
    sys.setrecursionlimit(200)
    sys.path[:0] = hook_dirs
    runpy.run_path(entry, run_name="openfold3_ob0_opt_provenance_test")  # The first hook runs the others.
    import of3_fastinit, of3_graphs
    from openfold3_ob0_opt import stack
    rep = stack.activate(mode, home=home, environ=dict(os.environ), dry_run=True, log=False, **kw)
    rec = stack.levers_record({"levers_requested": [], "carrier": rep.get("carrier"), "home": home}, home)
    print("VERDICT " + json.dumps({"carrier": rep.get("carrier"), "off_carrier": rec.get("off_carrier"), "partial": rec.get("partial"),
                                  "arm_complete": rec.get("arm_complete"), "levers_pending": rec.get("levers_pending"),
                                  "files": {"of3_fastinit": of3_fastinit.__file__, "of3_graphs": of3_graphs.__file__}}))
''')


def _cases():
    out = []
    for (mode, el), ln in modes.LINES.items():
        if "fast_inference" not in tuple(ln.hooks or ()):
            continue
        if el in modes.TP_LINES:
            out.append(pytest.param(mode, el, dict(TP_ENV), {"n_gpu": 2}, id=f"{mode}/{el}"))
        elif mode == "big":
            out.append(pytest.param(mode, el, {}, {"n_tokens": 6000}, id=f"{mode}/{el}@6000"))
            out.append(pytest.param(mode, el, {}, {"n_tokens": 300}, id=f"{mode}/{el}@300"))
        else:
            out.append(pytest.param(mode, el, {}, {}, id=f"{mode}/{el or '-'}"))
    return out


def test_every_line_with_levers_carries_fast_inference_last():
    for (mode, el), ln in modes.LINES.items():
        if ln.hooks:
            assert tuple(ln.hooks)[-1] == "fast_inference", (mode, el, ln.hooks)


@pytest.mark.parametrize("mode,el,environ,kw", _cases())
def test_carrier_provenance_verdict_is_complete_on_every_line(mode, el, environ, kw):
    res = modes.resolve(mode, HOME, environ=environ, **kw)
    assert "fast_inference" in res.hooks
    want = os.path.realpath(res.hook_dirs[list(res.hooks).index("fast_inference")])
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("OPENFOLD3_OB0_OPT", "OF3T_", "OF3O_", "OF3TP_", "OF3_", "MODEL_OPT_LEVERS_OFF"))
    }
    env.update({k: str(v) for k, v in res.exports.items()})
    env.update(environ)
    env.update(
        {
            "_PROV_TEST_HOOK_DIRS": json.dumps(res.hook_dirs),
            "_PROV_TEST_ENTRY": res.entry_hook,
            "_PROV_TEST_MODE": mode,
            "_PROV_TEST_KW": json.dumps(kw),
            "_PROV_TEST_HOME": HOME,
            "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
        }
    )
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"{mode}/{el}: rc={r.returncode}\n{r.stderr[-3000:]}"
    line = [x for x in r.stdout.splitlines() if x.startswith("VERDICT ")]
    assert line, r.stdout[-2000:] + r.stderr[-1500:]
    v = json.loads(line[-1][len("VERDICT ") :])
    assert v["carrier"] and os.path.realpath(v["carrier"]) == want, (
        f"{mode}/{el}: carrier {v['carrier']} is not the mode's fast_inference hook {want}"
    )
    for mn, f in v["files"].items():
        assert os.path.realpath(f).startswith(want + os.sep), (
            f"{mode}/{el}: {mn} resolved from {f}, not {want} (another of3_levers comes first on sys.path)"
        )
    assert v["off_carrier"] == [], f"{mode}/{el}: PARTIAL by provenance: {v['off_carrier']}"
    assert v["partial"] is False and v["levers_pending"] == [] and v["arm_complete"] is True, f"{mode}/{el}: {v}"
