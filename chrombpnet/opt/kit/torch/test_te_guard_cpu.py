#!/usr/bin/env python
"""Test replacing an old typing_extensions with the kit's vendored copy.

Also check that torch then imports, that a typing_extensions with the needed names is kept, and that
the copy ships with its licence.
"""

import os, sys, subprocess, json, textwrap

here = os.path.dirname(os.path.abspath(__file__))
env = dict(
    os.environ,
    MODEL_OPT_VERBOSE="1",
    PYTHONDONTWRITEBYTECODE="1",
    PYTHONPATH=here + os.pathsep + os.environ.get("PYTHONPATH", ""),
)


def run(code):
    r = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=300, env=env
    )
    return r


r = run(f'''
import sys, types, json
stub = types.ModuleType("typing_extensions"); stub.__file__ = "/simulated/image/site-packages/typing_extensions.py"; stub.Protocol = object; stub.Literal = None
sys.modules["typing_extensions"] = stub  # An old copy, as imported by TensorFlow.
import chrombpnet_k1
te = sys.modules["typing_extensions"]; import torch
print(json.dumps({{"action": chrombpnet_k1.TE_GUARD["action"], "has_deprecated": hasattr(te, "deprecated"), "file": te.__file__, "torch": torch.__version__, "detail": chrombpnet_k1.TE_GUARD["detail"][:160]}}))
''')
out = [l for l in r.stdout.splitlines() if l.startswith("{")]
assert r.returncode == 0 and out, r.stderr[-800:]
j = json.loads(out[-1])
assert (
    j["action"] == "replaced"
    and j["has_deprecated"]
    and j["file"].endswith(os.path.join("chrombpnet_k1", "_vendor", "typing_extensions.py"))
    and "simulated/image" in j["detail"]
), j
assert "typing_extensions was replaced" in r.stdout, r.stdout[-300:]
cases = 1
r = run('''
import sys, json, typing_extensions as te0
import chrombpnet_k1
te = sys.modules["typing_extensions"]; import torch
print(json.dumps({"action": chrombpnet_k1.TE_GUARD["action"], "same": te is te0, "has_deprecated": hasattr(te, "deprecated")}))
''')
out = [l for l in r.stdout.splitlines() if l.startswith("{")]
assert r.returncode == 0 and out, r.stderr[-800:]
j = json.loads(out[-1])
assert j["action"] == "kept" and j["same"] and j["has_deprecated"], j
cases += 1
r = run('''
import json, chrombpnet_k1
from chrombpnet_k1._te_guard import ensure_typing_extensions
a = ensure_typing_extensions(); b = ensure_typing_extensions(); print(json.dumps({"same": a is b, "action": a["action"]}))
''')
out = [l for l in r.stdout.splitlines() if l.startswith("{")]
assert r.returncode == 0 and out and json.loads(out[-1])["same"], r.stderr[-400:]
v = json.load(open(os.path.join(here, "chrombpnet_k1", "_vendor", "VENDOR.json")))["typing_extensions"]
assert (
    v["version"] == "4.13.2"
    and os.path.exists(os.path.join(here, "chrombpnet_k1", "_vendor", "typing_extensions.py"))
    and os.path.exists(os.path.join(here, "chrombpnet_k1", "_vendor", "LICENSE.typing_extensions"))
)
cases += 1
assert '"typing_extensions_guard": dict(TE_GUARD)' in open(os.path.join(here, "chrombpnet_k1", "forward.py")).read()
cases += 1
print(f"PASS test_te_guard_cpu: {cases} cases")
