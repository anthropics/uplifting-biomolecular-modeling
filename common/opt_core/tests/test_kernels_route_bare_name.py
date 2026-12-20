"""Check that bundled kernels import as top-level modules without relative-import errors.

Covers both a bare name on sys.path and a top-level alias, in a fresh interpreter. Interface
packages in `FACES` are exempt.
"""

import ast
import json
import os
import subprocess
import sys
import textwrap

import pytest

from opt_core import kernels as KS

KERNELS_DIR = os.path.dirname(os.path.abspath(KS.__file__))
OPT_CORE_ROOT = os.path.dirname(os.path.dirname(KERNELS_DIR))  # Directory containing the opt_core package.
# Interface packages, imported only through their opt_core path.
FACES = {"apb", "ln", "pallas", "transition", "triattn", "triattn_xla", "trimul", "trimul_xla"}
RELMSG = (
    "attempted relative import beyond top-level package",
    "attempted relative import with no known parent package",
)


def _routable():
    return [(n, KS.sums(n)["kind"]) for n in KS.names()]


def _climbing_imports(name):
    root = KS.carried_path(name)
    hits = []
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for fn in fns:
            if not fn.endswith(".py"):
                continue
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, root)
            depth = len(rel.split(os.sep))
            try:
                tree = ast.parse(open(p, encoding="utf-8").read())
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level and node.level > depth:
                    hits.append((rel, node.lineno, "." * node.level + (node.module or "")))
    return hits


def test_no_routable_kernel_package_climbs_beyond_its_root_with_a_relative_import():
    pk = [n for n, k in _routable() if k == "package"]
    assert {"fpf_trimul_v4", "fpf_transition_v2"} <= set(pk), pk
    offenders = {n: h for n in pk for h in [_climbing_imports(n)] if h}
    bad = {n: h for n, h in offenders.items() if n not in FACES}
    assert not bad, (
        "kernel packages importable as top-level modules must not use relative imports beyond their root: %s" % bad
    )
    assert not [h for h in offenders.get("trimul", []) if h[0].startswith("native" + os.sep)], offenders


CHILD = textwrap.dedent('''
    import ast, importlib, importlib.util, json, os, sys, traceback
    KERNELS_DIR, OPT_CORE_ROOT, NAME, KIND, FORM, EXTRA = json.loads(os.environ.pop("OPT_CORE_ROUTE_TEST"))
    RELMSG = ("attempted relative import beyond top-level package", "attempted relative import with no known parent package")
    sys.argv = ["route-test"]  # Some submodules parse argv at import.

    def is_script(path):
        """A submodule that acts at import (parses argv / runs a main outside a __main__ guard) is a tool, not importable library code: skipped."""
        try:
            tree = ast.parse(open(path, encoding="utf-8").read())
        except SyntaxError:
            return True
        for st in tree.body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
                continue
            if isinstance(st, ast.If) and "__name__" in ast.dump(st.test):
                continue
            src = ast.dump(st)
            if "parse_args" in src or "sys.argv" in src or "attr='exit'" in src:
                return True
        return False
    sys.path.insert(0, KERNELS_DIR)  # Make NAME importable as a top-level module.
    if OPT_CORE_ROOT not in sys.path:
        sys.path.append(OPT_CORE_ROOT)

    def bail(e, where):
        msg = "%s: %s" % (type(e).__name__, e)
        if isinstance(e, ImportError) and any(k in msg for k in RELMSG):
            print("RELATIVE-IMPORT at %s: %s" % (where, msg)); traceback.print_exc(); sys.exit(3)
        print("ENV at %s: %s" % (where, msg[:300])); sys.exit(0)

    def load_alias(alias):
        """Load the module under a top-level alias, as RouteFinder does."""
        if KIND == "package":
            pdir = os.path.join(KERNELS_DIR, NAME)
            spec = importlib.util.spec_from_file_location(alias, os.path.join(pdir, "__init__.py"), submodule_search_locations=[pdir])
        else:
            spec = importlib.util.spec_from_file_location(alias, os.path.join(KERNELS_DIR, NAME + ".py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[alias] = m
        spec.loader.exec_module(m)
        return m
    top = NAME if FORM == "bare" else "tp_" + NAME
    try:
        m = importlib.import_module(NAME) if FORM == "bare" else load_alias(top)
    except Exception as e:
        bail(e, "import %s (%s)" % (top, FORM))
    want = os.path.join(KERNELS_DIR, NAME) if KIND == "package" else os.path.join(KERNELS_DIR, NAME + ".py")
    assert m.__name__ == top and os.path.abspath(m.__file__).startswith(want), (m.__name__, m.__file__)
    subs = []
    if KIND == "package":
        for fn in sorted(os.listdir(want)):
            if fn.endswith(".py") and fn != "__init__.py" and not fn.startswith("test_") and not is_script(os.path.join(want, fn)):
                sub = top + "." + fn[:-3]
                try:
                    importlib.import_module(sub); subs.append(fn[:-3])
                except Exception as e:
                    msg = "%s: %s" % (type(e).__name__, e)
                    if isinstance(e, ImportError) and any(k in msg for k in RELMSG):
                        print("RELATIVE-IMPORT at %s: %s" % (sub, msg)); sys.exit(3)
                    print("ENV at %s: %s" % (sub, msg[:160]))
    if EXTRA == "v4_stamps":
        G = importlib.import_module(top + ".generic")
        NV = G._stamp_api()
        assert NV is not None and NV.__name__ == "opt_core.kernels.trimul.native", NV
        facts = {"schema": G.PROBE_STAMP_SCHEMA, "package": "fpf_trimul_v4", "version": "x", "digest": G.package_digest(), "C": 128, "D": 128, "bias": False,
                 "in_f32": False, "sizes": [128, 512], "cell": "c", "bars": [G.SAME_CLASS_RMS, G.SAME_CLASS_MAX], "cc": "9.0", "device_name": "T",
                 "driver_version": None, "cuda_version": "13.0", "torch": "2", "triton": "3", "python": "3", "form": FORM}
        assert G.probe_stamp_facts("cpu", 128, 128, False, False, [128]) is None
        assert G.probe_stamp_read(facts) is None
        p = G.probe_stamp_write(facts, {"ok": True})
        assert p and os.path.isfile(p) and G.probe_stamp_read(facts)["_path"] == p, p
        assert NV.stamp_dirs(leaf=G.PROBE_STAMP_LEAF) == [("env", os.path.join(os.environ["OPT_CORE_VERDICT_DIR"], G.PROBE_STAMP_LEAF))]
        print("STAMPS-OK", FORM, p)
    print("OK", top, KIND, "submodules:", ",".join(subs))
''')


def _run_child(name, kind, form, extra="", env_extra=None):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["KMP_AFFINITY"] = "disabled"
    env.update(env_extra or {})
    env["OPT_CORE_ROUTE_TEST"] = json.dumps([KERNELS_DIR, OPT_CORE_ROOT, name, kind, form, extra])
    r = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True, timeout=600, env=env)
    return r.returncode, (r.stdout + r.stderr)


CASES = sorted((n, k, f) for n, k in _routable() if n not in FACES for f in ("bare", "alias"))


@pytest.mark.parametrize("name,kind,form", CASES, ids=["%s-%s" % (n, f) for n, k, f in CASES])
def test_routable_kernel_loads_top_level_without_a_relative_import_error(name, kind, form):
    rc, out = _run_child(name, kind, form)
    assert rc != 3 and not any(k in out for k in RELMSG), out[-2000:]
    assert rc == 0, out[-2000:]


@pytest.mark.parametrize("form", ["bare", "alias"])
def test_fpf_trimul_v4_stamp_paths_run_top_level_in_both_forms(form, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    rc, out = _run_child(
        "fpf_trimul_v4", "package", form, extra="v4_stamps", env_extra={"OPT_CORE_VERDICT_DIR": str(tmp_path)}
    )
    assert rc != 3 and not any(k in out for k in RELMSG), out[-2000:]
    if rc == 0 and "ENV at import" in out:
        pytest.skip("fpf_trimul_v4 does not import in this environment: %s" % out.strip()[-200:])
    assert rc == 0 and "STAMPS-OK %s" % form in out, out[-2000:]
