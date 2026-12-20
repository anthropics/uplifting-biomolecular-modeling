"""Check that kit modules resolve to the in-tree files that env.sh's PYTHONPATH selects."""

import importlib.util
import json
import os
import subprocess
import sys
import unittest

from protenix_opt import stack

FPF = "forward/flashpairformer"
# Expected path of each module, relative to `stack.opt_home()`.
EXPECTED = {
    "sitecustomize": f"{FPF}/src/sitecustomize.py",
    "ptx_lazy_init": f"{FPF}/src/ptx_lazy_init/__init__.py",
    "ptx_trunk2_levers": f"{FPF}/src/ptx_trunk2_levers.py",
    "ptx_fpf_v02": f"{FPF}/src/ptx_fpf_v02.py",
    "fpf": f"{FPF}/src/fpf/__init__.py",
    "deadskip": f"{FPF}/src/deadskip.py",
    "ptx_addon_levers": f"{FPF}/levers_addon/extra_speedups/ptx_addon_levers.py",
    "fpf_clisampler": f"{FPF}/src/fpf_clisampler/__init__.py",
    "ptx_trimul_routes": f"{FPF}/src/ptx_trimul_routes.py",
    "fpf_smalln": f"{FPF}/third_party/fpf_smalln/__init__.py",
    "fpf_stackgraph": f"{FPF}/src/fpf_stackgraph/__init__.py",
    "ptx_msa_adapt": f"{FPF}/src/ptx_msa_adapt/__init__.py",
    "infopt_graphs": f"{FPF}/src/infopt_graphs/__init__.py",
    "dit_hoist": f"{FPF}/src/dit_hoist.py",
    "fastln_prebuilt": f"{FPF}/third_party/fastln_prebuilt.py",
}
ADDON_SERVED = ("ptx_addon_levers", "sitecustomize")

PROBE = """
import importlib.util, json, os, sys
sys.path.insert(0, sys.argv[1])
from protenix_opt import stack
stack._install_sys_path(stack.kit_sys_path())
out = {}
for m in json.loads(sys.argv[2]):
    s = importlib.util.find_spec(m)
    out[m] = None if s is None else os.path.realpath(s.origin)
print(json.dumps(out))
"""


class TestKitPaths(unittest.TestCase):
    def test_every_kit_module_resolves_in_tree(self):
        r = subprocess.run(
            [sys.executable, "-S", "-c", PROBE, stack.opt_home(), json.dumps(sorted(EXPECTED))],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        got = json.loads(r.stdout.strip().splitlines()[-1])
        for m, rel in EXPECTED.items():
            self.assertEqual(got[m], os.path.realpath(os.path.join(stack.opt_home(), rel)), m)

    def test_sys_path_order_matches_env_sh(self):
        sp = stack.kit_sys_path()
        h = stack.kit_home()
        self.assertEqual(
            sp,
            [
                os.path.join(h, "src"),
                os.path.join(h, "third_party"),
                os.path.join(h, "levers_addon", "extra_speedups"),
                os.path.join(h, "third_party", "blockfuse_addon"),
            ],
        )
        self.assertEqual(sp, stack.env_sh_pythonpath(), "env.sh's entries, in its order")
        for mode in ("exact", "fast"):
            self.assertEqual(stack.kit_sys_path(mode=mode), sp, mode)
        self.assertEqual(stack.kit_sys_path(mode="off"), [])
        caller = ["/caller/one", "/caller/two"]
        with_caller = stack.kit_sys_path(sp[:3] + caller + sp[3:])
        self.assertEqual(with_caller, sp[:3] + caller + sp[3:], "the caller's entries stay where env.sh put them")
        for d in ("fastln_prebuilt", "fastln_prebuilt_cu130"):
            self.assertTrue(
                os.path.isdir(os.path.join(h, "third_party", d)),
                f"env.sh L50-59 lists third_party/{d}: carried in place",
            )
        self.assertTrue(
            os.path.isdir(os.path.join(h, "src", "infopt_graphs")), "env.sh L8: the kit's graph machinery under src/"
        )
        self.assertTrue(
            os.path.isdir(os.path.join(h, "src", "ptx_lazy_init")),
            "sitecustomize imports ptx_lazy_init: the kit's package under src/",
        )

    def test_addon_modules_served_once(self):
        sp = stack.kit_sys_path()
        for m in ADDON_SERVED:
            serving = [e for e in sp if os.path.isfile(os.path.join(e, m + ".py"))]
            self.assertEqual(len(serving), 1, f"{m}: exactly one env.sh entry serves it ({serving})")
        fpf_sc = open(os.path.join(stack.kit_home(), "src", "sitecustomize.py"), encoding="utf-8").read()
        for gate in ("PTX_TEMPL_DEDUPE", "PTX_DET"):
            self.assertIn(gate, fpf_sc, f"the FlashPairformer sitecustomize carries the add-on's {gate} import")

    def test_graphed_py_resolved(self):
        sp = stack.kit_sys_path()
        rel = os.path.join(FPF, "src", "infopt_graphs", "protenix", "graphed.py")
        self.assertEqual(stack.graphed_py(sp), os.path.join(stack.opt_home(), rel))
        self.assertIsNone(stack.graphed_py(["/nonexistent"]))

    def test_home_override(self):
        env = dict(os.environ, PROTENIX_OPT_HOME=stack.opt_home())
        r = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); from protenix_opt import stack; print(stack.opt_home())",
                stack.opt_home(),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(os.path.realpath(r.stdout.strip()), os.path.realpath(stack.opt_home()))
        env = dict(os.environ, PROTENIX_OPT_HOME="/nonexistent")
        env.pop("MODEL_OPT", None)
        r = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); from protenix_opt import stack; print(stack.opt_home())",
                stack.opt_home(),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(
            r.returncode, 0, "an override that names no kit is a named error, never a silent fallback to another tree"
        )
        self.assertIn("PROTENIX_OPT_HOME=/nonexistent does not contain the kit", r.stderr)


if __name__ == "__main__":
    unittest.main()
