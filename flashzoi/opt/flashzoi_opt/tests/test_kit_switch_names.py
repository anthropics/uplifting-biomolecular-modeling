"""Check KIT_ENV_SWITCHES against the environment variables that the kit's modules read."""

import ast
import os
import re
import unittest

from flashzoi_opt import stack

READ_RE = re.compile(
    r"""os\.environ(?:\.get)?\s*[\(\[]\s*["']([A-Z][A-Z0-9_]*)["']|os\.getenv\s*\(\s*["']([A-Z][A-Z0-9_]*)["']"""
)
CLOSURE = (
    "flashzoi_engines/flashzoi/kits/v1_25/__init__.py",
    "flashzoi_engines/flashzoi/kits/v1_25/_wrap.py",
    "flashzoi_engines/flashzoi/kits/v1_25/fz_exact.py",
    "flashzoi_engines/flashzoi/kits/v1_25/_pins.py",
    "flashzoi_engines/flashzoi/kits/v1_25/_oom.py",
    "flashzoi_engines/flashzoi/kits/v1_25/_class_records.py",
    "flashzoi_engines/flashzoi/predict_tracks_fast.py",
    "flashzoi_engines/flashzoi/result_pool.py",
)
# Cache and library settings, which KIT_ENV_SWITCHES need not list.
DATA_AND_HOST = {"TRITON_CACHE_DIR", "CUBLAS_WORKSPACE_CONFIG", "MODEL_OPT_VERBOSE"}


def _reads(path):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    scopes = [
        (n.name, n.lineno, n.end_lineno, isinstance(n, ast.ClassDef))
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    out = {}
    for i, line in enumerate(src.splitlines(), 1):
        for m in READ_RE.finditer(line):
            name = m.group(1) or m.group(2)
            inner = sorted((s for s in scopes if s[1] <= i <= s[2]), key=lambda s: s[2] - s[1])
            out.setdefault(name, []).append((inner[0][0] if inner else "<module>", [s[0] for s in inner if s[3]]))
    return out


class KitSwitchNames(unittest.TestCase):
    def test_list_equals_the_wired_reads(self):
        root = stack.kit_root()
        listed = set(stack.KIT_ENV_SWITCHES)
        all_reads = set()
        for rel in CLOSURE:
            p = os.path.join(root, rel)
            self.assertTrue(os.path.isfile(p), f"closure module missing: {rel}")
            all_reads.update(_reads(p))
        wired = all_reads - DATA_AND_HOST
        self.assertTrue(
            all_reads & DATA_AND_HOST, "no environ reads found under the kit root — the regex or the root is wrong"
        )
        self.assertEqual(
            sorted(wired - listed), [], f"switch names read in the closure but not refused: {sorted(wired - listed)}"
        )
        self.assertEqual(
            sorted(listed - all_reads),
            [],
            f"names in KIT_ENV_SWITCHES that no closure module reads: {sorted(listed - all_reads)}",
        )
        for n in listed:
            self.assertFalse(n.endswith("_"), f"{n}: a prefix is not a switch name")

    def test_one_env_list(self):
        from flashzoi_opt import modes

        self.assertEqual(stack.TF32_OVERRIDE_ENV, ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"))
        pred = os.path.join(stack.tree_home(), "opt", "flashzoi_opt", "stock_pred.py")
        lit = modes._literal_assignments(pred, ("FORBIDDEN_ENV",))
        self.assertEqual(
            tuple(lit.get("FORBIDDEN_ENV") or ()),
            stack.STRIPPED_ENV,
            "stock_pred.py FORBIDDEN_ENV must mirror stack.STRIPPED_ENV",
        )
        self.assertEqual(
            stack.env_hits(stack.TF32_OVERRIDE_ENV, {"NVIDIA_TF32_OVERRIDE": "0", "HOME": "/"}),
            ["NVIDIA_TF32_OVERRIDE"],
        )
        self.assertEqual(stack.env_hits(stack.FORBIDDEN_ENV, {"UNLISTED_NAME": "1"}), [])


if __name__ == "__main__":
    unittest.main()
