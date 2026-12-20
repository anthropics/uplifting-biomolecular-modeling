"""Tests for how the worker splits backbones into groups for the hybrid GEMM.

The definitions are extracted with ast so that the tests run without torch.
"""

import ast
import os
import unittest

from proteinmpnn_opt import modes, stack
from proteinmpnn_opt.tests import code_of

WORKER = os.path.join(stack.worker_dir(), modes.WORKER)


def worker_grouping():
    with open(WORKER, encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src)
    keep = [
        n
        for n in tree.body
        if (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "HYBRID_GROUP_ROWS" for t in n.targets))
        or (isinstance(n, ast.FunctionDef) and n.name == "hybrid_groups")
    ]
    ns: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), WORKER, "exec"), ns)
    return ns, code_of(src)


class TestHybridGroups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns, cls.src = worker_grouping()

    def test_definitions_present(self):
        self.assertIn("HYBRID_GROUP_ROWS", self.ns)
        self.assertIn("hybrid_groups", self.ns)

    def test_no_ceiling_is_one_group(self):
        f = self.ns["hybrid_groups"]
        for K in range(1, 33):
            for B in (1, 2, 8):
                self.assertEqual(f(K, B, None), [K])

    def test_sm80_ceiling(self):
        rows, f = self.ns["HYBRID_GROUP_ROWS"], self.ns["hybrid_groups"]
        # 14 backbones x 8 rows: the largest bit-identical group measured on A100-SXM4-80GB
        self.assertEqual(rows[(8, 0)], 112)
        c = rows[(8, 0)]
        for K in range(1, 15):
            self.assertEqual(f(K, 8, c), [K], K)
        self.assertEqual(f(15, 8, c), [8, 7])
        self.assertEqual(f(16, 8, c), [8, 8])
        self.assertEqual(f(32, 8, c), [11, 11, 10])
        self.assertEqual(f(16, 7, c), [16])
        self.assertEqual(f(16, 1, c), [16])
        for K in range(1, 65):
            for B in range(1, 9):
                gs = f(K, B, c)
                self.assertEqual(sum(gs), K, (K, B))
                self.assertTrue(all(g >= 1 for g in gs), (K, B))
                self.assertTrue(all(g * B <= c or g == 1 for g in gs), (K, B, gs))
                self.assertLessEqual(max(gs) - min(gs), 1, (K, B, gs))

    def test_sm90_has_no_ceiling(self):
        self.assertNotIn((9, 0), self.ns["HYBRID_GROUP_ROWS"])

    def test_probe_and_layer_group_alike(self):
        self.assertEqual(self.src.count("hybrid_groups(K, B, self.hybrid_group_rows)"), 2)


if __name__ == "__main__":
    unittest.main()
