"""Tests for the `exact` worker's batch planner, loaded from source without importing torch."""

import ast
import os
import unittest

from proteinmpnn_opt import modes, stack
from proteinmpnn_opt.tests import code_of

WORKER = os.path.join(stack.kit_home(), modes.WORKER_DIR, "addon", "mpnn_worker2.py")


def _plan_batches():
    src = open(WORKER, encoding="utf-8").read()
    tree = ast.parse(src)
    (fn,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "plan_batches"]
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), WORKER, "exec"), ns)
    return ns["plan_batches"], code_of(src)


class TestPlanBatches(unittest.TestCase):
    def test_no_short_backbone_is_the_plain_slicing(self):
        plan, _ = _plan_batches()
        for n in (1, 2, 15, 16, 17, 33, 100):
            order = list(range(n))[::-1]
            lengths = [100 + i for i in range(n)]
            for bb in (1, 4, 16, 32):
                self.assertEqual(plan(order, lengths, bb, 48), [order[i : i + bb] for i in range(0, n, bb)], (n, bb))

    def test_a_short_backbone_is_a_batch_of_its_own(self):
        plan, _ = _plan_batches()
        lengths = [30, 47, 48, 100, 120, 20, 300, 301, 302]
        order = sorted(range(len(lengths)), key=lambda i: lengths[i])
        self.assertEqual(plan(order, lengths, 4, 48), [[5], [0], [1], [2, 3, 4, 6], [7, 8]])
        self.assertEqual(plan(list(range(9)), lengths, 4, 48), [[0], [1], [2, 3, 4], [5], [6, 7, 8]])
        self.assertEqual(plan(order, lengths, 1, 48), [[i] for i in order])
        flat = [i for b in plan(order, lengths, 4, 48) for i in b]
        self.assertEqual(flat, order)

    def test_main_runs_the_plan_and_names_the_step_aside(self):
        _, src = _plan_batches()
        self.assertEqual(
            src.count(
                'batches = plan_batches(order, [len(p["seq"]) for p in proteins], args.bb_batch, int(ck["num_edges"]))'
            ),
            1,
        )
        self.assertEqual(src.count("Ks = [len(b) for b in batches]"), 1)
        self.assertIn(
            'for fin in w.run_pipelined([[proteins[j] for j in bi] for bi in batches], chain_id_dict, '
            'args.out_folder, args.batch_size):',
            src,
        )
        self.assertNotIn(code_of('assert min(len(p["seq"]) for p in batch)'), src)
        self.assertIn('print("bb_batch: %d backbone(s) shorter than %d residues will run one at a time', src)


if __name__ == "__main__":
    unittest.main()
