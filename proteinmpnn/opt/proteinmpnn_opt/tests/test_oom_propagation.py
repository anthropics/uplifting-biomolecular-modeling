"""Check that out-of-memory errors propagate and no broad handler swallows them."""

import glob
import os
import re
import unittest

from opt_core.oom import is_oom

from proteinmpnn_opt import stack
from proteinmpnn_opt.tests import code_of

TREE = stack.tree_home()
PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BROAD = re.compile(r"^\s*except\s*(:|(Exception|BaseException)\b|\(.*\b(RuntimeError|Exception|BaseException)\b.*\))")

# Expected broad exception handler counts for files under the kit directory.
CARRIED_BROAD = {
    "mpnn_exact_worker/addon/mpnn_worker2.py": 2,
}


def broad_handlers(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = code_of(fh.read()).split("\n")
    return [(i, lines) for i, line in enumerate(lines) if BROAD.match(line)]


class TestOOMPropagation(unittest.TestCase):
    def test_is_oom_is_the_cores(self):
        class OutOfMemoryError(RuntimeError):
            pass

        self.assertTrue(is_oom(OutOfMemoryError("CUDA out of memory (mock)")))
        self.assertTrue(is_oom(MemoryError()))
        self.assertFalse(is_oom(ValueError("shape mismatch")))
        self.assertEqual(is_oom.__module__, "opt_core.oom")

    def test_served_modules_carry_no_broad_handler(self):
        served = sorted(glob.glob(os.path.join(PACKAGE, "*.py"))) + [os.path.join(TREE, "stock", "check_pins.py")]
        self.assertGreaterEqual(len(served), 15, served)
        hits = [f"{os.path.relpath(p, TREE)}: {lines[i]}" for p in served for i, lines in broad_handlers(p)]
        self.assertEqual(
            hits, [], "a broad handler on a served path re-raises OOM first: `if is_oom(e): raise` (opt_core.oom)"
        )

    def test_carried_broad_handlers_are_the_named_ones(self):
        kit_home = stack.kit_home()
        found = {}
        for p in glob.glob(os.path.join(kit_home, "**", "*.py"), recursive=True):
            n = len(broad_handlers(p))
            if n:
                found[os.path.relpath(p, kit_home)] = n
        self.assertEqual(found, CARRIED_BROAD)
        (i, lines), (j, _) = broad_handlers(os.path.join(kit_home, "mpnn_exact_worker", "addon", "mpnn_worker2.py"))
        self.assertIn('["git", "--git-dir", ', lines[i - 1])
        self.assertEqual(lines[i + 1].strip(), 'self.commit = "unknown"')
        self.assertEqual(
            lines[j + 1 : j + 3], ['if isinstance(e, MemoryError) or "out of memory" in str(e).lower():', "raise"]
        )
        self.assertIn('"PROBE FAIL -> ', lines[j + 3])
        k = max(n for n in range(j) if lines[n].lstrip().startswith("def "))
        self.assertIn("def decide_fused_draw(", lines[k])


if __name__ == "__main__":
    unittest.main()
