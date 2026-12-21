"""Tests for the PEAK memory report lines."""

import sys
import types
import unittest
from unittest import mock

from esmfold2_opt import peakmem


class PeakLine(unittest.TestCase):
    def test_grammar_with_values(self):
        out = peakmem.lines("item0", 42, 74.02, 78.61, 23.4)
        self.assertEqual(
            out,
            ["PEAK item=item0 alloc_gib=74.02 reserved_gib=78.61", "PEAK-NOTE item=item0 seed=42 resident_gib=23.40"],
        )
        self.assertNotIn("seed=", out[0])

    def test_no_cuda_prints_no_peak_line_only_the_absent_note(self):
        fake = types.ModuleType("torch")
        fake.cuda = types.SimpleNamespace(is_available=lambda: False)
        avail_no_stats = types.ModuleType("torch")
        avail_no_stats.cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)
        # Torch stubs: CUDA unavailable, no `torch.cuda`, no memory statistics API.
        for mods in ({"torch": fake}, {"torch": types.ModuleType("torch")}, {"torch": avail_no_stats}):
            with mock.patch.dict(sys.modules, mods):
                self.assertFalse(peakmem.begin())
                self.assertEqual(peakmem.peak(), (None, None))
                self.assertIsNone(peakmem.resident())
                out = peakmem.lines("x", 0, *peakmem.peak(), peakmem.resident())
            self.assertEqual(out, ["PEAK-NOTE item=x cuda=absent"])
            self.assertFalse([l for l in out if l.startswith("PEAK ")])
        with mock.patch.dict(sys.modules):
            sys.modules.pop("torch", None)
            self.assertEqual(
                peakmem.lines("x", 1, *peakmem.peak(), peakmem.resident()), ["PEAK-NOTE item=x cuda=absent"]
            )

    def test_cuda_counters_are_read_and_reset(self):
        calls = []
        cuda = types.SimpleNamespace(
            is_available=lambda: True,
            reset_peak_memory_stats=lambda: calls.append("reset"),
            max_memory_allocated=lambda: 3 * 2**30,
            max_memory_reserved=lambda: int(4.5 * 2**30),
            memory_allocated=lambda: 2**29,
        )
        fake = types.ModuleType("torch")
        fake.cuda = cuda
        with mock.patch.dict(sys.modules, {"torch": fake}):
            self.assertTrue(peakmem.begin())
            self.assertEqual(calls, ["reset"])
            self.assertEqual(
                peakmem.lines("it", 7, *peakmem.peak(), peakmem.resident()),
                ["PEAK item=it alloc_gib=3.00 reserved_gib=4.50", "PEAK-NOTE item=it seed=7 resident_gib=0.50"],
            )

    def test_the_loop_prints_it_on_every_route(self):
        import inspect
        from esmfold2_opt import stock_fold

        src = inspect.getsource(stock_fold.fold_items)
        i_begin, i_fold, i_peak, i_phase, i_line = (
            src.index(k)
            for k in ("peakmem.begin()", "builder.fold(", "peakmem.peak()", "phases.line(", "peakmem.lines(")
        )
        self.assertTrue(i_begin < i_fold < i_peak < i_phase < i_line)


if __name__ == "__main__":
    unittest.main()
