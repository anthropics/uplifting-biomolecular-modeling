"""Tests for the mode table in `modes`. Needs no torch or GPU."""

import os
import re
import unittest

from proteinmpnn_opt import modes, registry, stack
from proteinmpnn_opt.tests import code_of

with open(os.path.join(stack.worker_dir(), modes.WORKER), encoding="utf-8") as fh:
    WORKER_CODE = code_of(fh.read())
WORKER_FLAGS = set(re.findall(r'add_argument\("(--\w+)"', WORKER_CODE))


def set_by_worker(condition, value):
    """Return the args that the worker sets to `value` when `condition` holds."""
    (names,) = re.findall(rf"if {re.escape(condition)}:\n((?:args\.\w+ = )+){value}\n", WORKER_CODE)
    return re.findall(r"args\.(\w+)", names)


class TestTable(unittest.TestCase):
    def test_modes_and_variants(self):
        self.assertEqual(tuple(modes.MODES), ("exact", "off"))
        self.assertEqual((modes.DEFAULT_MODE, modes.KIT_MODE), (None, "exact"))
        self.assertIn(modes.KIT_MODE, modes.MODES)
        self.assertEqual(tuple(modes.VARIANTS), ("soluble", "vanilla"))
        self.assertEqual(modes.DEFAULT_VARIANT, "vanilla")  # Upstream's default weights, without --use_soluble_model.
        self.assertEqual(set(modes.KIT_MODES), set(modes.MODES))
        for mode in modes.MODES:
            self.assertIn("route", modes.KIT_MODES[mode], mode)

    def test_off_is_stock_for_every_variant(self):
        for v in modes.VARIANTS:
            r = modes.resolve("off", v)
            self.assertEqual(r.route, "stock")
            self.assertEqual(r.flags, [])
            self.assertEqual(r.levers, [])

    def test_exact_runs_the_worker(self):
        for v in modes.VARIANTS:
            r = modes.resolve("exact", v)
            self.assertEqual(r.route, "worker")
            self.assertEqual(r.executable, "kit/mpnn_worker2.py")
            self.assertEqual(
                r.flags, ["--mode", "stream", "--bb_batch", "16", "--sort_by_length", "--x_all", "--hybrid_gemm"]
            )
            self.assertEqual(r.bb_batch, 16)
            self.assertTrue(r.hybrid_gemm)
            self.assertEqual(r.probe_gated, ["--hybrid_gemm"])
            self.assertEqual(r.transform, modes.LOWMEM)
            self.assertEqual(r.levers[-1], "lowmem")
            self.assertIn("mpnn_worker2_lowmem.py", modes.describe_line(r))
            self.assertEqual(
                modes.describe_line(r),
                "kit/mpnn_worker2.py <stock args> --mode stream --bb_batch 16 --sort_by_length --x_all --hybrid_gemm "
                "(run as kit/mpnn_worker2_lowmem.py: + the low-memory featuriser and decoding-order mask, lowmem.py)",
            )

    def test_resolve_takes_the_callers_backbone_batch(self):
        r = modes.resolve("exact", "soluble", bb_batch=3)
        self.assertEqual(
            r.flags, ["--mode", "stream", "--bb_batch", "3", "--sort_by_length", "--x_all", "--hybrid_gemm"]
        )
        self.assertEqual(r.bb_batch, 3)
        self.assertEqual(r.levers, modes.resolve("exact", "soluble").levers)
        self.assertEqual(modes.resolve("exact", "vanilla", bb_batch=None).flags[3], "16")
        for bad in (0, -1, True, 2.5, "4"):
            with self.assertRaises(modes.ModeError):
                modes.resolve("exact", "soluble", bb_batch=bad)
        with self.assertRaises(modes.ModeError) as cm:
            modes.resolve("off", "soluble", bb_batch=8)
        self.assertIn(
            "can't be used with --mode off, which runs one backbone at a time. Remove it or use --mode exact",
            str(cm.exception),
        )

    def test_x_all_expansion_matches_the_workers_own_assignment(self):
        exp, asg = modes.X_ALL, ["--" + name for name in set_by_worker("args.x_all", True)]
        self.assertEqual(sorted(exp), sorted(asg))
        self.assertEqual(len(exp), 7)
        self.assertNotIn("--hybrid_gemm", exp)
        r = modes.resolve("exact", "soluble")
        self.assertEqual(
            set(r.levers), {"stream", "sort_by_length", "hybrid_gemm"} | {f.lstrip("-") for f in exp} | {modes.LOWMEM}
        )
        self.assertIn(" ".join(exp), re.search(r'add_argument\("--x_all".*', WORKER_CODE)[0])

    def test_cpu_rule_is_the_workers_own(self):
        self.assertEqual(set(modes.NEED_A_GPU), set(set_by_worker("not torch.cuda.is_available()", False)))
        self.assertEqual(set(modes.NEED_A_GPU), {"graph_rng", "single_graph", "fused_draw"})

    def test_fast_is_refused_by_name(self):
        pointer = "fast mode is not available for ProteinMPNN. Use --mode exact"
        self.assertEqual(modes.unsupported_message("fast"), pointer)
        for v in modes.VARIANTS:
            with self.assertRaises(modes.UnsupportedMode) as cm:
                modes.resolve("fast", v)
            self.assertEqual(str(cm.exception), pointer, v)
        with self.assertRaises(modes.UnsupportedMode):
            modes.check_mode(" FAST ")
        self.assertNotIn("fast", modes.MODES)
        self.assertNotIn("fast", modes.KIT_MODES)
        self.assertEqual(set(modes.KIT_MODES), set(modes.MODES))
        with self.assertRaises(modes.ModeError) as cm:
            modes.check_mode("turbo")
        self.assertNotIsInstance(cm.exception, modes.UnsupportedMode)
        self.assertEqual(str(cm.exception), "unknown mode 'turbo': choose one of exact|off")

    def test_no_default_mode(self):
        self.assertIsNone(modes.DEFAULT_MODE)
        for v in modes.VARIANTS:
            for given in (None, "", "  "):
                with self.assertRaises(modes.ModeError) as cm:
                    modes.resolve(given, v)
                self.assertNotIsInstance(cm.exception, modes.UnsupportedMode)
                self.assertEqual(
                    str(cm.exception),
                    "--mode is required. Use --mode exact (faster, same results) or --mode off "
                    "(the original ProteinMPNN)",
                )
            for given in ("fast", " FAST "):
                with self.assertRaises(modes.UnsupportedMode) as cm:
                    modes.resolve(given, v)
                self.assertEqual(str(cm.exception), "fast mode is not available for ProteinMPNN. Use --mode exact")
            self.assertEqual(modes.resolve("exact", v).mode, "exact")
            self.assertEqual(modes.resolve("off", v).mode, "off")

    def test_unknown_names(self):
        with self.assertRaises(modes.ModeError):
            modes.resolve("turbo", "soluble")
        with self.assertRaises(modes.ModeError):
            modes.resolve("exact", "nope")
        with self.assertRaises(modes.ModeError):
            modes.check_mode(None)
        self.assertEqual(modes.check_variant(""), modes.DEFAULT_VARIANT)

    def test_documented_flags_exist_in_the_kit_executable(self):
        r = modes.resolve("exact", "soluble")
        for f in r.flags:
            if f.startswith("--"):
                self.assertIn(f, WORKER_FLAGS, f)
        for f in modes.X_ALL:
            self.assertIn(f, WORKER_FLAGS, f)

    def test_every_lever_flag_is_in_the_registry(self):
        for v in modes.VARIANTS:
            r = modes.resolve("exact", v)
            for f in r.flags:
                if f.startswith("--"):
                    self.assertIn(f, registry.LEVERS, f)
            self.assertEqual(registry.tier_of(modes.expanded_flags(r.flags)), 1)
        for f in modes.X_ALL:
            self.assertIn(f, registry.LEVERS, f)
            self.assertEqual(registry.LEVERS[f]["tier"], 1)
        for f, v in registry.LEVERS.items():
            self.assertTrue(os.path.isfile(os.path.join(stack.kit_home(), v["file"])), f)

    def test_tier_is_a_property_of_the_set(self):
        exact = modes.expanded_flags(modes.resolve("exact", "soluble").flags)
        self.assertIn("--chunk_gemm", exact)
        self.assertIn("--hybrid_gemm", exact)
        self.assertEqual(registry.tier_of(exact), 1)
        # Without these flags, batched GEMM accumulation is not exact.
        candidate = [f for f in exact if f not in ("--chunk_gemm", "--hybrid_gemm")]
        self.assertEqual(registry.tier_of(candidate), 2)
        self.assertEqual(registry.tier_of(candidate + ["--chunk_gemm"]), 1)
        one_bb = list(candidate)
        one_bb[one_bb.index("--bb_batch") + 1] = "1"  # A backbone batch of 1 gives upstream's shapes.
        self.assertEqual(registry.tier_of(one_bb), 1)
        self.assertEqual(registry.tier_of(exact + ["--hybrid_gemm"]), 1)
        self.assertEqual(registry.tier_of([]), 1)
        for f, v in registry.LEVERS.items():
            if f.startswith("--") and v["file"].endswith("mpnn_worker2.py"):
                self.assertIn(f, WORKER_FLAGS)
