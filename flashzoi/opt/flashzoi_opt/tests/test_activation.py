"""Tests for mode activation, the forward hook and kit attachment on CPU."""

import io
import os
import sys
import types
import unittest

import flashzoi_opt
from flashzoi_opt import modes, report, stack
from flashzoi_opt.tests import _stubs


class _Dev:
    def __init__(self, t):
        self.type = t

    def __repr__(self):
        return self.type


class TestGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kit = _stubs.require_kit()
        cls.table = modes.kit_table(cls.kit)
        _stubs.PINNED_GPU = cls.table["PINS"]["device_names"][0]

    def setUp(self):
        _stubs.reset_activation()

    def tearDown(self):
        _stubs.reset_activation()

    def test_kit_missing(self):
        t = _stubs.Tree(with_pins=True).enter()
        try:
            rep = stack.activate("exact", dry_run=True)
            self.assertIn("was not found. The flashzoi/ directory must include", rep["would_refuse"])
        finally:
            t.exit()

    def test_pins_missing_then_mismatch_then_switches_then_gpu(self):
        t = _stubs.Tree(with_pins=False, kit=self.kit).enter()
        try:
            rep = stack.activate("exact", dry_run=True)
            self.assertIn("stock/PINS.json not found", rep["would_refuse"])
            import json

            json.dump(_stubs.pins_stub(), open(os.path.join(t.root, "stock", "PINS.json"), "w"))
            # A different borzoi-pytorch release is rejected.
            undo = _stubs.stub_box(versions={"borzoi-pytorch": "0.5.0"})
            try:
                rep = stack.activate("exact", dry_run=True)
                self.assertIn("unsupported setup: borzoi-pytorch is 0.5.0, but 0.5.1 is required", rep["would_refuse"])
            finally:
                undo()
            undo = _stubs.stub_box(versions={"triton": "3.0.0"})
            try:
                rep = stack.activate("exact", dry_run=True)
                self.assertIsNone(rep.get("would_refuse"), rep.get("would_refuse"))
                self.assertIn("triton 3.0.0 (tested with 3.1.0)", rep["drift"])
                self.assertIn(
                    ". Differences from the tested setup: triton 3.0.0 (tested with 3.1.0)", report.dry_run_line(rep)
                )
            finally:
                undo()
            undo = _stubs.stub_box()
            try:
                os.environ["NVIDIA_TF32_OVERRIDE"] = "0"  # A TF32 override is reported as drift, not rejected.
                rep = stack.activate("exact", dry_run=True)
                self.assertIsNone(rep.get("would_refuse"))
                self.assertEqual(rep["drift"], ["NVIDIA_TF32_OVERRIDE=0"])
                self.assertEqual(rep["env_noted"], ["NVIDIA_TF32_OVERRIDE"])
                del os.environ["NVIDIA_TF32_OVERRIDE"]
                rep = stack.activate("exact", dry_run=True)
                self.assertIsNone(rep.get("would_refuse"), rep.get("would_refuse"))
                self.assertEqual(rep["drift"], [])
                self.assertNotIn("Differences from the tested setup", report.dry_run_line(rep))
                self.assertEqual(rep["components_planned"], list(self.table["LEVERS"]))
                self.assertEqual(rep["knobs"], self.table["knob_defaults"])
                self.assertEqual(rep["stack_key"], "9.0|3.1")
                self.assertTrue(rep["dry_run"])
                self.assertFalse(rep["active"])
            finally:
                undo()
            undo = _stubs.stub_box(gpu_name="NVIDIA L40S")
            try:
                rep = stack.activate("exact", dry_run=True)
                self.assertIsNone(rep.get("would_refuse"), rep.get("would_refuse"))
                self.assertEqual(rep["device_class"], "unpinned")
                self.assertEqual(len(rep["drift"]), 1)
                self.assertTrue(rep["drift"][0].startswith("NVIDIA L40S (compute capability "), rep["drift"])
            finally:
                undo()
            with _stubs.no_gpu():
                rep = stack.activate("exact", dry_run=True)
            self.assertTrue(rep.get("would_refuse"))
        finally:
            t.exit()

    def test_exact_default_dry_run(self):
        t = _stubs.Tree(kit=self.kit).enter()
        undo = _stubs.stub_box()
        try:
            d = stack.activate(None, dry_run=True)
            self.assertEqual(d["mode"], "exact")
            self.assertIsNone(d.get("would_refuse"), d.get("would_refuse"))
            self.assertEqual(d["knobs"], dict(self.table["knob_defaults"]))
            self.assertEqual(d["knobs"]["numerics"], "tf32")
            self.assertEqual(d["apply_line"], "kit.KitRunner(model)")
            self.assertEqual(d["numerics"], "tf32")
            self.assertEqual(d["components_planned"], list(self.table["LEVERS"]))
            e = stack.activate("exact", dry_run=True)
            self.assertEqual(e["mode"], "exact")
            self.assertEqual(e["knobs"], self.table["knob_defaults"])
            self.assertEqual(e["apply_line"], "kit.KitRunner(model)")
            self.assertEqual(e["numerics"], "tf32")
            e = stack.activate("exact", dry_run=True)
            self.assertEqual(e["apply_line"], "kit.KitRunner(model)")
            self.assertEqual(e["numerics"], "tf32")
            with self.assertRaises(ValueError):
                flashzoi_opt.enable("turbo")
        finally:
            undo()
            t.exit()

    def test_off_is_inactive_by_design(self):
        t = _stubs.Tree(kit=self.kit).enter()
        try:
            rep = flashzoi_opt.enable("off")
            self.assertFalse(rep["active"])
            self.assertEqual(rep["mode"], "off")
            self.assertIn("the original borzoi-pytorch", rep["reason"])
            self.assertIn("already active as mode=off", flashzoi_opt.enable("exact")["reason"])
        finally:
            t.exit()

    def test_status_before_enable(self):
        s = flashzoi_opt.status()
        self.assertFalse(s["active"])
        self.assertIn("has not run", s["reason"])


class TestHookAndLateRule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kit = _stubs.require_kit()
        _stubs.require_upstream()
        cls.table = modes.kit_table(cls.kit)
        _stubs.PINNED_GPU = cls.table["PINS"]["device_names"][0]

    def setUp(self):
        _stubs.reset_activation()
        self.tree = _stubs.Tree(kit=self.kit).enter()
        self.undo = _stubs.stub_box()

    def tearDown(self):
        self.undo()
        self.tree.exit()
        _stubs.reset_activation()

    def test_enable_arms_and_cpu_forward_runs_upstream(self):
        import torch

        rep = flashzoi_opt.enable("exact")
        self.assertTrue(rep["active"])
        self.assertEqual(rep["applied"], "deferred")
        self.assertEqual(rep["components_applied"], [])
        self.assertEqual(rep["numerics"], "tf32")
        self.assertEqual(rep["knobs"], self.table["knob_defaults"])
        self.assertEqual(rep["components_planned"], list(self.table["LEVERS"]))
        self.assertEqual(os.environ.get(modes.ENV_MODE), "exact")
        self.assertEqual(rep["gpu"]["name"], _stubs.PINNED_GPU)
        self.assertEqual(rep["gpu"]["cc"], "9.0")
        self.assertEqual(rep["borzoi_pytorch_version"], "0.5.1")
        self.assertEqual(rep["package_version"], flashzoi_opt.__version__)
        from borzoi_pytorch.pytorch_borzoi_model import Borzoi

        self.assertTrue(hasattr(Borzoi.forward, "__wrapped__"))
        m = _stubs.small_borzoi()
        x = torch.zeros(1, 4, 524288)
        x[:, 0, :] = 1
        err = io.StringIO()
        saved = sys.stderr
        sys.stderr = err
        try:
            with torch.no_grad():
                m(x)
        finally:
            sys.stderr = saved
        self.assertRegex(err.getvalue(), r"for model \d+: it is on device cpu")
        self.assertEqual(flashzoi_opt.status()["applied"], "deferred")
        self.assertIs(flashzoi_opt.enable("exact")["active"], True)
        r2 = flashzoi_opt.enable("off")
        self.assertFalse(r2["active"])
        self.assertIn("already active as mode=exact", r2["reason"])
        with self.assertRaises(flashzoi_opt.ActivationError):
            flashzoi_opt.enable("off", strict=True)

    def test_instances_before_enable_are_allowed_and_noted(self):
        m = _stubs.small_borzoi()
        rep = flashzoi_opt.enable("exact")
        self.assertTrue(rep["active"])
        self.assertGreaterEqual(rep["instances_at_enable"], 1)
        self.assertTrue(any("already existed" in n for n in rep["notes"]))
        del m

    def test_foreign_runner_other_knobs_refuses(self):
        m = _stubs.small_borzoi()
        # Runner built under a numerics setting other than the mode's.
        m._flashzoi_kit_runner = types.SimpleNamespace(numerics_knob="ieee")
        rep = flashzoi_opt.enable("exact")
        self.assertFalse(rep["active"])
        self.assertIn("is already optimized", rep["reason"])
        self.assertIn("'ieee'", rep["reason"])

    def test_foreign_runner_same_knobs_is_adopted(self):
        m = _stubs.small_borzoi()
        # An existing runner with the mode's numerics is adopted.
        m._flashzoi_kit_runner = types.SimpleNamespace(
            numerics_knob="tf32", components=frozenset(self.table["LEVERS"]), apply_s={}, device_name="x"
        )
        err = io.StringIO()
        saved = sys.stderr
        sys.stderr = err
        try:
            rep = flashzoi_opt.enable("exact")
        finally:
            sys.stderr = saved
        self.assertTrue(rep["active"])
        self.assertEqual(rep["applied"], "attached")
        self.assertEqual(rep["models"][0]["trigger"], "adopted")
        self.assertIn("[flashzoi-opt] ACTIVE mode=exact on ", err.getvalue())


class TestAttachThroughStubKit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        real = _stubs.require_kit()
        _stubs.require_upstream()
        cls.table = modes.kit_table(real)
        _stubs.PINNED_GPU = cls.table["PINS"]["device_names"][0]

    def setUp(self):
        _stubs.reset_activation()
        _stubs.forget_kit_modules()
        self.tree = _stubs.Tree().enter()
        self.stub_kit = _stubs.write_stub_kit(self.tree.root, self.table, _stubs.PINNED_GPU)
        self.undo = _stubs.stub_box()
        self._dev = stack._model_device
        stack._model_device = lambda model: _Dev("cuda")

    def tearDown(self):
        stack._model_device = self._dev
        self.undo()
        self.tree.exit()
        _stubs.reset_activation()
        _stubs.forget_kit_modules()

    def test_attach_at_first_forward(self):
        import torch

        rep = flashzoi_opt.enable("exact")
        self.assertTrue(rep["active"], rep.get("reason"))
        self.assertEqual(rep["kit_root"], self.stub_kit)
        kit = sys.modules[modes.KIT_MODULE]
        m1, m2 = _stubs.small_borzoi(), _stubs.small_borzoi()
        x = torch.zeros(1, 4, 8)
        err = io.StringIO()
        saved = sys.stderr
        sys.stderr = err
        try:
            y1 = m1(x)
            y1b = m1(x)
            y2 = m2(x)
        finally:
            sys.stderr = saved
        self.assertEqual(y1[0], "kit")
        self.assertEqual(y2[0], "kit")
        self.assertEqual(len(kit.CALLS), 2, "one KitRunner per instance, at its first forward")
        self.assertEqual(kit.CALLS[0], {"model": id(m1), "numerics": "tf32"})
        self.assertEqual(err.getvalue().count("[flashzoi-opt] ACTIVE mode=exact"), 1)
        self.assertEqual(flashzoi_opt.status()["components_planned"], list(self.table["LEVERS"]))
        self.assertIn("forward", m1.__dict__)  # The kit's instance-level forward shadows the class hook.
        self.assertEqual(m1._flashzoi_kit_runner.forwards, 2)
        st = flashzoi_opt.status()
        self.assertEqual(st["applied"], "attached")
        self.assertEqual(len(st["models"]), 2)
        self.assertEqual(st["components_applied"], sorted(self.table["LEVERS"]))
        self.assertEqual(st["models"][0]["knobs"], {"numerics": "tf32"})
        self.assertEqual(st["numerics"], "tf32")
        self.assertEqual(st["class_label"], "exact")
        self.assertTrue(st["route_class"])
        from borzoi_pytorch.pytorch_borzoi_model import Borzoi

        self.assertEqual(Borzoi.forward(m1, x)[0], "kit")  # A class-level call also dispatches to the kit.
        settled = stack.settle()
        self.assertFalse(settled["partial"])
        self.assertEqual(settled["components_fallback"], [])
        self.assertEqual(settled["models"][0]["counts"], {"predict_calls": 3})
        out = stack.remove()
        self.assertEqual(out["runner0"], {"forward_restored": True})
        self.assertNotIn("forward", m1.__dict__)
        self.assertFalse(flashzoi_opt.status()["active"])
        self.assertFalse(hasattr(Borzoi.forward, "__wrapped__"))

    def test_exact_is_the_kits_defaults(self):
        import torch

        rep = flashzoi_opt.enable("exact")
        self.assertTrue(rep["active"], rep.get("reason"))
        self.assertEqual(rep["numerics"], "tf32")
        kit = sys.modules[modes.KIT_MODULE]
        m = _stubs.small_borzoi()
        err = io.StringIO()
        saved = sys.stderr
        sys.stderr = err
        try:
            y = m(torch.zeros(1, 4, 8))
        finally:
            sys.stderr = saved
        self.assertEqual(y[0], "kit")
        self.assertEqual(kit.CALLS, [{"model": id(m), "numerics": "tf32"}])
        self.assertIn("[flashzoi-opt] ACTIVE mode=exact on ", err.getvalue())
        st = flashzoi_opt.status()
        self.assertEqual(st["components_applied"], sorted(self.table["LEVERS"]))
        self.assertEqual(st["numerics"], "tf32")
        self.assertEqual(st["class_label"], "exact")
        self.assertEqual(st["models"][0]["route_class"], kit.CALLS and m._flashzoi_kit_runner.route_class)
        self.assertEqual(flashzoi_opt.enable("off")["reason"][:27], "already active as mode=exact"[:27])

    def test_apply_to_eager_and_partial(self):
        rep = flashzoi_opt.enable("exact")
        self.assertTrue(rep["active"], rep.get("reason"))
        m = _stubs.small_borzoi()
        err = io.StringIO()
        saved = sys.stderr
        sys.stderr = err
        try:
            rec = stack.apply_to(m, trigger="pred")
            rec2 = stack.apply_to(m, trigger="pred")
        finally:
            sys.stderr = saved
        self.assertEqual(rec["trigger"], "pred")
        self.assertEqual(rec2["model_index"], rec["model_index"])
        self.assertEqual(rec["describe"]["arm"], self.table["ARM"])
        self.assertEqual(rec["numerics"], "tf32")
        r = m._flashzoi_kit_runner
        r.effective_flags = lambda: {lv: (lv != "graph") for lv in self.table["LEVERS"]}
        settled = stack.settle()
        self.assertTrue(settled["partial"])
        self.assertEqual(settled["components_fallback"], ["graph"])
        self.assertNotIn("graph", settled["components_applied"])
        self.assertTrue(report.exit_tally_line().endswith(" partial=graph"))

    def test_kit_table_disagreement_refuses(self):
        init = os.path.join(self.stub_kit, modes.KIT_INIT_RELPATH)
        src = open(init).read().replace("from ._wrap import", "LEVERS = LEVERS[:-1]\nfrom ._wrap import")
        open(init, "w").write(src)
        err = io.StringIO()
        saved = sys.stderr
        sys.stderr = err
        try:
            rep = flashzoi_opt.enable("exact")
        finally:
            sys.stderr = saved
        self.assertFalse(rep["active"])
        self.assertIn("the imported code does not match its source file", rep["reason"])
        self.assertIn("NOT ACTIVE", err.getvalue())


if __name__ == "__main__":
    unittest.main()
