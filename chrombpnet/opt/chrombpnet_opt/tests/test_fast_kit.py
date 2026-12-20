"""Tests for the fast-mode kit: tf/ code in opt/kit_host, bundled torch kit in opt/kit."""

import glob, os
import unittest

from chrombpnet_opt import stack, report, registry
from . import _stubs


@unittest.skipUnless(
    _stubs.real_kit() and _stubs.real_kit("kit_host"), "opt/kit and opt/kit_host are not both in this tree"
)
class FastKitTests(unittest.TestCase):
    def test_kit_home_is_kit_ho(self):
        k = stack.kit_home()
        self.assertTrue(k.endswith(os.path.join("opt", "kit_host")), k)
        self.assertTrue(os.path.isfile(os.path.join(k, "tf", "pred_bw_fast.py")))
        self.assertTrue(os.path.isdir(os.path.join(os.path.dirname(k), "kit", "torch")))
        self.assertTrue(stack.kit_version(k).endswith("+ho2"), stack.kit_version(k))
        self.assertEqual(stack.kit_tables_root(k), os.path.join(os.path.dirname(k), "kit"))

    def test_kit_env_composes_no_kit_switch(self):
        kenv, stripped = stack.kit_env({"HOME": "/x"}, False, stack.kit_home(), "k1")
        self.assertEqual([n for n in registry.KIT_SWITCH_NAMES if n in kenv], [])

    def test_kit_ho_route_files_present(self):
        integ = stack.kit_integrity(stack.kit_home(), scope="route")
        self.assertGreater(integ["n_present"], 0)
        self.assertEqual(integ["missing"], [])

    def test_one_fast_kit_tree(self):
        k = stack.kit_home()
        carried = stack.carried_kit(k)
        self.assertNotEqual(carried, k)
        self.assertTrue(os.path.isfile(os.path.join(k, "tf", "det_subprocess", "sitecustomize.py")))
        self.assertTrue(glob.glob(os.path.join(k, "tf", "test_*_cpu.py")))
        self.assertTrue(os.path.isdir(os.path.join(carried, "torch", "chrombpnet_k1")))
        self.assertFalse(os.path.exists(os.path.join(carried, "tf")))
        self.assertEqual(stack.kit_tables_root(k), carried)

    def test_mode_line(self):
        rep = {
            "active": True,
            "mode": "fast",
            "route": "k1",
            "kit_version": "0.12.73+ho2",
            "gpu": {"class": "H100"},
            "det": False,
        }
        self.assertTrue(
            report.mode_line(rep).endswith(" kit=0.12.73+ho2 gpu=H100 det=0 precision=tf32"), report.mode_line(rep)
        )


if __name__ == "__main__":
    unittest.main()
