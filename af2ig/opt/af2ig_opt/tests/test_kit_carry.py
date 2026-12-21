"""Check the bundled kit's directory, manifest and files against stock/PINS.json."""

import json
import os
import unittest

from af2ig_opt import registry
from . import _stubs


class TestKitCarry(unittest.TestCase):
    def test_carry(self):
        kit = _stubs.KIT
        self.assertEqual(sorted(os.listdir(os.path.dirname(kit))), ["af2ig_kit"])
        man = json.load(open(os.path.join(kit, "MANIFEST.json"), encoding="utf-8"))
        pins = json.load(open(os.path.join(_stubs.TREE, "stock", "PINS.json"), encoding="utf-8"))
        self.assertEqual(man["name"], pins["kit"]["name"])
        self.assertEqual(os.path.normpath(pins["kit"]["dir"]), os.path.relpath(kit, _stubs.TREE))
        for rel in (registry.DRIVER, *pins["checkout"]["patches"]):
            self.assertTrue(os.path.isfile(os.path.join(kit, rel)), rel)


if __name__ == "__main__":
    unittest.main()
