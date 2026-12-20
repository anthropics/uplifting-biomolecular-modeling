"""Check that every optimization has a valid strategy id."""

import unittest

from af2ig_opt import registry
from opt_core import strategies


class TestStrategyCatalogue(unittest.TestCase):
    def test_every_strategy_id_is_in_the_catalogue(self):
        for lv, lever in registry.LEVERS.items():
            self.assertEqual(strategies.check(lever.strategy), lever.strategy, lv)


if __name__ == "__main__":
    unittest.main()
