"""Check that `opt_core.strategies` accepts every optimization's strategy id."""

from af3_torch_opt import registry
from opt_core import strategies


def test_every_strategy_id_is_in_the_catalogue():
    for lever, sid in registry.STRATEGY.items():
        assert strategies.check(sid) == sid, lever
