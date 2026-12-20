"""Check that `opt_core` accepts each optimization's strategy id."""

from af3_jax_opt import registry as kit_registry
from opt_core import strategies


def test_every_strategy_id_is_in_the_catalogue():
    for lv, row in kit_registry.LEVERS.items():
        if row.get("strategy"):
            assert strategies.check(row["strategy"]) == row["strategy"], lv
