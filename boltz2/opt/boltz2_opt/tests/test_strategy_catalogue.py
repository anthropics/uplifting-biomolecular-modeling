"""Check that every optimization has a valid strategy ID."""

from boltz2_opt import registry
from opt_core import strategies


def test_every_strategy_id_is_in_the_catalogue():
    for name, L in registry.LEVERS.items():
        assert strategies.check(L["strategy"]) == L["strategy"], name
