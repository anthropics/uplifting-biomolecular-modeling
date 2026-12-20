"""Check that `opt_core.strategies` accepts every strategy id in `big.TABLE`."""

from opt_core import strategies
from protenix_v1_opt import big as B


def test_every_strategy_id_is_in_the_catalogue():
    for lever, row in B.TABLE.items():
        assert strategies.check(row["strategy"]) == row["strategy"], lever
