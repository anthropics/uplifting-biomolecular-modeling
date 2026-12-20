"""Check that every optimization's strategy ID is valid."""

from opt_core import strategies
from protenix_opt import report as R, tp


def test_every_strategy_id_is_in_the_catalogue():
    for lever, sid in R.STRATEGY_IDS.items():
        assert strategies.check(sid) == sid, lever
    assert strategies.check(tp.STRATEGY) == tp.STRATEGY
