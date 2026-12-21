"""Check that every strategy id used by this kit's optimizations is in the `opt_core` catalogue."""

from openfold3_ob0_opt import registry
from opt_core import strategies
from opt_core.mem import ngpu


def test_every_strategy_id_is_in_the_catalogue():
    for lever, sid in registry.STRATEGY.items():
        assert strategies.check(sid) == sid, lever
    assert strategies.check(ngpu.TP_LEVER) == ngpu.TP_LEVER
