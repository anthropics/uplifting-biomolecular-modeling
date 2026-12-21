"""Check that every strategy ID in the kit's registry is in the opt_core catalog."""

from openfold3_opt import registry
from opt_core import strategies
from opt_core.mem import ngpu


def test_every_strategy_id_is_in_the_catalogue():
    for lever, sid in registry.STRATEGY.items():
        assert strategies.check(sid) == sid, lever
    assert strategies.check(ngpu.TP_LEVER) == ngpu.TP_LEVER  # Also check the tensor-parallel sharding strategy ID.
