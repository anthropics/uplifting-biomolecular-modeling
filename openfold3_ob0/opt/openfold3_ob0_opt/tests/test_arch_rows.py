"""Test GPU support declarations for this kit's optimizations."""

from opt_core import arch

from openfold3_ob0_opt import registry


# Optimizations not certified on sm80.
NO_A100_RECORD = ("writer_overlap", "hostfeat", "ckpt_mmap", "trimul_provider", "trimul_form")


def test_every_lever_is_declared_once_with_the_kit_facts():
    sup = registry.declare_arch()
    assert set(sup) == set(registry.LEVERS)
    for name, row in sup.items():
        assert (
            row.certified == registry.tested_sm(name)
            and "sm90" in row.certified
            and ("sm80" in row.certified) == (name in registry.A100_TESTED)
            and row.min_sm == "sm80"
            and row.exclude == ()
        ), (name, row)
    assert set(registry.A100_TESTED) <= set(registry.LEVERS)
    assert set(registry.A100_TESTED) | set(NO_A100_RECORD) == set(registry.LEVERS) and not set(NO_A100_RECORD) & set(
        registry.A100_TESTED
    )
    assert registry.declare_arch() == sup
    assert arch.supports(registry.ARCH_PREFIX + "tp_shard_s", "sm90").word == "supported"
    assert (
        arch.CARD_SM["H200"] == "sm90"
        and arch.CARD_SM["A100"] == "sm80"
        and arch.CARD_SM["B200"] == "sm100"
        and arch.CARD_SM["B300"] == "sm103"
    )
    for card, word in (("sm80", "supported"), ("sm100", "uncertified"), ("sm103", "uncertified")):
        assert arch.supports(registry.ARCH_PREFIX + "cuda_graphs", card).word == word, (
            card,
            arch.supports(registry.ARCH_PREFIX + "cuda_graphs", card),
        )
    assert "80GB" in sup["tp_shard_s"].note


def test_card_table_is_levers_by_class():
    t = registry.card_table()
    assert set(t) == set(registry.LEVERS)
    assert t["tp_shard_s"] == {
        "sm80": "supported",
        "sm90": "supported",
        "sm100": "uncertified",
        "sm103": "uncertified",
    }, t["tp_shard_s"]
    assert t["confhead"] == {
        "sm80": "supported",
        "sm90": "supported",
        "sm100": "uncertified",
        "sm103": "uncertified",
    }, t["confhead"]
