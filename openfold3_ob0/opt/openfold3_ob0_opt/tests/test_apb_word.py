"""Test how modes and environment variables select the pair-bias attention kernel."""

import importlib

import pytest

from openfold3_ob0_opt import _autoload, modes
from openfold3_ob0_opt.cells import apb_word, dit_attn, dit_glue, apb_trunk
from opt_core.of3_sampler import dit_rows as DR


def _fresh():
    apb_word.STATE.update(word=None, source="none", bound=False, error=None)
    DR.set_apb_word(None)


def test_names_and_lines():
    assert (
        (apb_word.ENV_TIER, apb_word.ENV_WORD)
        == modes.APB_WORD_ENVS
        == ("OPENFOLD3_OB0_OPT_APB_TIER", "OPENFOLD3_OB0_OPT_APB_WORD")
    )
    assert modes.APB_WORD_ENVS in modes.CELL_FAMILIES and set(modes.APB_WORD_ENVS) <= set(_autoload.DECLARED)
    assert modes.LINES[("fast", None)].env[apb_word.ENV_TIER] == "fast"
    for key, ln in modes.LINES.items():
        if key[0] == "big" and dit_attn.ENV in ln.env:
            assert ln.env[apb_word.ENV_TIER] == "big", key
        if key[0] == "exact":
            assert apb_word.ENV_TIER not in ln.env, key
        assert apb_word.ENV_WORD not in ln.env, key


def test_word_precedence_and_validation():
    assert apb_word.word({}) is None and apb_word.requested({}) is False
    assert (
        apb_word.word({apb_word.ENV_TIER: "fast"}) == "fast"
        and apb_word.word({apb_word.ENV_TIER: "big", apb_word.ENV_WORD: "apb_attn"}) == "apb_attn"
    )
    assert (
        apb_word.requested({apb_word.ENV_WORD: "sdpa:cudnn"}) is True
        and apb_word.requested({apb_word.ENV_WORD: "dtk_loop"}) is True
    )
    for bad in (
        {apb_word.ENV_TIER: "exact"},
        {apb_word.ENV_TIER: "on"},
        {apb_word.ENV_WORD: "flash"},
        {apb_word.ENV_WORD: "sdpa:nonsense_variant_x"},
    ):
        with pytest.raises(ValueError) as ei:
            apb_word.requested(bad)
        assert list(bad)[0] in str(ei.value)


def test_bind_hands_the_word_to_the_tree_and_resolve_returns_the_provider_core():
    _fresh()
    try:
        assert apb_word.bind({}) is None and DR.apb_word() is None
        core, why = DR.resolve_apb_core("auto")
        assert not isinstance(core, DR.ProviderCore)
        _fresh()
        assert (
            apb_word.bind({apb_word.ENV_TIER: "big"}) == "big"
            and DR.apb_word() == "big"
            and apb_word.STATE["source"] == "tier"
        )
        assert apb_word.bind({apb_word.ENV_TIER: "fast"}) == "big"  # Only the first bind in a process takes effect.
        core, why = DR.resolve_apb_core("auto")
        assert (
            isinstance(core, DR.ProviderCore)
            and core.word == "big"
            and why == ""
            and core.Unsupported is DR.ProviderUnsupported
        )
        c = core.census()
        assert c["word"] == "big" and c["served"] == 0 and set(c) >= {"rows", "cells", "timing", "fallback", "refused"}
        assert DR.resolve_apb_core("dtk") == (None, "pinned:dtk")
        pc, _ = DR.resolve_apb_core("dtk_loop")
        assert isinstance(pc, DR.ProviderCore) and pc.word == "dtk_loop"
        _fresh()
        assert (
            apb_word.bind({apb_word.ENV_TIER: "fast", apb_word.ENV_WORD: "fpf_apb"}) == "fpf_apb"
            and apb_word.STATE["source"] == "caller"
        )
        with pytest.raises(ValueError):
            DR.set_apb_word("not_a_row")
    finally:
        _fresh()


def test_the_levers_bind_before_their_core_resolves():
    assert (
        dit_attn.CORE_PREF == {"auto": "auto", "dtk": "dtk_loop"}
        and "flash_bias_attn(" not in open(dit_attn.__file__).read()
    )
    for cell in (dit_glue, apb_trunk):
        assert cell.install is not cell._core.install and callable(cell.install)
    src = open(dit_attn.__file__).read()
    assert src.index("apb_word.bind(environ)") < src.index("core0 = _apb_core()")
