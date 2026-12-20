"""Check the mode definitions and that configs set no optimization flags."""

import os
import re
import sys

import pytest

from .. import modes, registry, stack

KIT_LINE_ROW = {"RF3_CUDAGRAPH": "1", "RF3_HOIST": "1"}
FPF_ARM_FAST = "fast.fast+gflash+ttr+apb.fast+res+tg+xmul.eager+xln+msa@L1.warm"
FPF_ARM_FAST_TG = "fast.fast+gflash+ttr+apb.fast+res+tg+xmul.eager+xln+msa@L1.warm"
FPF_LEVERS_FAST = [
    "fpf_trimul", "fpf_gflash", "fpf_ttr", "fpf_apb", "fpf_res", "fpf_tg", "fpf_xmul", "fpf_xln", "fpf_msa", "warm",
]
FPF_LEVERS_FAST_NOTG = ["fpf_trimul", "fpf_gflash", "fpf_ttr", "fpf_apb", "fpf_res", "fpf_xmul", "fpf_xln", "fpf_msa"]
KIT_LEVERS = ["graph", "graph_safe_ops", "hoist"]


def test_modes_are_off_exact_and_fast():
    assert modes.MODES == ("off", "exact", "fast", "big")
    assert set(modes.KIT_MODES) == set(modes.MODES)
    assert modes.KIT_MODES["fast"].fpf_arm == FPF_ARM_FAST
    assert modes.KIT_MODES["fast"].kit_levers == (
        "mkdit",
        "confhoist",
        "confln",
        "hostlean",
        "prefetch",
        "awrite",
    ) and modes.KIT_MODES["exact"].kit_levers == ("xtr", "confhoist", "hostlean", "prefetch", "awrite")
    assert (
        modes.KIT_MODES["exact"].fpf_arm == modes.FPF_ARM_TG_SAPB == "tg+sapb+xatt+xmul.eager+xln+smsa@L1.warm"
        and modes.KIT_MODES["off"].fpf_arm is None
    )
    assert modes.KIT_MODES["fast"].switches == modes.KIT_MODES["exact"].switches == KIT_LINE_ROW
    assert (
        modes.KIT_MODES["big"].switches == {**KIT_LINE_ROW, "RF3_CUDAGRAPH": "0"}
        and modes.kit_mode("big").fpf_arm == "fast.big+gflash+ttr+apb.big+res+xmul.eager+xln+msa.pwa"
        and modes.kit_mode("big").kit_levers == ("dtk", "confhoist", "confln", "hostlean", "prefetch", "awrite")
    )
    with pytest.raises(ValueError):
        modes.check_mode("faster")
    with pytest.raises(ValueError):
        modes.resolve("faster", stack.kit_home())


def test_default_mode_rule():
    assert modes.DEFAULT_MODE == "fast"
    assert modes.DEFAULT_MODE in modes.MODES and modes.DEFAULT_MODE in modes.KIT_MODES
    assert modes.check_mode(None) == modes.DEFAULT_MODE and modes.check_mode("") == modes.DEFAULT_MODE
    from .. import _autoload, cli

    assert cli.mode_of(None) == modes.DEFAULT_MODE
    for f in list(sys.meta_path):
        if isinstance(f, _autoload.Finder):
            sys.meta_path.remove(f)
    assert _autoload.install({}) is None
    assert modes.resolve("off", stack.kit_home()).switches == {}


def test_exact_row_is_the_two_flags_on():
    assert modes.KIT_MODES["exact"].switches == KIT_LINE_ROW
    assert modes.resolve("exact", stack.kit_home()).switches == KIT_LINE_ROW


def test_fast_arm_is_the_component_stack_with_apb_and_tg_under_its_budget():
    assert modes.FPF_ARM == FPF_ARM_FAST == FPF_ARM_FAST_TG == modes.KIT_MODES["fast"].fpf_arm and modes.fpf_lever_subs(
        modes.FPF_ARM
    ) == ["warm"]
    r = modes.resolve("fast", stack.kit_home(), fpf_home=stack.fpf_home())
    assert r.fpf_arm == FPF_ARM_FAST and r.fpf_components == [
        "fast.fast", "gflash", "ttr", "apb.fast", "res", "tg", "xmul.eager", "xln", "msa",
    ]
    assert r.levers == KIT_LEVERS + FPF_LEVERS_FAST + [
        "mkdit",
        "confhoist",
        "confln",
        "hostlean",
        "prefetch",
        "awrite",
    ] and r.levers_off == ["fpf_sapb", "fpf_dattn", "fpf_xatt", "fpf_smsa", "dtk", "xtr"]
    assert r.tree_state == "patched" and r.interpreter == "opt" and r.notes == []
    assert modes.KIT_MODES["exact"].fpf_arm == modes.FPF_ARM_TG_SAPB == "tg+sapb+xatt+xmul.eager+xln+smsa@L1.warm"


def test_fpf_arm_grammar_is_the_adapters():
    assert modes.fpf_components("fast+gflash+ttr+apb+tg+res@L1") == (
        ["fast", "gflash", "ttr", "apb", "tg", "res"],
        True,
    )
    assert modes.fpf_components("tg+sapb@L1") == (["tg", "sapb"], True)
    assert modes.fpf_components("fast") == (["fast"], None)
    assert modes.fpf_components("@L1") == (["stock"], True)
    for bad in ("fast+turbo@L1", "fast@L2", "fast+@Lx", "tg+sapb@L0", "exact@L1", "fast+flash@L1"):
        with pytest.raises(ValueError):
            modes.fpf_components(bad)
    src = open(os.path.join(stack.fpf_home(), modes.FPF_ADAPTER_RELPATH), encoding="utf-8").read()
    for p in modes.FPF_COMPONENTS:
        assert re.search(r"[\"']%s[\"']" % re.escape(p), src), p
    assert modes.fpf_levers_of(None) == [] and modes.fpf_levers_of("stock@L1") == []
    assert modes.fpf_levers_of("tg@L1") == ["fpf_tg"] and modes.fpf_levers_of("stock+tg@L1") == ["fpf_tg"]


def test_an_arm_may_not_contradict_the_row():
    km = modes.KitMode("bad", {"RF3_CUDAGRAPH": "0", "RF3_HOIST": "1"}, "patched", "test", fpf_arm="fast@L1")
    modes.KIT_MODES["_test_bad"] = km
    try:
        with pytest.raises(ValueError, match="turns the kit optimizations on, but the mode exports"):
            modes.resolve("_test_bad", stack.kit_home())
    finally:
        del modes.KIT_MODES["_test_bad"]


def test_the_modes_are_the_only_selections():
    assert set(modes.MODES) == {"off", "exact", "fast", "big"}
    with pytest.raises(ValueError, match="unknown mode"):
        modes.resolve("bogus", stack.kit_home())
    re_ = modes.resolve("exact", stack.kit_home(), fpf_home=stack.fpf_home())
    assert (
        re_.fpf_arm == modes.FPF_ARM_TG_SAPB == "tg+sapb+xatt+xmul.eager+xln+smsa@L1.warm"
        and re_.kit_levers == ["xtr", "confhoist", "hostlean", "prefetch", "awrite"]
        and re_.notes == []
    )
    assert re_.levers == KIT_LEVERS + [
        "fpf_tg", "fpf_sapb", "fpf_xatt", "fpf_xmul", "fpf_xln", "fpf_smsa", "warm", "xtr", "confhoist",
        "hostlean", "prefetch", "awrite",
    ] and re_.fpf_components == ["tg", "sapb", "xatt", "xmul.eager", "xln", "smsa"]


def test_the_kit_file_reads_the_switches_and_nothing_else():
    table = modes.flag_table(os.path.join(stack.kit_home(), modes.GRAPH_FLAGS_RELPATH))
    assert table == {"RF3_CUDAGRAPH": "1", "RF3_HOIST": "0"}
    assert set(table) == set(modes.SWITCHES)
    r = modes.resolve("exact", stack.kit_home())
    assert r.notes == []


def test_fpf_knobs_match_the_adapters_own_table():
    table = modes.flag_table(os.path.join(stack.fpf_home(), modes.FPF_ADAPTER_RELPATH))
    assert set(table) == set(modes.FPF_KNOBS), set(table) ^ set(modes.FPF_KNOBS)
    for k, v in modes.FPF_KNOBS.items():
        assert table[k] == v, (k, table[k], v)
        assert k.startswith(modes.FPF_ENV_PREFIXES)
    r = modes.resolve("fast", stack.kit_home(), fpf_home=stack.fpf_home())
    assert r.fpf_knobs == modes.FPF_KNOBS
    assert modes.resolve("exact", stack.kit_home(), fpf_home=stack.fpf_home()).fpf_knobs == modes.FPF_KNOBS


def test_no_mode_exports_a_knob_or_an_instrument():
    for km in list(modes.KIT_MODES.values()):
        assert set(km.switches) <= set(modes.SWITCHES)
        assert not {k for k in km.switches if k.startswith(modes.FPF_ENV_PREFIXES)}
        assert "replay" not in km.switches.values()  # No mode exports RF3_CUDAGRAPH=replay.


def test_registry_levers_cover_the_switches_and_the_arm_components():
    assert set(registry.switches()) >= set(modes.SWITCHES)
    for sw, names in modes.LEVERS_OF_SWITCH.items():
        for n in names:
            assert (
                n in registry.LEVERS
                and registry.LEVERS[n].cls == registry.CLASS_FORWARD
                and registry.LEVERS[n].component is None
            )
    for comp, names in modes.LEVERS_OF_FPF.items():
        assert comp in modes.FPF_COMPONENTS + ("fast",)
        for n in names:
            lv = registry.LEVERS[n]
            assert (
                lv.kit == registry.FPF
                and lv.switch is None
                and lv.cls == registry.CLASS_FORWARD
                and lv.probe[0].startswith("fpf_")
            )
    assert set(registry.FPF_LEVERS) == set(modes.FPF_LEVERS)
    for n, lv in registry.FPF_LEVERS.items():
        assert lv.component in modes.LEVERS_OF_FPF and n in modes.LEVERS_OF_FPF[lv.component]
        assert "Tier" in lv.tier
    for lv in registry.LEVERS.values():
        for f in lv.kit_files:
            assert os.path.exists(os.path.join(stack.opt_root(), lv.kit, f)), (lv.name, f)


def test_configs_carry_no_lever_switch():
    cfg_dir = os.path.join(stack.tree_root(), "configs")
    for fn in os.listdir(cfg_dir):
        text = open(os.path.join(cfg_dir, fn)).read()
        for ln in text.splitlines():
            ln = ln.split("#", 1)[0]
            assert not re.search(
                r"(^|\s|export\s+)(RF3_|RFD3_|FPF_RF3_|FPF_TRIMUL_|FOUNDRY_DET_SCATTER|CUBLAS_WORKSPACE_CONFIG|NVIDIA_TF32_OVERRIDE)[A-Z_0-9]*=",
                ln,
            ), (fn, ln)
            assert "ROSETTAFOLD3_OPT=" not in ln, (fn, ln)


def test_describe_line_grammar():
    assert modes.describe_line(modes.resolve("exact", stack.kit_home())) == "RF3_CUDAGRAPH=1,RF3_HOIST=1"
    assert modes.describe_line(modes.resolve("fast", stack.kit_home())) == "RF3_CUDAGRAPH=1,RF3_HOIST=1"
    assert modes.describe_line(modes.resolve("off", stack.kit_home())) == "none"
    assert modes.jit_cache_key("2.13.0", "9.0") == "torch2.13.0-sm90"


def test_the_row_sharded_levers_ride_every_mode_at_multi_gpu_only():
    from .. import fold, stack

    assert modes.reach_env(1) == {} and modes.reach_env(2) == dict(modes.TP_ENV) == modes.reach_env(8) == modes.tp_env()
    # Mode `big` runs without CUDA graphs.
    assert (
        modes.kit_mode("big").switches == {**modes.KIT_MODES["fast"].switches, "RF3_CUDAGRAPH": "0"}
        and modes.KIT_MODES["exact"].switches == modes.KIT_MODES["fast"].switches
    )
    base = {k: v for k, v in os.environ.items() if k not in modes.TP_ENV}
    fast = modes.resolve("fast", stack.kit_home())
    assert all(fold.kit_env(fast, environ=base, n_gpu=2)[k] == v for k, v in modes.TP_ENV.items()) and not set(
        modes.TP_ENV
    ) & set(fold.kit_env(fast, environ=base, n_gpu=1))


def test_a_row_names_at_most_one_diffusion_transformer_lever():
    """Check that each mode enables at most one diffusion transformer optimization."""
    from .. import big

    assert modes.DIT_LEVERS == ("mkdit", "dtk") and set(modes.DIT_LEVERS) <= set(modes.KIT_LEVERS)
    for name, km in list(modes.KIT_MODES.items()):
        km = modes.kit_mode(name) if name == "big" else km
        comps = modes.fpf_components(km.fpf_arm)[0] if km.fpf_arm else []
        dit = [lv for lv in km.kit_levers if lv in modes.DIT_LEVERS] + (["dattn"] if "dattn" in comps else [])
        assert len(dit) <= 1, (name, dit)
    assert (
        big.REPLACED_KIT == {"mkdit": "dtk"}
        and "mkdit" in big.DISENGAGED_KIT
        and modes.kit_mode("big").kit_levers == ("dtk", "confhoist", "confln", "hostlean", "prefetch", "awrite")
    )
    assert [n for n, km in modes.KIT_MODES.items() if "mkdit" in km.kit_levers] == ["fast"]


def test_the_row_sharded_line_exports_its_levers_at_multi_gpu_only():
    from .. import fold, stack

    assert modes.TP_ENV["ROWPAIR_PARK_ZINIT"] == "1"
    assert all(k.startswith("ROWPAIR_") for k in modes.TP_ENV)
    assert modes.tp_env() == modes.TP_ENV and modes.reach_env(2) == modes.TP_ENV == modes.reach_env(8)
    assert not set(modes.TP_ENV) & set(modes.reach_env(1))
    base = {k: v for k, v in os.environ.items() if k not in modes.TP_ENV}
    big = modes.resolve("big", stack.kit_home())
    env2 = fold.kit_env(big, environ=base, n_gpu=2)
    assert {k: env2[k] for k in modes.TP_ENV} == modes.TP_ENV
    # The `TP_ENV` value overrides the caller's environment.
    assert fold.kit_env(big, environ={**base, "ROWPAIR_PARK_ZINIT": "0"}, n_gpu=2)["ROWPAIR_PARK_ZINIT"] == "1"
    assert not set(modes.TP_ENV) & set(fold.kit_env(big, environ=base, n_gpu=1))
    for km in list(modes.KIT_MODES.values()):
        assert not set(km.switches) & set(modes.TP_ENV)


def test_fpf_subwords_are_the_rows_modules_component_words():
    import ast

    for comp, rel in modes.FPF_SUBWORD_MODULES.items():
        src = open(os.path.join(stack.fpf_home(), rel)).read()
        words = None
        for n in ast.parse(src).body:
            if isinstance(n, ast.Assign) and any(getattr(tg, "id", "") == "COMPONENT_WORDS" for tg in n.targets):
                words = ast.literal_eval(n.value)
        assert words is not None and comp in words, (comp, rel)
        assert tuple(words[comp]) == modes.FPF_SUBWORDS[comp], (comp, words[comp], modes.FPF_SUBWORDS[comp])
    assert set(modes.FPF_SUBWORDS) == set(modes.FPF_SUBWORD_MODULES)
