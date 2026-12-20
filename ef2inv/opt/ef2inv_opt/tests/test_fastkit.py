"""Tests for fastkit, which installs the design kit onto the upstream cookbook module."""

import glob
import logging
import os
import sys
import types

import pytest

from .. import fastkit as FK, launch, modes, stock_design as SD
from . import _paths as P
from .test_big import _fake_cookbook, _fake_kit, _Model


class _Guard:
    def __init__(self, **kw):
        self.kw = kw
        self.checks = []

    def check(self, label):
        self.checks.append(label)


def _kit_with(calls, guards):
    kit = _fake_kit(calls)
    kit["ef2_state_guard"].StateGuard = lambda **kw: guards.append(_Guard(**kw)) or guards[-1]
    return kit


def test_the_tree_carries_one_cookbook_the_stock_file():
    assert os.path.isfile(P.STOCK_FILE)
    assert not glob.glob(os.path.join(P.FWD, "**", "binder_design*.py"), recursive=True)
    assert all(m.is_kit == (m.kit_switch is not None) for m in modes.MODES.values())
    # Mode `fast` sets EF2_FAST_KIT to `agk3`.
    assert (
        set(FK.COMPOSITION)
        == set(FK.KIT_SWITCHES)
        == {m.kit_switch for m in modes.MODES.values() if m.is_kit}
        == {"exact", "agk3", "big"}
        and FK.COMPOSITION["agk3"] is not FK.COMPOSITION["big"]
    )


def test_install_hooks_three_names_and_leaves_the_rest(monkeypatch):
    for name, mod in _kit_with([], []).items():
        monkeypatch.setitem(sys.modules, name, mod)
    BD = _fake_cookbook()
    before = dict(vars(BD))
    orig_design = BD.ESMFold2Design.design
    rec = FK.install(BD, "exact")
    assert rec == {
        "name": "design_kit",
        "applied": True,
        "kit": "exact",
        "hooks": list(FK.HOOKS),
        "module": "binder_design",
        "source": FK.SOURCE,
        "levers_off": [],
        "user_switches": {},
        "function_sha256": rec["function_sha256"],
    }
    assert BD._USER_SWITCHES == {} and FK.user_switches_of(BD) == {}
    assert (
        BD.prepare_esmfold2_tensors is not before["prepare_esmfold2_tensors"]
        and BD.prepare_esmfold2_tensors.__wrapped__ is before["prepare_esmfold2_tensors"]
    )
    assert (
        BD.fold_and_get_distogram is before["fold_and_get_distogram"]
        and BD.ESMFold2Design.design.__wrapped__ is orig_design
    )
    assert (
        callable(BD.ESMFold2Design._enable_fast_kit)
        and BD.FAST_KIT == "exact"
        and BD._STATE_GUARD is None
        and BD._FEATURE_CACHE == {}
    )
    changed = {k for k in vars(BD) if k not in before or vars(BD)[k] is not before.get(k)}
    assert changed == {
        "prepare_esmfold2_tensors", "FAST_KIT", "_STATE_GUARD", "_FEATURE_CACHE", "_design_folds", "_LEVERS_OFF",
        "_KIT_ASIDE", "_USER_SWITCHES", "_AS_FOUND",
    }, changed
    assert BD._LEVERS_OFF == () and BD._KIT_ASIDE == {}


def test_featurisation_cache_memoises_the_stock_function_per_designed_sequence(monkeypatch):
    for name, mod in _kit_with([], []).items():
        monkeypatch.setitem(sys.modules, name, mod)
    BD = _fake_cookbook()
    n_calls = []
    stock = BD.prepare_esmfold2_tensors
    BD.prepare_esmfold2_tensors = lambda input, **kw: n_calls.append(1) or stock(input, **kw)
    FK.install(BD, "exact")
    prot = lambda i, seq: types.SimpleNamespace(id=i, sequence=seq, msa=None, modifications=None)
    inp = types.SimpleNamespace(sequences=[prot("A", "ACDE"), prot("B", "XXXX")])
    a = BD.prepare_esmfold2_tensors(inp, max_atoms=7)
    b = BD.prepare_esmfold2_tensors(inp, max_atoms=7)
    assert a == b == {"n": [4, 4], "max_atoms": 7} and a is not b and len(n_calls) == 1
    BD.prepare_esmfold2_tensors(inp, max_atoms=8)
    assert len(n_calls) == 2
    BD.prepare_esmfold2_tensors(types.SimpleNamespace(sequences=[prot("A", "ACDF"), prot("B", "XXXX")]), max_atoms=7)
    assert len(n_calls) == 3
    with_msa = types.SimpleNamespace(
        sequences=[types.SimpleNamespace(id="A", sequence="ACDE", msa=object(), modifications=None)]
    )
    # Inputs with an MSA bypass the cache.
    BD.prepare_esmfold2_tensors(with_msa, max_atoms=7)
    BD.prepare_esmfold2_tensors(with_msa, max_atoms=7)
    assert len(n_calls) == 5
    assert len(BD._FEATURE_CACHE) == 3


def test_design_enables_for_the_complex_size_then_runs_the_stock_loop_with_the_guard_checked_per_step(monkeypatch):
    calls, guards = [], []
    for name, mod in _kit_with(calls, guards).items():
        monkeypatch.setitem(sys.modules, name, mod)
    BD = _fake_cookbook()
    stock_fold = BD.fold_and_get_distogram
    FK.install(BD, "agk3")
    app = BD.ESMFold2Design()
    out = app.design("pd-l1", "minibinder", seed=2)
    assert out == (["SEQ"], {}, []) and app._fast_kit_tokens == 19 == FK.complex_tokens(
        BD, target_name="pd-l1", target_sequence=None, binder_name="minibinder", binder_sequence=None, seed=2
    )
    assert (
        FK.complex_tokens(BD, target_name="x", target_sequence="ABCD", binder_name=None, binder_sequence="WWW", seed=0)
        == 7
    )
    names = [n for n, _ in calls]
    assert [kw for n, kw in calls if n == "agk.enable"] == [
        {"trimul": None, "transition": "refround_lean", "checkpoint": "block", "transition_fwd": "t16"}
    ] * 2
    assert (
        [kw for n, kw in calls if n == "trimul"] == [{"variant": "fused"}] * 2
        and names.count("fused_ln") == 1
        and names.count("stepgraph") == 2
    )
    assert (
        names.count("esmc_graph") == 1
        and names.count("pppl_graph") == 1
        and all(m.chunk_set == [FK.BIG_CHUNK_SIZE] for m in app.inversion_models.values())
    )
    assert [kw["copies"] for n, kw in calls if n == "bwd_ckpt"] == [2, 2] and all(
        kw["extra_reserved_bytes"] > 2.4 * 2**30 for n, kw in calls if n == "bwd_ckpt"
    )
    assert BD.fold_and_get_distogram is not stock_fold and getattr(BD.fold_and_get_distogram, "_ef2_fold_guard", False)
    assert len(guards) == 1 and guards[0].kw["mode"] == "assert"
    assert guards[0].checks == ["end of design step 0", "end of design step 1", "end of design step 2"]
    assert len(BD.folds) == 4
    calls.clear()
    app.design("pd-l1", "minibinder", seed=2)
    assert calls == []
    app.design("pd-l1", "minibinder", seed=3)
    names = [n for n, _ in calls]
    assert (
        names[:5]
        == ["stepgraph.disable", "stepgraph.disable", "esmc_graph.release", "esmc_hoist.release", "pppl_graph.release"]
        and "loop_prep.release" in names
        and names.count("bwd_ckpt") == 2
        and app._fast_kit_tokens == 20
    )


def test_a_script_can_design_and_its_edits_are_noticed(monkeypatch, recwarn):
    """Check the safeguards that run for a user's own script but not for the kit's command."""
    torch = pytest.importorskip("torch")

    def fold_and_get_distogram(model, **kw):
        return model.folding_trunk(torch.ones(1))

    class Block(torch.nn.Sequential):
        def __init__(self):
            super().__init__(torch.nn.Linear(1, 1))

    class Trunk(torch.nn.Sequential):
        blocks = property(list)

    calls = []
    kit = _kit_with(calls, [])
    kit["ef2_autograd_kernels"].C = types.SimpleNamespace(FoldingTrunk=Trunk, PairUpdateBlock=Block)
    kit["ef2_loop_prep"].enable = lambda BD: setattr(BD, "fold_and_get_distogram", fold_and_get_distogram)
    kit["ef2_pppl_graph"]._stack_of = lambda lm: lm
    for name, mod in kit.items():
        mod.disable = lambda m, name=name: calls.append((f"{name}.disable", {}))
        monkeypatch.setitem(sys.modules, name, mod)
    # Get the two upstream functions that the kit replaces, without running their file.
    consts = compile(open(P.STOCK_FILE, "rb").read(), P.STOCK_FILE, "exec").co_consts
    original = {c.co_name: types.FunctionType(c, {}) for c in consts if getattr(c, "co_name", "") in FK.OWN_VERSIONS}
    esmc, head, trunk = torch.nn.Identity(), Block().requires_grad_(False), Trunk(Block()).requires_grad_(False)

    def script(**edits):
        BD = _fake_cookbook()
        del BD._FROM_COMMAND
        vars(BD).update(original, torch=torch, **edits)
        FK.install(BD, "agk3")
        app = BD.ESMFold2Design()
        app.esmc_model = torch.nn.ModuleDict({"esmc": esmc, "lm_head": head})
        app.inversion_models = {"a": torch.nn.ModuleDict({"_esmc": esmc, "folding_trunk": trunk})}
        app.inversion_models["a"].set_chunk_size = lambda size: None
        return lambda: app.design("pd-l1", "minibinder")

    def called(function, *args):
        calls.clear()
        function(*args)
        return {name for name, _ in calls}

    design = script()
    assert design() == (["SEQ"], {}, [])
    assert not called(design) and not [w for w in recwarn if w.filename == FK.__file__]
    states = torch.ones(1)
    assert esmc({"hidden_states": states})["hidden_states"].data_ptr() != states.data_ptr()

    trunk[0][0].weight.data.add_(1)
    assert {"ef2_trimul.disable", "ef2_trimul_nosave.disable", "stepgraph"} <= called(design)

    trunk.requires_grad_(True)
    with pytest.warns(RuntimeWarning, match="changed or isn't frozen"):
        assert {"ef2_stepgraph.disable", "ef2_trimul.disable"} <= called(trunk, states)
    assert "agk.enable" in called(design) and not called(design)

    head.requires_grad_(True)
    assert {"ef2_pppl_graph.disable", "loop_prep.release"} <= called(esmc, states)

    trunk[0][0] = torch.nn.Identity()
    assert "agk.enable" not in called(design)

    with pytest.warns(RuntimeWarning, match="fold_and_get_distogram was modified"):
        assert not called(script(fold_and_get_distogram=fold_and_get_distogram)) & {"loop_pppl", "pppl_graph"}


def test_enable_order_every_rebinding_before_any_capture(monkeypatch):
    """Check that every rebinding happens before any CUDA graph capture."""
    for kit, n in (("agk3", 200), ("exact", 200), ("exact", 300), ("big", 200), ("big", 900)):
        calls, guards = [], []
        for name, mod in _kit_with(calls, guards).items():
            monkeypatch.setitem(sys.modules, name, mod)
        BD = _fake_cookbook()
        FK.install(BD, kit)
        app = BD.ESMFold2Design()
        app._enable_fast_kit(n)
        names = [nm for nm, _ in calls]
        first = {nm: names.index(nm) for nm in set(names)}
        captures = [first[nm] for nm in ("stepgraph", "esmc_graph", "esmc_hoist", "pppl_graph") if nm in first]
        rebind = [
            first[nm]
            for nm in (
                "loop_prep", "loop_pppl", "overlap", "fused_ln", "t16.engage", "trimul", "rope", "agk.enable",
                "skip_conf", "lazy", "pairbias", "sampler_graph", "bwd_ckpt",
            )
            if nm in first
        ]
        moff = FK.mode_off(kit)
        assert names[:3] == (
            ["loop_prep", "loop_pppl", "overlap"]
            if "ef2_esmc_overlap" not in moff
            else ["loop_prep", "loop_pppl", "fused_ln"]
        ) and max(rebind) < min(captures, default=len(names)), (kit, n, names)
        # `esmc_hoist` wraps the ESMC graph's forward, so it is enabled after `esmc_graph`.
        assert first["bwd_ckpt"] > max(
            first[nm] for nm in ("agk.enable", "trimul", "pairbias", "sampler_graph") if nm in first
        ) and (
            names[-3:] == ["esmc_graph", "esmc_hoist", "pppl_graph"]
            or {"ef2_esmc_graph", "ef2_esmc_hoist", "ef2_pppl_graph"} <= set(moff)
        )
        assert (
            names.count("rope") == 3
            and names.count("pairbias") == (0 if "ef2_pairbias_attn" in moff else 3)
            and names.count("sampler_graph") == (0 if "ef2_sampler_graph" in moff else 3)
        )
        pool = FK.trunk_pool_wanted(kit, n)
        assert names.count("stepgraph") == (2 if pool else 0) and pool == (n <= FK.POOL_MAX_TOKENS and kit != "big")
        if kit == "exact":
            assert (
                "trimul" not in names
                and "fused_ln" not in first
                and "bf16_conf" not in first
                and all(m.chunk_set == [] for m in app.inversion_models.values())
            )
            assert [kw for nm, kw in calls if nm == "agk.enable"] == [
                {"trimul": None, "transition": None, "checkpoint": "block", "transition_fwd": None}
            ] * 2
            assert not [kw for nm, kw in calls if nm == "t16.engage"]
        else:
            assert [kw for nm, kw in calls if nm == "trimul"] == [
                {"variant": "fused"}
            ] * 2 and [kw for nm, kw in calls if nm == "agk.enable"] == [
                {"trimul": None, "transition": "refround_lean", "checkpoint": "block", "transition_fwd": "t16"}
            ] * 2
            assert (
                names.count("fused_ln") == 1
                and names.count("bf16_conf") == 2
                and all(m.chunk_set == [FK.BIG_CHUNK_SIZE] for m in app.inversion_models.values())
            )
            assert names.count("t16.engage") == 1 and first["t16.engage"] < first["agk.enable"] < first["bwd_ckpt"]
            assert "_ef2_trimul_handle" not in app.hf_critic_models["c"].__dict__


def test_pool_size_rule_and_its_word():
    assert FK.POOL_MAX_TOKENS == 256 and FK.TRUNK_POOL_SLOTS == 2 == FK.TRUNK_PASSES
    assert (
        FK.trunk_pool_wanted("exact", 256)
        and not FK.trunk_pool_wanted("exact", 257)
        and FK.trunk_pool_wanted("agk3", 195)
        and not FK.trunk_pool_wanted("agk3", 257)
        and not FK.trunk_pool_wanted("big", 195)
        and not FK.trunk_pool_wanted("big", 257)
    )
    assert (
        FK.pool_word("big", 200) == "none" == FK.pool_word("big", 431)
        and FK.pool_word("agk3", 200) == "2 slots"
        and FK.pool_word("agk3", 431) == "none above 256 tokens"
        and FK.pool_word("exact", 257) == "none above 256 tokens"
    )


def test_pppl_knob_is_read_with_the_kit_default(monkeypatch):
    calls, guards = [], []
    for name, mod in _kit_with(calls, guards).items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delenv(FK.PPPL_VAR, raising=False)
    monkeypatch.delenv(FK.GUARD_VAR, raising=False)
    BD = _fake_cookbook()
    FK.install(BD, "exact")
    BD.ESMFold2Design()._enable_fast_kit(250)
    assert [n for n, _ in calls].count("pppl_graph") == 1
    monkeypatch.setenv(FK.PPPL_VAR, "0")
    calls.clear()
    BD2 = _fake_cookbook()
    FK.install(BD2, "exact")
    BD2.ESMFold2Design()._enable_fast_kit(250)
    assert [n for n, _ in calls].count("pppl_graph") == 0


def test_stock_design_enables_before_its_fold_observer_on_kit_arms_only():
    """Check that `stock_design` enables the kit before installing its fold observer."""
    import inspect

    src = inspect.getsource(SD.main)
    assert (
        "kit_rec = FK.install(BD, mode, user_switches=user_switches) if mode.is_kit else FK.record_off()" in src
        and src.count("import_cookbook(a.cookbook, \"binder_design\")") == 1
    )
    assert (
        0 < src.index("app._enable_fast_kit(n_tokens)") < src.index("BD.fold_and_get_distogram = fold_observed")
        and src.count("BD.fold_and_get_distogram = ") == 1
    )
    assert "apply_big" not in inspect.getsource(SD)


# MODEL_OPT_LEVERS_OFF lists optimizations to disable.
def test_levers_of_each_arm_are_the_census_names_in_enable_order():
    ex, fa, bi = FK.levers_of("exact"), FK.levers_of(modes.MODES["fast"]), FK.levers_of(modes.MODES["big"])
    assert (
        ex
        == [
            "ef2_loop_prep", "ef2_loop_pppl", "ef2_esmc_overlap", "cueq_tiles", "ef2_esmc_rope",
            "skip_unused_confidence", "ef2_lazy_structure", "ef2_pairbias_attn", "ef2_sampler_graph", "ef2_bwd_ckpt",
            "ef2_stepgraph", "ef2_esmc_graph", "ef2_esmc_hoist", "ef2_pppl_graph", "featurisation_cache",
        ]
        == FK.levers_of(modes.MODES["exact"])
    )
    assert fa == [
        "ef2_loop_prep", "ef2_loop_pppl", "ef2_esmc_overlap", "ef2_fused_ln", "cueq_tiles", "ef2_esmc_rope",
        "chunk", "agk_transition", "ef2_t16_transition", "ef2_kd3_gemmswiglu", "trimul", "ef2_trimul_nosave",
        "skip_unused_confidence", "ef2_lazy_structure", "ef2_bf16_confidence", "ef2_pairbias_attn",
        "ef2_sampler_graph", "ef2_bwd_ckpt", "ef2_stepgraph", "ef2_esmc_graph", "ef2_esmc_hoist", "ef2_pppl_graph",
        "featurisation_cache", "critic_switches",
    ]
    assert (
        bi == [n for n in fa if n != "ef2_stepgraph" and n not in FK.BIG_MODE_OFF]
        and FK.levers_of("agk3") == fa[:-1]
        and FK.levers_of("big") == bi[:-1]
        and FK.levers_of("off") == []
        and FK.levers_of(modes.MODES["off"]) == []
    )


def test_resolve_levers_off_names_the_closure_and_refuses_typos_and_foreign_names_by_name():
    assert (
        FK.resolve_levers_off(None, "agk3")
        == {"asked": [], "off": [], "chained": {}}
        == FK.resolve_levers_off(" , ", "agk3")
    )
    r = FK.resolve_levers_off("ef2_esmc_hoist", modes.MODES["exact"])
    assert r["off"] == ["ef2_esmc_hoist"] and r["chained"] == {}
    r = FK.resolve_levers_off("ef2_loop_prep, chunk", modes.MODES["fast"])
    assert (
        r["asked"] == ["ef2_loop_prep", "chunk"]
        and r["off"] == ["ef2_loop_prep", "ef2_loop_pppl", "ef2_esmc_overlap", "chunk"]
        and r["chained"] == {"ef2_loop_pppl": "ef2_loop_prep", "ef2_esmc_overlap": "ef2_loop_pppl"}
    )
    assert FK.resolve_levers_off("agk_transition", "agk3")["off"] == [
        "ef2_fused_ln",
        "agk_transition",
        "ef2_t16_transition",
        "ef2_kd3_gemmswiglu",
    ]
    assert FK.resolve_levers_off("ef2_t16_transition", "big")["off"] == ["ef2_t16_transition"]
    assert FK.resolve_levers_off("critic_switches", modes.MODES["big"])["off"] == ["critic_switches"]
    with pytest.raises(FK.LeversOffError, match="unknown optimization\\(s\\) esmc_hoist. This mode has ef2_loop_prep,"):
        FK.resolve_levers_off("esmc_hoist", "exact")
    with pytest.raises(FK.LeversOffError, match="this mode does not use chunk,trimul. It has "):
        FK.resolve_levers_off("chunk,trimul", modes.MODES["exact"])
    with pytest.raises(FK.LeversOffError, match="does not use critic_switches"):
        FK.resolve_levers_off("critic_switches", "agk3")
    assert (
        issubclass(FK.LeversOffError, ValueError)
        and FK.LEVERS_OFF_VAR == "MODEL_OPT_LEVERS_OFF" == launch.LEVERS_OFF_VAR
        and FK.LEVERS_OFF_VAR == "MODEL_OPT_LEVERS_OFF"
    )


def test_enable_yields_to_the_users_pair_stack_switches_by_name(monkeypatch):
    def run(mode, user, n=200):
        calls, guards = [], []
        for name, mod in _kit_with(calls, guards).items():
            monkeypatch.setitem(sys.modules, name, mod)
        BD = _fake_cookbook()
        rec = FK.install(BD, modes.MODES[mode], user_switches=user)
        assert rec["user_switches"] == user == BD._USER_SWITCHES == FK.user_switches_of(BD)
        app = BD.ESMFold2Design()
        app._enable_fast_kit(n)
        return BD, app, calls, [nm for nm, _ in calls]

    BD, app, calls, names = run("big", {"chunk_size": None})
    assert (
        all(m.chunk_set == [] for m in app.inversion_models.values())
        and BD._KIT_ASIDE.get("chunk") == "user_chunk_size:none"
    )
    assert (
        [kw for nm, kw in calls if nm == "trimul"] == [{"variant": "fused"}] * 2
        and names[-1] == "bwd_ckpt"
        and "esmc_graph" not in names
    )
    BD, app, calls, names = run("big", {"chunk_size": 32})
    assert (
        all(m.chunk_set == [] for m in app.inversion_models.values())
        and BD._KIT_ASIDE.get("chunk") == "user_chunk_size:32"
    )
    BD, app, calls, names = run("big", {"kernel_backend": None})
    assert (
        [kw for nm, kw in calls if nm == "trimul"] == [{"variant": "fused"}] * 2
        and "chunk" not in BD._KIT_ASIDE
        and all(m.chunk_set == [FK.BIG_CHUNK_SIZE] for m in app.inversion_models.values())
    )
    assert "_ef2_trimul_handle" not in app.hf_critic_models["c"].__dict__
    BD, app, calls, names = run("exact", {"kernel_backend": "fused"})
    assert (
        "trimul" not in names
        and BD._KIT_ASIDE == {}
        and names[-3:] == ["esmc_graph", "esmc_hoist", "pppl_graph"]
        and names[:3] == ["loop_prep", "loop_pppl", "overlap"]
    )
    assert [kw for nm, kw in calls if nm == "agk.enable"] == [
        {"trimul": None, "transition": None, "checkpoint": "block", "transition_fwd": None}
    ] * 2 and all(m.chunk_set == [] for m in app.inversion_models.values())
    BD, app, calls, names = run("exact", {"chunk_size": 64})
    assert (
        "trimul" not in names
        and "chunk" not in BD._KIT_ASIDE
        and all(m.chunk_set == [] for m in app.inversion_models.values())
    )
    BD, app, calls, names = run("big", {})
    assert (
        all(m.chunk_set == [FK.BIG_CHUNK_SIZE] for m in app.inversion_models.values())
        and "chunk" not in BD._KIT_ASIDE
        and [kw for nm, kw in calls if nm == "trimul"] == [{"variant": "fused"}] * 2
    )


@pytest.mark.parametrize("kit", FK.KIT_SWITCHES)
def test_a_broken_cuequivariance_fails_at_setup_only_if_a_model_uses_it(monkeypatch, kit):
    for name, mod in {**_fake_kit([]), "cuequivariance_ops_torch": None}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    BD = _fake_cookbook()
    FK.install(BD, kit)
    BD.ESMFold2Design()._enable_fast_kit(200)
    app = BD.ESMFold2Design()
    app.hf_critic_models["c"].set_kernel_backend("cuequivariance")
    with pytest.raises(ImportError, match="cuequivariance_ops_torch"):
        app._enable_fast_kit(200)


def test_kit_modes_get_the_tuning_tables_unless_the_user_says_otherwise():
    def folder(mode, **base):
        return launch.arm_env(modes.MODES[mode], [], base=base).get("CUEQ_TRITON_CACHE_DIR")

    assert folder("off") is None
    for mode in ("exact", "fast", "big"):
        assert len(glob.glob("*.[89].0.json", root_dir=folder(mode))) == 4
        assert folder(mode, MODEL_OPT_LEVERS_OFF="ef2_esmc_rope,cueq_tiles") is None
        assert folder(mode, CUEQ_TRITON_TUNING="ONDEMAND") is None
        assert folder(mode, CUEQ_TRITON_CACHE_DIR="/own") == "/own"


def test_install_reads_the_word_once_and_enable_installs_what_is_not_named(monkeypatch):
    calls, guards = [], []
    for name, mod in _kit_with(calls, guards).items():
        monkeypatch.setitem(sys.modules, name, mod)
    BD = _fake_cookbook()
    stock_prep = BD.prepare_esmfold2_tensors
    rec = FK.install(
        BD,
        modes.MODES["fast"],
        environ={
            FK.LEVERS_OFF_VAR: "ef2_loop_prep,ef2_esmc_hoist,ef2_stepgraph,chunk,featurisation_cache,critic_switches"
        },
    )
    assert (
        rec["levers_off"]
        == [
            "ef2_loop_prep", "ef2_loop_pppl", "ef2_esmc_overlap", "chunk", "ef2_stepgraph",
            "ef2_esmc_hoist", "featurisation_cache", "critic_switches",
        ]
        == list(BD._LEVERS_OFF)
    )
    assert (
        BD.prepare_esmfold2_tensors is stock_prep
        and BD._FEATURE_CACHE is None
        and FK.ablated(BD, "chunk")
        and not FK.ablated(BD, "trimul")
    )
    monkeypatch.setenv(FK.LEVERS_OFF_VAR, "trimul")  # The variable is read once, at install.
    app = BD.ESMFold2Design()
    app._enable_fast_kit(200)
    names = [n for n, _ in calls]
    for absent in ("loop_prep", "loop_pppl", "overlap", "stepgraph", "esmc_hoist"):
        assert absent not in names, (absent, names)
    assert (
        [kw for n, kw in calls if n == "trimul"] == [{"variant": "fused"}] * 2
        and names.count("esmc_graph") == 1
        and names.count("pppl_graph") == 1
        and names.count("rope") == 3
    )
    assert all(m.chunk_set == [None] for m in app.inversion_models.values())
    assert [kw["copies"] for n, kw in calls if n == "bwd_ckpt"] == [1, 1]
    assert getattr(BD.fold_and_get_distogram, "_ef2_fold_guard", False)
    off = FK.install(_fake_cookbook(), "big", environ={FK.LEVERS_OFF_VAR: "ef2_bwd_ckpt"})
    assert off["levers_off"] == ["ef2_bwd_ckpt"]
    with pytest.raises(FK.LeversOffError):
        FK.install(_fake_cookbook(), "exact", environ={FK.LEVERS_OFF_VAR: "nope"})


def test_the_kit_line_names_the_ablated_levers(monkeypatch, caplog):
    calls, guards = [], []
    for name, mod in _kit_with(calls, guards).items():
        monkeypatch.setitem(sys.modules, name, mod)
    BD = _fake_cookbook()
    FK.install(BD, "exact", environ={FK.LEVERS_OFF_VAR: "ef2_esmc_hoist"})
    with caplog.at_level(logging.INFO, logger="fake_cookbook"):
        BD.ESMFold2Design()._enable_fast_kit(200)
    assert any(
        r.getMessage()
        == "fast kit: exact, checkpoint policy none for 200 tokens, trunk graph pool 2 slots, esmc hoist "
        "ablated, ablated ef2_esmc_hoist"
        for r in caplog.records
    ), [r.getMessage() for r in caplog.records]
    BD2 = _fake_cookbook()
    FK.install(BD2, "agk3", environ={FK.LEVERS_OFF_VAR: "ef2_stepgraph"})
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="fake_cookbook"):
        BD2.ESMFold2Design()._enable_fast_kit(200)
    assert any(
        r.getMessage()
        == "fast kit: agk3, checkpoint policy none for 200 tokens, trunk graph pool none (ablated), esmc hoist "
        "on, ablated ef2_stepgraph"
        for r in caplog.records
    ), [r.getMessage() for r in caplog.records]
    assert (
        FK.pool_word("agk3", 200, True) == "none (ablated)" == FK.pool_word("agk3", 431, True)
        and FK.pool_word("big", 200, True) == "none"
    )
    with pytest.raises(FK.LeversOffError, match="does not use"):
        FK.install(_fake_cookbook(), "big", environ={FK.LEVERS_OFF_VAR: "ef2_stepgraph"})
    BD3 = _fake_cookbook()
    FK.install(BD3, "big")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="fake_cookbook"):
        BD3.ESMFold2Design()._enable_fast_kit(200)
    assert any(
        r.getMessage()
        == "fast kit: big, checkpoint policy block for 200 tokens, trunk graph pool none, esmc hoist off, off by mode "
        + ",".join(FK.BIG_MODE_OFF)
        for r in caplog.records
    ), [r.getMessage() for r in caplog.records]


def test_the_launcher_carries_the_word_into_kit_arms_only_and_words_it(monkeypatch, capsys):
    fast, off = modes.MODES["fast"], modes.MODES["off"]
    base = {"PATH": "/usr/bin", FK.LEVERS_OFF_VAR: " ef2_esmc_hoist ", "EF2INV_OTHER": "x"}
    env = launch.arm_env(fast, ["EF2_", "EF2INV_"], base=base)
    assert env[FK.LEVERS_OFF_VAR] == "ef2_esmc_hoist" and "EF2INV_OTHER" not in env and env["EF2_FAST_KIT"] == "agk3"
    assert FK.LEVERS_OFF_VAR not in launch.arm_env(
        off, ["EF2_", "EF2INV_"], base=base
    ) and FK.LEVERS_OFF_VAR not in launch.arm_env(fast, ["EF2_", "EF2INV_"], base={"PATH": "/usr/bin"})
    from .. import report as R

    assert R.active_line(fast, {"ablated": ["ef2_esmc_hoist"], "cache": "per-box"}).split(" line=")[0].endswith(
        " cache=per-box compile=stock ablated=ef2_esmc_hoist"
    ) and " ablated=" not in R.active_line(fast, {"cache": "per-box"})


def test_no_compile_is_accepted_and_worded_never_refused_and_switches_nothing():
    """Check that `--no-compile` disables nothing, since the kit adds no torch.compile."""
    import types
    from .. import cli, report as R

    for arm in ("exact", "agk3", "big", modes.MODES["off"]):
        assert FK.resolve_levers_off("compile", arm) == {
            "asked": [],
            "off": [],
            "chained": {},
            "compile": "stock:not_kit_added",
        }
    r = FK.resolve_levers_off("compile,ef2_esmc_hoist", "agk3")
    assert r["off"] == ["ef2_esmc_hoist"] and r["compile"] == "stock:not_kit_added" and "compile" not in r["asked"]
    with pytest.raises(FK.LeversOffError):
        FK.resolve_levers_off("compile,ef2_no_such_lever", "agk3")
    assert (
        FK.compile_word() == "stock"
        and FK.compile_word(True) == "stock:not_kit_added"
        and FK.COMPILE_LEVER == "compile"
        and cli.NO_COMPILE_FLAG == "--no-compile"
    )
    fast = modes.MODES["fast"]
    assert " compile=stock " in R.active_line(
        fast, {"cache": "per-box"}
    ) and " compile=stock:not_kit_added " in R.active_line(fast, {"cache": "per-box", "compile": FK.compile_word(True)})
    lines = []
    orig = R.log
    R.log = lines.append
    try:
        assert cli.compile_optout(types.SimpleNamespace(no_compile=True), "") == (True, "")
        assert cli.compile_optout(types.SimpleNamespace(no_compile=False), " compile , ef2_esmc_hoist ") == (
            True,
            "ef2_esmc_hoist",
        )
        assert (
            cli.compile_optout(types.SimpleNamespace(), "ef2_esmc_hoist") == (False, "ef2_esmc_hoist")
            and len(lines) == 2
        )
    finally:
        R.log = orig
    assert all(
        l.startswith("NOTE --no-compile (MODEL_OPT_LEVERS_OFF=compile): compile=stock:not_kit_added")
        and l.endswith("; proceeding")
        for l in lines
    ), lines
    ap_src = open(cli.__file__).read()
    assert ap_src.count("add_argument(NO_COMPILE_FLAG") == 2


def test_the_design_verb_refuses_a_bad_word_before_any_launch_and_words_a_good_one(monkeypatch, tmp_path, capsys):
    from .. import cli
    from .test_model_switches import _design_rig, _notes

    ns, card, runs, writes = _design_rig(monkeypatch, tmp_path)
    card("NVIDIA H100 80GB HBM3", 81559)
    monkeypatch.setenv(FK.LEVERS_OFF_VAR, "esmc_hoist")
    assert cli.cmd_design(ns(mode="exact")) == 3 and runs == []
    err = capsys.readouterr().err
    assert "NOT ACTIVE reason=REFUSED MODEL_OPT_LEVERS_OFF: unknown optimization(s) esmc_hoist" in err, err
    monkeypatch.setenv(FK.LEVERS_OFF_VAR, "trimul")
    assert (
        cli.cmd_design(ns(mode="exact")) == 3
        and runs == []
        and "this mode does not use trimul" in capsys.readouterr().err
    )
    monkeypatch.setenv(FK.LEVERS_OFF_VAR, "ef2_loop_prep,cueq_tiles")
    assert cli.cmd_design(ns(mode="fast")) == 0 and len(runs) == 1
    err = capsys.readouterr().err
    notes = [ln for ln in err.splitlines() if ln.startswith("[ef2inv-opt] NOTE ")]
    assert len(notes) == 1 and notes[0].startswith(
        "[ef2inv-opt] NOTE MODEL_OPT_LEVERS_OFF=ef2_loop_prep,cueq_tiles: turned off "
        "ef2_loop_prep,ef2_loop_pppl,ef2_esmc_overlap,cueq_tiles (ef2_loop_pppl needs ef2_loop_prep, "
        "ef2_esmc_overlap needs ef2_loop_pppl) — this is not a standard --mode fast run"
    ), notes
    active = [ln for ln in err.splitlines() if ln.startswith("[ef2inv-opt] ACTIVE ")]
    assert (
        len(active) == 1
        and " ablated=ef2_loop_prep,ef2_loop_pppl,ef2_esmc_overlap,cueq_tiles line=" in active[0]
        and active[0].startswith("[ef2inv-opt] ACTIVE mode=fast route=subprocess ")
        and " alias=" not in active[0]
    ), active
    assert runs[0][1][FK.LEVERS_OFF_VAR] == "ef2_loop_prep,cueq_tiles" and runs[0][1]["EF2_FAST_KIT"] == "agk3"
    runs.clear()
    assert cli.cmd_design(ns(mode="off")) == 0 and len(runs) == 1 and FK.LEVERS_OFF_VAR not in runs[0][1]
    err = capsys.readouterr().err
    assert (
        any(
            ln.startswith("[ef2inv-opt] NOTE MODEL_OPT_LEVERS_OFF=ef2_loop_prep,cueq_tiles is ignored")
            for ln in err.splitlines()
        )
        and " ablated=" not in err
    )


def test_nosave_rows_asked_by_name_and_the_tier_word_printed():
    import ast

    src = open(os.path.join(P.KDIR, "ef2_trimul_nosave.py"), encoding="utf-8").read()
    consts = {
        t.id: ast.literal_eval(node.value)
        for node in ast.parse(src).body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name) and t.id in ("ROWS", "TIER_WORD", "ENGAGE_CC")
    }
    assert consts == {
        "ROWS": ("tx_sm90a", "esm_v61", "esm_v5_fwd", "v4"),
        "TIER_WORD": "fast",
        "ENGAGE_CC": ((9, 0),),
    }, consts
    assert (
        'tier = f"tier_fast={h.tier_fast or \'unasked\'}"' in src
        and "refused={refused} {tier}" in src
        and "cc=sm_{h.cc[0]}{h.cc[1]} {tier}" in src
    )
    assert "def tier_row(" in src and "word=TIER_WORD, stack=PT.stack_word()" in src
    assert (
        'ef2_trimul_nosave.enable(m, word=comp["nosave_fwd"], n_tokens=n_tokens)'
        in open(os.path.join(os.path.dirname(FK.__file__), "fastkit.py"), encoding="utf-8").read()
    )
