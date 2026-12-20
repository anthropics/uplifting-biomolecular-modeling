"""Tests for tensor-parallel `big` mode on multiple GPUs. CPU only."""

import os
import re
import sys

import pytest

from protenix_opt import tp

HERE = os.path.dirname(os.path.abspath(__file__))
UNIT_PKG = os.path.join(tp.unit_dir(), "ptx_tp")
FORCED = {
    "PTX_TP_DIFF_REPLICATE_BELOW": "0",
    "PTX_TP_F2_GATHER_BELOW": "0",
    "PTX_TP_DROPOUT_FULL_MAX": "0",
    "PTX_TP_DIFF_ATTN": "rowsplit",
    "PTX_TP_APB_SHARD_ABOVE": "0",
    "PTX_TP_DROP_BOND_MASK": "1",
}
GATES_TOKEN = "gates=" + ",".join(f"{k}={v}" for k, v in FORCED.items())


def _rank_env(base=None):
    return tp.rank_env(2, "/tmp/out", exports=None, base=dict(base or {}))


def test_gate_table_is_the_line_table():
    assert dict(tp.TP_GATES) == FORCED


def test_every_gate_forced_to_the_sharded_value_in_every_rank_env():
    env = _rank_env({})
    assert env["PTX_TP_DIFF_REPLICATE_BELOW"] == "0"
    assert env["PTX_TP_F2_GATHER_BELOW"] == "0"
    for k, v in FORCED.items():
        assert env[k] == v
    assert env["PROTENIX_OPT"] == tp.BASE_MODE and env[tp.tp_route.ENV] == tp.tp_route.WORD
    assert tp.ENV_NGPU not in env


def test_a_gate_already_at_the_forced_value_passes_and_stays():
    env = _rank_env({"PTX_TP_DIFF_REPLICATE_BELOW": "0"})
    assert env["PTX_TP_DIFF_REPLICATE_BELOW"] == "0"


@pytest.mark.parametrize(
    "name,value",
    [
        ("PTX_TP_DIFF_REPLICATE_BELOW", "3841"),
        ("PTX_TP_F2_GATHER_BELOW", "3841"),
        ("PTX_TP_DROPOUT_FULL_MAX", "6000"),
        ("PTX_TP_DIFF_ATTN", "replicated"),
        ("PTX_TP_APB_SHARD_ABOVE", "15000"),
        ("PTX_TP_DROP_BOND_MASK", "0"),
    ],
)
def test_an_open_gate_in_the_caller_environment_is_refused_by_name(name, value):
    why = tp.gate_refusal({name: value})
    assert (
        why
        and why.startswith(f"ERROR: {name}={value} is not supported in big mode with --n_gpu > 1")
        and f"{name}={FORCED[name]}" in why
    )
    with pytest.raises(tp.TpError, match=re.escape(f"ERROR: {name}={value} is not supported")):
        _rank_env({name: value})


def test_the_single_gpu_selection_touches_no_gate():
    assert tp.selection(None, {}) == (1, "default")
    assert tp.selection(1, {"PTX_TP_APB_SHARD_ABOVE": "2560"}) == (1, tp.FLAG_NGPU)
    assert not tp.line_selected("big", 1) and tp.line_selected("big", 2) and not tp.line_selected("fast", 2)


def test_active_line_states_the_gates_and_the_census():
    line = tp.active_line(
        "[protenix-opt]", 4, {"levers_applied": ["layernorm_fast", "stackgraph"], "protenix_version": "2.0.0"}
    )
    assert " n_gpu=4 sharding=rowpair " in line and " line=tp " in line
    assert GATES_TOKEN + " " in line and " launcher=torchrun_loopback " in line
    assert (
        "sharded_rows=" in line
        and "replicated_by_design=input_features;s_inputs;s;msa_raw_features;atom_features_/_coordinates;" in line
    )
    assert "dropped_by_line=stackgraph," in line and "levers_installed=layernorm_fast " in line
    for k in ("sharded_rows", "replicated_by_design", "gathers_inside_trunk"):
        assert tp.CENSUS[k]


def test_a_replicated_diffusion_regime_after_the_run_is_a_named_failure():
    recs = {
        11: {"ptx_tp": {"rank": "0", "diffusion": {"mode": "replicated", "precision": "fp32", "N": 2956, "P": 2}}},
        12: {"ptx_tp": {"rank": "1", "diffusion": {"mode": "replicated", "precision": "fp32", "N": 2956, "P": 2}}},
    }
    reg = tp.diffusion_regime(recs)
    assert reg["mode"] == "replicated" and reg["mode"] in tp.REGIME_FALLBACK_MODES
    ok = tp.diffusion_regime(
        {11: {"ptx_tp": {"rank": "0", "diffusion": {"mode": "tp", "precision": "fp32", "N": 2956, "P": 2}}}}
    )
    assert ok["mode"] == "tp" and ok["mode"] not in tp.REGIME_FALLBACK_MODES


def test_an_empty_environment_opens_no_gate():
    assert tp.gate_refusal({}) is None


def test_the_rank_launcher_pins_torchrun_rendezvous_to_loopback():
    from protenix_opt import tp_route
    from protenix_opt.tp_bind import launch

    cmd = launch.torchrun_cmd(4, ["--entry", "x:y", "--", "pred"], python="py", run_id="t")
    assert cmd == [
        "py", "-m", "torch.distributed.run", "--nnodes=1", "--nproc_per_node=4", "--rdzv-backend=c10d",
        "--rdzv-endpoint=", "--rdzv-conf=store_type=file", "--rdzv-id=t", "--local-addr=127.0.0.1", "--max-restarts=0",
        "-m", "ptx_tp.launch_core", "--rank-side", "--entry", "x:y", "--", "pred",
    ]
    assert "--standalone" not in cmd
    auto = launch.torchrun_cmd(2, [], python="py")
    assert [a.split("=")[0] for a in auto[5:10]] == [
        "--rdzv-backend",
        "--rdzv-endpoint",
        "--rdzv-conf",
        "--rdzv-id",
        "--local-addr",
    ] and auto[8].startswith("--rdzv-id=ptx2-")
    assert launch.torchrun_cmd(1, ["--rank"], python="py") == [
        "py",
        "-m",
        "ptx_tp.launch_core",
        "--rank-side",
        "--rank",
    ]
    assert tp.LAUNCHER == launch.NAME == "torchrun_loopback"
    assert tp_route.LAUNCH_SITE == ("ptx_tp.launch_core", "torchrun_cmd", "protenix_opt.tp_bind.launch")
    assert tp_route._launch_factory(None) is launch.torchrun_cmd
    src = open(os.path.join(UNIT_PKG, "launch.py"), encoding="utf-8").read()
    assert "from ptx_tp.launch_core import torchrun_cmd" in src and "cmd = torchrun_cmd(a.nproc, rank_args)" in src


def test_the_pair_block_binding_is_not_routed_and_not_claimed():
    from protenix_opt import tp_route

    assert all(not target.startswith("protenix_opt.tp_bind") for target, _names in tp_route.ROUTES.values())
    assert "pairformer" not in tp_route.ROUTED and "msa" not in tp_route.ROUTED
    assert "pairstack" not in tp.active_line("[protenix-opt]", 2, {})


def test_the_line_never_forces_the_diffusion_regime():
    import glob

    offenders = [
        f
        for f in glob.glob(os.path.join(UNIT_PKG, "*.py")) + glob.glob(os.path.join(HERE, "..", "*.py"))
        if "force_mode" in open(f, encoding="utf-8").read()
        and not (
            os.path.dirname(os.path.abspath(f)) == os.path.abspath(UNIT_PKG) and os.path.basename(f) == "diffusion.py"
        )
    ]
    assert offenders == [], offenders


def test_every_big_memory_lever_is_named_under_the_line():
    from protenix_opt import big

    assert tuple(tp.P1_LEVERS_UNDER_TP) == tuple(big.LINE)
    assert tp.P1_LEVERS_UNDER_TP["drop_bond_mask"] == "per_rank"
    assert all(
        v.startswith("replaced_by_rowpair:")
        for k, v in tp.P1_LEVERS_UNDER_TP.items()
        if k in ("cond_chunk", "apb_bias_chunk", "relp_lazy", "msa_zfree", "diffcache_free")
    )
    line = tp.active_line("[protenix-opt]", 2, {})
    assert " p1_levers=drop_bond_mask:per_rank,cond_chunk:replaced_by_rowpair:z_cond_rows," in line
    hooks = open(os.path.join(UNIT_PKG, "runner_hooks.py"), encoding="utf-8").read()
    assert "def install_bond_mask_drop" in hooks
    assert "--lazy-relp" in tp.LINE_ARGS


def test_census_marks_ride_the_units_phase_log_and_seam_returns():
    from protenix_opt.tp_bind import census as tc

    assert tc.stages_for_phase("trunk_start") == ("trunk_entry",) and tc.stages_for_phase("confidence_end") == (
        "confidence",
        "done",
    )
    assert tc.stages_for_phase("trunk_end") == ("no_gather",) and tc.stages_for_phase("unknown_phase") == ()
    assert tc.CALL_STAGES == {
        ("ptx_tp.msa", "tp_template_embedder"): "after_template",
        ("ptx_tp.msa", "tp_msa_module"): "after_msa",
        ("ptx_tp.confidence", "tp_distogram_contact_rows"): "distogram",
    }
    mirror = open(os.path.join(UNIT_PKG, "mirror.py"), encoding="utf-8").read()
    trunk = open(os.path.join(UNIT_PKG, "trunk.py"), encoding="utf-8").read()
    assert (
        "class PhaseLog" in mirror
        and "    def phase(self, name: str, reset_peak: bool = False, **extra) -> dict:" in mirror
    )
    for ph in tc.PHASE_STAGES:
        assert f'phase("{ph}"' in trunk, ph
    assert (
        "msa_mod.tp_msa_module(" in trunk
        and "msa_mod.tp_template_embedder(" in trunk
        and "conf_mod.tp_distogram_contact_rows(" in trunk
    )
    msa = open(os.path.join(UNIT_PKG, "msa.py"), encoding="utf-8").read()
    assert "tp_template_embedder" in msa
    calls = []
    tc_mark = tc._mark
    try:
        tc._mark = lambda stage, **extra: calls.append((stage, extra))

        class PL:
            def phase(self, name, reset_peak=False, **extra):
                return {"phase": name}

        wrapped = tc._phase_factory(PL.phase)
        assert wrapped(PL(), "confidence_end") == {"phase": "confidence_end"} and calls == [
            ("confidence", {"phase": "confidence_end"}),
            ("done", {"phase": "confidence_end"}),
        ]
        calls.clear()
        f = tc._after_factory("after_msa")(lambda z, k=1: ("z", k))
        assert f(0, k=2) == ("z", 2) and calls == [("after_msa", {})]
    finally:
        tc._mark = tc_mark


def test_the_rank_layout_guard_refuses_replicated_empty_and_unsupported_grids():
    from opt_core.mem.rowpair import RowpairRefused
    from opt_core.mem.rowpair.dist import Layout
    from protenix_opt.tp_bind import layout_guard as lg

    lg.check(Layout(992, 8, 0, B=64), tp.BLOCKS_SUPPORTED)
    lg.check(Layout(2956, 8, 7, B=128), tp.BLOCKS_SUPPORTED)
    for lay, word in (
        (Layout(992, 8, 0, B=128), "too small to shard"),
        (Layout(1592, 8, 0, B=128), "own zero rows"),
        (Layout(250, 8, 0, B=16), "not supported"),
    ):
        with pytest.raises(RowpairRefused) as e:
            lg.check(lay, tp.BLOCKS_SUPPORTED)
        assert word in str(e.value)
    wrapped = lg.guard_factory(lambda N: Layout(N, 8, 0, B=16))
    with pytest.raises(RowpairRefused):
        wrapped(250)
    assert lg.SITE == ("ptx_tp.trunk", "make_layout")
    trunk = open(os.path.join(UNIT_PKG, "trunk.py"), encoding="utf-8").read()
    assert (
        "def make_layout(N: int) -> D.Layout:" in trunk
        and "layout = layout or make_layout(N)" in trunk
        and "layout = make_layout(N_token)" in trunk
    )


def test_the_bound_diffusion_seam_sync_policy_follows_the_det_level():
    """Check that diffusion noise sync is `bcast` at `det_level` 0 and `guard` at 1."""
    assert tp.NOISE_SYNC_BY_DET == {0: "bcast", 1: "guard"}
    assert tp.rank_env(2, "/nonexistent/out", base={"PATH": "/bin"})["ROWPAIR_DIFF_NOISE_SYNC"] == "bcast"
    assert tp.rank_env(2, "/nonexistent/out", base={"PATH": "/bin"}, det_level=0)["ROWPAIR_DIFF_NOISE_SYNC"] == "bcast"
    assert tp.rank_env(2, "/nonexistent/out", base={"PATH": "/bin"}, det_level=1)["ROWPAIR_DIFF_NOISE_SYNC"] == "guard"
    assert (
        tp.rank_env(2, "/nonexistent/out", base={"PATH": "/bin", "PTX_DET": "1"})["ROWPAIR_DIFF_NOISE_SYNC"] == "guard"
    )
    assert tp.rank_env(2, "/nonexistent/out", base={"PATH": "/bin"})[
        "ROWPAIR_DIFF_BIAS_CACHE_GB"
    ] == "8" and tp.BIND_ENV == {"ROWPAIR_DIFF_BIAS_CACHE_GB": "8"}
    assert " noise_sync=bcast " in tp.active_line(
        "[protenix-opt]", 2, {}, det_level=0
    ) and " noise_sync=guard " in tp.active_line("[protenix-opt]", 2, {}, det_level=1)


def test_the_units_guard_lift_has_no_size_keyed_sampler_setting():
    src = open(os.path.join(UNIT_PKG, "runner_hooks.py"), encoding="utf-8").read()
    body = src[src.index("def install_guard_lift") : src.index("RI.update_inference_configs = _uic")]
    assert re.search(r"skip_amp\.sample_diffusion\s*=\s*True\b(?!\s*if)", body) and "3840 else" not in body
    assert body.count('environ.get("XL_DIFF_FP32")') == 1 and "raise ValueError" in body


def test_the_lines_guard_lift_keeps_the_diffusion_sampler_fp32_at_every_size(monkeypatch):
    """Check that `install_guard_lift` keeps the protenix-v2 diffusion sampler in fp32 at every size."""
    import types

    pytest.importorskip("torch")
    from protenix_opt.tests import _stock_stub

    monkeypatch.syspath_prepend(os.path.dirname(UNIT_PKG))
    runner_pkg = types.ModuleType("runner")
    runner_pkg.__path__ = []
    stock = types.ModuleType("runner.inference")
    stock.update_inference_configs = _stock_stub.pinned_update_inference_configs()
    monkeypatch.setitem(sys.modules, "runner", runner_pkg)
    monkeypatch.setitem(sys.modules, "runner.inference", stock)
    runner_pkg.inference = stock
    from ptx_tp import runner_hooks as RH

    monkeypatch.setenv("XL_DIFF_FP32", "0")
    with pytest.raises(ValueError):
        RH.install_guard_lift()
    monkeypatch.delenv("XL_DIFF_FP32")
    RH.install_guard_lift()
    RH.install_guard_lift()
    assert getattr(stock.update_inference_configs, "_ptx_tp_lifted", False) is True
    for n in (2561, 3840, 3841, 4032, 31000):
        cfg = types.SimpleNamespace(
            model_name="protenix-v2", skip_amp=types.SimpleNamespace(confidence_head=None, sample_diffusion=None)
        )
        out = stock.update_inference_configs(cfg, n)
        assert (out.skip_amp.confidence_head, out.skip_amp.sample_diffusion) == (False, True), n
    small = types.SimpleNamespace(
        model_name="protenix-v2", skip_amp=types.SimpleNamespace(confidence_head=None, sample_diffusion=None)
    )
    assert stock.update_inference_configs(small, 400).skip_amp.sample_diffusion is True
    base = types.SimpleNamespace(
        model_name="protenix-base", skip_amp=types.SimpleNamespace(confidence_head=None, sample_diffusion=None)
    )
    assert stock.update_inference_configs(base, 4032).skip_amp.sample_diffusion is False
