"""Tests for `--n_gpu` under mode `big` and the row-sharded pair adapter."""

import json
import os
import re

import pytest

from af3_torch_opt import big, cli, modes, registry, report, stack
from opt_core.mem import ngpu

from .test_cli_manifest import _inputs

HERE = os.path.dirname(os.path.abspath(__file__))
OPT = os.path.dirname(os.path.dirname(HERE))
HOME = os.path.dirname(OPT)


def _read(*rel):
    with open(os.path.join(HOME, *rel), encoding="utf-8") as f:
        return f.read()


def test_p_set_and_default():
    assert modes.N_GPU_DEFAULT == 1
    assert modes.N_GPU_SUPPORTED == (1, 2, 4, 8)
    assert modes.N_GPU_MODES == ("big",) and ngpu.MEMORY_MODE == "big"


def test_served_set_refuses_every_p_outside_it_by_name(box, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    for P in (3, 5, 6, 7, 16):
        assert stack.n_gpu_gate("big", P) == (P, f"--n_gpu must be one of 1, 2, 4, 8, got {P}", None)
        assert stack.n_gpu_gate("fast", P)[1] == ngpu.REFUSE_MODE
    for P in (2, 4, 8):
        assert stack.n_gpu_gate("fast", P)[1] == ngpu.REFUSE_MODE and stack.n_gpu_gate("off", P)[1] == ngpu.REFUSE_MODE
    rep = stack.check("big", n_gpu=3)
    assert not rep["active"] and "--n_gpu must be one of 1, 2, 4, 8, got 3" in rep["reason"] and rep["n_gpu"] == 3
    assert stack.check("big", n_gpu=1)["n_gpu"] == 1


MECHANISM_SET = (1, 2, 4)  # Smaller set of supported GPU counts that several tests patch in.


def test_tokens_exact_text():
    assert report.kv(*stack.n_gpu_fields(1)) == "n_gpu=1 sharding=none"
    assert report.kv(*stack.n_gpu_fields(2)) == "n_gpu=2 sharding=rowpair"
    assert report.kv(*stack.n_gpu_fields(4)) == "n_gpu=4 sharding=rowpair"
    on = report.activation_line({"active": True, "mode": "big", "n_gpu": 2})
    assert " n_gpu=2 sharding=rowpair " in on and on.index(" dtk=") < on.index(" n_gpu=2 ")
    assert " n_gpu=1 sharding=none " in report.activation_line({"active": True, "mode": "fast", "n_gpu": 1})
    # Missing n_gpu means 1.
    assert " n_gpu=1 sharding=none " in report.activation_line({"active": True, "mode": "fast"})
    off = report.activation_line({"active": False, "mode": "fast", "n_gpu": 2, "reason": ngpu.REFUSE_MODE})
    assert off.endswith("reason=" + ngpu.REFUSE_MODE) and " n_gpu=2 " in off


def test_refusals_by_name_in_the_cores_words(monkeypatch):
    monkeypatch.setattr(modes, "N_GPU_SUPPORTED", MECHANISM_SET)
    assert stack.n_gpu_gate("fast", 2) == (2, ngpu.REFUSE_MODE, None)
    assert stack.n_gpu_gate("off", 4)[1] == ngpu.REFUSE_MODE
    assert ngpu.REFUSE_MODE == "refused: --n_gpu > 1 requires --mode big"
    assert stack.n_gpu_gate("big", 1) == (1, None, None)
    assert stack.n_gpu_gate("fast", 1) == (1, None, None)
    P, why, k = stack.n_gpu_gate("big", 2, {"CUDA_VISIBLE_DEVICES": "0"})
    assert (P, why, k) == (
        2,
        (
            "refused: not enough visible GPUs: n_gpu=2 visible=1. Lower --n_gpu, or make 2 GPUs visible "
            "with CUDA_VISIBLE_DEVICES"
        ),
        1,
    )
    assert (
        stack.n_gpu_gate("big", 4, {"CUDA_VISIBLE_DEVICES": "0,1"})[1]
        == "refused: not enough visible GPUs: n_gpu=4 visible=2. Lower --n_gpu, or make 4 GPUs visible "
        "with CUDA_VISIBLE_DEVICES"
    )
    assert stack.n_gpu_gate("big", 2, {"CUDA_VISIBLE_DEVICES": "3,5"}) == (2, None, 2)
    assert stack.n_gpu_gate("big", 3, {"CUDA_VISIBLE_DEVICES": "0,1,2"})[1] == "--n_gpu must be one of 1, 2, 4, got 3"
    for bad in (0, -1, "x", "2.5", True):
        P, why, _ = stack.n_gpu_gate("big", bad)
        assert P == 0 and why.startswith("refused: n_gpu=") and "positive integer" in why, (bad, why)
    assert stack.visible_gpus({"CUDA_VISIBLE_DEVICES": ""}) == 0
    assert stack.visible_gpus({"CUDA_VISIBLE_DEVICES": "1, 2"}) == 2


def test_check_reports_the_refusal_and_never_a_smaller_p(box, monkeypatch):
    monkeypatch.setattr(modes, "N_GPU_SUPPORTED", MECHANISM_SET)
    rep = stack.check("fast", n_gpu=2)
    assert not rep["active"] and ngpu.REFUSE_MODE in rep["reason"] and rep["n_gpu"] == 2
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    rep = stack.check("big", n_gpu=2)
    assert (
        not rep["active"]
        and "refused: not enough visible GPUs: n_gpu=2 visible=1" in rep["reason"]
        and rep["n_gpu"] == 2
    )
    rep1 = stack.check("big", n_gpu=1)
    assert rep1["n_gpu"] == 1 and rep1["sharding"] == "none"


def test_cli_parser_carries_n_gpu():
    ap = cli.build_parser()
    a = ap.parse_args(["pred", "--output_dir", "/tmp/x", "--json_path", "a.json"])
    assert a.n_gpu == 1
    a = ap.parse_args(["pred", "--mode", "big", "--n_gpu", "4", "--output_dir", "/tmp/x", "--json_path", "a.json"])
    assert a.n_gpu == 4
    a = ap.parse_args(["check", "--mode", "big", "--n_gpu", "2"])
    assert a.n_gpu == 2


def test_forward_carries_the_axis_and_the_template_refusal():
    fwd = _read("opt", "af3_torch_opt", "forward.py")
    fwd_impl = _read("opt", "af3_torch_opt", "forward_impl.py")
    for needle in (
        '"--n-gpu"',
        "def main_sharded(",
        "launch.run_sharded(",
        "def _rank_entry(",
        "rowpair_xfold.py",
        '"--templates-declared"',
        '"peak_mem_gb_ranks"',
    ):
        assert needle in fwd, needle
    assert "def _run_trunk_prev_free(" in fwd_impl and "ConsumeOnce(emb)" in fwd_impl
    c = _read("opt", "af3_torch_opt", "cli.py")
    assert '"--n-gpu", str(rep["n_gpu"])' in c
    assert "--templates-declared" in c and "templates_declared(" in c
    assert "**dict(stack.n_gpu_fields(rep[\"n_gpu\"]))" in c


def test_templates_declared_counts_the_fold_inputs_lists(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(
        json.dumps(
            {
                "sequences": [
                    {"protein": {"id": "A", "sequence": "AC", "templates": [{"mmcif": "x"}, {"mmcif": "y"}]}},
                    {"protein": {"id": "B", "sequence": "AC", "templates": []}},
                    {"ligand": {"id": "L", "ccdCodes": ["ATP"]}},
                    {"protein": {"id": "C", "sequence": "AC"}},
                ]
            }
        )
    )
    assert cli.templates_declared(str(p)) == 2
    q = tmp_path / "b.json"
    q.write_text(json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "AC", "templates": None}}]}))
    assert cli.templates_declared(str(q)) == 0
    assert cli.templates_declared(str(tmp_path / "missing.json")) == 0


def test_prev_free_is_a_shipped_big_lever():
    assert "prev_free" in big.LEVER_ORDER
    assert registry.STRATEGY["prev_free"] == "F7.chunked_eval" and registry.IMPL["prev_free"] == (
        "forward_impl._run_trunk_prev_free",
        "kit",
    )
    assert "prev_free" in registry.BIG_LEVERS
    sel = {"levers": list(big.LEVER_ORDER), "settings": {}}
    line, (state, _) = report.lever_line(
        "prev_free", {"mode": "big", "big": sel, "big_record": {"prev_free_calls": 2, "items_ok": 2}}
    )
    assert state == "on" and " strategy=F7.chunked_eval " in line and line.endswith("calls=2")
    line, (state, reason) = report.lever_line(
        "prev_free", {"mode": "big", "big": sel, "big_record": {"prev_free_calls": 0, "items_ok": 0}}
    )
    assert state == "skipped" and reason == "no_item_completed_its_trunk"


def test_rowpair_lever_line():
    assert registry.STRATEGY["rowpair"] == "F7.tensor_parallel" and registry.IMPL["rowpair"] == (
        "opt_core.mem.rowpair",
        "core",
    )
    line, (state, reason) = report.lever_line("rowpair", {"mode": "fast", "n_gpu": 1})
    assert (
        (state, reason) == ("off", "n_gpu=1")
        and " n_gpu=1 sharding=none" in line
        and " strategy=F7.tensor_parallel " in line
    )
    rec = {
        "P": 2,
        "align": 32,
        "trimul": "rowpair_rows",
        "triattn": "flash_rows",
        "heads": "sharded_rows",
        "diffusion": "zcond_rows+dit_local_queries",
        "dtk": "skipped:n_gpu>1",
        "core_version": "0.4.3",
        "prev_free": "rowpair_carry",
        "stats": {"items": 1, "pair_blocks": 530, "gathers_in_trunk": 0},
    }
    line, (state, _) = report.lever_line("rowpair", {"mode": "big", "n_gpu": 2, "rowpair_record": rec})
    assert state == "on" and re.search(
        r" n_gpu=2 sharding=rowpair ranks=2 align=32 trimul=rowpair_rows triattn=flash_rows heads=sharded_rows diffusion=zcond_rows\+dit_local_queries dtk=skipped:n_gpu>1 ",
        line,
    ), line
    assert " gathers_in_trunk=0" in line
    line, (state, reason) = report.lever_line("rowpair", {"mode": "big", "n_gpu": 2})
    assert (state, reason) == ("skipped", "no_rowpair_record(forward.json)")


def test_rowpair_adapter_binds_the_core_seams_and_rebinds_no_class():
    src = _read("opt", "af3_torch_opt", "rowpair_xfold.py")
    assert not re.search(r"^\s*\w+\.\w+\.forward = _", src, re.M), "no class-level rebinding under 0.4.3"
    assert "torch.distributed" not in src and "dist.all_reduce(" not in src
    assert "conf_full_matrices_rank0" in src and "xfold_replicated" in src


# A reported GPU count other than the requested one must fail with exit code 3.


def _pred(box, monkeypatch, capsys, n_gpu, **stub_env):
    monkeypatch.setattr(modes, "N_GPU_SUPPORTED", (1, 2, 4))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    for k, v in stub_env.items():
        monkeypatch.setenv(k, str(v))
    inp = _inputs(box["tmp"])[0]
    out = os.path.join(box["tmp"], f"o-p{n_gpu}-{len(stub_env)}")
    rc = cli.main(["pred", "--json_path", inp, "--output_dir", out, "--mode", "big", "--n_gpu", str(n_gpu)])
    err = capsys.readouterr().err
    fwd = cli.last_run()["reports"]["forward"]
    return rc, err, fwd


def test_requested_p_reaches_the_model_process(box, monkeypatch, capsys):
    rc, err, fwd = _pred(box, monkeypatch, capsys, 2)
    assert fwd["n_gpu_received"] == 2 and fwd["n_gpu"] == 2 and fwd["world"] == 2, fwd
    cmd = [l for l in err.splitlines() if l.startswith("[af3-torch-opt] COMMAND step=forward")][0]
    assert " --n-gpu 2 " in cmd, cmd
    from af3_torch_opt import forward as fwdmod

    assert fwdmod.RANK_TIMEOUT_S == 1800.0 and fwdmod.ROWPAIR_BLOCK is None
    src = _read("opt", "af3_torch_opt", "forward.py")
    assert "nccl_timeout_s=RANK_TIMEOUT_S" in src and '"B": ROWPAIR_BLOCK' in src
    active = [l for l in err.splitlines() if l.startswith("[af3-torch-opt] ACTIVE ")][0]
    assert active.startswith(
        "[af3-torch-opt] ACTIVE mode=big lever_set=big "
        "levers=bf16w+trimul+triattn+transition+apb+resid_fold+attn_epi+tmpl_trimul+pwa_lnl+opm+pwa_msa+hoist+compile+sbatch+atom_window+token_agg+atom_rows+prologue+glu_proj+trimul_exact "
        "dtk=1 n_gpu=2 sharding=rowpair params="
    ), active
    assert (
        rc == 0 and "ACTIVE mode=big" in err and " n_gpu=2 sharding=rowpair " in err and "n_gpu_mismatch" not in err
    ), err[-3000:]
    done = [l for l in err.splitlines() if l.startswith("[af3-torch-opt] DONE ")][0]
    assert " n_gpu=2 sharding=rowpair " in done, done
    (templates,) = [l for l in err.splitlines() if l.startswith("[af3-torch-opt] TEMPLATES ")]
    assert templates.endswith(" form=row_born"), templates


def test_a_model_process_that_ran_another_p_is_not_active(box, monkeypatch, capsys):
    rc, err, fwd = _pred(box, monkeypatch, capsys, 2, STUB_NGPU_REPORT=1, STUB_WORLD_REPORT=1)
    assert fwd["n_gpu_received"] == 2 and fwd["n_gpu"] == 1
    assert rc == 3, (rc, err[-2000:])
    line = [l for l in err.splitlines() if l.startswith("[af3-torch-opt] NOT ACTIVE")]
    assert line and "reason=n_gpu_mismatch requested=2 active=1 world=1" in line[0], err[-3000:]
    done = [l for l in err.splitlines() if l.startswith("[af3-torch-opt] DONE ")][0]
    assert " ok=0 rc=3 " in done, done


def test_a_short_rank_census_is_not_active(box, monkeypatch, capsys):
    rc, err, fwd = _pred(box, monkeypatch, capsys, 4, STUB_WORLD_REPORT=3)
    assert rc == 3 and "reason=n_gpu_mismatch requested=4 active=4 world=3" in err, err[-3000:]


def test_p1_passes_the_assertion(box, monkeypatch, capsys):
    rc, err, fwd = _pred(box, monkeypatch, capsys, 1)
    assert rc == 0 and fwd["n_gpu"] == 1 and " n_gpu=1 sharding=none " in err and "n_gpu_mismatch" not in err
    t = [l for l in err.splitlines() if l.startswith("[af3-torch-opt] TEMPLATES ")]
    assert t and " items=1 declared=0 live=0 refused=0" in t[0] and t[0].endswith(" real=0/4 form=dense"), t
    assert " templates=0/0 " in [l for l in err.splitlines() if l.startswith("[af3-torch-opt] DONE ")][0]


def _gates():
    src = _read("opt", "af3_torch_opt", "forward.py")
    body = src[src.index("ROWPAIR_GATES = (") : src.index(")\n\n\ndef main_sharded")]
    return dict(re.findall(r'\("(\w+)", "([^"]+)"\)', body))


def test_gate_table_covers_every_kit_lever():
    gates = _gates()
    for lever in list(registry.LEVERS) + list(big.LEVER_ORDER):
        if lever in ("graph_drop",):
            continue
        assert lever in gates, f"lever {lever} has no row in forward.ROWPAIR_GATES"
    for name in (
        "trimul", "triattn", "transition", "apb", "hoist", "stepgraph", "dtk", "prev_free",
        "diff_free", "bf16w", "compile",
    ):
        assert name in gates, name
    assert all(
        v.split(":")[0] in ("replaced", "composes", "off", "skipped", "subsumed", "n/a", "bcast")
        for v in gates.values()
    ), gates


def test_gates_are_forced_in_the_model_process_source():
    fwd = _read("opt", "af3_torch_opt", "forward.py")
    fwd_impl = _read("opt", "af3_torch_opt", "forward_impl.py")
    rpx = _read("opt", "af3_torch_opt", "rowpair_xfold.py")
    gates = _gates()
    assert (
        gates["dtk"].startswith("skipped")
        and 'rep["dtk_state"] = "skipped:n_gpu>1' in fwd
        and "if a.dtk and tp is not None:" in fwd
    )
    assert (
        gates["hoist"].startswith("replaced")
        and "dh.use_hoist = False" in rpx
        and "pair_cond_rows(" in rpx
        and "PairBiasCache(" in rpx
    )
    assert gates["stepgraph"].startswith("off") and "dh.use_step_graph = False" in rpx
    body = rpx.split("def trimul_fns")[1].split("\ndef ")[0]
    assert gates["trimul"] == "replaced:rowpair_rows" and "TriMulFns(" in body and "lnl_fused" not in body
    assert (
        "RF.fused_trimul_fns(trimul_weights(mod, outgoing), stock, eps=TRIMUL_EPS)" in body
        and 'if not _kernel_on("trimul"):' in body
    )
    assert gates["triattn"].startswith("composes") and "flash_triangle_attention(" in rpx and "flash_supported(" in rpx
    assert (
        gates["apb"].startswith("composes") and "scaled_dot_product_attention(" in rpx and "apb_local_queries(" in rpx
    )
    assert gates["prev_free"].startswith("subsumed") and 'item["prev_free_mode"] = "rowpair_carry"' in fwd_impl
    # No size threshold may switch to a replicated pair tensor.
    assert not re.search(r"REPLICATE_BELOW|GATHER_BELOW|if\s+N\s*[<>]=?\s*\d{3,}", rpx)


def test_a_reduced_protocol_is_named_on_the_settings_line():
    cli_src = _read("opt", "af3_torch_opt", "cli.py")
    assert (
        'line("SETTINGS", num_recycles=a.num_recycles, num_diffusion_samples=a.num_diffusion_samples' in cli_src
        and 'rep["settings"]' in cli_src
        and "def protocol_named(" in cli_src
    )


def test_stage_boundaries_are_a_census_entry_not_a_comment():
    fwd_impl = _read("opt", "af3_torch_opt", "forward_impl.py")
    rpx = _read("opt", "af3_torch_opt", "rowpair_xfold.py")
    assert 'rpx.stage_boundary("trunk_done")' in fwd_impl and 'rpx.stage_boundary("diffusion_done")' in fwd_impl
    assert 'st["boundary_sync"] = BOUNDARY_SYNC' in rpx and 'BOUNDARY_SYNC = "barrier"' in rpx
    assert "boundary_sync=%s boundaries=%s" in fwd_impl


def test_the_f2_line_is_relayed_and_its_record_kept(box, monkeypatch, capsys):
    rc, err, fwd = _pred(box, monkeypatch, capsys, 2, STUB_ROWPAIR_F2="below_gate@2016;c=64/64@968;served@26048")
    assert rc == 0, err[-3000:]
    assert f"{report.PREFIX} LEVER name=F2.trimul_rows state=on served=26048 fallback=2984" in err
    assert (
        "lever=trimul_rows" not in err
        and "partial=none" in [l for l in err.splitlines() if l.startswith("[af3-torch-opt] DONE ")][0]
    )
    M = cli.last_run()
    assert (
        M["activation"]["trimul_rows"]["fallback_by"] == {"below_gate": 2016, "c=64/64": 968}
        and M["activation"]["trimul_rows"]["served"] == 26048
    )


def test_a_refusal_raised_inside_the_fold_fails_the_item_by_name(box, monkeypatch, capsys):
    words = (
        "RowpairRefused('F2.trimul_rows (fpf_trimul_v4): cannot run in this process — no cells row and no safe "
        "settings for cc 8.6; run the kit with `--mode off`, or opt this lever out with "
        "ROWPAIR_TRIMUL_KERNELS=torch')"
    )
    rc, err, fwd = _pred(box, monkeypatch, capsys, 2, STUB_FAIL="forward:a", STUB_FAIL_ERROR=words)
    assert rc == 1, err[-3000:]
    assert f"[af3-torch-opt] FAILED item=a seed=1 error={words}" in err
    done = [l for l in err.splitlines() if l.startswith("[af3-torch-opt] DONE ")][0]
    assert " ok=0 rc=1 " in done and "failed=a" in done, done


def test_positions_sync_is_bcast_and_recorded_in_the_cores_words():
    import pytest

    pytest.importorskip("torch")
    from af3_torch_opt import rowpair_xfold as rpx

    src = open(rpx.__file__, encoding="utf-8").read()
    assert rpx.POSITIONS_SYNC == "bcast" and '"guard"' not in src
    seen = []

    class _EV:
        @staticmethod
        def record_schedule(**kw):
            seen.append(kw)

    saved = {k: rpx.STATE.get(k) for k in ("C", "sync_recorded", "stats")}
    try:
        rpx.STATE["C"] = {"EV": _EV}
        rpx.STATE["sync_recorded"] = False
        rpx.STATE["stats"] = {**(saved["stats"] or {}), "levers": {}}
        assert rpx._positions_sync_mode() == "bcast" and rpx._positions_sync_mode() == "bcast"
        assert seen == [{"det": rpx.det_level(), "noise_sync": "bcast", "diff_noise": "bcast_rank0_state"}], seen
        assert rpx.STATE["stats"]["levers"].get("positions_sync") == "bcast"
    finally:
        for k, v in saved.items():
            if v is not None:
                rpx.STATE[k] = v
