"""Test multi-GPU `big` mode defaults and check modules for undefined global names."""

import builtins
import importlib
import symtable

import pytest

from opendde_opt import modes, tp


def test_big_tp_line_carries_no_offload_or_xl_unit():
    line = tp.register_line()
    assert line.name == modes.BIG_TP_LINE == "BIG_TP"
    assert modes.BIG_TP_LINE not in modes.BIG_OFFLOAD_STAGES and modes.BIG_TP_LINE not in modes.BIG_OFFLOAD_LINES
    assert "ODDE_OFFLOAD" not in line.exports and not any(k.startswith("ODDE_OFFLOAD") for k in line.exports)
    assert line.exports["TORCH_NCCL_AVOID_RECORD_STREAMS"] == "1" == modes.TP_EXPORTS["TORCH_NCCL_AVOID_RECORD_STREAMS"]
    assert line.exports["ROWPAIR_TRANSPOSE_INPLACE"] == "1" == modes.TP_EXPORTS["ROWPAIR_TRANSPOSE_INPLACE"]
    assert line.exports[tp.ENV_STRUCT_PAIR_DTYPE] == "bf16" and modes.TP_STRUCT_BF16_LEVER in line.levers
    assert line.exports[tp.ENV_PARK_ZINIT] == "1"
    assert line.exports[tp.ENV_PARK_ZRES] == "1"
    assert line.exports[tp.ENV_STRUCT_TRIMUL_RB] == "128"
    assert line.exports["ROWPAIR_NCCL_TIMEOUT_S"] == "600"  # Fail fast if a rank dies during a collective.
    assert not (set(line.levers) & set(modes._OFFLOAD_LEVERS)) and not (set(line.levers) & set(modes._XL_LEVERS)), (
        line.levers
    )
    assert modes.TP_LEVER in line.levers and "no_dit_hoist" in line.levers and "sample_chunk" in line.levers
    assert line.path_order == modes.KIT_PATH_ORDER
    assert line.tier == "tier2"


def test_a_pair_stack_call_shape_the_adapter_does_not_shard_REFUSES_by_default(monkeypatch):
    from opt_core.mem.rowpair import RowpairRefused

    monkeypatch.delenv(tp.ENV_ALLOW_UNSHARDED, raising=False)
    before = tp.STATS["unsharded"]
    with pytest.raises(RowpairRefused, match=tp.ENV_ALLOW_UNSHARDED):
        tp._note_unsharded("pair tensor (2, 8, 8, 4): a leading batch > 1")
    assert tp.STATS["unsharded"] == before
    monkeypatch.setenv(tp.ENV_ALLOW_UNSHARDED, "1")
    tp._note_unsharded("pair tensor (2, 8, 8, 4): a leading batch > 1")
    assert tp.STATS["unsharded"] == before + 1
    tp.STATS["unsharded"] = before
    tp.STATS["unsharded_reasons"].clear()


def test_adapter_gates_default_to_the_sharded_statement(monkeypatch):
    for k in (tp.ENV_MSA_TRANS_SHARD, tp.ENV_CONF_FINISH, tp.ENV_ALLOW_UNSHARDED):
        monkeypatch.delenv(k, raising=False)
    assert tp._msa_trans_shard() is True
    monkeypatch.delenv("ODDE_SERVED_DETERMINISTIC", raising=False)
    assert tp._noise_sync() == "bcast"
    monkeypatch.setenv("ODDE_SERVED_DETERMINISTIC", "1")
    assert tp._noise_sync() == "guard"
    monkeypatch.delenv("ODDE_SERVED_DETERMINISTIC", raising=False)
    assert tp._m_layout() == "token_sharded"
    monkeypatch.setenv(tp.ENV_MSA_M_LAYOUT, "replicated")
    assert tp._m_layout() == "replicated"
    monkeypatch.delenv(tp.ENV_MSA_M_LAYOUT)
    assert tp._conf_finish() == "exact"
    monkeypatch.setenv(tp.ENV_MSA_TRANS_SHARD, "2")
    from opt_core.mem.rowpair import RowpairRefused

    with pytest.raises(RowpairRefused, match=tp.ENV_MSA_TRANS_SHARD):
        tp._msa_trans_shard()
    monkeypatch.setenv(tp.ENV_CONF_FINISH, "allgather")
    with pytest.raises(RowpairRefused, match=tp.ENV_CONF_FINISH):
        tp._conf_finish()
    monkeypatch.setenv(tp.ENV_STRUCT_PAIR_DTYPE, "fp16")
    with pytest.raises(RowpairRefused, match=tp.ENV_STRUCT_PAIR_DTYPE):
        tp._struct_pair_dtype()
    monkeypatch.delenv(tp.ENV_STRUCT_PAIR_DTYPE)
    assert tp._struct_pair_dtype() == "fp32"


def test_gate_names_are_grep_able_module_constants():
    assert (
        tp.ENV_ALLOW_UNSHARDED, tp.ENV_MSA_TRANS_SHARD, tp.ENV_CONF_FINISH, tp.ENV_CONF_ROWS, tp.ENV_PWA_SCHUNK,
        tp.ENV_RING_ROWS, tp.ENV_ATTN_ROWS, tp.ENV_LAYOUT_B, tp.ENV_MSA_M_LAYOUT, tp.ENV_NOISE_SYNC,
    ) == (
        "ROWPAIR_ALLOW_UNSHARDED", "ROWPAIR_MSA_TRANS_SHARD", "ROWPAIR_CONF_FINISH", "ROWPAIR_CONF_ROWS",
        "ROWPAIR_PWA_SCHUNK", "ROWPAIR_HOSTGATHER_ROWS", "ROWPAIR_ATTN_ROWS", "ROWPAIR_LAYOUT_B",
        "ROWPAIR_MSA_M_LAYOUT", "ROWPAIR_DIFF_NOISE_SYNC",
    )


def test_kit_schedule_census_carries_every_word(monkeypatch):
    from opt_core.mem.rowpair import dist as _dist

    for k in (
        tp.ENV_LAYOUT_B, tp.ENV_PWA_SCHUNK, tp.ENV_RING_ROWS, tp.ENV_CONF_ROWS, tp.ENV_NOISE_SYNC, tp.ENV_MSA_M_LAYOUT,
        tp.ENV_MSA_TRANS_SHARD, tp.ENV_CONF_FINISH,
    ):
        monkeypatch.delenv(k, raising=False)
    lay = _dist.Layout.auto(256, 2, 0, lever=tp.LEVER)
    tp._record_schedule(lay)
    got = tp.STATS["schedule"]
    assert tuple(got) == tp.KIT_SCHEDULE_KEYS, sorted(set(tp.KIT_SCHEDULE_KEYS) ^ set(got))
    for k in (
        "layout_B", "layout_B_source", "pwa_schunk", "pwa_schunk_source", "hostgather_rows",
        "hostgather_rows_source", "conf_rows", "conf_rows_source", "msa_m", "msa_transition", "conf_logits",
        "diff_noise", "contact_probs", "struct_stage", "dit_queries", "atom_band", "trunk_init", "input_feats",
        "inputs", "diffz", "struct_pair_dtype", "zinit", "recycle", "template", "zres", "template_rows_after_trunk",
        "struct_trimul_rb", "nccl_timeout_s", "transpose_inplace",
    ):
        assert k in got, k
    assert (
        got["conf_rows"] == 128
        and got["conf_rows_source"] == "fixed"
        and got["layout_B"] == 128
        and got["diff_noise"].startswith("bcast_rank0_state")
    )


def test_struct_trimul_rb_is_explicit_and_refuses_by_name(monkeypatch):
    from opt_core.mem.rowpair import RowpairRefused

    monkeypatch.setenv(tp.ENV_STRUCT_TRIMUL_RB, "128")
    assert tp._struct_trimul_rb() == 128
    for bad in ("12x", "4", "100"):
        monkeypatch.setenv(tp.ENV_STRUCT_TRIMUL_RB, bad)
        with pytest.raises(RowpairRefused, match=tp.ENV_STRUCT_TRIMUL_RB):
            tp._struct_trimul_rb()
    monkeypatch.setenv(tp.ENV_STRUCT_TRIMUL_RB, "0")
    assert tp._struct_trimul_rb() is None


def test_refiner_bind_carries_rb(monkeypatch):
    import types
    from opt_core.mem.rowpair import pairstack as _ps

    seen = {}
    monkeypatch.setattr(_ps, "bind", lambda **kw: seen.setdefault("kw", kw) or types.SimpleNamespace(**kw))
    monkeypatch.setattr(tp, "_trimul_fns", lambda m: None)
    monkeypatch.setattr(tp, "_triatt_fns", lambda *a, **k: None)
    monkeypatch.setattr(tp, "_trimul_inplace_chunk", lambda m: 64)
    monkeypatch.setattr(tp, "_attn_rows", lambda c, lay: 32)
    blk = types.SimpleNamespace(
        training=False,
        c_s=0,
        tri_mul_out=None,
        tri_mul_in=None,
        tri_att_start=None,
        tri_att_end=None,
        pair_transition=lambda x: x,
    )
    tp._pair_fns(blk, None, triangle_attention="torch", trimul_rb=128)
    assert seen["kw"]["trimul_kw"] == {"inplace_chunk": 64, "RB": 128}
    seen.clear()
    tp._pair_fns(blk, None, triangle_attention="torch")
    assert seen["kw"]["trimul_kw"] == {"inplace_chunk": 64}


MODULES = (
    "opendde_opt.tp", "opendde_opt.tp_feats", "opendde_opt.tp_struct", "opendde_opt.tp_diffusion", "opendde_opt.modes",
    "opendde_opt.registry", "opendde_opt.ran", "opendde_opt.report", "opendde_opt.stack", "opendde_opt.cli",
    "opendde_opt.big", "opendde_opt.settings",
)


def _implicit_global_refs(table, out):
    for child in table.get_children():
        for sym in child.get_symbols():
            if (
                sym.is_referenced()
                and sym.is_global()
                and not sym.is_declared_global()
                and not sym.is_assigned()
                and not sym.is_imported()
            ):
                out.setdefault(sym.get_name(), []).append(
                    f"{child.get_type()} {child.get_name()} (line {child.get_lineno()})"
                )
            elif sym.is_referenced() and sym.is_declared_global():
                out.setdefault(sym.get_name(), []).append(
                    f"{child.get_type()} {child.get_name()} (line {child.get_lineno()}, declared global)"
                )
        _implicit_global_refs(child, out)
    return out


@pytest.mark.parametrize("modname", MODULES)
def test_every_global_reference_resolves(modname):
    pytest.importorskip("torch")
    mod = importlib.import_module(modname)
    src = open(mod.__file__, encoding="utf-8").read()
    refs = _implicit_global_refs(symtable.symtable(src, mod.__file__, "exec"), {})
    known = set(vars(mod)) | set(dir(builtins))
    missing = {name: sites for name, sites in refs.items() if name not in known}
    assert not missing, (
        f"{modname}: names referenced in a function/class body but defined nowhere in the module: {missing}"
    )


def test_pyflakes_reports_no_undefined_name():
    api = pytest.importorskip(
        "pyflakes.api",
        reason="pyflakes is not installed on this image: the symtable scan above is the check as shipped",
    )
    from pyflakes import reporter
    import io

    bad = []
    for modname in MODULES:
        mod = importlib.import_module(modname)
        out, err = io.StringIO(), io.StringIO()
        api.checkPath(mod.__file__, reporter.Reporter(out, err))
        bad += [l for l in out.getvalue().splitlines() if "undefined name" in l]
    assert not bad, bad
