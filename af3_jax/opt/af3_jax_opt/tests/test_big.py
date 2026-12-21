"""Tests for `big` mode, which saves GPU memory."""

import ast
import os
import re

import json
import pytest

from af3_jax_opt import big, modes, registry as kit_registry, report, stack
from opt_core import modes as core_modes

WHY_040 = "needs opt_core.mem"
from .conftest import chain, render
import inspect
from af3_jax_opt import cli, inputs, modes, stack, warm
from .conftest import PKG
from af3_jax_opt import modes, report


def _mem():
    """Return (registry, compose, big_launch, big_levers), or skip if `opt_core.mem` is missing."""
    registry = pytest.importorskip("opt_core.mem.registry", reason=WHY_040)
    compose = pytest.importorskip("opt_core.mem.compose", reason=WHY_040)
    from af3_jax_opt import big_launch, big_levers

    return registry, compose, big_launch, big_levers


HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
STOCK_NET = os.path.join(PKG, "..", "..", "stock", "src", "src", "alphafold3", "model", "network")
STOCK_DH = os.path.join(STOCK_NET, "diffusion_head.py")
HOIST = os.path.join(PKG, "..", "forward", "flashpairformer", "af3_flashpairformer", "diffusion_hoist.py")
LINE = ("samples_per_pass", "transition_shard", "cond_shard", "logits_shard", "trimul_chunk")
OK = (
    "[af3-jax-opt] ACTIVE mode=big:transition_shard,cond_shard,trimul_chunk base=fast drop=none exact=measured "
    "refused=none off=samples_per_pass,logits_shard on=none allocator=none line=big n_gpu=1"
)
CENSUS = (
    "[af3-jax-opt] BIG census units=1 applied=transition_shard,cond_shard,trimul_chunk refused=none "
    "traced=samples_per_pass=1,transition_shard=1,cond_shard=2,logits_shard=1,trimul_chunk=2 verdict=ok n_gpu=1"
)
LEVERS = "[af3-jax-opt] LEVERS active=L-ATTNCFG+L-GLUT af3_pallas_levers.py=x script=run_alphafold_fast.py sha256=y"
L1 = (
    "Featurisation prefetch enabled: 3 worker process(es), 4 item(s) ahead.\n"
    "Output writer enabled: result extraction and output writing run on one writer thread behind the next fold job."
)
SERVED_OFF = (
    "[af3-jax-opt] SERVED trimul fused=0 fallback=0 triatt fused=0 fallback=0 fallback_shapes=none hoist=off "
    "tiles=own:9.0 cc=9.0 dattn=10 dattn_sites=diffusion:2,pairformer_single:8 ttr=off ttr_routed=0 "
    "ttr_fallback=none sbf16=16 sbf16_sites=atom:12,token:4 txla=24 txla_rows=cuda_sm90a:20,k2b_aot:4 "
    "txla_aside=none atomattn=7 atomattn_sites=diffusion_decoder:3,diffusion_encoder:3,evoformer_encoder:1 "
    "atomattn_fallback=none hlog=2 hlog_dtype=float32 cshare=2 achoist=2 achoist_sites=enc:2,dec:2,passed:2 "
    "achoist_aside=none tcd=24 tcd_rows=cd_trimul:24 tcd_aside=none tcd_word=fast "
    "tcd_uncovered=af3_tmpl_c64_ch64_incoming:2 tcd_word=fast tcd_uncovered=af3_tmpl_c64_ch64_incoming:2 "
    "tcd_uncovered=af3_tmpl_c64_ch64_incoming:2" + "\n"
    "[af3-jax-opt] LNP served=150 word=fast rows=cd_ln:62,xla:88 units=msa:88,pair:58,tmpl:4 "
    "routed=adaptive:40,axis:2,channels:12 aside=none uncovered=none"
)
SERVED_ON = SERVED_OFF.replace("trimul fused=0", "trimul fused=48")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("AF3_JAX_"):
            monkeypatch.delenv(k, raising=False)


def test_gate_refuses_by_name_below_core_040(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "opt_core.mem.registry", None)  # Makes importing the module raise ImportError.
    why = big.gate()
    assert why and why.startswith("big: core_missing:opt_core.mem.registry") and "Reinstall opt_core" in why, why
    with pytest.raises(modes.UnsupportedMode):
        modes.resolve("big")
    assert (
        modes.resolve("exact")["levers"] == modes.KIT_MODES["exact"]["levers"]
        and modes.resolve("fast")["cache_class"] == "__fast"
    )


def test_modes_literal_carries_big_as_the_one_memory_mode():
    _, _, big_launch, big_levers = _mem()
    src = open(os.path.join(PKG, "modes.py"), encoding="utf-8").read()
    m = re.search(r"(?m)^MODES = \((.*)\)$", src)
    assert m, "MODES is a literal tuple statement"
    literal = tuple(x.strip().strip('"') for x in m.group(1).split(",") if x.strip())
    assert (
        literal == modes.MODES == ("off", "exact", "fast", "big")
        and modes.BIG == big.MODE == "big"
        and modes.DEFAULT_MODE != modes.BIG
    )
    assert (
        modes.BIG_LINES == {"big": "fast"}
        and big.LINE == "big"
        and set(big_launch.INSTALL) == set(modes.BIG_LINES) == set(big_levers.LINE_LEVERS)
    )
    for m_ in modes.MODES:
        assert isinstance(modes.KIT_MODES[m_]["kits"], tuple) and isinstance(modes.KIT_MODES[m_]["levers"], list)
    assert (
        modes.KIT_MODES["big"]["launcher"] == "big"
        and modes.KIT_MODES["big"]["cache_class"] == "__big"
        and set(modes.KIT_MODES["big"]["kits"]) == {"fast_inference", "pallas", "fpf"}
    )


def test_compose_big_validates_the_literal():
    registry, compose, big_launch, big_levers = _mem()
    table = core_modes.ModeTable(modes=tuple(m for m in modes.MODES if m != "big"), default=modes.DEFAULT_MODE)
    new, bl = compose.compose_big(table, modes.BIG_BASE, big.levers(), name="big")
    assert new.modes == modes.MODES and bl.base == "fast" and bl.levers == big.levers() == LINE


def test_lever_ids_agree_across_the_tables():
    registry, compose, big_launch, big_levers = _mem()
    assert big_levers.LINE == big.levers() == LINE
    assert (
        tuple(x.lower() for x in modes.KIT_MODES["big"]["levers"])
        == tuple(l for l in LINE if l.upper() not in modes.BIG_NOT_COMPOSED)
        == ("transition_shard", "cond_shard", "trimul_chunk")
    )
    assert set(modes.BIG_NOT_COMPOSED) == {"SAMPLES_PER_PASS", "LOGITS_SHARD"} and modes.BIG_NGPU_LEVERS == []
    assert (
        not hasattr(big, "FLAG_PREFIX")
        and not hasattr(stack, "FLAG_PREFIX")
        and not hasattr(big, "RECORD_NAME")
        and not hasattr(big_launch, "RECORD_NAME")
    )
    assert (
        modes.OFF_ARG == big_launch.OFF_ARG
        and not hasattr(modes, "ALLOW_PARTIAL_ARG")
        and not hasattr(big_launch, "ALLOW_PARTIAL_ARG")
    )
    for lv in modes.KIT_MODES["big"]["levers"]:
        row = kit_registry.LEVERS[lv]
        assert (
            row["kind"] in modes.GRAPH_KINDS
            and row["impl"] == "jax"
            and row["switch"].startswith("--mode big")
            and "BIG" not in row["switch"]
            and modes.INPROCESS_MODULES[lv] == "big_levers.py"
        )
        report._core.strategy_form(row["strategy"])
    assert set(modes.BIG_DISENGAGED) < set(modes.KIT_MODES["fast"]["levers"]) and set(modes.BIG_FALLBACK) < set(
        modes.KIT_MODES["exact"]["levers"]
    )
    assert modes.base_levers_of("big") == [
        "FIX1", "DATTN", "TRIATT_XLA", "SAMPLER_BF16", "ATOM_ATTN", "LNP", "GLUT", "ATTNCFG",
    ] and modes.fpf_env_disengaged() == {"AF3_FLASHPAIRFORMER": "off", "AF3_DIFFUSION_HOIST": "0"}


def test_resolution_is_the_one_composition_on_the_fast_base():
    registry, compose, big_launch, big_levers = _mem()
    res = modes.resolve("big", "/c")
    assert (
        res["base"] == "fast"
        and res["cache_class"].startswith("__big-big-")
        and res["cache_class"] == modes.cache_class_of("big") == "__big" + big.cache_suffix()
    )
    assert (
        res["levers"]
        == [
            "FIX1", "DATTN", "TRIATT_XLA", "SAMPLER_BF16", "ATOM_ATTN", "LNP", "GLUT", "ATTNCFG", "TRANSITION_SHARD",
            "COND_SHARD", "TRIMUL_CHUNK", "L1", "WRITER",
        ]
        == modes.levers_of("big")
    )
    assert (
        res["row_levers"] == ["L1", "WRITER"]
        and res["script"] == modes.FAST_SCRIPT
        and set(res["disengaged"]) == set(modes.BIG_DISENGAGED) | set(modes.BIG_DISENGAGED_AT_EDGE)
    )
    sized = modes.resolve("big", "/c", region="reach", size={"n_padded": 4096, "n_gpu": 1})
    assert sized["levers"] == [
        "FIX1", "FPF_TRIATT", "TTR", "DATTN", "TRIATT_XLA", "SAMPLER_BF16", "ATOM_ATTN", "COND_SHARE", "LNP", "GLUT",
        "TRANSITION_SHARD", "COND_SHARD", "TRIMUL_CHUNK", "L1", "WRITER",
    ]
    assert (
        set(sized["disengaged"]) == set(modes.BIG_DISENGAGED)
        and sized["env"]["AF3_FLASHPAIRFORMER"] == "triatt"
        and sized["env"]["AF3_DIFFUSION_HOIST"] == "0"
        and sized["env"]["AF3_JAX_TTR"] == "big"
        and "AF3P_ATTN_CFG" not in sized["env"]
        and sized["env"]["AF3P_GLU_T"] == "1"
    )
    for size in ({"n_padded": 6144, "n_gpu": 1}, {"n_padded": 2048, "n_gpu": 2}, None):
        assert modes.resolve("big", "/c", region="reach", size=size)["levers"] == res["levers"]
    assert (
        res["env"]["AF3_FLASHPAIRFORMER"] == "off"
        and res["env"]["AF3_DIFFUSION_HOIST"] == "0"
        and set(modes.pallas_levers()).issubset(res["env"])
        and set(modes.fpf_env()) <= set(res["env"])
        and res["env"]["AF3_JAX_DATTN"] == "big"
        and "AF3_JAX_TTR" not in res["env"]
    )
    assert [os.path.basename(x) for x in res["launcher"]][0] == modes.BIG_LAUNCHER == big.LAUNCHER and res["launcher"][
        4:
    ] == ["--line", "big", "--base", "fast", modes.OFF_ARG, "samples_per_pass,logits_shard"]
    assert (
        os.path.isfile(res["launcher"][0])
        and os.path.isfile(os.path.join(res["launcher"][1], "opt_core", "mem", "registry.py"))
        and os.path.isfile(res["launcher"][3])
    )
    assert big_launch.parse_argv(res["launcher"] + ["/x/run_alphafold_fast.py", "--json_path=a"])[3:] == (
        "big",
        "fast",
        ("samples_per_pass", "logits_shard"),
        "/x/run_alphafold_fast.py",
        ["--json_path=a"],
    )
    for mode in ("exact", "fast"):
        assert (
            modes.levers_of(mode) == modes.KIT_MODES[mode]["levers"]
            and modes.cache_class_of(mode) == modes.KIT_MODES[mode]["cache_class"]
        )
        assert (
            modes.resolve(mode)["base"] is None
            and modes.resolve(mode)["disengaged"] == {}
            and not any("BIG" in k for k in modes.resolve(mode)["env"])
        )


def test_the_mode_has_one_lever_set_and_no_caller_switch():
    registry, compose, big_launch, big_levers = _mem()
    sel = big.selection()
    assert (
        sel["levers"] == LINE
        and sel["off"] == sel["on"] == ()
        and sel["flags"] == {}
        and sel["refusals"] == []
        and sel["allow_partial"] is False
        and sel["line"] == "big"
    )
    assert (
        "environ" not in inspect.signature(big.selection).parameters
        and "environ" not in inspect.signature(big.cache_suffix).parameters
    )
    assert (
        "environ" not in inspect.signature(modes.levers_of).parameters
        and "environ" not in inspect.signature(modes.cache_class_of).parameters
        and not hasattr(big, "flags_env")
    )
    assert (
        re.fullmatch(r"-big-[0-9a-f]{8}", big.cache_suffix())
        and modes.cache_class_of("big") == "__big" + big.cache_suffix()
    )
    recorded = set(
        re.findall(
            r"__big(-big-[0-9a-f]{8})", open(os.path.join(PKG, "tests", "printed_lines.json"), encoding="utf-8").read()
        )
    )
    assert recorded == {big.cache_suffix()}
    assert (
        {
            **modes.mode_env("big"),
            "AF3_JAX_DATTN": "big",
            "AF3_JAX_TRIATT_XLA": "big",
            **modes.TREE_LEVER_ENV["SAMPLER_BF16"],
            **modes.TREE_LEVER_ENV["ATOM_ATTN"],
            "AF3_JAX_LNP": "big",
        }
        == modes.resolve("big")["env"]
        == modes.lever_env("big", modes.levers_of("big"))
    )
    assert not any("BIG" in k for k in modes.resolve("big", "/c")["env"]) and modes.resolve("big", "/c")["launcher"][
        -2:
    ] == [modes.OFF_ARG, "samples_per_pass,logits_shard"]


def _switch_name(which: str) -> str:
    """Return an undeclared `BIG_` environment variable name for the given case."""
    pre = stack.ENV_PREFIX + "BIG_"
    return {
        "lever": pre + "COND_SHARD",
        "setting": pre + "TRANSITION_SHARD_ROWS",
        "line": pre + "LINE",
        "allow_partial": pre + "ALLOW_PARTIAL",
        "bogus": pre + "BOGUS",
    }[which]


@pytest.mark.parametrize(
    "which,value", [("lever", "0"), ("setting", "128"), ("line", "big"), ("allow_partial", "1"), ("bogus", "1")]
)
def test_a_callers_memory_lever_name_is_an_undeclared_variable(box, capsys, monkeypatch, which, value):
    name = _switch_name(which)
    assert (
        name.startswith(stack.ENV_PREFIX)
        and stack.undeclared_env({name: value}) == [name]
        and name not in stack.DECLARED_ENV
    )
    monkeypatch.setenv(name, value)
    inp = box.input_json("envname", seeds=(1,))
    out = os.path.join(box.root, "o_envname")
    for argv in (
        ["check", "--variant", "p2", "--mode", "big", "--n_est", "4000"],
        ["pred", "--variant", "p2", "--mode", "big", "--n_est", "4000", "--json_path", inp, "--output_dir", out],
        ["pred", "--variant", "p2", "--mode", "big", "--n_gpu", "2", "--json_path", inp, "--output_dir", out],
    ):
        stack._REPORT = None
        stack._LAUNCHED.clear()
        rc, txt = _run_ngpu(argv, capsys)
        assert rc == 3 and "NOT ACTIVE" in txt and "unknown environment variable" in txt and name in txt, (
            argv,
            rc,
            txt,
        )
    assert not os.path.exists(out) and not os.path.exists(box.record)


def test_active_and_census_lines_parse_in_the_core_grammar():
    registry, compose, big_launch, big_levers = _mem()
    a = big.parse_active(OK)
    assert (
        a["levers"] == tuple(l for l in LINE if l.upper() not in modes.BIG_NOT_COMPOSED)
        and a["off"] == "samples_per_pass,logits_shard"
        and a["base"] == "fast"
        and a["line"] == "big"
        and a["refused"] == "none"
        and a["drop"] == "none"
        and a["n_gpu"] == "1"
    )
    c = big.parse_census(CENSUS)
    assert (
        c["applied"] == tuple(l for l in LINE if l.upper() not in modes.BIG_NOT_COMPOSED)
        and c["refused"] == ()
        and c["verdict"] == "ok"
        and c["traced"]["cond_shard"] == 2
    )
    assert big.parse_active("[af3-jax-opt] ACTIVE mode=big variant=p2 script=run_alphafold_fast.py") is None
    assert all(modes.is_evidence_line(x) for x in (OK, CENSUS, LEVERS)) and not modes.is_evidence_line(
        "I0902 some model log line"
    )
    from opt_core.mem import record as core_record

    sel = registry.selection(LINE)
    rec = core_record.AppliedRecord.from_selection(sel, prefix=big.PREFIX, base="fast")
    parsed = big.parse_active(rec.active_line("af3-jax-opt", line="big", n_gpu=1))
    assert (
        parsed is not None
        and parsed["levers"] == ()
        and parsed["base"] == "fast"
        and parsed["line"] == "big"
        and parsed["refused"] == "none"
    )


def test_evidence_composes_the_launcher_lines_with_the_base():
    registry, compose, big_launch, big_levers = _mem()
    assert big.lever_evidence([OK, CENSUS])["ok"]
    ev = modes.lever_evidence("big", [OK, CENSUS, LEVERS, L1, SERVED_OFF])
    assert ev["ok"] and ev["reason"] is None and [d["state"] for d in ev["per_lever"].values()] == ["on"] * 13
    assert (
        ev["per_lever"]["TRIMUL_CHUNK"]["evidence"] == "applied traced=2"
        and ev["per_lever"]["GLUT"]["state"] == "on"
        and ev["per_lever"]["DATTN"]["evidence"] == "dattn=10 sites=diffusion:2,pairformer_single:8"
    )
    nod = modes.lever_evidence("big", [OK, CENSUS, LEVERS, L1, SERVED_OFF.replace("dattn=10", "dattn=off")])
    assert (
        not nod["ok"]
        and "DATTN not traced: dattn=off" in nod["reason"]
        and nod["per_lever"]["DATTN"]["state"] == "skipped"
    )
    lines = report.lever_lines("big", ev["per_lever"])
    assert len(lines) == 13 and all(ln.startswith("[af3-jax-opt] LEVER name=") for ln in lines)
    assert sum("name=F7.chunked_eval state=on impl=jax origin=kit" in ln for ln in lines) == 3 and any(
        "lever=TRIMUL_CHUNK mode=big" in ln for ln in lines
    )
    assert (
        not modes.lever_evidence("big", [OK, CENSUS, LEVERS, L1])["ok"]
        and "DATTN not traced: dattn=absent" in modes.lever_evidence("big", [OK, CENSUS, LEVERS, L1])["reason"]
    )
    NOD = ["FIX1", "GLUT", "ATTNCFG"] + [l.upper() for l in LINE] + ["L1"]
    assert modes.lever_evidence("big", [OK, CENSUS, LEVERS, L1], NOD)["ok"]
    assert not modes.lever_evidence("big", [OK, CENSUS, L1])["ok"]
    no_census = modes.lever_evidence("big", [OK, LEVERS, L1])
    assert (
        not no_census["ok"]
        and "no BIG census line" in no_census["reason"]
        and no_census["per_lever"]["COND_SHARD"]["state"] == "skipped"
    )
    partial = modes.lever_evidence(
        "big",
        [OK, CENSUS.replace("verdict=ok", "verdict=partial").replace("refused=none", "refused=cond_shard"), LEVERS, L1],
    )
    assert (
        not partial["ok"]
        and "census verdict=partial" in partial["reason"]
        and partial["per_lever"]["COND_SHARD"]["state"] == "skipped"
    )
    served = modes.lever_evidence("big", [OK, CENSUS, LEVERS, L1, SERVED_ON])
    assert not served["ok"] and "kernels ran that should be disabled: FPF_TRIMUL served fused=48" in served["reason"]
    assert not big.lever_evidence([OK.replace("refused=none", "refused=cond_shard"), CENSUS])["ok"]
    assert not big.lever_evidence([OK.replace("line=big", "line=fpf"), CENSUS])["ok"]
    short = OK.replace("big:transition_shard,cond_shard,trimul_chunk", "big:transition_shard")
    assert "but expected transition_shard,cond_shard,trimul_chunk" in big.lever_evidence([short, CENSUS])["reason"]
    assert big.lever_evidence(
        [short, CENSUS.replace("applied=transition_shard,cond_shard,trimul_chunk", "applied=transition_shard")],
        expected=["TRANSITION_SHARD"],
    )["ok"]
    assert not big.lever_evidence([LEVERS])["ok"] and "did not run" in big.lever_evidence([LEVERS])["reason"]
    tp_ok = (
        OK.replace("big:transition_shard,cond_shard,trimul_chunk", "big:transition_shard")
        .replace("off=samples_per_pass,logits_shard", "off=samples_per_pass,logits_shard,cond_shard,trimul_chunk")
        .replace("n_gpu=1", "n_gpu=2 sharding=rowpair")
    )
    tp_census = CENSUS.replace("applied=transition_shard,cond_shard,trimul_chunk", "applied=transition_shard")
    assert (
        big.parse_active(tp_ok)["off"] == "samples_per_pass,logits_shard,cond_shard,trimul_chunk"
        and big.lever_evidence([tp_ok, tp_census], expected=["TRANSITION_SHARD"])["ok"]
    )
    assert not big.lever_evidence([tp_ok, tp_census])["ok"]


def test_evidence_at_n_gpu_2_expects_the_one_gpu_lines_memory_levers_kept():
    registry, compose, big_launch, big_levers = _mem()
    P_ = "[af3-jax-opt]"
    res2 = modes.with_n_gpu(modes.resolve("big", "/c"), 2)
    assert [
        l
        for l in res2["levers"]
        if l in set(modes.KIT_MODES["big"]["levers"]) | set(modes.BIG_NGPU_LEVERS) | set(modes.BIG_NOT_COMPOSED)
    ] == ["TRANSITION_SHARD"]
    x2_ok = (
        OK.replace("big:transition_shard,cond_shard,trimul_chunk", "big:transition_shard")
        .replace("off=samples_per_pass,logits_shard", "off=samples_per_pass,logits_shard,cond_shard,trimul_chunk")
        .replace("n_gpu=1", "n_gpu=2 sharding=rowpair")
    )
    x2_census = CENSUS.replace("applied=transition_shard,cond_shard,trimul_chunk", "applied=transition_shard").replace(
        "n_gpu=1", "n_gpu=2"
    )
    levers1 = LEVERS.replace("L-ATTNCFG+L-GLUT", "L-ATTNCFG")
    inst = (
        f"{P_} ROWPAIR installed n_gpu=2 sites=31 heads=sharded conf=sharded diffusion=sharded "
        "schedule=gather library=ab12cd34"
    )
    fam_on = (
        f"{P_} LEVER name=rowpair state=on impl=opt_core.mem.rowpair_jax@0.4.1 origin=core n_gpu=2 sharding=rowpair "
        "xla_peak_gb_max=31.5 schedule=gather kernel=xla sites=trunk,model,heads"
    )
    x2 = [x2_ok, x2_census, levers1, L1, SERVED_OFF, inst, fam_on]
    ev = modes.lever_evidence("big", x2, res2["levers"], n_gpu=2)
    assert ev["ok"] and ev["reason"] is None, ev["reason"]
    assert (
        "SAMPLES_PER_PASS" not in ev["per_lever"]
        and ev["per_lever"]["TRANSITION_SHARD"]["state"] == "on"
        and all(d["state"] == "on" for d in ev["per_lever"].values())
    ), ev["per_lever"]
    withsp = modes.lever_evidence(
        "big",
        [
            x2_ok.replace("big:transition_shard", "big:samples_per_pass,transition_shard"),
            x2_census.replace("applied=transition_shard", "applied=samples_per_pass,transition_shard"),
            levers1,
            L1,
            SERVED_OFF,
            inst,
            fam_on,
        ],
        res2["levers"],
        n_gpu=2,
    )
    assert (
        not withsp["ok"]
        and withsp["reason"] == "levers active=samples_per_pass,transition_shard, but expected transition_shard"
    )
    nokept = modes.lever_evidence(
        "big",
        [x2_ok.replace("big:transition_shard", "big:"), x2_census, levers1, L1, SERVED_OFF, inst, fam_on],
        res2["levers"],
        n_gpu=2,
    )
    assert not nokept["ok"]
    ev1 = modes.lever_evidence("big", [OK, CENSUS, LEVERS, L1, SERVED_OFF])
    assert ev1["ok"] and "SAMPLES_PER_PASS" not in ev1["per_lever"]
    assert not modes.lever_evidence(
        "big", [x2_ok.replace("n_gpu=2 sharding=rowpair", "n_gpu=1"), x2_census, LEVERS, L1, SERVED_OFF]
    )["ok"]


def _def_params(path, qualname):
    """Return the parameter names of a module-level function or `Class.method`, or None."""
    if not os.path.isfile(path):
        return None
    src = open(path, encoding="utf-8").read()
    owner, _, meth = qualname.partition(".")
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and not meth and node.name == owner:
            return tuple(a.arg for a in node.args.args)
        if isinstance(node, ast.ClassDef) and meth and node.name == owner:
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == meth:
                    return tuple(a.arg for a in sub.args.args)
    return None


def test_transcription_bases_are_the_stock_sources():
    """Check that the source functions keep their expected signatures.

    The transcriptions (the chunked sampler, the sharded conditioning, the sharded transformer pair
    path, the row-blocked TriangleMultiplication) each hand-copy a named upstream, hoist or
    GLUT function.
    """
    assert _def_params(STOCK_DH, "sample") == ("denoising_step", "batch", "key", "config")
    assert _def_params(STOCK_DH, "DiffusionHead._conditioning") == (
        "self",
        "batch",
        "embeddings",
        "noise_level",
        "use_conditioning",
    )
    assert _def_params(HOIST, "_pair_conditioning") == ("self", "batch", "embeddings", "use_conditioning")
    assert _def_params(os.path.join(STOCK_NET, "featurization.py"), "create_relative_encoding") == (
        "seq_features",
        "max_relative_idx",
        "max_relative_chain",
    )
    assert _def_params(STOCK_DH, "no_such_function") is None
    assert _def_params(os.path.join(STOCK_NET, "diffusion_transformer.py"), "Transformer.__call__") == (
        "self",
        "act",
        "mask",
        "single_cond",
        "pair_cond",
    )
    assert _def_params(os.path.join(STOCK_NET, "modules.py"), "TriangleMultiplication.__call__") == (
        "self",
        "act",
        "mask",
    )
    assert _def_params(
        os.path.join(PKG, "..", "forward", "pallas_addon", "patches", "af3_pallas_levers.py"),
        "make_patched_trimul_class",
    ) == ("modules",)


def test_registered_levers_declare_their_contract():
    registry, compose, big_launch, big_levers = _mem()
    for name in big_levers.LINE:
        lv = registry.LEVERS[name]
        assert (
            lv.exact == "measured"
            and lv.frameworks == ("jax",)
            and lv.settings
            and lv.applies is not None
            and lv.module.endswith("big_levers")
        )
        assert set(big_levers.SETTINGS[name]) == set(lv.settings)
    assert registry.LEVERS["samples_per_pass"].family == "ckpt"
    assert big.gate() is None


def test_n_gpu_is_read_by_name():
    registry, compose, big_launch, big_levers = _mem()
    assert big_launch.ENV_N_GPU == stack.ENV_N_GPU == modes.ENV_N_GPU
    assert big_launch.n_gpu_requested({}) == 1 and big_launch.n_gpu_requested({"AF3_JAX_N_GPU": "4"}) == 4
    for bad in ("0", "-1", "two"):
        with pytest.raises(SystemExit) as e:
            big_launch.n_gpu_requested({"AF3_JAX_N_GPU": bad})
        assert "AF3_JAX_N_GPU" in str(e.value.code) and "must be a whole number, 1 or more" in str(e.value.code)
    res2 = modes.with_n_gpu(modes.resolve("big", "/c"), 2)
    memory = [l for l in res2["levers"] if l in modes.KIT_MODES["big"]["levers"]]
    assert "SAMPLES_PER_PASS" not in res2["levers"] and modes.BIG_NGPU_LEVERS == []
    assert (
        memory == ["TRANSITION_SHARD"]
        and res2["launcher"][-2:] == [modes.OFF_ARG, "samples_per_pass,logits_shard,cond_shard,trimul_chunk"]
        and res2["launcher"][:-2] == modes.resolve("big", "/c")["launcher"][:-2]
    )
    assert not any("BIG" in k for k in res2["env"]) and not hasattr(
        __import__("af3_jax_opt._autoload", fromlist=["_"]), "PROTOCOL_ENV"
    )


def test_the_launchers_argv_selection_is_the_line_minus_off(box, capsys):
    registry, compose, big_launch, big_levers = _mem()
    pre = modes.resolve("big", "/c")["launcher"]
    script, flags = (
        os.path.join(box.root, "repo", "run_alphafold_fast.py"),
        ["--json_path=/x/a.json", "--output_dir=/x/o"],
    )
    got = big_launch.parse_argv(pre + [script] + flags)
    assert got[3:7] == ("big", "fast", ("samples_per_pass", "logits_shard"), script) and got[7] == flags
    x2 = modes.with_n_gpu(modes.resolve("big", "/c"), 2)["launcher"]
    got = big_launch.parse_argv(x2 + [script] + flags)
    assert got[5:7] == (("samples_per_pass", "logits_shard", "cond_shard", "trimul_chunk"), script) and got[7] == flags
    core = pre[:-2]
    for bad in (
        core + ["--off"],
        core + [modes.OFF_ARG, "cond_shard"],
        core[:-2] + [script],
        core + ["--allow-partial", script],
    ):
        with pytest.raises(SystemExit):
            big_launch.parse_argv(bad)
    with pytest.raises(SystemExit) as e:
        big_launch.lever_switches(("nonesuch",), registry)
    assert "unknown optimization in --off: nonesuch" in str(e.value.code) and "(valid names: " in str(e.value.code)
    off = got[5]
    switches = big_launch.lever_switches(off, registry)
    assert switches == {n: False for n in off} and big_launch.lever_switches((), registry) == {}
    sel = registry.selection(big_levers.LINE, switches=switches)
    assert (
        tuple(sel.levers) == tuple(l for l in big_levers.LINE if l not in off) == ("transition_shard",)
        and tuple(sel.off_by_flag) == off
    )
    assert tuple(sel.on_by_flag) == () and not sel.refusals and sel.allow_partial is False
    with pytest.raises(TypeError):
        registry.selection(big_levers.LINE, big.PREFIX, switches)
    one = registry.selection(big_levers.LINE)
    assert tuple(one.levers) == big_levers.LINE == big.selection()["levers"] and tuple(one.off_by_flag) == ()
    inp = box.input_json("apz", seeds=(1,))
    out = os.path.join(box.root, "o_apz")
    rc, txt = _run_ngpu(["pred", "--variant", "p2", "--mode", "fast", "--json_path", inp, "--output_dir", out], capsys)
    rec = box.stub_record()
    assert (
        rec["launcher"] == "fpf_launch.py"
        and rec["argv"][1].endswith(modes.FPF_LAUNCHER)
        and "--allow-partial" not in rec["argv"]
        and not any("PARTIAL" in k for k in rec["env"] if k.startswith("AF3"))
    )


def test_activation_gates_and_records_the_lever_set(box):
    _mem()
    rep = stack.check("big", "p2")
    assert (
        rep["mode"] == "big"
        and rep["big"]["base"] == "fast"
        and rep["big"]["levers"] == LINE
        and rep["big"]["off"] == ()
        and rep["cache_class"] == "__big" + big.cache_suffix()
    )
    assert rep["levers"] == modes.levers_of("big") and rep["launcher"] == ["big_launch.py"]
    assert stack.check("exact", "p2")["reason"] is None or "BIG" not in str(stack.check("exact", "p2")["reason"])


def test_region_rule_is_decided_up_front(monkeypatch):
    """Check the rule that picks `big` mode's region."""
    monkeypatch.setattr(modes, "card_compute_cap", lambda: 9.0)
    tile, n_star = modes.kernel_tile(), modes.BIG_N_STAR
    assert (
        n_star % tile == 0
        and n_star == 1408
        and modes.n_star_for_card(81559) == 1408
        and modes.n_star_for_card(40536) == 1408
        and modes.n_star_for_card(None) == 1408
    )
    r = modes.big_region(400)
    assert (r["region"], r["n_padded"], r["n_star"]) == (
        "fast",
        448,
        n_star,
    ) and "about 448 tokens with padding, and memory saving starts above 1408" in r["rule"]
    assert modes.big_region(n_star)["region"] == "fast" and modes.big_region(n_star - 63)["n_padded"] == n_star
    assert (
        modes.big_region(n_star + 1)["region"] == "reach" and modes.big_region(n_star + 1)["n_padded"] == n_star + tile
    )
    assert modes.big_region(400, n_gpu=2)["region"] == "reach" and "n_gpu=2" in modes.big_region(400, n_gpu=2)["rule"]
    assert modes.big_region(None)["region"] == "reach" and "size is unknown" in modes.big_region(None)["rule"]
    assert (
        modes.effective_mode("big", "fast") == "fast"
        and modes.effective_mode("big", "reach") == "big"
        and modes.effective_mode("exact", "fast") == "exact"
    )
    note = modes.region_note(modes.big_region(400))
    assert note.startswith(
        "BIG NOTE region=fast n_est=400 n_star=1408: running like mode fast, because the input is small (about 448 "
        "tokens with padding, and memory saving starts above 1408). These memory optimizations are off: "
        "transition_shard,cond_shard,trimul_chunk."
    ) and " " not in note.split(":")[0].split("NOTE ")[1].replace(" n_est", "").replace(" n_star", "")
    assert (
        modes.region_note(modes.big_region(4000)).startswith(
            "BIG NOTE region=reach n_est=4000 n_star=1408: saving GPU memory"
        )
        and "are off: ATOM_COND_HOIST,FPF_HOIST,FPF_TRIMUL,HOIST_LOGITS,TRIMUL_CD."
        in modes.region_note(modes.big_region(4000))
        and "FPF_TRIATT+TTR are kept on" in modes.region_note(modes.big_region(4000))
    )
    assert (
        "are off: ATOM_COND_HOIST,COND_SHARE,FPF_HOIST,FPF_TRIATT,FPF_TRIMUL,HOIST_LOGITS,TRIMUL_CD,TTR."
        in modes.region_note(modes.big_region(6000))
        and "kept" not in modes.region_note(modes.big_region(None))
    )


def test_region_fast_is_the_fast_line_lever_for_lever(box):
    _mem()
    f, bf, br = (
        modes.resolve("fast", "/c"),
        modes.resolve("big", "/c", region="fast"),
        modes.resolve("big", "/c", region="reach"),
    )
    assert {k: v for k, v in bf.items() if k not in ("mode", "base", "disengaged", "region", "env")} == {
        k: v for k, v in f.items() if k not in ("mode", "base", "disengaged", "region", "env")
    }
    words = set(modes.TIER_WORD_SWITCHES.values())
    assert bf["env"] == f["env"] and all(f["env"][w] in ("fast", "1") for w in words if w in f["env"])
    assert (bf["mode"], bf["base"], bf["region"], bf["disengaged"]) == ("big", "fast", "fast", {}) and bf["launcher"][
        0
    ].endswith("fpf_launch.py")
    assert (
        br == modes.resolve("big", "/c")
        and br["region"] == "reach"
        and br["launcher"][0].endswith("big_launch.py")
        and set(modes.BIG_DISENGAGED) == {"FPF_TRIMUL", "FPF_HOIST", "HOIST_LOGITS", "ATOM_COND_HOIST", "TRIMUL_CD"}
        and set(modes.BIG_DISENGAGED_AT_EDGE) == {"FPF_TRIATT", "TTR", "COND_SHARE"}
    )
    dis = set(modes.big_disengaged(None))
    assert not dis & set(br["levers"]) and dis <= set(bf["levers"])
    assert modes.cache_class_of("big", region="fast") == modes.KIT_MODES["fast"][
        "cache_class"
    ] == "__fast" and modes.cache_class_of("big").startswith("__big-big-")
    assert (
        [t for t in bf["flags"] if t.startswith("--buckets=")]
        == [t for t in br["flags"] if t.startswith("--buckets=")]
        == modes.pad_flags("fast")
    )
    served = (
        "[af3-jax-opt] SERVED trimul fused=3 fallback=0 triatt fused=2 fallback=0 fallback_shapes=none hoist=1 "
        "tiles=own:9.0 cc=9.0 dattn=5 dattn_sites=diffusion:5 ttr=3 ttr_routed=1 ttr_fallback=none sbf16=16 "
        "sbf16_sites=atom:12,token:4 txla=24 txla_rows=cuda_sm90a:20,k2b_aot:4 txla_aside=none atomattn=7 "
        "atomattn_sites=diffusion_decoder:3,diffusion_encoder:3,evoformer_encoder:1 atomattn_fallback=none hlog=2 "
        "hlog_dtype=float32 cshare=2 achoist=2 achoist_sites=enc:2,dec:2,passed:2 achoist_aside=none tcd=24 "
        "tcd_rows=cd_trimul:24 tcd_aside=none tcd_word=fast tcd_uncovered=af3_tmpl_c64_ch64_incoming:2 tcd_word=fast "
        "tcd_uncovered=af3_tmpl_c64_ch64_incoming:2 tcd_uncovered=af3_tmpl_c64_ch64_incoming:2" + "\n"
        "[af3-jax-opt] LNP served=150 word=fast rows=cd_ln:62,xla:88 units=msa:88,pair:58,tmpl:4 "
        "routed=adaptive:40,axis:2,channels:12 aside=none uncovered=none"
    )
    inst = (
        "af3_flashpairformer: mode=both (TriangleMultiplication=FlashTriangleMultiplication, "
        "GridSelfAttention=FlashGridSelfAttention), jax 0.10.2 backend gpu"
    )
    L1 = (
        "Featurisation prefetch enabled: 3 worker process(es), 4 item(s) ahead.\n"
        "Output writer enabled: result extraction and output writing run on one writer thread "
        "behind the next fold job."
    )
    assert modes.lever_evidence("big", [inst, L1, served], bf["levers"], region="fast") == modes.lever_evidence(
        "fast", [inst, L1, served], f["levers"]
    )
    rep = stack.check("big", "p2", region=modes.big_region(400))
    assert (
        rep["active"]
        and rep["partial_conditions"] == ["cold_cache"]
        and rep["mode"] == "big"
        and rep["region"]["region"] == "fast"
        and rep["levers"] == f["levers"]
        and rep["launcher"] == ["fpf_launch.py"]
        and rep["cache_class"] == "__fast"
    )
    assert rep["cache_dir"] == stack.cache_dir(rep["key"], "fast") and report.activation_line(rep).endswith(
        " region=fast n_est=400 n_star=1408"
    )


def test_token_estimate_reads_the_fold_input(tmp_path):
    from af3_jax_opt import inputs
    from .conftest import ligand

    a = render(
        "a",
        [
            chain("A", "MKTAYIAKQR"),
            {"protein": {"id": ["B", "C"], "sequence": "ACDE"}},
            {"ligand": {"id": "L", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}},
            ligand("M", ["ATP", "MG"]),
        ],
    )
    (tmp_path / "a.json").write_text(json.dumps(a))
    (tmp_path / "b.json").write_text(json.dumps(render("b", [chain("A", "M" * 500)])))
    est = inputs.token_estimate(str(tmp_path / "a.json"))
    assert (
        est
        == {
            "n_est": 10 + 2 * 4 + 13 + 2 * inputs.LIGAND_CCD_TOKENS,
            "files": 1,
            "per_file": {"a.json": 231},
            "unreadable": [],
        }
        and inputs.smiles_heavy_atoms("[NH4+].[Cl-]") == 2
    )
    assert inputs.token_estimate(str(tmp_path))["n_est"] == 500 and inputs.token_estimate(str(tmp_path))["files"] == 2
    # An alphafoldserver-style list, not an AlphaFold 3 fold input.
    (tmp_path / "c.json").write_text(json.dumps([{"name": "x"}]))
    est = inputs.token_estimate(str(tmp_path))
    assert (
        est["n_est"] is None
        and est["unreadable"]
        and est["unreadable"][0].startswith("c.json:")
        and modes.big_region(est["n_est"])["region"] == "reach"
    )


def _run(argv, capsys):
    rc = cli.main(argv)
    out = capsys.readouterr()
    return rc, out.err, out.out


def _reset():
    stack._REPORT = None
    stack._LAUNCHED.clear()


def _input_dir(root: str, name: str, n_residues: int) -> str:
    """Write a directory holding one fold input with `n_residues` residues."""
    d = os.path.join(root, f"in_{name}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{name}.json"), "w") as f:
        json.dump(render(name, [chain("A", "M" * n_residues)], seeds=(1,)), f)
    return d


AT_N_STAR = modes.BIG_N_STAR - 8  # Pads to exactly `BIG_N_STAR`, the largest size in the fast region.
SIZES = [
    ("below", 400, None, "fast"),
    ("at_n_star", AT_N_STAR, None, "fast"),
    ("exactly_n_star", modes.BIG_N_STAR, None, "fast"),
    ("above", modes.BIG_N_STAR + 1, None, "reach"),
    ("large", 4000, None, "reach"),
]


def _mem_guard():
    pytest.importorskip("opt_core.mem.registry", reason="needs opt_core.mem")


@pytest.mark.parametrize("label,n_est,forced,region", SIZES, ids=[s[0] for s in SIZES])
def test_the_resolver_decides_region_program_and_class(box, label, n_est, forced, region):
    _mem_guard()
    by_flag = modes.effective_line("big", n_est=n_est)
    by_input = modes.effective_line("big", input_path=_input_dir(box.root, label, n_est))
    assert (
        by_flag["region"] == by_input["region"] == region
        and by_flag["cache_class"] == by_input["cache_class"]
        and by_flag["mode_effective"] == by_input["mode_effective"]
    )
    assert (
        by_input["record"]["estimate"]["n_est"] == n_est
        and by_input["record"]["estimate"]["files"] == 1
        and by_flag["record"]["estimate"]["given_by"] == "--n_est"
    )
    if region == "fast":
        assert (
            by_flag["cache_class"] == modes.KIT_MODES["fast"]["cache_class"] == "__fast"
            and by_flag["mode_effective"] == "fast"
        )
    else:
        assert (
            by_flag["cache_class"] == modes.cache_class_of("big")
            and re.fullmatch(r"__big-big-[0-9a-f]{8}", by_flag["cache_class"])
            and by_flag["mode_effective"] == "big"
        )
    if label == "at_n_star":
        assert by_flag["record"]["n_padded"] == modes.BIG_N_STAR
    assert modes.effective_line("big", record=by_input["record"]) == by_input


@pytest.mark.parametrize("label,n_est,forced,region", SIZES, ids=[s[0] for s in SIZES])
def test_warm_builds_the_class_pred_reads_for_the_same_input(box, capsys, label, n_est, forced, region):
    _mem_guard()
    d = _input_dir(box.root, label, n_est)
    extra = []
    rc, err, _ = _run(["warm", "--variant", "p2", "--mode", "big", "--input_dir", d, *extra], capsys)
    # The stub `big_launch.py` prints no optimization report, so `warm` exits with 3 in the `reach` region.
    assert rc == (0 if region == "fast" else 3) and " WARM " in err, err
    wline = [ln for ln in err.splitlines() if " WARM " in ln][0]
    warm_cache = re.search(r" cache=(\S+) ", wline).group(1)
    act = [ln for ln in err.splitlines() if " ACTIVE mode=big" in ln][0]
    assert (
        act.endswith(f" region={region} n_est={n_est} n_star={modes.BIG_N_STAR}")
        and err.count(f"BIG NOTE region={region} ") == 1
    )
    warm_flags = box.stub_record()["flags"]
    assert f"--cache_dir={warm_cache}" in warm_flags and f"--input_dir={d}" in warm_flags
    _reset()
    out = os.path.join(box.root, f"out_{label}")
    rc, err, _ = _run(
        ["pred", "--variant", "p2", "--mode", "big", "--input_dir", d, "--output_dir", out, *extra], capsys
    )
    assert "NOT ACTIVE" not in err and "cold_cache" not in err, err
    pact = [ln for ln in err.splitlines() if " ACTIVE mode=big" in ln][0]
    assert pact.endswith(f" region={region} n_est={n_est} n_star={modes.BIG_N_STAR}")
    assert f"--cache_dir={warm_cache}" in box.stub_record()["flags"]
    if region == "fast":
        assert rc == 0, err
        assert warm_cache == box.cache_dir("fast") and box.stub_record()["launcher"] == "fpf_launch.py"
    else:
        assert warm_cache == box.cache_dir("big") and box.stub_record()["launcher"] == "big_launch.py"
    _reset()
    rc, err, _ = _run(["check", "--variant", "p2", "--mode", "big", "--n_est", str(n_est), *extra], capsys)
    assert rc == 0 and f"cache={warm_cache} " in err and "partial=" not in err, err


def test_warm_big_with_nothing_to_size_is_refused_by_name(box, capsys):
    """Check that `warm --mode big` without a size is rejected before launching."""
    _mem_guard()
    rc, err, _ = _run(["warm", "--variant", "p2", "--mode", "big"], capsys)
    assert (
        rc == 2
        and modes.BIG_UNSIZED in err
        and "mode big needs to know the input size. Pass --json_path, --input_dir or --n_est N" in err
    ), err
    assert " ACTIVE " not in err and " WARM " not in err and not os.path.exists(box.record)
    assert (
        not os.path.isdir(os.path.join(box.cache_root, "warm_records"))
        and not os.path.isdir(box.cache_dir("big"))
        and not os.path.isdir(box.cache_dir("fast"))
    )
    with pytest.raises(modes.BigUnsized, match="needs to know the input size"):
        warm.warm("p2", mode="big")
    with pytest.raises(ValueError):
        warm.warm("p2", mode="big")
    _reset()
    rc, err, _ = _run(["warm", "--variant", "p2", "--mode", "big", "--n_est", "400", "--allow-partial"], capsys)
    assert rc == 0 and f" cache={box.cache_dir('fast')} " in err and "region=fast n_est=400" in err, err
    _reset()
    _reset()
    rc, err, _ = _run(["warm", "--variant", "p2", "--mode", "fast"], capsys)
    assert rc == 0 and f" cache={box.cache_dir('fast')} " in err and "region=" not in err


def test_the_resolver_alone_and_by_name(tmp_path):
    _mem_guard()
    assert modes.effective_line("fast") == {
        "mode": "fast",
        "mode_effective": "fast",
        "region": None,
        "record": None,
        "cache_class": "__fast",
    }
    assert (
        modes.effective_line("exact")["cache_class"] == modes.effective_line("off")["cache_class"] == ""
        and modes.effective_line("exact", require_size=True)["region"] is None
    )
    blind = modes.effective_line("big")
    assert (
        blind["region"] == "reach"
        and blind["record"]["estimate"]["unreadable"] == ["no input given"]
        and "the input size is unknown" in blind["record"]["rule"]
        and blind["mode_effective"] == "big"
    )
    with pytest.raises(modes.BigUnsized) as e:
        modes.effective_line("big", require_size=True)
    assert (
        str(e.value) == modes.BIG_UNSIZED
        and isinstance(e.value, ValueError)
        and all(w in modes.BIG_UNSIZED for w in ("--input_dir", "--n_est N"))
    )
    assert (
        modes.effective_line("big", n_gpu=2, require_size=True)["region"] == "reach"
        and "n_gpu=2" in modes.effective_line("big", n_gpu=2)["record"]["rule"]
    )
    big = _input_dir(str(tmp_path), "big", 3000)
    won = modes.effective_line("big", input_path=big, n_est=400)
    assert won["region"] == "fast" and won["record"]["estimate"] == {
        "n_est": 400,
        "files": 0,
        "per_file": {},
        "unreadable": [],
        "given_by": "--n_est",
    }
    (tmp_path / "in_big" / "list.json").write_text(json.dumps([{"name": "x"}]))
    unread = modes.effective_line("big", input_path=big, require_size=True)
    assert (
        unread["region"] == "reach" and unread["record"]["estimate"]["unreadable"] and unread["record"]["n_est"] is None
    )
    with pytest.raises(modes.UnsupportedMode, match="unknown mode"):
        modes.effective_line("huge")
    with pytest.raises(ValueError, match="a positive integer is required"):
        modes.effective_line("big", n_est=10, n_gpu="two")


def test_one_home_for_the_decision():
    """Check that the commands decide `big` mode's region only through `modes.effective_line`."""
    src = {name: open(os.path.join(PKG, name), encoding="utf-8").read() for name in ("warm.py", "cli.py", "stack.py")}
    for name, text in src.items():
        assert ".effective_line(" in text, name
        assert (
            not re.search(r"(?<![\w_])_?modes\.big_region\(", text)
            and "modes.effective_mode(" not in text
            and "_modes.effective_mode(" not in text
        ), name
        assert "token_estimate(" not in text, name
    assert "cache_class_of(" not in src["warm.py"] and "cache_class_of(" not in src["cli.py"]
    body = inspect.getsource(modes.effective_line)
    assert (
        "token_estimate(" in body
        and "big_region(" in body
        and "cache_class_of(" in body
        and "effective_mode(" in body
        and "BigUnsized" in body
    )
    assert [
        a.dest
        for a in cli.build_parser()._subparsers._group_actions[0].choices["warm"]._actions
        if a.dest in ("region", "n_est")
    ] == ["n_est"]
    for verb in ("pred", "check"):
        dests = {a.dest for a in cli.build_parser()._subparsers._group_actions[0].choices[verb]._actions}
        assert "n_est" in dests and "region" not in dests


ngpu = pytest.importorskip("opt_core.mem.ngpu", reason="needs opt_core.mem")


def test_tokens_are_the_cores_words():
    assert report.ngpu_fields(1) == "n_gpu=1 sharding=none" == ngpu.active_fields(1)
    assert report.ngpu_fields(2) == "n_gpu=2 sharding=rowpair" and report.ngpu_fields(8) == "n_gpu=8 sharding=rowpair"


def test_p1_is_the_unchanged_composition():
    for m in modes.MODES:
        res = modes.resolve(m, "/c")
        out = modes.with_n_gpu(res, 1)
        assert out["n_gpu"] == 1 and out["sharding"] == "none" and out["superseded"] == []
        assert {k: out[k] for k in res} == res


@pytest.mark.parametrize("mode", [m for m in ("off", "exact", "fast") if m in modes.MODES])
def test_p_gt_1_outside_the_memory_mode_is_refused_by_name(mode):
    with pytest.raises(ngpu.NGpuRefused) as e:
        modes.with_n_gpu(modes.resolve(mode, "/c"), 2)
    assert e.value.reason == ngpu.REFUSE_MODE == "refused: --n_gpu > 1 requires --mode big"


def _run_ngpu(argv, capsys):
    from af3_jax_opt import cli

    rc = cli.main(argv)
    o = capsys.readouterr()
    return rc, o.err + o.out


def test_pred_n_gpu_above_one_requires_mode_big(box, capsys):
    from af3_jax_opt import stack

    inp = box.input_json("ng", seeds=(1,))
    for extra in (["--mode", "exact"], ["--mode", "fast"], ["--mode", "off"], []):
        stack._REPORT = None
        stack._LAUNCHED.clear()
        out = os.path.join(box.root, "o_ng_" + (extra[1] if extra else "default"))
        rc, txt = _run_ngpu(
            ["pred", "--variant", "p2", *extra, "--n_gpu", "2", "--json_path", inp, "--output_dir", out], capsys
        )
        assert (
            rc == 3 and "NOT ACTIVE" in txt and "--n_gpu > 1 requires --mode big" in txt and ngpu.REFUSE_MODE in txt
        ), (extra, rc, txt)
        assert not os.path.exists(out) and not os.path.exists(box.record), extra


def test_activation_refuses_by_name(box, capsys):
    from af3_jax_opt import stack

    rc, txt = _run_ngpu(["check", "--variant", "p2", "--mode", "exact", "--n_gpu", "2"], capsys)
    assert rc == 3 and "NOT ACTIVE" in txt and ngpu.REFUSE_MODE in txt, txt
    stack._REPORT = None
    rc, txt = _run_ngpu(["check", "--variant", "p2", "--mode", "off"], capsys)
    assert rc == 0 and " n_gpu=1 sharding=none" in txt, txt
    stack._REPORT = None
    rc, txt2 = _run_ngpu(["check", "--variant", "p2", "--mode", "off", "--n_gpu", "1"], capsys)
    assert rc == 0 and " n_gpu=1 sharding=none" in txt2
    stack._REPORT = None
    box.warm_cache(mode="exact")
    rc, txt = _run_ngpu(["check", "--variant", "p2", "--mode", "exact"], capsys)
    assert rc == 0 and re.search(r"ACTIVE mode=exact .* n_gpu=1 sharding=none", txt), txt


@pytest.mark.skipif(
    ngpu.MEMORY_MODE not in modes.MODES, reason="the memory mode's rows are not in this tree's mode table"
)
def test_memory_mode_p2_composition_and_visible_rule(box, capsys):
    from af3_jax_opt import stack

    res = modes.with_n_gpu(modes.resolve(ngpu.MEMORY_MODE, "/c"), 2)
    assert (
        res["env"][modes.ENV_N_GPU] == "2"
        and modes.ROWPAIR in res["levers"]
        and res["cache_class"] == modes.resolve(ngpu.MEMORY_MODE, "/c")["cache_class"]
    )
    assert (
        res["launcher"][-2:]
        == [
            modes.OFF_ARG,
            ",".join(
                ["samples_per_pass", "logits_shard"]
                + [lv.lower() for lv in res["superseded"] if lv != "GLUT" and lv not in modes.TREE_LEVER_ENV]
            ),
        ]
        == [modes.OFF_ARG, "samples_per_pass,logits_shard,cond_shard,trimul_chunk"]
        and "AF3P_GLU_T" not in res["env"]
    )
    assert (
        "DATTN" in res["superseded"]
        and not any(k in res["env"] for k in modes.TREE_LEVER_ENV["DATTN"])
        and "dattn" not in res["launcher"][-1]
    )
    assert all(l not in res["levers"] for l in modes.ROWPAIR_SUPERSEDES) and set(res["superseded"]) <= set(
        modes.ROWPAIR_SUPERSEDES
    )
    stack._REPORT = None
    # The stubbed `gpu_info` reports one H100.
    rc, txt = _run_ngpu(["check", "--variant", "p2", "--mode", ngpu.MEMORY_MODE, "--n_gpu", "2"], capsys)
    assert rc == 3 and "refused: not enough visible GPUs: n_gpu=2 visible=1" in txt, txt


def test_rowpair_evidence_by_name():
    P_ = "[af3-jax-opt]"
    inst = (
        f"{P_} ROWPAIR installed n_gpu=2 sites=31 heads=sharded conf=sharded diffusion=sharded "
        "schedule=gather library=ab12cd34"
    )
    fam_on = (
        f"{P_} LEVER name=rowpair state=on impl=opt_core.mem.rowpair_jax@0.4.1 origin=core n_gpu=2 sharding=rowpair "
        "xla_peak_gb_max=31.5 schedule=gather kernel=xla sites=trunk,model,heads"
    )
    ok = modes.rowpair_evidence([inst, fam_on], 2)
    assert (
        ok["ok"] and ok["installed"] == 2 and ok["family_state"] == "on" and "heads=sharded" in ok["installed_fields"]
    )
    assert modes.rowpair_evidence([inst, fam_on], 4)["reason"] == "ROWPAIR installed n_gpu=2, but 4 GPUs were requested"
    assert modes.rowpair_evidence(
        [f"{P_} ROWPAIR refused: install: the conditioning module lacks conditioning_factory"], 2
    )["reason"].startswith("ROWPAIR refused: install:")
    assert "no 'ROWPAIR installed' line" in modes.rowpair_evidence([fam_on], 2)["reason"]
    assert "no LEVER name=rowpair line" in modes.rowpair_evidence([inst], 2)["reason"]
    bad = modes.rowpair_evidence(
        [inst, f"{P_} LEVER name=rowpair state=skipped reason=evidence_error:ValueError:x n_gpu=2 sharding=rowpair"], 2
    )
    assert not bad["ok"] and bad["reason"].startswith("ROWPAIR family line state=skipped")
    pl = modes.per_lever(
        ngpu.MEMORY_MODE if ngpu.MEMORY_MODE in modes.MODES else "fast",
        [modes.ROWPAIR],
        {"rowpair": ok},
        [inst, fam_on],
    )
    assert pl[modes.ROWPAIR]["state"] == "on" and pl[modes.ROWPAIR]["name"] == "F7.tensor_parallel"
    assert modes.per_lever("fast", [modes.ROWPAIR], {"rowpair": bad}, [])[modes.ROWPAIR] == {
        "name": "F7.tensor_parallel",
        "state": "skipped",
        "reason": bad["reason"],
        "evidence": None,
    }


def test_n_gpu_is_fail_closed_against_the_launchers_report():
    """Check that a mismatch between requested and reported n_gpu is rejected."""
    P_ = "[af3-jax-opt]"
    launcher = (
        lambda n: f"{P_} ACTIVE mode=big:samples_per_pass,transition_shard base=fast drop=none refused=none off=cond_shard "
        f"on=none allocator=none line=big n_gpu={n}" + (" sharding=rowpair" if n > 1 else "")
    )
    wrapper = (
        f"{P_} ACTIVE mode=big variant=p2 script=run_alphafold_fast.py launcher=big_launch.py n_gpu=2 sharding=rowpair"
    )
    inst = (
        f"{P_} ROWPAIR installed n_gpu=2 sites=31 heads=sharded conf=sharded diffusion=sharded "
        "schedule=gather library=ab12cd34"
    )
    assert modes.n_gpu_evidence([wrapper, launcher(2), inst], 2, True)["ok"]
    assert modes.n_gpu_evidence([wrapper, launcher(1)], 2, True)["reason"] == "n_gpu_mismatch requested=2 active=1"
    assert modes.n_gpu_evidence([wrapper], 2, True)["reason"].startswith("n_gpu_mismatch requested=2 active=unreported")
    assert modes.n_gpu_evidence([launcher(1), inst], 1, False)["reason"].startswith(
        "n_gpu_mismatch requested=1 active=1 but ROWPAIR installed"
    )
    assert modes.n_gpu_evidence([launcher(1)], 1, False)["ok"]
    ev = modes._lever_evidence(
        "big", [wrapper, launcher(1)], modes.with_n_gpu(modes.resolve("big", "/c"), 2)["levers"], n_gpu=2
    )
    assert not ev["ok"] and "n_gpu_mismatch requested=2 active=1" in ev["reason"] and ev["n_gpu"]["active"] == 1


@pytest.mark.skipif(
    ngpu.MEMORY_MODE not in modes.MODES, reason="the memory mode's rows are not in this tree's mode table"
)
def test_requested_n_gpu_reaches_the_model_process(box, capsys, monkeypatch):
    from af3_jax_opt import stack
    from .conftest import GPU_H100

    monkeypatch.setattr(stack, "gpu_info", lambda index=0: {**GPU_H100, "count": 2})
    stack._REPORT = None
    box.warm_cache(mode=ngpu.MEMORY_MODE)
    inp = box.input_json("n2", seeds=(1,))
    out = os.path.join(box.root, "out_big2")
    rc, txt = _run_ngpu(
        [
            "pred", "--variant", "p2", "--mode", ngpu.MEMORY_MODE, "--n_gpu", "2",
            "--json_path", inp, "--output_dir", out,
        ],
        capsys,
    )
    rec = box.stub_record()
    assert rec["launcher"] == "big_launch.py" and rec["env"].get(modes.ENV_N_GPU) == "2", rec
    i = rec["argv"].index(modes.OFF_ARG)
    assert (
        rec["argv"][i - 2 : i + 2]
        == ["--base", "fast", modes.OFF_ARG, "samples_per_pass,logits_shard,cond_shard,trimul_chunk"]
        and rec["argv"][i + 2].endswith("run_alphafold_fast.py")
        and "AF3P_GLU_T" not in rec["env"]
        and "AF3_JAX_DATTN" not in rec["env"]
    )
    assert not any("BIG" in k for k in rec["env"])
    # The stub launcher reports no n_gpu, so the run fails.
    assert rc == 3 and "n_gpu_mismatch requested=2 active=unreported" in txt, txt


def test_headroom_estimate_is_a_note_not_a_refusal(capsys):
    """Check that `headroom` prints a note, not an error, above the XLA pool fraction ceiling."""
    from af3_jax_opt.inprocess import rowpair as rp
    from opt_core.mem import MemLeverRefused

    P_ = report.PREFIX

    class Mesh:
        n_gpu, lever = 8, "rowpair"

        def pool_fraction(self):
            return 0.95

    class GateWithin:
        @staticmethod
        def mem_fraction_gate(rmesh, ceilings):
            return {"mem_fraction_ceiling": 0.9, "xla_pool_fraction": 0.85}

    class GateOver:
        @staticmethod
        def mem_fraction_gate(rmesh, ceilings):
            raise MemLeverRefused(
                rmesh.lever,
                "refused: n_gpu=8 needs the XLA pool fraction <= 0.9 (live 0.950; env "
                "XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 XLA_CLIENT_MEM_FRACTION=unset); NCCL communicators "
                "allocate outside XLA's pool",
            )

    assert rp.headroom(GateWithin, Mesh(), MemLeverRefused) == {"mem_fraction_ceiling": 0.9, "xla_pool_fraction": 0.85}
    assert capsys.readouterr().out == ""
    rec = rp.headroom(GateOver, Mesh(), MemLeverRefused)
    out = capsys.readouterr().out
    assert (
        rec["mem_fraction_ceiling"] == 0.9
        and rec["xla_pool_fraction"] == 0.95
        and rec["note"].startswith("refused: n_gpu=8 needs the XLA pool fraction <= 0.9")
    )
    assert (
        out.count("\n") == 1
        and out.startswith(f"{P_} ROWPAIR NOTE mem_headroom: refused: n_gpu=8 needs the XLA pool fraction <= 0.9")
        and out.rstrip().endswith("; proceeding anyway, and may run out of memory")
    )
    assert "ROWPAIR refused" not in out and modes.ROWPAIR_REFUSED_RX.search(out) is None
    lines = [
        out.strip(),
        (
            f"{P_} ROWPAIR installed n_gpu=8 sites=18 heads=sharded conf=sharded diffusion=sharded n_sites=18 "
            "library=x schedule=gather mem_fraction_ceiling=0.9 xla_pool_fraction=0.95"
        ),
        f"{P_} LEVER name=rowpair state=on impl=opt_core.mem.rowpair_jax@0 origin=core n_gpu=8 sharding=rowpair",
    ]
    ev = modes.rowpair_evidence(lines, 8)
    assert (
        ev["ok"]
        and ev["reason"] is None
        and ev["notes"] == ["mem_headroom: " + rec["note"] + "; proceeding anyway, and may run out of memory"]
    )
    assert modes.rowpair_evidence(lines[1:], 8)["notes"] == []


def test_every_size_pads_to_a_multiple_of_n_gpu():
    import bisect
    from af3_jax_opt import settings
    from af3_jax_opt.inprocess import rowpair as rp
    from opt_core.mem.rowpair_jax import shard

    buckets = settings.upstream_buckets()

    def stock(num_tokens, bks):  # Upstream bucket rule, as in pipeline.calculate_bucket_size.
        i = bisect.bisect_left(list(bks), num_tokens)
        return num_tokens if i == len(bks) else bks[i]

    assert stock(6426, buckets) == 6426 and stock(992, buckets) == 1024 and stock(57, buckets) == 64
    for P in (2, 4, 8):
        seen = []
        f = rp.padded_bucket_size(stock, P, on_pad=lambda n, b, padded: seen.append((n, b, padded)))
        assert f.__wrapped__ is stock and f.n_gpu == P
        for n in list(range(1, 5121, 37)) + buckets + [5121, 6114, 6426, 6427, 6432, 7824, 8000, 12345, 16384]:
            b, padded = stock(n, buckets), f(n, buckets)
            assert padded % P == 0 and b <= padded < b + P and padded == shard.pad_plan(b, P)["n_padded"], (
                P,
                n,
                b,
                padded,
            )
            if n <= buckets[-1]:
                assert padded == b, (P, n)  # Every upstream bucket is divisible by 2, 4 and 8.
        assert (6426, 6426, 6428) in seen if P == 4 else (6427, 6427, {2: 6428, 8: 6432}[P]) in seen
        assert all(b != padded for _, b, padded in seen)
    assert rp.BUCKET_SITE == "alphafold3.model.pipeline.pipeline.calculate_bucket_size"
    src = open(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "..", "stock", "src", "src",
            "alphafold3", "model", "pipeline", "pipeline.py",
        ),
        encoding="utf-8",
    ).read()
    assert "def calculate_bucket_size(" in src and "padded_token_length = calculate_bucket_size(" in src


def test_pool_fraction_rule_is_decided_up_front(box, monkeypatch):
    from af3_jax_opt import report, stack

    image = stack.pins()["image"]["env"]
    assert (
        modes.rowpair_mem_fraction_ceilings() == {8: 0.9}
        and modes.rowpair_mem_fraction_ceiling(8) == 0.9
        and modes.rowpair_mem_fraction_ceiling(16) == 0.9
    )
    assert (
        modes.rowpair_mem_fraction_ceiling(2) is None
        and modes.rowpair_mem_fraction_ceiling(4) is None
        and image["XLA_CLIENT_MEM_FRACTION"] == "0.95"
    )
    base = {k: v for k, v in os.environ.items() if "MEM_FRACTION" not in k}
    # The image's default environment is not treated as a user setting.
    r = stack.xla_pool_fraction(8, dict(base, **image))
    assert (r["applies"], r["source"], r["name"], r["value"], r["env"], r["refused"]) == (
        True,
        "kit",
        "XLA_CLIENT_MEM_FRACTION",
        "0.9",
        {"XLA_CLIENT_MEM_FRACTION": "0.9"},
        None,
    )
    assert stack.xla_pool_fraction(8, dict(base))["env"] == {"XLA_CLIENT_MEM_FRACTION": "0.9"}
    env = stack.model_process_env(dict(base, **image), n_gpu=8)
    assert (
        env["XLA_CLIENT_MEM_FRACTION"] == "0.9"
        and "XLA_PYTHON_CLIENT_MEM_FRACTION" not in env
        and stack.model_process_env(dict(base, **image), n_gpu=2)["XLA_CLIENT_MEM_FRACTION"] == "0.95"
    )
    assert stack.model_process_env(dict(base, **image))["XLA_CLIENT_MEM_FRACTION"] == "0.95"
    r = stack.xla_pool_fraction(8, dict(base, XLA_CLIENT_MEM_FRACTION="0.85"))
    assert (r["source"], r["value"], r["env"], r["refused"]) == ("user", "0.85", {}, None) and stack.model_process_env(
        dict(base, XLA_CLIENT_MEM_FRACTION="0.85"), n_gpu=8
    )["XLA_CLIENT_MEM_FRACTION"] == "0.85"
    r = stack.xla_pool_fraction(8, dict(base, XLA_CLIENT_MEM_FRACTION="0.97"))
    assert (
        r["source"] == "user"
        and r["refused"].startswith("n_gpu=8 needs the XLA pool fraction <= 0.9")
        and "XLA_CLIENT_MEM_FRACTION=0.97" in r["refused"]
        and r["env"] == {}
    )
    r = stack.xla_pool_fraction(8, dict(base, XLA_PYTHON_CLIENT_MEM_FRACTION="0.8", **image))
    assert r["refused"] is None and (r["name"], r["value"]) == ("XLA_CLIENT_MEM_FRACTION", "0.8")
    assert stack.xla_pool_fraction(2, dict(base, XLA_CLIENT_MEM_FRACTION="0.97")) == {
        "applies": False,
        "n_gpu": 2,
        "ceiling": None,
        "name": None,
        "value": None,
        "source": None,
        "env": {},
        "refused": None,
    }
    note = report.xla_pool_note(stack.xla_pool_fraction(8, dict(base, **image)))
    assert (
        note
        == "[af3-jax-opt] NOTE xla_mem_fraction=0.9 source=kit name=XLA_CLIENT_MEM_FRACTION n_gpu=8 (with this many "
        "GPUs, XLA's memory fraction is limited to 0.9 to leave room for NCCL)"
    )


def test_pool_fraction_rule_at_activation(box, capsys, monkeypatch):
    from af3_jax_opt import stack
    from .conftest import GPU_H100

    monkeypatch.setattr(stack, "gpu_info", lambda index=0: {**GPU_H100, "count": 8})
    monkeypatch.setenv("XLA_CLIENT_MEM_FRACTION", "0.95")
    monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION", raising=False)
    stack._REPORT = None
    rc, txt = _run_ngpu(
        ["check", "--variant", "p2", "--mode", ngpu.MEMORY_MODE, "--n_gpu", "8", "--allow-partial"], capsys
    )
    assert (
        rc == 0
        and "n_gpu=8 sharding=rowpair" in txt
        and txt.count("[af3-jax-opt] NOTE xla_mem_fraction=0.9 source=kit name=XLA_CLIENT_MEM_FRACTION n_gpu=8 ") == 1
    ), txt
    stack._REPORT = None
    box.warm_cache(mode=ngpu.MEMORY_MODE)
    inp = box.input_json("n8", seeds=(1,))
    rc, txt = _run_ngpu(
        [
            "pred", "--variant", "p2", "--mode", ngpu.MEMORY_MODE, "--n_gpu", "8", "--json_path", inp,
            "--output_dir", os.path.join(box.root, "out_big8"),
        ],
        capsys,
    )
    rec = box.stub_record()
    assert (
        rec["env"].get("XLA_CLIENT_MEM_FRACTION") == "0.9"
        and "XLA_PYTHON_CLIENT_MEM_FRACTION" not in rec["env"]
        and rec["env"].get(modes.ENV_N_GPU) == "8"
    ), rec["env"]
    assert "NOTE xla_mem_fraction=0.9 source=kit" in txt
    stack._REPORT = None
    stack._LAUNCHED.clear()
    monkeypatch.setenv("XLA_CLIENT_MEM_FRACTION", "0.97")
    rc, txt = _run_ngpu(
        ["check", "--variant", "p2", "--mode", ngpu.MEMORY_MODE, "--n_gpu", "8", "--allow-partial"], capsys
    )
    assert (
        rc == 3
        and "NOT ACTIVE" in txt
        and "n_gpu=8 needs the XLA pool fraction <= 0.9" in txt
        and "XLA_CLIENT_MEM_FRACTION=0.97" in txt
    ), txt
    stack._REPORT = None
    monkeypatch.setenv("XLA_CLIENT_MEM_FRACTION", "0.88")
    rc, txt = _run_ngpu(
        ["check", "--variant", "p2", "--mode", ngpu.MEMORY_MODE, "--n_gpu", "8", "--allow-partial"], capsys
    )
    assert rc == 0 and "NOTE xla_mem_fraction=0.88 source=user name=XLA_CLIENT_MEM_FRACTION n_gpu=8 " in txt, txt


def test_samples_per_pass_composes_with_the_sampler_scope_lever():
    """Check that SAMPLES_PER_PASS composes with the SAMPLER_BF16 scope wrapper."""
    from af3_jax_opt.inprocess import sampler_bf16 as sb
    from af3_jax_opt import big_levers as bl

    calls = []

    def stock_sample(denoising_step, batch, key, config):
        calls.append(sb._STATE["depth"])
        return "stock"

    scoped = sb._scoped_sample(stock_sample)
    assert getattr(scoped, "__wrapped_stock__", None) is None and scoped._sampler_bf16_scope is sb.scope
    assert (
        scoped(denoising_step=None, batch=None, key=None, config=None) == "stock"
        and calls == [1]
        and sb._STATE["depth"] == 0
    )
    assert bl._scope_of(scoped) is sb.scope
    chunked_like = lambda **k: None
    chunked_like.__wrapped_stock__ = scoped
    assert bl._scope_of(chunked_like) is sb.scope
    import contextlib

    assert bl._scope_of(stock_sample) is contextlib.nullcontext
    with bl._scope_of(scoped)():
        assert sb._STATE["depth"] == 1
    assert sb._STATE["depth"] == 0


REACH_TRANSCRIPT = [
    (
        '[af3-jax-opt] ACTIVE mode=big:transition_shard,cond_shard,trimul_chunk base=fast drop=none exact=measured '
        'refused=none off=samples_per_pass,logits_shard on=none allocator=none line=big n_gpu=1'
    ),
    (
        '[af3-jax-opt] BIG census units=1 applied=transition_shard,cond_shard,trimul_chunk refused=none '
        'traced=transition_shard=2,cond_shard=10,trimul_chunk=24 verdict=ok n_gpu=1'
    ),
    (
        '[af3-jax-opt] SERVED trimul fused=0 fallback=0 triatt fused=24 fallback=0 fallback_shapes=none hoist=off '
        'tiles=own:9.0 cc=9.0 dattn=18 dattn_sites=diffusion:10,pairformer_single:8 ttr=38 ttr_routed=8 '
        'ttr_fallback=none sbf16=80 sbf16_sites=atom:60,token:20 txla=24 txla_rows=cuda_sm90a:20,k2b_aot:4 '
        'txla_aside=none atomattn=22 atomattn_sites=diffusion_decoder:10,diffusion_encoder:10,evoformer_encoder:2 '
        'atomattn_fallback=none hlog=off hlog_dtype=none cshare=2 achoist=off achoist_sites=none achoist_aside=none '
        'tcd=24 tcd_rows=cd_trimul:24 tcd_aside=none'
    ),
    (
        '[af3-jax-opt] LNP served=150 word=big rows=cd_ln:62,xla:88 units=msa:88,pair:58,tmpl:4 '
        'routed=adaptive:40,axis:2,channels:12 aside=none uncovered=none'
    ),
    (
        '[af3-jax-opt] KERNELS route=big mode=big flash_impl=engaged:triton@tokamax0.0.12 pair_attn=fpf '
        'trimul=glut+w:TriangleMultiplication glu_impl=engaged:triton@tokamax0.0.12 xla_flags=upstream '
        'requested=triton:fork_default tokamax=0.0.12 device=NVIDIA_H100_80GB_HBM3 cc=9.0 autotune=ok '
        'dpa_calls=triton:18 glu_calls=None:120 probe=ok verdict=ok'
    ),
]
REACH_FUSED = modes.resolve("big", "/c", region="reach", size={"n_padded": 2048, "n_gpu": 1})["levers"]


def test_kept_fused_levers_in_reach_are_judged_by_their_served_words():
    _mem()
    glut_line = "[af3-jax-opt] LEVERS active=L-GLUT af3_pallas_levers.py=x script=run_alphafold_fast.py sha256=y"
    ev = modes.lever_evidence("big", REACH_TRANSCRIPT + [glut_line, L1], REACH_FUSED)
    pl = ev["per_lever"]
    assert ev["ok"] and ev["reason"] is None, ev["reason"]
    assert pl["FPF_TRIATT"]["state"] == "on" and pl["FPF_TRIATT"].get("reason") is None, pl["FPF_TRIATT"]
    assert pl["TTR"]["state"] == "on" and pl["TTR"]["evidence"] == "ttr=38 routed=8", pl["TTR"]
    assert (
        pl["TRIATT_XLA"]["state"] == "on"
        and "cuda_sm90a:20,k2b_aot:4" in pl["TRIATT_XLA"]["evidence"]
        and [d["state"] for d in pl.values()] == ["on"] * 15
    ), {k: d["state"] for k, d in pl.items()}
    lv = {ln.split(" lever=")[1].split()[0]: ln for ln in report.lever_lines("big", pl)}
    assert (
        " state=on " in lv["FPF_TRIATT"]
        and "served=24" in lv["FPF_TRIATT"]
        and " state=on " in lv["TTR"]
        and "ttr=38" in lv["TTR"]
        and "reason=" not in lv["FPF_TRIATT"] + lv["TTR"]
    ), (lv["FPF_TRIATT"], lv["TTR"])
    # An enabled fused kernel that handled no calls fails the check.
    short = modes.lever_evidence(
        "big", [l.replace("triatt fused=24", "triatt fused=0") for l in REACH_TRANSCRIPT] + [glut_line, L1], REACH_FUSED
    )
    assert (
        not short["ok"]
        and "FPF_TRIATT not served: fused=0 fallback=0" in short["reason"]
        and short["per_lever"]["FPF_TRIATT"]["state"] == "skipped"
    )
    defect = modes.lever_evidence(
        "big", [l.replace("trimul fused=0", "trimul fused=24") for l in REACH_TRANSCRIPT] + [glut_line, L1], REACH_FUSED
    )
    assert not defect["ok"] and "kernels ran that should be disabled: FPF_TRIMUL served fused=24" in defect["reason"]


def test_memory_line_drops_the_fused_pair_kernels_below_the_cc_floor():
    size = {"n_padded": 2048, "n_gpu": 1}
    keep = modes.resolve("big", "/c", region="reach", size={**size, "cc": 9.0})
    none = modes.resolve("big", "/c", region="reach", size=size)
    drop = modes.resolve("big", "/c", region="reach", size={**size, "cc": 8.0})
    assert (
        keep["levers"] == none["levers"]
        and "FPF_TRIATT" in keep["levers"]
        and "TTR" in keep["levers"]
        and "ATTNCFG" not in keep["levers"]
    )
    assert (
        "FPF_TRIATT" not in drop["levers"]
        and "TTR" not in drop["levers"]
        and "ATTNCFG" in drop["levers"]
        and "COND_SHARE" in drop["levers"]
        and "LNP" in drop["levers"]
    )
    assert set(drop["disengaged"]) - set(keep["disengaged"]) == {"FPF_TRIATT", "TTR"} and all(
        "cc=8.0 < 9.0" in drop["disengaged"][lv] for lv in ("FPF_TRIATT", "TTR")
    )
    reg = {**modes.big_region(2000, 1, 81920), "cc": 8.0}
    assert reg[
        "region"
    ] == "reach" and "FPF_TRIATT+TTR would use more memory on this GPU (cc=8.0 < 9.0" in modes.region_note(reg)
    note = modes.region_note(modes.big_region(2000, 1, 81920, cc=8.0))
    assert "kept" not in note and "more memory on this GPU (cc=8.0 < 9.0" in note
    assert "FPF_TRIATT+TTR are kept on" in modes.region_note({**modes.big_region(2000, 1, 81559), "cc": 9.0})
    x2 = modes.resolve("big", "/c", region="reach", size={"n_padded": 2048, "n_gpu": 2, "cc": 8.0})
    assert "FPF_TRIATT" not in x2["levers"] and "[n_gpu=2 > 1" in x2["disengaged"]["FPF_TRIATT"]
