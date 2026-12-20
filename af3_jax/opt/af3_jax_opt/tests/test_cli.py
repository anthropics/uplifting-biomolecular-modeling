"""Tests for the `af3_jax_opt` command line, run against a stub model process."""

import hashlib
import json
import os
import time
import pytest
import re
import sys

from af3_jax_opt import carry, cli, modes, outputs, stack
from .conftest import FPF, KIT, PALLAS, PKG


def _run(argv, capsys):
    rc = cli.main(argv)
    out = capsys.readouterr()
    return rc, out.err, out.out


def _fast_script_sha():
    return hashlib.sha256(
        open(os.path.join(KIT, "patches", "patched_files", "run_alphafold.py"), "rb").read()
    ).hexdigest()


def test_pred_off_is_the_stock_command_at_its_defaults(box, capsys):
    from af3_jax_opt import settings

    inp = box.input_json("a", seeds=(1, 2))
    out = os.path.join(box.root, "out")
    rc, err, _ = _run(["pred", "--variant", "p2", "--mode", "off", "--json_path", inp, "--output_dir", out], capsys)
    assert rc == 0, err
    rec = box.stub_record()
    assert (
        rec["script"] == "run_alphafold.py"
        and rec["script_path"] == os.path.join(box.repo, "run_alphafold.py")
        and rec["launcher"] is None
    )
    assert rec["argv"][0] == rec["script_path"]
    assert not [
        k for k in rec["env"] if k.startswith(("AF3_JAX_", "AF3P_", "AF3_FLASHPAIRFORMER", "AF3_DIFFUSION_HOIST"))
    ]
    assert rec["env"]["XLA_FLAGS"] == "--xla_gpu_enable_triton_gemm=false"
    assert rec["flags"] == [
        "--norun_data_pipeline",
        "--cache_dir=",
        "--of3_weights",
        f"--model_dir={box.params_root}/p2",
        *modes.pad_flags("off"),
        f"--output_dir={out}",
        f"--json_path={inp}",
    ]
    assert rec["cwd"] == out  # At its defaults, mode `off` runs the model process in the output directory.
    assert modes.pad_flags("off") == modes.pad_flags("exact") and modes.pad_flags("off")[0].startswith(
        "--buckets=64,128,"
    )
    assert (
        "[af3-jax-opt] ACTIVE mode=off variant=p2" in err
        and f"cache={settings.CWD_JAX_CACHE}" in err
        and "autotune=skipped(cache_dir empty)" in err
    )
    assert "[af3-jax-opt] STOCK script=run_alphafold.py" in err and "proof=ok" in err
    assert "[af3-jax-opt] DONE status=ok rc=0 predictions=10/10" in err  # 2 seeds x upstream's 5 default samples.
    rep, cmd = stack._REPORT, [x for x in err.splitlines() if x.startswith("[af3-jax-opt] COMMAND ")][0]
    assert (
        rep["mode"] == "off"
        and f"CACHE when=after dir={os.path.join(out, 'jax')} " in err
        and re.search(r" --cache_dir=(\s|$)", cmd)
        and rep["stated"] == []
        and not rep["launcher"]
        and " launcher=none " in err
    )
    assert (
        "proof=ok" in err
        and "predictions=10/10" in err
        and carry.carry_check()["ok"]
        and carry.carry_check()["files"] == 10
    )
    assert len(outputs.output_files(out)) == 30 and re.findall(r"\] PHASE item=\S+ seed=(\d+)", err) == ["1", "2"]
    assert (
        int(re.search(r"CACHE when=after \S+ files=(\d+)", err).group(1)) >= 1
        and os.path.isfile(os.path.join(out, cli.LOG_NAME))
        and " launcher=none " in err
    )
    assert sorted(os.listdir(out)) == sorted(
        [cli.LOG_NAME, "jax"] + [d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d)) and d != "jax"]
    )


def test_pred_off_with_a_callers_cache_dir_and_stated_defaults(box, capsys):
    inp = box.input_json("a", seeds=(1, 2))
    out = os.path.join(box.root, "out_det")
    stated = ["--num_recycles=10", "--num_diffusion_samples=5", "--flash_attention_implementation=triton"]
    rc, err, _ = _run(
        [
            "pred", "--variant", "p2", "--mode", "off", "--json_path", inp, "--output_dir", out,
            f"--cache_dir={box.cache_dir('exact')}", *stated,
        ],
        capsys,
    )
    assert rc == 0, err
    rec = box.stub_record()
    assert rec["script"] == "run_alphafold.py" and rec["launcher"] is None and rec["argv"][0] == rec["script_path"]
    assert not [
        k for k in rec["env"] if k.startswith(("AF3_JAX_", "AF3P_", "AF3_FLASHPAIRFORMER", "AF3_DIFFUSION_HOIST"))
    ]
    assert (
        rec["env"]["XLA_FLAGS"] == "--xla_gpu_enable_triton_gemm=false"
        and rec["env"]["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"
        and rec["env"]["XLA_CLIENT_MEM_FRACTION"] == "0.95"
    )
    assert rec["flags"] == [
        "--norun_data_pipeline", "--of3_weights", f"--model_dir={box.params_root}/p2", *modes.pad_flags("off"),
        f"--output_dir={out}", f"--json_path={inp}", f"--cache_dir={box.cache_dir('exact')}", *stated,
    ]
    # With a caller's --cache_dir, the model process runs in the caller's working directory.
    assert rec["cwd"] == os.getcwd()
    assert (
        "[af3-jax-opt] ACTIVE mode=off variant=p2" in err
        and f"cache={box.cache_dir('exact')}" in err
        and "autotune=caller_cache_dir" in err
        and "proof=ok" in err
    )
    assert "[af3-jax-opt] DONE status=ok rc=0 predictions=10/10" in err
    rep, cmd = stack._REPORT, [x for x in err.splitlines() if x.startswith("[af3-jax-opt] COMMAND ")][0]
    assert (
        f"CACHE when=after dir={box.cache_dir('exact')} " in err
        and int(re.search(r"CACHE when=after \S+ files=(\d+)", err).group(1)) >= 1
        and f"--cache_dir={box.cache_dir('exact')}" in cmd
    )
    assert rep["stated"] == stated


def test_pred_exact_composes_the_kit_script_and_the_pallas_levers(box, capsys):
    box.warm_cache(mode="exact")
    inp = box.input_json("b", seeds=(1,))
    out = os.path.join(box.root, "out_exact")
    rc, err, _ = _run(["pred", "--variant", "p2", "--mode", "exact", "--json_path", inp, "--output_dir", out], capsys)
    assert rc == 0, err
    rec = box.stub_record()
    assert rec["launcher"] == "levers_launch.py" and rec["script"] == "run_alphafold_fast.py"
    assert rec["argv"][:3] == [
        os.path.join(PKG, "levers_launch.py"),
        os.path.join(PALLAS, "patches"),
        os.path.join(box.repo, "run_alphafold_fast.py"),
    ]
    fast = os.path.join(box.repo, "run_alphafold_fast.py")
    assert hashlib.sha256(open(fast, "rb").read()).hexdigest() == _fast_script_sha()
    flags = rec["flags"]
    assert [t for t in flags if t.startswith("--featurisation_")] == [
        "--featurisation_workers=3",
        "--featurisation_prefetch=4",
    ]
    assert f"--cache_dir={box.cache_dir('exact')}" in flags
    assert (
        rec["env"]["AF3P_GLU_T"] == "1"
        and rec["env"]["AF3P_ATTN_CFG"] == "64,64,4,3"
        and "AF3_FLASHPAIRFORMER" not in rec["env"]
    )
    assert not [k for k in rec["env"] if k.startswith("AF3_JAX_")]
    assert (
        "[af3-jax-opt] ACTIVE mode=exact variant=p2 script=run_alphafold_fast.py launcher=levers_launch.py "
        "alphafold3=v3.1.4@bc32b22f" in err
    )
    assert "levers=FIX1+GLUT+ATTNCFG" in err and "partial=" not in err
    assert "[af3-jax-opt] SCRIPT path=" in err and "state=copied" in err
    assert "lever_env=AF3P_GLU_T=1 AF3P_ATTN_CFG=64,64,4,3" in err
    rep, rec = stack._REPORT, box.stub_record()
    assert rep["levers_applied"] == ["FIX1", "GLUT", "ATTNCFG", "L1", "WRITER"] and rep["launcher"][0].endswith(
        "levers_launch.py"
    )
    ev = modes.lever_evidence("exact", err.splitlines())
    assert ev["ok"] and ev["reported"] == [
        "L-ATTNCFG+L-GLUT",
        "Featurisation prefetch enabled: 3 worker process(es), 4 item(s) ahead.",
        (
            "Output writer enabled: result extraction and output writing run on one writer thread "
            "behind the next fold job."
        ),
    ]
    assert {k: rec["env"].get(k) for k in modes.pallas_levers()} == modes.pallas_levers()


def test_check_big_reports_its_region(box, capsys):
    rc, err, _ = _run(["check", "--variant", "p2", "--mode", "big", "--allow-partial"], capsys)
    assert (
        rc == 0
        and "launcher=big_launch.py" in err
        and "region=reach n_est=unknown n_star=1408" in err
        and err.count("BIG NOTE region=reach n_est=unknown n_star=1408: saving GPU memory") == 1
    )


def test_pred_big_below_n_star_is_the_fast_line(box, capsys):
    box.warm_cache(mode="fast")
    inp = box.input_json("g", seeds=(1,))
    out = os.path.join(box.root, "out_big_fast")
    rc, err, _ = _run(["pred", "--variant", "p2", "--mode", "big", "--json_path", inp, "--output_dir", out], capsys)
    assert rc == 0, err
    rec = box.stub_record()
    assert (
        rec["launcher"] == "fpf_launch.py"
        and rec["script"] == "run_alphafold_fast.py"
        and rec["env"]["AF3_FLASHPAIRFORMER"] == "both"
        and rec["env"]["AF3_JAX_DATTN"] == "1"
        and rec["env"]["AF3_JAX_TTR"] == "fast"
    )
    assert f"--cache_dir={box.cache_dir('fast')}" in rec["flags"] and modes.pad_flags("fast")[0] in rec["flags"]
    assert (
        "ACTIVE mode=big variant=p2 script=run_alphafold_fast.py launcher=fpf_launch.py" in err
        and "levers=FIX1+FPF_TRIMUL+FPF_TRIATT+FPF_HOIST+TTR+DATTN+TRIATT_XLA+SAMPLER_BF16+ATOM_ATTN+TRIMUL_CD+HOIST_LOGITS+COND_SHARE+ATOM_COND_HOIST+LNP+L1"
        in err
    )
    act = [ln for ln in err.splitlines() if " ACTIVE mode=big" in ln][0]
    assert (
        act.endswith(" region=fast n_est=10 n_star=1408")
        and " n_gpu=1 sharding=none " in act
        and all("=" in tok for tok in act.split("] ACTIVE ")[1].split())
    )
    assert (
        err.count(
            "[af3-jax-opt] BIG NOTE region=fast n_est=10 n_star=1408: running like mode fast, because the input is "
            "small (about 64 tokens with padding, and memory saving starts above 1408). These memory optimizations "
            "are off: transition_shard,cond_shard,trimul_chunk."
        )
        == 1
    )
    rep = stack._REPORT
    assert (
        rep["mode"] == "big"
        and rep["region"]["region"] == "fast"
        and rep["cache_class"] == "__fast"
        and rep["region"]["estimate"]["n_est"] == 10
        and "DONE status=ok" in err
    )


@pytest.mark.parametrize("mode", ["off", "fast"])
def test_pred_carries_the_peak_probe_on_both_routes(box, capsys, mode):
    from af3_jax_opt import peakmem

    for extra in ([],):
        if mode == "fast":
            box.warm_cache(mode="fast")
        inp = box.input_json(f"pk_{mode}", seeds=(1,))
        out = os.path.join(box.root, f"out_peak_{mode}")
        rc, err, _ = _run(
            ["pred", "--variant", "p2", "--mode", mode, "--json_path", inp, "--output_dir", out, *extra], capsys
        )
        assert rc == 0, err
        rec = box.stub_record()
        hook_dir = rec["env"]["PYTHONPATH"].split(os.pathsep)[-1]
        assert (
            rec["env"]["OPT_PEAK_MEM_PATH"] == os.path.join(hook_dir, "records", "peak_mem.json")
            and rec["env"]["OPT_PEAK_MEM_PER_PROCESS"] == "1"
        )
        assert os.path.basename(hook_dir).startswith("af3_jax_opt_hook_") and not hook_dir.startswith(out)
        peaks = [ln for ln in err.splitlines() if " PEAK-NOTE scope=pass " in ln]
        assert len(peaks) == 1 and peakmem.PEAK_RX.search(peaks[0]), peaks
        assert not [ln for ln in err.splitlines() if ln.startswith("[af3-jax-opt] PEAK ") and " item=" not in ln]
        st = peakmem.PEAK_RX.search(peaks[0]).group("status")
        assert st in ("no_backend_record", "no_probe_record"), st  # The stub interpreter never creates a backend.
        if mode == "off":
            assert "proof=ok" in err
        assert (
            "DONE status=ok" in err and not os.path.exists(os.path.join(out, "peak")) and not os.path.exists(hook_dir)
        )


def test_pred_fast_runs_through_the_addons_launcher_in_its_own_class(box, capsys):
    box.warm_cache(mode="fast")
    inp = box.input_json("f", seeds=(1,))
    out = os.path.join(box.root, "out_fast")
    rc, err, _ = _run(["pred", "--variant", "p2", "--mode", "fast", "--json_path", inp, "--output_dir", out], capsys)
    assert rc == 0, err
    rec = box.stub_record()
    assert rec["launcher"] == "fpf_launch.py" and rec["script"] == "run_alphafold_fast.py"
    assert rec["argv"][:3] == [
        os.path.join(PKG, "fpf_launch.py"),
        os.path.join(FPF, "run_alphafold_flashpairformer.py"),
        os.path.join(box.repo, "run_alphafold_fast.py"),
    ]
    assert (
        rec["env"]["AF3_FLASHPAIRFORMER"] == "both"
        and rec["env"]["AF3_DIFFUSION_HOIST"] == "1"
        and rec["env"]["AF3_JAX_DATTN"] == "1"
        and rec["env"]["AF3_JAX_TTR"] == "fast"
        and "AF3P_GLU_T" not in rec["env"]
    )
    assert f"--cache_dir={box.cache_dir('fast')}" in rec["flags"] and box.cache_dir("fast").endswith("__fast")
    assert "ACTIVE mode=fast variant=p2 script=run_alphafold_fast.py launcher=fpf_launch.py" in err
    assert (
        "levers=FIX1+FPF_TRIMUL+FPF_TRIATT+FPF_HOIST+TTR+DATTN+TRIATT_XLA+SAMPLER_BF16+ATOM_ATTN+TRIMUL_CD+HOIST_LOGITS+COND_SHARE+ATOM_COND_HOIST+LNP+L1"
        in err
        and f"cache={box.cache_dir('fast')}" in err
    )
    rep, rec = stack._REPORT, box.stub_record()
    want_env = modes.lever_env("fast", modes.KIT_MODES["fast"]["levers"])
    assert (
        rep["cache_class"] == "__fast"
        and {k: rec["env"].get(k) for k in want_env} == want_env
        and rec["env"]["AF3_JAX_DATTN"] == "1"
    )
    ev = modes.lever_evidence("fast", err.splitlines())
    assert (
        ev["reported"][0]
        == "af3_flashpairformer: mode=both (TriangleMultiplication=FlashTriangleMultiplication, "
        "GridSelfAttention=FlashGridSelfAttention)"
        and len(ev["reported"]) == 4
    )
    assert (
        "[af3-jax-opt] LEVER name=LOCAL.step_invariant_hoist state=on impl=jax origin=kit lever=FPF_HOIST mode=fast "
        "site=flashpairformer/af3_flashpairformer/diffusion_hoist.py evidence=hoist=1"
        in err
        and err.count("[af3-jax-opt] LEVER ") == 16
    )
    assert (
        "[af3-jax-opt] LEVER name=F1.flash_triatt state=on impl=cuda+triton_aot origin=kit lever=TRIATT_XLA "
        "mode=fast site=opt/af3_jax_opt/inprocess/triatt_xla.py "
        "evidence=txla=24_rows=cuda_sm90a:20,k2b_aot:4_aside=none" in err
    )
    assert (
        "[af3-jax-opt] LEVER name=F4.autocast_policy state=on impl=jax origin=kit lever=SAMPLER_BF16 mode=fast "
        "site=opt/af3_jax_opt/inprocess/sampler_bf16.py evidence=sbf16=16_sites=atom:12,token:4" in err
    )
    assert (
        "[af3-jax-opt] LEVER name=F2.fpf_trimul_fast state=on impl=pallas_triton origin=kit lever=FPF_TRIMUL "
        "mode=fast site=flashpairformer/af3_flashpairformer/patch.py served=3 fallback=0" in err
    )
    assert (
        ev["hoist"] == "1"
        and ev["served_via"] == "traced"
        and ev["reported"][3].endswith(
            "dattn=53 dattn_sites=diffusion:5,pairformer_single:48 ttr=4 ttr_routed=2 ttr_fallback=none sbf16=16 "
            "sbf16_sites=atom:12,token:4 txla=24 txla_rows=cuda_sm90a:20,k2b_aot:4 txla_aside=none atomattn=7 "
            "atomattn_sites=diffusion_decoder:3,diffusion_encoder:3,evoformer_encoder:1 atomattn_fallback=none "
            "hlog=2 hlog_dtype=float32 cshare=2 achoist=2 achoist_sites=enc:2,dec:2,passed:2 achoist_aside=none "
            "tcd=24 tcd_rows=cd_trimul:24 tcd_aside=none tcd_word=fast tcd_uncovered=af3_tmpl_c64_ch64_incoming:2"
        )
    )
    assert (
        ev["dattn"] == "53"
        and ev["ttr"] == "4"
        and ev["ttr_fallback"] == "none"
        and ev["txla"] == "24"
        and ev["txla_aside"] == "none"
        and ev["atomattn"] == "7"
        and ev["hlog"] == "2"
        and ev["hlog_dtype"] == "float32"
        and ev["cshare"] == "2"
        and ev["achoist"] == "2"
        and ev["tcd"] == "24"
    )
    assert (
        "[af3-jax-opt] LEVER name=LOCAL.fused_transition state=on impl=pallas_triton origin=kit lever=TTR mode=fast "
        "site=opt/af3_jax_opt/inprocess/ttr.py evidence=ttr=4_routed=2" in err
    )
    assert (
        "[af3-jax-opt] LEVER name=F5.flash_attn_dense state=on impl=opt_core.kernels.pallas origin=kit lever=DATTN "
        "mode=fast site=opt/af3_jax_opt/inprocess/dattn.py "
        "evidence=dattn=53_sites=diffusion:5,pairformer_single:48_word=fast_rows=tokamax@triton:53_aside=none_uncovered=none"
        in err
    )
    assert "[af3-jax-opt] DATTN word=fast served=53 rows=tokamax@triton:53 aside=none uncovered=none" in err
    assert ev["ok"] and "DONE status=ok" in err and "predictions=5/5" in err
    assert (
        ev["served"] == {"FPF_TRIMUL": {"fused": 3, "fallback": 0}, "FPF_TRIATT": {"fused": 2, "fallback": 0}}
        and ev["fallback_shapes"] == []
    )
    assert (
        "[af3-jax-opt] SERVED trimul fused=3 fallback=0 triatt fused=2 fallback=0 fallback_shapes=none"
        in ev["reported"][-1]
    )


def test_pred_fast_kernel_installed_but_not_served_at_a_declared_shape_is_a_named_aside_exit_0(box, capsys):
    box.warm_cache(mode="fast")
    inp = box.input_json("g", seeds=(1,))
    out = os.path.join(box.root, "out_fast_fb")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("STUB_FPF_FALLBACK", "6000")
        rc, err, _ = _run(
            ["pred", "--variant", "p2", "--mode", "fast", "--json_path", inp, "--output_dir", out], capsys
        )
    assert (
        rc == 0
        and "DONE status=ok" in err
        and "PARTIAL levers_short: FPF_TRIMUL aside:pad64:1 at trimul:6000x6000x128:bfloat16" in err
    ), err[-900:]
    ev = modes.lever_evidence("fast", err.splitlines())
    assert not ev["ok"] and ev["softened"] and ev["served"]["FPF_TRIATT"] == {"fused": 0, "fallback": 1}
    assert ev["fallback_shapes"] == ["trimul:6000x6000x128:bfloat16", "triatt:6000x6000x128:bfloat16"]
    assert "allow_partial" not in err


def test_pred_fast_kernel_engaged_with_some_fallback_is_named_and_exit_0(box, capsys):
    box.warm_cache(mode="fast")
    inp = box.input_json("gp", seeds=(1,))
    out = os.path.join(box.root, "out_fast_pfb")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("STUB_FPF_PARTIAL", "6000")
        rc, err, _ = _run(
            ["pred", "--variant", "p2", "--mode", "fast", "--json_path", inp, "--output_dir", out], capsys
        )
    words = (
        "levers_short: FPF_TRIMUL not served: fused=3 fallback=1 at trimul:6000x6000x128:bfloat16; FPF_TRIATT not "
        "served: fused=2 fallback=1 at triatt:6000x6000x128:bfloat16"
    )
    assert rc == 0 and "DONE status=ok" in err, err[-2000:]
    assert (
        f"[af3-jax-opt] PARTIAL {words}; the original code ran for those calls instead. This "
        "doesn't affect the exit code."
        in err
        and f"partial={words}" in err
        and "allow_partial=1" not in err
    )
    ev = modes.lever_evidence("fast", err.splitlines())
    assert not ev["ok"] and ev["softened"] and ev["served"]["FPF_TRIMUL"] == {"fused": 3, "fallback": 1}


def test_default_output_hides_status_lines_but_shows_results_and_problems(box, capsys, monkeypatch):
    monkeypatch.delenv("MODEL_OPT_VERBOSE")
    monkeypatch.setenv("STUB_FPF_PARTIAL", "6000")
    box.warm_cache(mode="fast")
    flags = ["--variant", "p2", "--mode", "fast", "--json_path", box.input_json("q", seeds=(1,))]
    for command, result in (
        (["pred", "--output_dir", os.path.join(box.root, "out_quiet")], "DONE status=ok"),
        (["warm"], "WARM PASS"),
    ):
        rc, err, _ = _run(command + flags, capsys)
        assert rc == 0 and "] ACTIVE mode=fast" in err and "] PARTIAL levers_short: " in err and result in err, err
        assert "] COMMAND " not in err and "] SERVED " not in err, err
    monkeypatch.setenv("AF3_JAX_FOO", "1")
    rc, err, _ = _run(["warm"] + flags, capsys)
    assert rc == 3 and "NOT ACTIVE" in err, err


def test_exit_tally(box, capsys):
    inp = box.input_json("c", seeds=(1,))
    out = os.path.join(box.root, "o")
    # No such mode.
    assert _run(["pred", "--variant", "p2", "--mode", "turbo", "--json_path", inp, "--output_dir", out], capsys)[0] == 2
    # Variant is required.
    assert _run(["pred", "--mode", "off", "--json_path", inp, "--output_dir", out], capsys)[0] == 2
    rc, err, _ = _run(["pred", "--variant", "p2", "--json_path", inp, "--output_dir", out], capsys)
    assert rc == 0 and "ACTIVE mode=fast" in err and "partial=cold_cache" in err and "NOT ACTIVE" not in err
    stack._REPORT = None
    stack._LAUNCHED.clear()
    assert _run(["pred", "--variant", "p2", "--mode", "off", "--output_dir", out], capsys)[0] == 2
    for flag in ("--of3_weights", "--use_msa_server", "--norun_data_pipeline"):
        assert (
            _run(["pred", "--variant", "p2", "--mode", "off", "--json_path", inp, "--output_dir", out, flag], capsys)[0]
            != 2
        ), flag
        stack._REPORT = None
        stack._LAUNCHED.clear()
    rc, err, _ = _run(
        [
            "pred", "--variant", "p2", "--mode", "exact", "--json_path", inp, "--output_dir", out,
            f"--cache_dir={out}_cold_class",
        ],
        capsys,
    )
    assert rc == 0 and "partial=cold_cache" in err and f"cache={out}_cold_class" in err, err
    stack._REPORT = None
    stack._LAUNCHED.clear()
    rc, err, _ = _run(
        [
            "pred", "--variant", "p2", "--mode", "off", "--json_path", inp, "--output_dir", out,
            "--featurisation_workers=3",
        ],
        capsys,
    )
    assert rc == 3 and "exact_only_flags=['--featurisation_workers=3'] proof=FAILED" in err, err
    stack._REPORT = None
    stack._LAUNCHED.clear()
    rc, err, _ = _run(["pred", "--variant", "p2", "--mode", "exact", "--json_path", inp, "--output_dir", out], capsys)
    assert rc == 0 and "ACTIVE mode=exact" in err and "partial=cold_cache" in err
    stack._REPORT = None
    stack._LAUNCHED.clear()
    os.environ["STUB_FAIL"] = "1"
    try:
        rc, err, _ = _run(["pred", "--variant", "p2", "--mode", "off", "--json_path", inp, "--output_dir", out], capsys)
    finally:
        del os.environ["STUB_FAIL"]
    assert rc == 1 and "DONE status=FAILED rc=7" in err  # The model process failed.
    stack._LAUNCHED.clear()
    stack._REPORT = None
    rc, err, _ = _run(["pred", "--variant", "p2", "--mode", "off", "--json_path", inp, "--output_dir", out], capsys)
    assert rc == 0


def test_switch_disagreement(box, capsys, monkeypatch):
    monkeypatch.setenv("AF3_JAX_OPT", "exact")
    rc, err, _ = _run(["check", "--variant", "p2", "--mode", "off"], capsys)
    assert rc == 2 and "conflicts with" in err
    monkeypatch.setenv("AF3_JAX_VARIANT", "p3")
    rc, err, _ = _run(["check", "--variant", "p2", "--mode", "exact"], capsys)
    assert rc == 2 and "conflicts with" in err
    monkeypatch.delenv("AF3_JAX_OPT")
    monkeypatch.delenv("AF3_JAX_VARIANT")


def test_check_json_and_env_route(box, capsys, monkeypatch):
    rc, err, out = _run(["check", "--variant", "p2", "--json"], capsys)
    assert (
        rc == 0
        and json.loads(out)["mode"] == "fast"
        and json.loads(out)["active"]
        and json.loads(out)["partial_conditions"] == ["cold_cache"]
        and "partial=cold_cache" in err
    )
    stack._REPORT = None
    rc, err, out = _run(["check", "--variant", "p2", "--mode", "off", "--json"], capsys)
    rep = json.loads(out)
    assert (
        rc == 0
        and rep["mode"] == "off"
        and rep["command"].startswith(box.py + " " + os.path.join(box.repo, "run_alphafold.py"))
        and rep["carry_all"]["ok"]
    )
    monkeypatch.setenv("AF3_JAX_OPT", "exact")
    monkeypatch.setenv("AF3_JAX_VARIANT", "p2")
    rc, err, out = _run(["check", "--json"], capsys)
    assert (
        rc == 0
        and json.loads(out)["mode"] == "exact"
        and json.loads(out)["variant"] == "p2"
        and json.loads(out)["cold_cache"] is True
        and "partial=cold_cache" in err
    )
    box.warm_cache(mode="exact")
    stack._REPORT = None
    rc, err, out = _run(["check", "--json"], capsys)
    rep = json.loads(out)
    assert (
        rc == 0
        and rep["active"]
        and rep["command"].startswith(
            box.py + " " + os.path.join(PKG, "levers_launch.py") + " " + os.path.join(PALLAS, "patches") + " "
        )
    )
    assert "run_alphafold_fast.py" in rep["command"] and "--featurisation_workers=3" in rep["command"]


def test_late_activation_through_the_cli(box, capsys):
    inp = box.input_json("d", seeds=(1,))
    assert (
        _run(
            [
                "pred", "--variant", "p2", "--mode", "off", "--json_path", inp,
                "--output_dir", os.path.join(box.root, "o1"),
            ],
            capsys,
        )[0]
        == 0
    )
    box.warm_cache(mode="exact")
    rc, err, _ = _run(
        [
            "pred", "--variant", "p2", "--mode", "exact", "--json_path", inp,
            "--output_dir", os.path.join(box.root, "o2"),
        ],
        capsys,
    )
    assert rc == 3 and "already ran the model" in err


def test_warm_builds_each_modes_class(box, capsys):
    from af3_jax_opt import warm

    res = warm.warm("p2", mode="exact")
    assert res["status"] == "PASS", res
    assert res["predictions"] == 25 == res["predictions_expected"]  # 5 seeds x 5 samples.
    assert (
        res["cache"]["before"] is None
        and res["cache"]["after"]["files"] >= 1
        and box.stub_record()["launcher"] == "levers_launch.py"
    )
    assert "WARM PASS mode=exact variant=p2" in warm.summary_line(res) and box.stub_record()["env"]["AF3P_GLU_T"] == "1"
    assert box.stub_record()["env"]["PYTHONPATH"].split(os.pathsep)[0] == stack.core_dir()
    assert [t for t in box.stub_record()["flags"] if t.startswith("--featurisation_")] == [
        "--featurisation_workers=3",
        "--featurisation_prefetch=4",
    ]
    stack._REPORT = None
    stack._LAUNCHED.clear()
    res = warm.warm("p2", mode="fast")
    assert (
        res["status"] == "PASS"
        and res["cache_dir"] == box.cache_dir("fast")
        and box.stub_record()["launcher"] == "fpf_launch.py"
    )
    assert (
        box.stub_record()["env"]["AF3_FLASHPAIRFORMER"] == "both"
        and box.stub_record()["env"]["PYTHONPATH"].split(os.pathsep)[0] == stack.core_dir()
    )
    stack._REPORT = None
    stack._LAUNCHED.clear()
    res = warm.warm("p2", mode="off", user_args=[f"--cache_dir={box.cache_dir('exact')}"])
    assert (
        res["status"] == "PASS"
        and box.stub_record()["script"] == "run_alphafold.py"
        and box.stub_record()["launcher"] is None
    )
    # In mode `off`, `warm` adds nothing to PYTHONPATH.
    assert box.stub_record()["env"].get("PYTHONPATH", "") == os.environ.get("PYTHONPATH", "")
    assert (
        res["cache_dir"] == box.cache_dir("exact")
        and f"--cache_dir={box.cache_dir('exact')}" in box.stub_record()["flags"]
        and "--cache_dir=" not in box.stub_record()["flags"]
    )
    stack._REPORT = None
    stack._LAUNCHED.clear()
    from af3_jax_opt import settings

    mine = os.path.join(box.root, "a_cache_of_my_own")
    res = warm.warm("p2", mode="off", user_args=[f"--cache_dir={mine}", "--num_recycles=3"])
    assert (
        res["status"] == "PASS"
        and res["cache_dir"] == mine
        and os.path.isdir(mine)
        and box.stub_record()["flags"][-2:] == [f"--cache_dir={mine}", "--num_recycles=3"]
    )
    assert res["activation"]["autotune"] == "caller_cache_dir" and res["activation"]["cache_dir"] == mine
    assert res["activation"]["stated"] == ["--num_recycles=3"]
    stack._REPORT = None
    stack._LAUNCHED.clear()
    res = warm.warm("p2", mode="off")
    assert res["status"] == "SKIP" and res["cache_dir"] == settings.CWD_JAX_CACHE and "nothing to warm" in res["reason"]


def test_stock_proof_fails_on_a_dirty_environment_or_command():
    from af3_jax_opt import stock_pred

    clean = {"PATH": "/usr/bin", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false"}
    argv = [
        "/venv/bin/python",
        "/repo/run_alphafold.py",
        "--norun_data_pipeline",
        "--cache_dir=/c",
        "--json_path=/i.json",
    ]
    assert stock_pred.proof(clean, argv)["ok"]
    for k in ("AF3_JAX_OPT", "AF3P_GLU_T", "AF3_FLASHPAIRFORMER", "AF3_DIFFUSION_HOIST"):
        p = stock_pred.proof(dict(clean, **{k: "x"}), argv)
        assert not p["ok"] and p["env_present"] == [k], k
    p = stock_pred.proof(clean, argv + ["--featurisation_workers=3"])
    assert not p["ok"] and p["exact_only_flags"] == ["--featurisation_workers=3"]
    p = stock_pred.proof(clean, ["/venv/bin/python", "/repo/run_alphafold_fast.py"] + argv[2:])
    assert not p["ok"] and p["script"] == "run_alphafold_fast.py"
    p = stock_pred.proof(clean, ["/venv/bin/python", "/x/levers_launch.py", "/p", "/repo/run_alphafold.py"] + argv[2:])
    assert not p["ok"] and p["script"] == "levers_launch.py"
    assert "proof=FAILED" in stock_pred.proof_line(p)


def test_stale_fast_script_is_recopied(box, capsys):
    box.warm_cache(mode="exact")
    inp = box.input_json("d", seeds=(1,))
    fast = os.path.join(box.repo, "run_alphafold_fast.py")
    with open(fast, "w") as f:
        f.write("# a stale copy, not the kit's bytes\n")
    rc, err, _ = _run(
        [
            "pred", "--variant", "p2", "--mode", "exact", "--json_path", inp,
            "--output_dir", os.path.join(box.root, "o4"),
        ],
        capsys,
    )
    assert rc == 0, err
    assert hashlib.sha256(open(fast, "rb").read()).hexdigest() == _fast_script_sha() and "state=copied" in err
    stack._LAUNCHED.clear()
    stack._REPORT = None
    rc, err, _ = _run(
        [
            "pred", "--variant", "p2", "--mode", "exact", "--json_path", inp,
            "--output_dir", os.path.join(box.root, "o5"),
        ],
        capsys,
    )
    assert rc == 0 and "state=present" in err


def test_warm_fail_path(box, capsys):
    from af3_jax_opt import warm

    os.environ["STUB_FAIL"] = "1"
    try:
        res = warm.warm("p2", mode="exact")
    finally:
        del os.environ["STUB_FAIL"]
    assert (
        res["status"] == "FAIL"
        and res["exit_code"] == 7
        and res["reason"].startswith("model process exited 7; predictions=0 expected=25")
    )
    assert "WARM FAIL mode=exact variant=p2 key=" in warm.summary_line(
        res
    ) and "reason=model process exited 7" in warm.summary_line(res)
    stack._REPORT = None
    stack._LAUNCHED.clear()
    os.environ["STUB_FAIL"] = "1"
    try:
        rc, err, _ = _run(["warm", "--variant", "p2", "--mode", "exact"], capsys)
    finally:
        del os.environ["STUB_FAIL"]
    assert rc == 1 and "WARM FAIL" in err
    stack._REPORT = None
    stack._LAUNCHED.clear()
    assert _run(["warm", "--variant", "p2", "--mode", "turbo"], capsys)[0] == 2
    stack._REPORT = None
    stack._LAUNCHED.clear()
    rc, err, _ = _run(["warm", "--variant", "p2"], capsys)
    assert rc == 0 and "WARM PASS mode=fast" in err


def test_warm_partial_path(box, capsys):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("STUB_NO_ROW_LINES", "1")
        rc, err, _ = _run(["warm", "--variant", "p2", "--mode", "exact"], capsys)
    assert (
        rc == 0
        and "WARM PASS mode=exact" in err
        and re.search("WARNING: .*L1 printed no", err)
        and "allow_partial" not in err
        and "partial=cold_cache" in err
    ), err
    assert "record=" not in err and not os.path.exists(os.path.join(stack.cache_root(), "warm_records"))
    stack._REPORT = None
    stack._LAUNCHED.clear()
    rc, err, _ = _run(
        ["warm", "--variant", "p2", "--mode", "off", "--cache_dir", os.path.join(box.root, "warm_mine")], capsys
    )
    assert rc == 0 and "WARM PASS mode=off" in err and "partial=" not in err
    stack._REPORT = None
    stack._LAUNCHED.clear()
    rc, err, _ = _run(["warm", "--variant", "p2", "--mode", "off"], capsys)
    assert (
        rc == 0
        and "WARM SKIP mode=off" in err
        and "reason=mode_off_keeps_its_JAX_cache_in_each_run's_output_directory" in err
    )
    stack._REPORT = None
    stack._LAUNCHED.clear()
    mine = os.path.join(box.root, "my_class")
    rc, err, _ = _run(["warm", "--variant", "p2", "--mode", "exact", f"--cache_dir={mine}"], capsys)
    assert rc != 2 and f"cache={mine}" in err, err
    stack._REPORT = None
    stack._LAUNCHED.clear()
    rc, err, _ = _run(["warm", "--variant", "p2", "--mode", "exact"], capsys)
    warm_line = [ln for ln in err.splitlines() if "] WARM " in ln][0]
    assert rc == 0 and "WARM PASS mode=exact" in warm_line and "partial=" not in warm_line
    assert "partial=" not in err and "cold_cache" not in err
    stack._REPORT = None
    stack._LAUNCHED.clear()


def test_lever_evidence_gates_the_run(box, capsys):
    """Check that a missing optimization warns and a kernel that should be off fails the run."""
    import pytest
    from af3_jax_opt import modes as _m

    box.warm_cache(mode="exact")
    box.warm_cache(mode="fast")
    inp = box.input_json("g", seeds=(1,))
    out = os.path.join(box.root, "o_ev")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            _m, "pallas_levers", lambda kit=None: {"AF3P_GLU_T": "1", "AF3P_ATTN_CFG": "64,64,4,3", "AF3P_EXTRA": "1"}
        )
        rc, err, _ = _run(
            ["pred", "--variant", "p2", "--mode", "exact", "--json_path", inp, "--output_dir", out], capsys
        )
    assert rc == 0 and re.search("WARNING: .*: 2 enabled, out of 3", err)
    assert (
        "DONE status=ok" in err
        and "partial=levers_short" in err
        and "allow_partial=1" not in [x for x in err.splitlines() if " DONE " in x][0]
    )
    stack._REPORT = None
    stack._LAUNCHED.clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_m, "fpf_env", lambda kit=None: {"AF3_FLASHPAIRFORMER": "trimul", "AF3_DIFFUSION_HOIST": "1"})
        mp.setattr(
            _m,
            "mode_env",
            lambda mode: {"AF3_FLASHPAIRFORMER": "both", "AF3_DIFFUSION_HOIST": "1"} if mode == "fast" else {},
        )
        rc, err, _ = _run(
            ["pred", "--variant", "p2", "--mode", "fast", "--json_path", inp, "--output_dir", out], capsys
        )
    assert rc == 3 and "DONE status=partial" in err and "af3_flashpairformer mode=both, but expected trimul" in err
    stack._REPORT = None
    stack._LAUNCHED.clear()
    L1 = (
        "Featurisation prefetch enabled: 3 worker process(es), 4 item(s) ahead.\n"
        "Output writer enabled: result extraction and output writing run on one writer thread "
        "behind the next fold job."
    )
    sub = lambda d: {k: d[k] for k in ("ok", "reported", "reason")}
    assert sub(modes.lever_evidence("exact", [L1])) == {
        "ok": False,
        "reported": [L1, L1],
        "reason": "no LEVERS line: the launcher did not run",
    }
    assert (
        modes.lever_evidence("exact", [L1])["per_lever"]["GLUT"]["state"] == "skipped"
        and modes.lever_evidence("exact", [L1])["per_lever"]["L1"]["state"] == "on"
    )
    assert (
        modes.lever_evidence("exact", [])["reason"]
        == "no LEVERS line: the launcher did not run; L1 printed no 'Featurisation prefetch enabled:' line; WRITER "
        "printed no 'Output writer enabled:' line"
    )
    assert sub(modes.lever_evidence("fast", ["x", L1])) == {
        "ok": False,
        "reported": [L1, L1],
        "reason": "af3_flashpairformer didn't report that it started",
    }
    assert (
        modes.lever_evidence(
            "exact", ["[af3-jax-opt] LEVERS active=none af3_pallas_levers.py=x script=y sha256=z", L1]
        )["reason"]
        == "levers active=none: 0 enabled, out of 2"
    )
    assert modes.lever_evidence("off", []) == {"ok": True, "reported": [], "reason": None, "per_lever": {}}


def test_prediction_count_is_gated_against_the_inputs(box, capsys):
    """Check the expected prediction count is seeds times diffusion samples."""
    from af3_jax_opt import outputs

    inp = box.input_json("h", seeds=(1, 2, 3))
    out = os.path.join(box.root, "o_cnt")
    rc, err, _ = _run(["pred", "--variant", "p2", "--mode", "off", "--json_path", inp, "--output_dir", out], capsys)
    assert rc == 0 and "predictions=15/15" in err
    assert "predictions=15/15" in err and "failures=" not in err and "DONE status=ok" in err
    stack._REPORT = None
    stack._LAUNCHED.clear()
    out2 = os.path.join(box.root, "o_cnt_kit")
    rc, err, _ = _run(
        [
            "pred", "--variant", "p2", "--mode", "off", "--json_path", inp, "--output_dir", out2,
            "--num_diffusion_samples=1",
        ],
        capsys,
    )
    assert rc == 0 and "predictions=3/3" in err
    assert (
        outputs.expected_predictions(["--num_diffusion_samples=4"], 3) == 12
        and outputs.expected_predictions(["--x", "--num_diffusion_samples=1"], 7) == 7
    )
    assert outputs.expected_predictions(["--num_recycles=10"], 3) == 15 == outputs.expected_predictions([], 3)


def test_dattn_sites_are_expected_under_their_declared_impl_and_a_reused_output_dir_counts_this_pass_only(tmp_path):
    """Check DATTN's reported implementations and prediction counts in a reused output directory."""
    from af3_jax_opt import kernels, outputs
    from af3_jax_opt.inprocess import dattn

    exp = kernels.expected("fast", ["FPF_TRIATT", "FPF_TRIMUL", "DATTN"], "xla")
    reading = {**exp, "attn_impls": "cudnn,triton,xla"}
    sc = {
        "probe": reading,
        "probes": 1,
        "traps": {k: [] for k in kernels.TRAPS},
        "census": {"dpa": {"triton": 8}, "glu": {}, "lines": 1},
        "refused_inprocess": False,
    }
    lines = [
        dattn.census_line({"word": "fast", "traced": 53, "rows": {"tokamax@triton": 53}, "aside": {}, "uncovered": {}})
    ]
    assert lines[0] == "[af3-jax-opt] DATTN word=fast served=53 rows=tokamax@triton:53 aside=none uncovered=none"
    assert (
        kernels.lever_impls(["FPF_TRIATT", "DATTN"], lines) == {"DATTN": ("triton",)}
        and kernels.lever_impls(["FPF_TRIATT"], lines) == {}
        and kernels.lever_impls(["DATTN"], []) == {"DATTN": ()}
    )
    assert kernels.refusal(exp, sc, 0, lever_impls=kernels.lever_impls(["DATTN"], lines)) == []
    bare = kernels.refusal(exp, sc, 0)
    assert len(bare) == 1 and bare[0].startswith(
        "dpa_calls: 8 attention call(s) used implementation=triton, but expected xla"
    )
    assert kernels.refusal(exp, sc, 0, lever_impls=kernels.lever_impls(["DATTN"], [])) == bare
    sc2 = {**sc, "census": {"dpa": {"cudnn": 3}, "glu": {}, "lines": 1}}
    assert kernels.refusal(exp, sc2, 0, lever_impls=kernels.lever_impls(["DATTN"], lines))
    mixed = [
        dattn.census_line(
            {
                "word": "fast",
                "traced": 53,
                "rows": {"tokamax@triton": 5, "tokamax@xla": 48},
                "aside": {},
                "uncovered": {},
            }
        )
    ]
    exp_t = kernels.expected("fast", ["FPF_TRIATT", "FPF_TRIMUL", "DATTN"], "triton")
    sc3 = {
        **sc,
        "probe": {**exp_t, "attn_impls": "cudnn,triton,xla"},
        "census": {"dpa": {"triton": 5, "xla": 48}, "glu": {}, "lines": 1},
    }
    assert (
        kernels.lever_impls(["DATTN"], mixed) == {"DATTN": ("triton", "xla")}
        and kernels.refusal(exp_t, sc3, 0, lever_impls=kernels.lever_impls(["DATTN"], mixed)) == []
    )
    assert kernels.refusal(exp_t, sc3, 0, lever_impls=kernels.lever_impls(["DATTN"], lines))
    out = tmp_path / "out"
    old = out / "job" / "seed-1_sample-0"
    old.mkdir(parents=True)
    (old / "job_seed-1_sample-0_model.cif").write_text("x")
    (out / "job" / "seed-1_sample-1").mkdir()
    (out / "job" / "seed-1_sample-1" / "job_seed-1_sample-1_model.cif").write_text("x")
    before = outputs.prediction_files(str(out))
    assert (
        len(before) == 2
        and outputs.count_predictions(str(out)) == 2
        and outputs.count_predictions(str(out), before=before) == 0
    )
    new = out / "job_20260912_010203"  # Upstream writes a second run to a timestamped sibling directory.
    for smp in (0, 1):
        d = new / f"seed-1_sample-{smp}"
        d.mkdir(parents=True)
        (d / f"job_seed-1_sample-{smp}_model.cif").write_text("y")
    assert outputs.count_predictions(str(out)) == 4 and outputs.count_predictions(str(out), before=before) == 2
    # A model rewritten after the snapshot counts for this run.
    time.sleep(0.01)
    (old / "job_seed-1_sample-0_model.cif").write_text("z")
    assert outputs.count_predictions(str(out), before=before) == 3


def test_declared_full_fallback_is_a_named_aside_exit_0_and_norun_inference_exits_0(box, capsys):
    from af3_jax_opt import modes, settings

    inst = (
        "af3_flashpairformer: mode=both (TriangleMultiplication=FlashTriangleMultiplication, "
        "GridSelfAttention=FlashGridSelfAttention), jax 0.10.2 backend gpu"
    )
    L1 = "Featurisation prefetch enabled: 1 worker"
    wr = "Output writer enabled: result extraction"
    served480 = (
        (
            "[af3-jax-opt] SERVED trimul fused=0 fallback=24 triatt fused=0 fallback=24 "
            "fallback_shapes=trimul:480x480x128:bfloat16,triatt:480x480x128:bfloat16 hoist=2 tiles=own:9.0 cc=9.0 "
            "dattn=10 dattn_sites=diffusion:2,pairformer_single:8 ttr=14 ttr_routed=0 ttr_fallback=rows:480 sbf16=16 "
            "sbf16_sites=atom:12,token:4 txla=24 txla_rows=cuda_sm90a:20,k2b_aot:4 txla_aside=none atomattn=6 "
            "atomattn_sites=diffusion_decoder:2,diffusion_encoder:2,evoformer_encoder:2 atomattn_fallback=none "
            "hlog=2 hlog_dtype=float32 cshare=5 achoist=5 achoist_sites=enc:5,dec:5,passed:0 achoist_aside=none "
            "tcd=24 tcd_rows=cd_trimul:24 tcd_aside=none tcd_word=fast tcd_uncovered=none"
        )
        + "\n"
        "[af3-jax-opt] LNP served=150 word=fast rows=cd_ln:62,xla:88 units=msa:88,pair:58,tmpl:4 "
        "routed=adaptive:40,axis:2,channels:12 aside=none uncovered=none"
    )
    ev = modes.lever_evidence("fast", [inst, L1, wr, served480], modes.resolve("fast")["levers"])
    assert not ev["ok"] and ev["softened"], ev["reason"]
    assert (
        "FPF_TRIMUL aside:pad64:24 at trimul:480x480x128:bfloat16" in ev["fell_back"]
        and "FPF_TRIATT aside:pad64:24 at triatt:480x480x128:bfloat16" in ev["fell_back"]
        and "TTR aside at rows:480" in ev["fell_back"]
    )
    undeclared = modes.lever_evidence(
        "fast",
        [
            inst,
            L1,
            wr,
            served480.replace(
                "fallback_shapes=trimul:480x480x128:bfloat16,triatt:480x480x128:bfloat16", "fallback_shapes=none"
            ),
        ],
        modes.resolve("fast")["levers"],
    )
    assert (
        not undeclared["ok"]
        and not undeclared["softened"]
        and "FPF_TRIMUL not served: fused=0 fallback=24" in undeclared["reason"]
    )
    assert (
        settings.flag_false(["--norun_inference"], "run_inference")
        and settings.flag_false(["--run_inference=false"], "run_inference")
        and settings.flag_false(["--run_inference=0"], "run_inference")
    )
    assert (
        not settings.flag_false(["--run_inference=true"], "run_inference")
        and not settings.flag_false(["--norun_inference", "--run_inference"], "run_inference")
        and not settings.flag_false([], "run_inference")
    )
    inp = box.input_json("noinf", seeds=(1,))
    out = os.path.join(box.root, "o_noinf")
    rc, err, _ = _run(
        ["pred", "--variant", "p2", "--mode", "off", "--json_path", inp, "--output_dir", out, "--norun_inference"],
        capsys,
    )
    assert (
        rc == 0
        and "no inference requested (--norun_inference)" in err
        and "DONE status=ok" in err
        and "partial=no_inference_requested" in err
    ), err[-600:]


def test_expected_predictions_honours_num_seeds_and_both_flag_spellings(tmp_path):
    from af3_jax_opt import inputs, settings

    one = tmp_path / "one.json"
    one.write_text('{"dialect": "alphafold3", "version": 2, "name": "x", "modelSeeds": [7], "sequences": []}')
    d = tmp_path / "dir"
    d.mkdir()
    for i in range(2):
        (d / f"in{i}.json").write_text(
            '{"dialect": "alphafold3", "version": 2, "name": "y", "modelSeeds": [1], "sequences": []}'
        )
    assert (
        outputs.num_seeds(["--num_seeds=3"]) == 3 == outputs.num_seeds(["--json_path=x", "--num_seeds", "3"])
        and outputs.num_seeds([]) is None
    )
    assert inputs.seeds_in(str(one)) == 1 and inputs.seeds_in(str(one), outputs.num_seeds(["--num_seeds=3"])) == 3
    assert inputs.seeds_in(str(d), 4) == 8
    argv = ["--num_seeds=3", "--num_diffusion_samples=5"]
    assert outputs.expected_predictions(argv, inputs.seeds_in(str(one), outputs.num_seeds(argv))) == 15
    assert outputs.expected_predictions([], inputs.seeds_in(str(one), outputs.num_seeds([]))) == 1 * int(
        settings.upstream_defaults()["num_diffusion_samples"]
    )
    assert (
        outputs.expected_predictions(["--num_diffusion_samples", "2"], 3)
        == 6
        == outputs.expected_predictions(["--num_diffusion_samples=2"], 3)
    )
    assert (
        settings.flag_int(["--num_seeds=2", "--num_seeds=4"], "--num_seeds") == 4
        and settings.flag_int(["--num_seeds", "--other"], "--num_seeds") is None
    )


def test_unpinned_weights_warn_and_run(unpinned_box, capsys):
    from af3_jax_opt import variants

    rep = stack.check("off", "p2")
    assert (
        rep["active"]
        and rep["params"]["pinned"] is False
        and rep["params"]["matches_pin"] is False
        and rep["reason"] is None
    )
    assert len(rep["params"]["sha256"]) == 64 and rep["params"]["source"] == "variant"
    from af3_jax_opt import digest_memo

    assert (
        rep["params"]["sha256"] == stack.sha256_file(rep["params"]["file"])
        and rep["params"]["digest_cached_utc"] is None
    )
    table = json.load(open(os.path.join(unpinned_box.cache_root, digest_memo.MEMO_NAME)))
    assert table[digest_memo.stat_key(rep["params"]["file"])]["sha256"] == rep["params"]["sha256"]
    want = (
        f"[af3-jax-opt] WEIGHTS weights sha256={rep['params']['sha256'][:12]} NOT PINNED (speed and accuracy were "
        "only tested with the default weights)"
    )
    stack._REPORT = None
    rc, err, _ = _run(["check", "--variant", "p2", "--mode", "off"], capsys)
    assert rc == 0 and want in err and "NOT ACTIVE" not in err, err
    for mode in ("off", "exact"):
        # Reset state, since a process activates only one mode and variant.
        stack._REPORT = None
        stack._LAUNCHED.clear()
        if mode != "off":
            unpinned_box.warm_cache(mode=mode)
        inp = unpinned_box.input_json(f"unc_{mode}", seeds=(1,))
        out = os.path.join(unpinned_box.root, f"out_unc_{mode}")
        rc, err, _ = _run(["pred", "--variant", "p2", "--mode", mode, "--json_path", inp, "--output_dir", out], capsys)
        assert rc == 0 and want in err and "predictions=" in err, (mode, err)
        assert (
            stack._REPORT["params"]["pinned"] is False and stack._REPORT["params"]["sha256"] == rep["params"]["sha256"]
        )


def test_check_hashes_afresh_and_pred_reads_the_memo(unpinned_box, capsys, monkeypatch):
    from af3_jax_opt import digest_memo, variants

    calls = []
    real_digest = digest_memo.digest
    monkeypatch.setattr(
        digest_memo,
        "digest",
        lambda path, memo, refresh=False, hasher=digest_memo.sha256_file: calls.append((refresh, memo))
        or real_digest(path, memo, refresh=refresh, hasher=hasher),
    )
    rc, err, _ = _run(["check", "--variant", "p2", "--mode", "off"], capsys)
    assert rc == 0 and calls == [(True, unpinned_box.cache_root)] and "(cached digest" not in err, (calls, err)
    assert os.path.isfile(os.path.join(unpinned_box.cache_root, digest_memo.MEMO_NAME))
    stack._REPORT = None
    variants._DIGESTS.clear()
    calls.clear()
    inp = unpinned_box.input_json("memo_off", seeds=(1,))
    out = os.path.join(unpinned_box.root, "out_memo_off")
    rc, err, _ = _run(["pred", "--variant", "p2", "--mode", "off", "--json_path", inp, "--output_dir", out], capsys)
    assert rc == 0 and calls and calls[0] == (False, unpinned_box.cache_root), (calls, err)
    assert re.search(
        r"WEIGHTS weights sha256=[0-9a-f]{12} NOT PINNED \(speed and accuracy were only tested with the default weights\) \(cached digest \S+\)",
        err,
    ), err
    w = os.path.join(unpinned_box.params_root, "p2", variants.PARAMS_FILE)
    same_size_other_bytes = b"\x28\xb5\x2f\xfd" + b"q2"
    with open(w, "wb") as f:
        f.write(same_size_other_bytes)
    variants._DIGESTS.clear()
    pc = variants.check_params("p2")
    assert (
        pc["sha256"] == hashlib.sha256(same_size_other_bytes).hexdigest()
        and pc["pinned"] is False
        and pc["digest_cached_utc"] is None
    )


def test_a_memo_dir_the_process_cannot_use_is_named_and_the_digest_computed_afresh(
    unpinned_box, capsys, monkeypatch, tmp_path
):
    """Check that an unusable cache directory is reported and the weights checksum still computed."""
    from af3_jax_opt import variants

    # A regular file where the cache root's parent should be.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    monkeypatch.setenv("AF3_JAX_CACHE_ROOT", str(blocker / "cache"))
    variants._DIGESTS.clear()
    stack._REPORT = None
    rc, err, _ = _run(["check", "--variant", "p2", "--mode", "off"], capsys)
    real = stack.sha256_file(os.path.join(unpinned_box.params_root, "p2", variants.PARAMS_FILE))
    assert rc == 0 and f"WEIGHTS weights sha256={real[:12]} NOT PINNED" in err, err
    assert "checksum can't be cached, so each run computes it (NotADirectoryError: " in err, err
    assert "NOT ACTIVE" not in err and "Traceback" not in err


def test_pinned_weights_line(box, capsys):
    pinned = stack.pins()["variants"]["p2"]["converted"]["sha256"]
    want = f"[af3-jax-opt] WEIGHTS weights=p2 sha256={pinned[:12]} (pinned)"
    rc, err, _ = _run(["check", "--variant", "p2", "--mode", "off"], capsys)
    assert rc == 0 and want in err, err
    stack._REPORT = None
    inp = box.input_json("cert", seeds=(1,))
    out = os.path.join(box.root, "out_cert")
    rc, err, _ = _run(["pred", "--variant", "p2", "--mode", "off", "--json_path", inp, "--output_dir", out], capsys)
    assert rc == 0 and want in err and stack.check("off", "p2")["params"]["pinned"] is True


def test_missing_weights_refuse_by_name(box, capsys, tmp_path):
    from af3_jax_opt import variants

    os.remove(os.path.join(box.params_root, "p2", variants.PARAMS_FILE))
    rc, err, _ = _run(["check", "--variant", "p2", "--mode", "off"], capsys)
    assert rc == 3 and "NOT ACTIVE" in err and f"{variants.PARAMS_FILE} not found in {box.params_root}/p2" in err, err
    empty = tmp_path / "myweights"
    empty.mkdir()
    stack._REPORT = None
    rc, err, _ = _run(["check", "--variant", "p2", "--mode", "exact", "--model_dir", str(empty)], capsys)
    assert rc == 3 and "NOT ACTIVE" in err and f"{variants.PARAMS_FILE} not found in --model_dir {empty}" in err, err
    stack._REPORT = None
    inp = box.input_json("miss", seeds=(1,))
    rc, err, _ = _run(
        [
            "pred", "--variant", "p2", "--mode", "off", f"--model_dir={empty}", "--json_path", inp,
            "--output_dir", str(tmp_path / "o"),
        ],
        capsys,
    )
    assert rc == 3 and "NOT ACTIVE" in err and not os.path.exists(box.record), err


def test_callers_model_dir_is_always_accepted(box, capsys, tmp_path):
    from af3_jax_opt import variants

    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / variants.PARAMS_FILE).write_bytes(b"\x28\xb5\x2f\xfd" + b"my own weights")
    rc, err, _ = _run(["check", "--variant", "p2", "--mode", "off", "--model_dir", str(mine)], capsys)
    assert rc == 0 and "WEIGHTS weights sha256=" in err and "NOT PINNED" in err, err
    rep = stack.check("off", "p2", model_dir=str(mine))
    assert (
        rep["active"]
        and rep["params"]["dir"] == str(mine)
        and rep["params"]["source"] == "model_dir"
        and rep["params"]["pinned"] is False
    )
    stack._REPORT = None
    inp = box.input_json("mdir", seeds=(1,))
    out = str(tmp_path / "out_mdir")
    rc, err, _ = _run(
        ["pred", "--variant", "p2", "--mode", "off", "--json_path", inp, "--output_dir", out, f"--model_dir={mine}"],
        capsys,
    )
    assert rc == 0 and "NOT PINNED" in err, err
    rec = box.stub_record()
    assert rec["flags"].count(f"--model_dir={mine}") == 1 and not [
        t for t in rec["flags"] if t.startswith("--model_dir=") and t != f"--model_dir={mine}"
    ]
    assert "--of3_weights" in rec["flags"]
    assert (
        stack._REPORT["params"]["dir"] == str(mine)
        and stack._REPORT["params"]["source"] == "model_dir"
        and stack._REPORT["params"]["pinned"] is False
    )
    stack._REPORT = None
    rc, err, _ = _run(
        ["pred", "--variant", "p2", "--mode", "off", "--json_path", inp, "--output_dir", out, "--of3_weights"], capsys
    )
    assert rc != 2, err


@pytest.mark.parametrize("mode", ["off", "exact"])
def test_pred_prints_one_phase_line_per_item_on_every_route(box, capsys, mode):
    from af3_jax_opt import report

    if mode != "off":
        box.warm_cache(mode=mode)
    inp = box.input_json("a", seeds=(1, 2))
    out = os.path.join(box.root, "out_phase_" + mode)
    rc, err, _ = _run(["pred", "--variant", "p2", "--mode", mode, "--json_path", inp, "--output_dir", out], capsys)
    assert rc == 0, err
    phase = [ln for ln in err.splitlines() if ln.startswith("[af3-jax-opt] PHASE ")]
    assert phase == [
        f"[af3-jax-opt] PHASE item=a seed={s} lm_s=- trunk_s=NA sampler_s=NA conf_s=NA total_s=1.23" for s in (1, 2)
    ], (mode, phase)
    notes = [ln for ln in err.splitlines() if ln.startswith("[af3-jax-opt] PHASE-NOTE ")]
    assert [ln.split()[2] for ln in notes] == list(report.NOT_SEPARABLE) and all(
        " not separable: " in ln for ln in notes
    ), (mode, notes)
    assert err.index("PHASE-NOTE") < err.index("[af3-jax-opt] PHASE item=")
    assert re.findall(r"\] PHASE item=\S+ seed=(\d+)", err) == ["1", "2"] and "[af3-jax-opt] DONE status=ok" in err


def test_phase_line_grammar():
    from af3_jax_opt import report

    assert (
        report.phase_line(7, 83.456, job="2PV7 dimer")
        == "[af3-jax-opt] PHASE item=2PV7_dimer seed=7 lm_s=- trunk_s=NA sampler_s=NA conf_s=NA total_s=83.46"
    )
    assert (
        report.phase_line(7, 83.456).startswith("[af3-jax-opt] PHASE item=unnamed seed=7 ")
        and report.phase_line(7, 83.456).endswith("total_s=83.46")
        and report.PHASE_FIELDS == ("lm_s", "trunk_s", "sampler_s", "conf_s")
    )
    assert cli.JOB_RX.search("\nRunning fold job 2PV7...\n").group(1) == "2PV7" and not cli.JOB_RX.search(
        "Running fold job 2PV7 took 3 s"
    )


def test_off_with_the_forks_own_cache_and_buckets_stated(box, capsys):
    from af3_jax_opt import settings

    inp = box.input_json("dflt", seeds=(1,))
    out = os.path.join(box.root, "out_default")
    fork_cache = os.path.join(box.root, "tmp_alphafold_cache")
    fork_buckets = "--buckets=" + ",".join(str(b) for b in settings.upstream_buckets())
    rc, err, _ = _run(
        [
            "pred", "--variant", "p2", "--mode", "off", "--json_path", inp, "--output_dir", out,
            f"--cache_dir={fork_cache}", fork_buckets,
        ],
        capsys,
    )
    assert rc == 0, err
    rec = box.stub_record()
    assert (
        [f for f in rec["flags"] if f.startswith("--cache_dir")] == [f"--cache_dir={fork_cache}"]
        and rec["cwd"] == os.getcwd()
        and rec["flags"][-1] == fork_buckets
    )
    assert f"cache={fork_cache}" in err and "autotune=caller_cache_dir" in err
    # The caller's --buckets comes last and wins.
    assert f"[af3-jax-opt] BUCKETS buckets={fork_buckets.split('=', 1)[1]} source=caller occurrences=2" in err


def test_peak_item_lines_grammar():
    from af3_jax_opt import report

    assert report.peak_item_lines({"status": "ok", "peak_alloc_gb": 42.949672960}, ["2PV7"]) == [
        "[af3-jax-opt] PEAK item=2PV7 inuse_gib=40.00"
    ]
    many = report.peak_item_lines({"status": "ok", "peak_alloc_gb": 42.949672960}, ["a", "b"])
    assert len(many) == 1 and many[0].startswith(
        "[af3-jax-opt] PEAK-NOTE scope=pass items=2 inuse_gib=40.00 per_item=unavailable("
    )
    assert report.peak_item_lines({"status": "no_backend_record"}, ["a"]) == []


import shutil  # noqa: E402


def test_tokamax_line_names_the_class_table_on_every_route(box, capsys):
    from af3_jax_opt import det, warm

    res = warm.warm("p2", mode="exact")
    err = capsys.readouterr().err
    tk = os.path.join(box.cache_dir("exact"), "tokamax_autotune.json")
    assert (
        res["status"] == "PASS"
        and res["tokamax"]["state"] == "written"
        and res["tokamax"]["autotune"] == "saved"
        and res["tokamax"]["entries"] == 1
        and os.path.isfile(tk)
    )
    assert (
        f"[af3-jax-opt] TOKAMAX table={tk} state=written entries=1 "
        f"sha256={det.tokamax_table(box.cache_dir('exact'))['sha256'][:16]} policy=heuristics autotune=saved" in err
    )
    sha = det.tokamax_table(box.cache_dir("exact"))["sha256"]
    stack._REPORT = None
    stack._LAUNCHED.clear()
    rc, err, _ = _run(
        [
            "pred", "--variant", "p2", "--mode", "exact", "--json_path", box.input_json("a", seeds=(1,)),
            "--output_dir", os.path.join(box.root, "o1"),
        ],
        capsys,
    )
    assert (
        rc == 0
        and f"[af3-jax-opt] TOKAMAX table={tk} state=loaded entries=1 sha256={sha[:16]} "
        "policy=heuristics autotune=loaded"
        in err
    )
    assert (
        f"state=loaded entries=1 sha256={sha[:16]}" in err.replace("entries=0", "entries=1")
        and det.tokamax_table(box.cache_dir("exact"))["sha256"] == sha
    )
    shutil.rmtree(box.cache_dir("exact"))
    stack._REPORT = None
    stack._LAUNCHED.clear()
    os.environ["STUB_TOKAMAX"] = "unavailable"
    try:
        rc, err, _ = _run(
            [
                "pred", "--variant", "p2", "--mode", "exact", "--json_path", box.input_json("b", seeds=(1,)),
                "--output_dir", os.path.join(box.root, "o2"), "--allow-partial",
            ],
            capsys,
        )
    finally:
        del os.environ["STUB_TOKAMAX"]
    assert (
        rc == 0
        and f"[af3-jax-opt] TOKAMAX table={tk} state=absent entries=na sha256=none policy=heuristics "
        "autotune=unavailable:RuntimeError"
        in err
    )
    stack._REPORT = None
    stack._LAUNCHED.clear()
    rc, err, _ = _run(
        [
            "pred", "--variant", "p2", "--mode", "off", "--json_path", box.input_json("c", seeds=(1,)),
            "--output_dir", os.path.join(box.root, "o3"),
        ],
        capsys,
    )
    assert (
        rc == 0
        and "[af3-jax-opt] TOKAMAX table=none state=absent entries=na sha256=none policy=heuristics autotune=none"
        in err
    )


def test_warm_json_path_warms_that_input_not_the_kits_example(box, capsys):
    inp = box.input_json("wj", seeds=(1, 2))
    rc, err, _ = _run(["warm", "--variant", "p2", "--mode", "fast", "--json_path", inp], capsys)
    cmd = [ln for ln in err.splitlines() if ln.startswith("[af3-jax-opt] COMMAND ")][-1]
    assert rc == 0 and f"--json_path={os.path.abspath(inp)}" in cmd and "--input_dir=" not in cmd, cmd
    assert "WARM PASS" in err and " predictions=10 " in err, err[-1500:]
    rc2, err2, _ = _run(
        ["warm", "--variant", "p2", "--mode", "fast", "--json_path", inp, "--input_dir", os.path.dirname(inp)], capsys
    )
    assert rc2 == 2 and "warm takes --json_path or --input_dir, but not both" in err2


def test_pair_stack_switches_carry_the_modes_tier_word():
    """Check pair-stack environment variables take their value from the mode."""
    from af3_jax_opt import modes

    fast = modes.lever_env("fast", modes.levers_of("fast"))
    assert fast["AF3_JAX_TRIMUL_CD"] == "fast" and fast["AF3_JAX_TRIATT_XLA"] == "fast"
    # In `big` mode, region `fast` uses the `fast` configuration and cache.
    big = modes.resolve(modes.BIG, "/c", region="fast")
    assert big["env"]["AF3_JAX_TRIMUL_CD"] == "fast" and big["env"]["AF3_JAX_TRIATT_XLA"] == "fast", big["env"]
    reach = modes.resolve(modes.BIG, "/c", region="reach", size={"n_padded": 3072, "n_gpu": 1})
    assert reach["env"].get("AF3_JAX_TRIATT_XLA") == "big" and "AF3_JAX_TRIMUL_CD" not in reach["env"], reach["env"]
    src_cd = open(os.path.join(os.path.dirname(modes.__file__), "inprocess", "trimul_cd.py")).read()
    src_tx = open(os.path.join(os.path.dirname(modes.__file__), "inprocess", "triatt_xla.py")).read()
    for src in (src_cd, src_tx):
        assert "CC_FLOOR" not in src and "ROW_WHEN_UNCOVERED" not in src and "compute_capability()" not in src
