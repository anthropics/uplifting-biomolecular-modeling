"""Tests for the log lines that report.py prints."""

from progen2_opt import report


def test_report_lines():
    rep = {
        "active": True,
        "mode": "exact",
        "variant": "small",
        "route": "score",
        "kit_line": "score=forward:fast_scoring+fused_ops",
        "stack": {"torch": "2.8.0+cu128", "transformers": "4.16.2", "tokenizers": "0.10.3"},
        "gpu": {"name": "NVIDIA H100 80GB HBM3", "sm": "sm90"},
        "card_class": "h100",
        "optimizations": {"sample": [], "score": ["rotary_tables"]},
        "applied": "configured",
        "package_home": "/t/progen2/opt",
        "kit_dirs": {
            "scoring": "/t/progen2/opt/forward/progen2_engines/progen2/kits/fast_scoring",
            "serving": "/t/progen2/opt/serving/sampling_pipeline",
        },
    }
    line = report.activation_line(rep)
    assert (
        line == "[progen2-opt] ACTIVE mode=exact variant=small route=score "
        "kit=opt/forward/progen2_engines/progen2/kits/fast_scoring on=rotary_tables"
    ), line
    assert report.stack_line(rep).startswith(
        "[progen2-opt] stack torch=2.8.0+cu128 transformers=4.16.2 tokenizers=0.10.3"
    ) and "gpu_class=h100" in report.stack_line(rep)
    rep2 = dict(rep, route="sample", optimizations={"sample": ["oneread_mmap", "static_kv"], "score": []})
    assert (
        report.activation_line(rep2)
        == "[progen2-opt] ACTIVE mode=exact variant=small route=sample kit=opt/serving/sampling_pipeline "
        "on=oneread_mmap,static_kv"
    )
    assert (
        report.activation_line({"active": False, "mode": "exact", "reason": "why"})
        == "[progen2-opt] NOT ACTIVE: why (mode=exact variant=None); " + report.REFUSED_ESCAPE
    )
    assert (
        report.activation_line(
            {"active": False, "mode": "off", "variant": "small", "reason": "mode off: running the original code"}
        )
        == "[progen2-opt] NOT ACTIVE: mode off: running the original code (mode=off variant=small)"
    )
    assert report.ready_line("small", 3.14159) == "[progen2-opt] ready variant=small t=3.14s"
    assert (
        report.load_line("xlarge", 24.514, [64], 512)
        == "[progen2-opt] load variant=xlarge t=24.51s slots=64 max_length=512"
    )
    assert report.load_line(
        "small", 9.8, [1, 2, 4], 256
    ) == "[progen2-opt] load variant=small t=9.80s slots=1,2,4 max_length=256" and report.load_line(
        "small", 9.8, [], 256
    ).endswith("slots=- max_length=256")
    assert report.KIT_MODULES == (
        "progen2_engines.progen2.kits.fast_scoring",
        "progen2_engines.progen2.kits.fused_ops",
        "progen2_decode",
        "sampler_exact",
        "oneread_loader",
        "kit_t1",
    )
    assert report.item_line("ctx1_L256", 1.23456) == "[progen2-opt] item ctx1_L256 1.235s"
    assert (
        report.exit_line("off", "sample", 3, []) == "[progen2-opt] EXIT mode=off route=sample items=3 kit_modules=none"
    )
    assert (
        report.score_ok_line(2, 4, {"calls": 4, "eager": 4})
        == "[progen2-opt] score path ok units=2 forwards=4 counters=calls=4,eager=4"
    )
    assert report.exit_tally_line().startswith("[progen2-opt] EXIT mode=")
    line = report.partial_line(
        [
            "the rotary embeddings differ from the original's at 3/1024 sequence lengths (starting with [5, 9])",
            "internal error: unexpected number of forward passes",
        ],
        "the results were kept",
        "exact",
        "small",
        "score",
    )
    assert line == (
        "[progen2-opt] NOT ACTIVE: a self-check failed (partial activation): the rotary embeddings differ from the "
        "original's at 3/1024 sequence lengths (starting with [5, 9]); internal error: unexpected number of forward "
        "passes; the results were kept (mode=exact variant=small route=score)"
    )
    assert (
        line.startswith("[progen2-opt] NOT ACTIVE: a self-check failed (partial activation): ")
        and line.endswith("(mode=exact variant=small route=score)")
        and "allow" not in line
    )
    assert not hasattr(report, "partial_allowed_line")
    assert (
        report.refused_line("the optimized code stopped: drift")
        == "[progen2-opt] NOT ACTIVE: the optimized code stopped: drift; " + report.REFUSED_ESCAPE
    )
    # By default, rejection messages say how to run upstream with `--mode off`.
    assert report.REFUSED_ESCAPE == "use --mode off to run the original code" and report.refused_line("x").endswith(
        "--mode off to run the original code"
    )
    assert (
        report.refused_line("KitRefused: drift", "exact", "small", "score")
        == "[progen2-opt] NOT ACTIVE: KitRefused: drift (mode=exact variant=small route=score); "
        + report.REFUSED_ESCAPE
    )
    assert report.refused_line(
        "the original ProGen2 files are modified or missing (sample.py: 1234abcd != 6451430c)",
        "off",
        "small",
        "score",
        escape="restore them",
    ) == (
        "[progen2-opt] NOT ACTIVE: the original ProGen2 files are modified or missing (sample.py: 1234abcd != "
        "6451430c) (mode=off variant=small route=score); restore them"
    )


def test_engagement_lines():
    import io

    rep = {
        "active": True,
        "mode": "exact",
        "variant": "small",
        "route": "score",
        "kit_line": "score=forward:fast_scoring+fused_ops",
        "stack": {"torch": "2.9.0+cu128", "transformers": "4.16.2", "tokenizers": "0.10.3", "python": "3.9.23"},
        "gpu": {"name": "NVIDIA RTX 6000 Ada", "sm": "sm89"},
        "card_class": "other",
        "stack_key": "torch2.9.0-cu128-sm89",
        "applied": "deferred",
        "optimizations": {"sample": [], "score": ["rotary_tables", "one_forward_per_direction", "ew:gelu", "ew:ln"]},
        "notes": [
            "the optimizations were tested with other versions (torch is 2.9.0+cu128, tested with 2.8.0+cu128)",
            "these settings differ from the tested defaults: fp16=false",
        ],
        "package_home": "/t/progen2/opt",
        "kit_dirs": {
            "scoring": "/t/progen2/opt/forward/progen2_engines/progen2/kits/fast_scoring",
            "serving": "/t/progen2/opt/serving/sampling_pipeline",
        },
    }
    err = io.StringIO()
    assert report.log_activation(rep, stream=err) == (
        "[progen2-opt] stack torch=2.9.0+cu128 transformers=4.16.2 tokenizers=0.10.3 python=3.9.23 gpu=NVIDIA RTX "
        "6000 Ada(sm89) gpu_class=other stack_key=torch2.9.0-cu128-sm89 applied=deferred notes=the optimizations "
        "were tested with other versions (torch is 2.9.0+cu128, tested with 2.8.0+cu128); these settings differ from "
        "the tested defaults: fp16=false"
    )
    line = report.log_active(
        rep,
        ["rotary_tables", "one_forward_per_direction", "ew:gelu", "ew:ln"],
        notes=[
            (
                "the custom kernels are compiled from PTX (compute_90) at run time, because this GPU (sm_120) has no "
                "prebuilt code in libew_progen2.so"
            )
        ],
        stream=err,
    )
    assert line == (
        "[progen2-opt] ACTIVE mode=exact variant=small route=score "
        "kit=opt/forward/progen2_engines/progen2/kits/fast_scoring on=rotary_tables,one_forward_per_direction,ew:gelu,ew:ln "
        "notes=the custom kernels are compiled from PTX (compute_90) at run time, because this GPU (sm_120) has no "
        "prebuilt code in libew_progen2.so"
    )
    assert (
        report.activation_line(rep) == line
        and rep["on"] == ["rotary_tables", "one_forward_per_direction", "ew:gelu", "ew:ln"]
        and rep["apply_notes"]
        == [
            (
                "the custom kernels are compiled from PTX (compute_90) at run time, because this GPU (sm_120) has no "
                "prebuilt code in libew_progen2.so"
            )
        ]
    )
    report.log_active(rep, ["x"], stream=err)  # A second call prints nothing.
    assert err.getvalue().splitlines() == [report.stack_line(rep), line]
    assert (
        report.active_line("exact", "small", "sample", "opt/serving/sampling_pipeline", ["oneread_mmap", "sampler_exact"])
        == "[progen2-opt] ACTIVE mode=exact variant=small route=sample kit=opt/serving/sampling_pipeline "
        "on=oneread_mmap,sampler_exact"
    )
    # Modes never run a subset of their optimizations.
    assert " off=" not in line and not hasattr(report, "off_words") and not hasattr(report, "levers_off_line")
    words = report.cannot_run_words(
        [("oneread_mmap", "the loader could not be imported"), ("static_kv", "its folder is missing")]
    )
    assert (
        words
        == "oneread_mmap cannot run: the loader could not be imported; static_kv cannot run: its folder is missing"
    )
    assert report.refused_line(f"{words}. Nothing was generated", "exact", "small", "sample") == (
        "[progen2-opt] NOT ACTIVE: oneread_mmap cannot run: the loader could not be imported; static_kv cannot run: "
        "its folder is missing. Nothing was generated (mode=exact variant=small route=sample); " + report.REFUSED_ESCAPE
    )
    cpu = {
        "active": False,
        "mode": "exact",
        "variant": "small",
        "route": "score",
        "reason": "--device cpu: the optimizations need an NVIDIA GPU",
        "escape": "use --mode off --device cpu to run the original code on the CPU",
    }
    assert (
        report.activation_line(cpu)
        == "[progen2-opt] NOT ACTIVE: --device cpu: the optimizations need an NVIDIA GPU (mode=exact variant=small "
        "route=score); use --mode off --device cpu to run the original code on the CPU"
    )
    assert report.activation_line(
        dict(cpu, dry_run=True, kit_line="k", optimizations={"score": []}, would_refuse=cpu["reason"])
    ).endswith("would_refuse='--device cpu: the optimizations need an NVIDIA GPU'")


def test_peak_line():
    assert (
        report.peak_line("gen-007", 43.129, 45.9, 4242)
        == "[progen2-opt] PEAK item=gen-007 alloc_gib=43.13 reserved_gib=45.90 pid=4242"
    )


def test_status_lines_are_hidden_by_default(monkeypatch, capsys):
    monkeypatch.delenv("MODEL_OPT_VERBOSE")
    rep = {"active": True, "mode": "exact", "variant": "small", "route": "score", "notes": ["untested GPU"]}
    report.log_activation(rep)
    active = report.log_active(rep, ["rotary_tables"])
    report.status("hidden")
    report._print_exit_tally()
    assert capsys.readouterr().err.splitlines() == ["[progen2-opt] note: untested GPU", active]
