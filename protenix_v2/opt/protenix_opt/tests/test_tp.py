"""CPU tests for the multi-GPU tensor-parallel path (`--n_gpu` > 1 under mode `big`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

import protenix_opt
from protenix_opt import _autoload, cli, det, kits, stack, tp
from protenix_opt.tests.test_cli_passthrough import fake_stock  # noqa: F401  # Fixture that stubs the upstream CLI.

BANNER = (
    "[launch_core] P={n} torch=2.13.0+cu130 cuda=13.0 nccl=2.29.7 python=3.11.5 env={{}}\n"
    "[launch] layout block B = 128 for N~1592, P={n} (auto: largest of 128/64/32/16 with no empty rank)\n"
    "[launch] TRIMUL/TRIATT env: N~1592 P={n} shard=0.6GB bcache=device\n"
)
RANK = "[launch_core] rank {r}/{n} device=cuda:{r} name=NVIDIA H100 80GB HBM3 cc=9.0 mem=79.2 GiB driver=580.95.05\n"
ROUTE = "".join(
    f"[protenix-opt] TP-ROUTE {m} -> {c} names={len(ns)} "
    "core=/venv/lib/python3.11/site-packages/opt_core/mem/rowpair/x.py\n"
    for m, (c, ns) in tp.tp_route.ROUTES.items()
)
ROUTE += "".join(
    f"[protenix-opt] TP-BIND {m} -> {b} names={len(ns)} core=?\n" for m, (b, ns) in tp.tp_route.BIND.items()
)
APPLIED = (
    ROUTE + "[ptx_tp r{r}] APPLIED P={n} feat=bcast relp=lazy zinit_recompute=0 extras=['atom_local'] seams: "
    "pairformer=tp msa=tp diffusion=tp confidence=tp summary=tp trimul=tp triatt=tp rowlocal=tp trunk=tp\n"
)
EFFECTIVE = (
    "per-rank peak alloc GiB = [19.062, 18.91] (max 19.06)  [N_token=1592, P={n}, seams: pairformer=tp "
    "msa=tp diffusion=tp confidence=tp summary=tp trimul=tp triatt=tp rowlocal=tp trunk=tp; tiling: "
    "N~1592 P={n} shard=0.6GB]\n"
)
RANKS_ON_ONE_LINE = (
    "[launch_core] rank 1/2 device=cuda:1 name=NVIDIA H100 80GB HBM3 cc=9.0 mem=79.2 GiB "
    "driver=580.95.05[launch_core] rank 0/2 device=cuda:0 name=NVIDIA H100 80GB HBM3 cc=9.0 "
    "mem=79.2 GiB driver=580.95.05\n"
)


def _phase_log(
    tp_dir,
    r,
    phases=("trunk_start", "trunk_end", "diffusion_start", "diffusion_end", "confidence_start", "confidence_end"),
):
    with open(os.path.join(tp_dir, f"phases_rank{r}.jsonl"), "w") as fh:
        for i, p in enumerate(phases):
            fh.write(json.dumps({"t": i, "rank": r, "phase": p, "cuda": {"max_alloc_GiB": 1.0 + i}}) + "\n")


def _run_dir(tmp_path, n=2, ranks=None, logs=None, applied=None, extra=""):
    out = tmp_path / "out"
    tp_dir = out / tp.PHASE_LOG_DIR
    tp_dir.mkdir(parents=True)
    text = (
        BANNER.format(n=n)
        + "".join(RANK.format(r=r, n=n) for r in (range(n) if ranks is None else ranks))
        + "".join(APPLIED.format(r=r, n=n) for r in (range(n) if applied is None else applied))
        + EFFECTIVE.format(n=n)
        + extra
    )
    (tp_dir / tp.LAUNCH_LOG).write_text(text)
    for r in range(n) if logs is None else logs:
        _phase_log(str(tp_dir), r)
    return str(out)


def test_split_n_gpu_forms_and_refusals():
    assert tp.split_n_gpu(["--n_gpu", "4", "pred", "-i", "x"]) == (4, ["pred", "-i", "x"])
    assert tp.split_n_gpu(["pred", "--n_gpu=2"]) == (2, ["pred"])
    assert tp.split_n_gpu(["pred", "--n_gpu", "1"]) == (1, ["pred"]), (
        "an explicit --n_gpu 1 is accepted (the single-GPU line)"
    )
    assert tp.split_n_gpu(["pred"]) == (None, ["pred"])
    for bad in (["--n_gpu"], ["--n_gpu", "two"], ["--n_gpu", "0"], ["--n_gpu=-1"]):
        with pytest.raises(tp.TpError):
            tp.split_n_gpu(bad)
    with pytest.raises(tp.TpError):
        tp._positive_int("2.5", "--n_gpu")


def test_selection_flag_env_default_and_disagreement():
    assert tp.selection(2, {}) == (2, tp.FLAG_NGPU)
    assert tp.selection(None, {tp.ENV_NGPU: "3"}) == (3, tp.ENV_NGPU)
    assert tp.selection(None, {}) == (1, "default"), (
        "absent --n_gpu == --n_gpu 1 (explicit default, never auto-detected)"
    )
    assert tp.selection(1, {}) == (1, tp.FLAG_NGPU)
    assert tp.selection(2, {tp.ENV_NGPU: "2"}) == (2, tp.FLAG_NGPU)
    with pytest.raises(tp.TpError):
        tp.selection(2, {tp.ENV_NGPU: "3"})
    with pytest.raises(tp.TpError):
        tp.n_gpu_from_env({tp.ENV_NGPU: "many"})
    assert tp.DEFAULT_NGPU == 1 and tp.FLAG_NGPU == "--n_gpu" and tp.ENV_NGPU == "PROTENIX_OPT_N_GPU"


def test_refusal_rule_and_line_selection():
    """Check that n_gpu > 1 requires `big`, with opt_core's exact message."""
    from opt_core.mem import ngpu

    assert tp.refusal("fast", 1) is None and tp.refusal("exact", 1) is None and tp.refusal("off", 1) is None, (
        "n_gpu 1 runs under any mode"
    )
    assert tp.refusal("big", 1) is None and tp.refusal("big", 2) is None and tp.refusal("big", 8) is None
    for mode in ("exact", "fast", "off"):
        assert tp.refusal(mode, 2) == "refused: --n_gpu > 1 requires --mode big" == ngpu.REFUSE_MODE
    assert (
        tp.line_selected("big", 2)
        and not tp.line_selected("big", 1)
        and not tp.line_selected("big", None)
        and not tp.line_selected("fast", 2)
    )
    assert tp.LINE_MODE == "big" and tp.BASE_MODE == "fast" and tp.LINE_ARGS == ("--lazy-relp", "--lift-guard")


def test_active_fields_token_text_is_exact(monkeypatch):
    from protenix_opt import report

    monkeypatch.delenv(tp.HASHSEED_ENV, raising=False)
    assert (
        tp.active_fields(2) == "n_gpu=2 sharding=rowpair"
        and tp.active_fields(4) == "n_gpu=4 sharding=rowpair"
        and tp.active_fields(8) == "n_gpu=8 sharding=rowpair"
    )
    assert tp.active_fields(1) == "n_gpu=1 sharding=none"
    assert tp.SCHEME == "rowpair" and tp.IMPL == "ptx_tp" and tp.STRATEGY == "F7.tensor_parallel"
    assert (
        report.ngpu_fields({}) == "n_gpu=1 sharding=none"
        and report.ngpu_fields({"n_gpu": 2, "sharding": "rowpair"}) == "n_gpu=2 sharding=rowpair"
    )
    base = {
        "active": True,
        "mode": "big",
        "protenix_version": "2.0.0",
        "gpu": None,
        "levers_applied": ["deadskip"],
        "levers_fallback": [],
    }
    assert " n_gpu=1 sharding=none " in report.activation_line(base) and " n_gpu=1 sharding=none " in report.final_line(
        base
    )
    assert (
        "ACTIVE mode=big line=tp n_gpu=2 sharding=rowpair impl=ptx_tp "
        "routed=dist,blockreduce,bcast,contract->opt_core.mem.rowpair "
        "bound=trunk,template,diffusion,pairformer,msa->protenix_opt.tp_bind across_P=tier2(gemm_m=rows_per_rank) "
        "inplace_chunk=256 noise_sync=bcast launcher=torchrun_loopback hashseed=0 source=default ranks=2 base=fast "
        in tp.active_line("[protenix-opt]", 2, base)
    )


def test_rank_env_composes_the_base_mode_through_the_env_route(monkeypatch, tmp_path):
    monkeypatch.setenv(tp.ENV_NGPU, "2")
    monkeypatch.setenv("PYTHONPATH", "/elsewhere")
    monkeypatch.setenv("PROTENIX_OPT", "big")
    env = tp.rank_env(
        2, str(tmp_path), exports={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PTX_FPF_XL": "1"}
    )
    assert env["PROTENIX_OPT"] == tp.BASE_MODE, "every rank activates the base mode through the installed .pth"
    assert tp.ENV_NGPU not in env, "a rank is not a selection"
    assert env["PYTHONPATH"].split(":") == [tp.unit_dir(), "/elsewhere"], "the unit first on the ranks' path"
    assert env["PTX_TP_PHASE_LOG"] == os.path.join(str(tmp_path), tp.PHASE_LOG_DIR)
    assert env["PTX_LEVER_REPORT"] == os.path.join(str(tmp_path), tp.PHASE_LOG_DIR, tp.LEVER_REPORT)
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True", (
        "the allocator policy precedes the rank's CUDA initialisation"
    )
    assert env["PTX_BLK_GRAPH"] == "0" and env["PTX_SAMPLER_GRAPH"] == "0", (
        "the graph levers stay uninstalled in every rank (TP_DROPPED)"
    )
    assert "PTX_FPF_XL" not in env, (
        "only the pre-CUDA keys are exported by the parent; the rank's own activation exports the rest"
    )


HASHSEED_CASES = (  # Cases of (parent PYTHONHASHSEED, rank value, expected ACTIVE line fields).
    (None, "0", "hashseed=0 source=default ranks=2"),
    ("7", "7", "hashseed=7 source=inherited ranks=2"),
    # `random` would give each rank a different seed, so it becomes 0.
    ("random", "0", "hashseed=0 source=default parent='random' ranks=2"),
    ("", "0", "hashseed=0 source=default ranks=2"),
    ("007", "7", "hashseed=7 source=inherited ranks=2"),
    ("4294967295", "4294967295", "hashseed=4294967295 source=inherited ranks=2"),
    ("4294967296", "0", "hashseed=0 source=default parent='4294967296' ranks=2"),
    ("-1", "0", "hashseed=0 source=default parent='-1' ranks=2"),
    # Rejected values are quoted, truncated to 16 characters.
    ("seed with spaces and length", "0", "hashseed=0 source=default parent='seed with spaces' ranks=2"),
)


def test_rank_env_starts_every_rank_with_one_str_hash_seed(monkeypatch, tmp_path):
    """Check that all ranks share one PYTHONHASHSEED, inherited or defaulted to 0."""
    from opt_core.mem.rowpair import rankdata

    assert tp.HASHSEED_ENV == rankdata.HASHSEED_ENV == "PYTHONHASHSEED"
    for pre, value, words in HASHSEED_CASES:
        if pre is None:
            monkeypatch.delenv("PYTHONHASHSEED", raising=False)
        else:
            monkeypatch.setenv("PYTHONHASHSEED", pre)
        explicit = {"PATH": "/bin", **({} if pre is None else {"PYTHONHASHSEED": pre})}
        env, word, fields = tp.launch_env(2, str(tmp_path))
        based = tp.rank_env(2, str(tmp_path), base=explicit)
        assert env["PYTHONHASHSEED"] == based["PYTHONHASHSEED"] == value == fields["hashseed"], (
            pre,
            env["PYTHONHASHSEED"],
            based["PYTHONHASHSEED"],
        )
        assert (
            word
            == words
            == tp.hashseed_token(2)
            == tp.hashseed_token(2, explicit)
            == rankdata.hashseed_word(explicit, 2)
        ), (pre, word)
        assert fields == rankdata.hashseed_fields(explicit) and ("hashseed_parent" in fields) == ("parent=" in words)
        assert f" launcher=torchrun_loopback {words} base=fast " in tp.active_line(
            "[protenix-opt]", 2, {}, hashseed=word
        ), "the launch's word, stated before any rank starts"
        assert f" launcher=torchrun_loopback {words} base=fast " in tp.active_line("[protenix-opt]", 2, {}), (
            "a caller without a launch reads the same word"
        )
    monkeypatch.setenv("PYTHONHASHSEED", "123")
    env, word, fields = tp.launch_env(4, str(tmp_path))
    assert (
        env["PYTHONHASHSEED"] == "123"
        and fields == {"hashseed": "123", "hashseed_source": "inherited"}
        and word == "hashseed=123 source=inherited ranks=4"
    )
    assert " hashseed=123 source=inherited ranks=4 " in tp.active_line("[protenix-opt]", 4, {}, hashseed=word)
    assert tp.launch_env(2, str(tmp_path), base={"PATH": "/bin", "PYTHONHASHSEED": "random"})[1:] == (
        "hashseed=0 source=default parent='random' ranks=2",
        {"hashseed": "0", "hashseed_source": "default", "hashseed_parent": "random"},
    )


def test_spawned_rank_interpreters_report_one_hash_seed(monkeypatch, tmp_path):
    """Check that spawned rank interpreters agree on PYTHONHASHSEED and str hashes."""
    probe = "import os; print(os.environ.get('PYTHONHASHSEED'), hash('rowpair'))"
    for pre, value in ((None, "0"), ("123", "123"), ("random", "0")):
        if pre is None:
            monkeypatch.delenv("PYTHONHASHSEED", raising=False)
        else:
            monkeypatch.setenv("PYTHONHASHSEED", pre)
        env = tp.rank_env(2, str(tmp_path))
        outs = [
            subprocess.run(
                [sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=True
            ).stdout.split()
            for _ in range(2)
        ]
        assert outs[0] == outs[1] and outs[0][0] == value and len(outs[0]) == 2, (pre, outs)


def test_command(tmp_path):
    cmd = tp.command(4, ["--input", "x", "--out_dir", "o"], str(tmp_path))
    assert cmd[:3] == [sys.executable, "-m", tp.LAUNCHER_MODULE]
    assert cmd[3:5] == ["--nproc", "4"] and all(a in cmd for a in tp.LINE_ARGS) and "--det" not in cmd
    assert cmd[cmd.index("--") + 1 :] == ["pred", "--input", "x", "--out_dir", "o"], (
        "the stock arguments pass through after `--`"
    )
    assert cmd[cmd.index("--out") + 1] == os.path.join(str(tmp_path), tp.PHASE_LOG_DIR)


def test_events_ok_when_every_rank_reports_and_finishes(tmp_path):
    ev = tp.events(_run_dir(tmp_path, 2), 2)
    assert ev["ok"] is True and ev["reason"] == "" and ev["world_size"] == 2 and ev["backend"]["nccl"] == "2.29.7"
    assert sorted(ev["ranks"]) == ["0", "1"] and ev["ranks"]["1"]["device"] == "cuda:1" and ev["layout"]["block"] == 128
    assert (
        ev["phases"]["0"]["last"] == tp.FINAL_PHASE
        and ev["phases"]["0"]["samples_finished"] == 1
        and ev["phases"]["1"]["max_alloc_GiB"] == 6.0
    )
    assert (
        ev["stock_arg_delta"] == ["--trimul_kernel", "torch"]
        and ev["line_args"] == list(tp.LINE_ARGS)
        and ev["n_gpu"] == 2
        and ev["sharding"] == "rowpair"
    )
    assert (
        ev["seams_applied"]["1"]["seams"]["pairformer"] == "tp"
        and ev["seams_applied"]["0"]["relp"] == "lazy"
        and ev["parse_failures"] == {}
    )
    assert ev["seams_effective"]["confidence"] == "tp" and "seam_policy" not in ev, (
        "the forward's seams record is named"
    )
    assert ev["backend"]["collective"] == "nccl" and "dist.py" in ev["backend"]["rule"] and ev["pg_timeout_s"] == 1800
    assert ev["shard_map"] == {
        "n_tokens": 1592,
        "world": 2,
        "block": 128,
        "replicated": False,
        "rows_per_rank": [[0, 896], [896, 1592]],
    }
    assert ev["not_applied"] == {} and ev["dropped_levers"] == list(tp.TP_DROPPED) and ev["runmeta"]["n_token"] == 1592


def test_a_rank_whose_unit_layers_did_not_route_to_the_core_is_not_ok(tmp_path):
    out = _run_dir(tmp_path / "r", 2)
    for r in range(2):
        d = tmp_path / "r" / "out" / tp.RANK_LOG_DIR / "run0" / "attempt_0" / str(r)
        d.mkdir(parents=True)
        text = (
            BANNER.format(n=2)
            + RANK.format(r=r, n=2)
            + APPLIED.format(r=r, n=2)
            + (EFFECTIVE.format(n=2) if r == 0 else "")
        )
        (d / "stderr.log").write_text(text if r == 0 else text.replace(ROUTE, ""))
    ev = tp.events(out, 2, block=128)
    assert ev["ok"] is False and ev["routed"] == {0: sorted(tp.tp_route.ROUTES), 1: []}, ev["routed"]
    assert ev["reason"].startswith("ranks where ptx_tp modules were not routed to opt_core: rank1: routed none of "), (
        ev["reason"]
    )
    (tmp_path / "r" / "out" / tp.RANK_LOG_DIR / "run0" / "attempt_0" / "1" / "stderr.log").write_text(
        BANNER.format(n=2) + RANK.format(r=1, n=2) + APPLIED.format(r=1, n=2)
    )
    ev = tp.events(out, 2, block=128)
    assert ev["ok"] is True and tp.routed_count(ev) == 2, ev["reason"]


def test_events_read_banners_that_share_a_line(tmp_path):
    out = _run_dir(tmp_path, 2, ranks=[])
    with open(os.path.join(out, tp.PHASE_LOG_DIR, tp.LAUNCH_LOG), "a") as fh:
        fh.write(RANKS_ON_ONE_LINE)  # Interleaved rank stderr can put two banners on one line.
    ev = tp.events(out, 2)
    assert sorted(ev["ranks"]) == ["0", "1"] and ev["ok"] is True, ev["reason"]


def test_events_name_every_way_a_run_falls_short(tmp_path):
    assert "reason=n_gpu_mismatch requested=4 active=2" in tp.events(_run_dir(tmp_path / "a", 2), 4)["reason"]
    assert (
        "ranks without a startup line in the log: [1]" in tp.events(_run_dir(tmp_path / "b", 2, ranks=[0]), 2)["reason"]
    )
    assert "ranks without a phase log: [1]" in tp.events(_run_dir(tmp_path / "c", 2, logs=[0]), 2)["reason"]
    out = _run_dir(tmp_path / "d", 2)
    _phase_log(os.path.join(out, tp.PHASE_LOG_DIR), 1, phases=("trunk_start", "diffusion_start"))
    ev = tp.events(out, 2)
    assert ev["ok"] is False and "did not reach confidence_end: [1]" in ev["reason"]
    assert tp.events(str(tmp_path / "nothing"), 2)["reason"].startswith(
        "reason=n_gpu_mismatch requested=2 active=unread"
    )
    ev = tp.events(_run_dir(tmp_path / "e", 2, applied=[0]), 2)
    assert ev["ok"] is False and "without a ptx_tp APPLIED line in the log: [1]" in ev["reason"]
    out = _run_dir(
        tmp_path / "f", 2, applied=[0], extra=APPLIED.format(r=1, n=2).replace("pairformer=tp", "pairformer=other")
    )
    ev = tp.events(out, 2)
    assert (
        ev["ok"] is False
        and "rank1:pairformer failed to read pairformer=tp from the APPLIED line of rank 1" in ev["reason"]
    )
    out = _run_dir(tmp_path / "g", 2, extra="[ptx_tp r1] NOT applied (PTX_TP='2'); stock behaviour\n")
    ev = tp.events(out, 2)
    assert ev["ok"] is False and "failed to enable tensor parallelism on rank(s) 1: PTX_TP='2'" in ev["reason"]
    # Another logger's output can be appended to the APPLIED line in shared stderr.
    glued = (
        APPLIED.format(r=1, n=2).rstrip("\n")
        + "2026-09-01 10:20:01,001 INFO [protenix.runner] some stock logger line\n"
    )
    out = _run_dir(tmp_path / "i", 2, applied=[0], extra=glued)
    ev = tp.events(out, 2)
    assert ev["ok"] is True and ev["seams_applied"]["1"]["seams"]["trunk"] == "tp" and ev["parse_failures"] == {}, ev[
        "reason"
    ]
    out = _run_dir(tmp_path / "j", 2, applied=[0], extra=APPLIED.format(r=1, n=2).replace(" trunk=tp", ""))
    ev = tp.events(out, 2)
    assert (
        ev["ok"] is False and "rank1:trunk" in ev["parse_failures"] and "failed to parse rank log lines" in ev["reason"]
    )
    out = _run_dir(
        tmp_path / "k",
        2,
        extra=(
            "[ptx_tp r0] N_token=190 < P*B=256 (or labels given): replicated regime -> STOCK main loop on every rank\n"
        ),
    )
    ev = tp.events(out, 2)
    assert (
        ev["ok"] is False
        and ev["regime"] == "replicated"
        and "the original main loop ran on every rank, without sharding" in ev["reason"]
        and ev["replicated"] == [{"n_tokens": 190, "p_times_b": 256}]
    )
    out = _run_dir(
        tmp_path / "l",
        2,
        extra=(
            "[ptx_tp r0] WARNING layout B=128: ranks [7] own ZERO rows at N=1592, P=8 (the trunk supports empty "
            "shards, but the diffusion and confidence stages may not). Launch with ptx_tp.launch to choose the block "
            "size automatically, or set PTX_TP_B to 64, 32 or 16.\n"
        ),
    )
    ev = tp.events(out, 2)
    assert (
        ev["ok"] is False
        and ev["empty_ranks"] == [{"block": 128, "ranks": [7], "n_tokens": 1592, "world": 8}]
        and "ranks with no rows" in ev["reason"]
    )
    ev = tp.events(_run_dir(tmp_path / "m", 2), 2, block=64)
    assert (
        ev["ok"] is True
        and ev["regime"] == "tp"
        and ev["shard_map"]["block"] == 64
        and ev["shard_map"]["n_tokens"] == ev["runmeta"]["n_token"]
    )


def _records(path, recs, tallies=None):
    with open(path, "w") as fh:
        for pid, rec in recs.items():
            fh.write(
                json.dumps(
                    {
                        "pid": pid,
                        "clisampler": {"installed": True, "sampler": {"captures": 0, "replays": 0}},
                        **(tallies or {}),
                    }
                )
                + "\n"
            )
            fh.write(
                json.dumps(
                    {
                        "pid": pid,
                        "protenix_opt": rec,
                        "ptx_tp": {
                            "rank": str(pid % 100),
                            "seams": "pairformer=tp",
                            "diffusion": {"mode": "tp", "precision": "fp32", "skip_amp": True, "N": 1592, "P": 2},
                        },
                    }
                )
                + "\n"
            )


def test_reconcile_ranks_applied_in_all_fallen_back_in_any(tmp_path):
    p = str(tmp_path / "lever_report.jsonl")
    base = {
        "mode": "big",
        "levers_applied": ["a", "b", "c"],
        "levers_fallback": [],
        "fallback_reasons": {},
        "partial": False,
    }
    _records(
        p,
        {
            11: {"active": True, "levers_applied": ["a", "b", "c"], "levers_fallback": []},
            12: {
                "active": True,
                "levers_applied": ["a", "b"],
                "levers_fallback": ["c"],
                "fallback_reasons": {"c": "no cell"},
            },
        },
    )
    r = tp.reconcile_ranks(base, p, 2)
    assert r["levers_applied"] == ["a", "b"] and r["levers_fallback"] == ["c"] and r["partial"] is True
    assert (
        r["fallback_reasons"]["c"] == "rank pid 12: no cell"
        and r["reconciled"]["ranks_reported"] == 2
        and r["reconciled"]["moves"] == {"c": "applied -> fallback"}
    )
    _records(
        p,
        {
            11: {"active": True, "levers_applied": ["a", "b", "c"], "levers_fallback": []},
            12: {"active": True, "levers_applied": ["a", "b", "c"], "levers_fallback": []},
        },
    )
    r = tp.reconcile_ranks(base, p, 2)
    assert r["partial"] is False and r["levers_fallback"] == [] and r["levers_applied"] == ["a", "b", "c"]
    r = tp.reconcile_ranks(base, p, 3)
    assert (
        r["partial"] is True
        and "rank_record_missing" in r["levers_fallback"]
        and "2 of 3 ranks" in r["fallback_reasons"]["rank_record_missing"]
    )
    r = tp.reconcile_ranks(base, str(tmp_path / "absent.jsonl"), 2)
    assert (
        r["partial"] is True
        and r["levers_fallback"] == ["rank_record_missing"]
        and r["reconciled"]["ranks_reported"] == 0
    )
    _records(
        p,
        {
            11: {"active": False, "reason": "stub refused", "levers_applied": [], "levers_fallback": []},
            12: {"active": True, "levers_applied": ["a", "b", "c"], "levers_fallback": []},
        },
    )
    r = tp.reconcile_ranks(base, p, 2)
    assert (
        "rank_not_active" in r["levers_fallback"]
        and r["levers_applied"] == []
        and "stub refused" in r["fallback_reasons"]["rank_not_active"]
    )


def test_reconcile_ranks_drops_the_graph_levers_by_name_and_reads_the_tallies(tmp_path):
    p = str(tmp_path / "lever_report.jsonl")
    base = {
        "mode": "big",
        "levers_applied": [
            "trimul_core",
            "k2b_flash_triattention",
            "deadskip",
            "lazy_init",
            "stackgraph",
            "sampler_graph",
        ],
        "levers_fallback": [],
        "fallback_reasons": {},
        "partial": False,
    }
    tall = {
        "trimul_routes": {"lever_calls": 0, "passthrough": 0},
        "blk_att_served": {"k2b": 0, "cueq": 0},
        "deadskip": {"n": 41},
    }
    _records(
        p,
        {
            11: {
                "active": True,
                "levers_applied": ["trimul_core", "k2b_flash_triattention", "deadskip", "lazy_init"],
                "levers_fallback": ["stackgraph", "sampler_graph"],
                "fallback_reasons": {"stackgraph": "no marker", "sampler_graph": "no marker"},
            },
            12: {
                "active": True,
                "levers_applied": ["trimul_core", "k2b_flash_triattention", "deadskip", "lazy_init"],
                "levers_fallback": ["stackgraph", "sampler_graph"],
            },
        },
        tallies=tall,
    )
    r = tp.reconcile_ranks(base, p, 2)
    assert (
        r["partial"] is False
        and r["levers_fallback"] == []
        and r["levers_dropped_by_line"] == ["stackgraph", "sampler_graph"]
    )
    assert r["levers_applied"] == ["deadskip", "k2b_flash_triattention", "lazy_init", "trimul_core"]
    assert (
        r["levers_executed"] == ["deadskip"]
        and r["levers_inert_under_tp"] == ["k2b_flash_triattention", "trimul_core"]
        and r["levers_env_only"] == ["lazy_init"]
    )
    assert r["execution"]["inert_under_tp"]["trimul_core"] == {"11": 0, "12": 0} and r["execution"]["executed"][
        "deadskip"
    ] == {"11": 41, "12": 41}
    assert r["reconciled"]["moves"] == {
        "stackgraph": "applied -> dropped_by_line",
        "sampler_graph": "applied -> dropped_by_line",
    }
    line = tp.execution_line("[p]", r)
    assert line.startswith(
        "[p] EXECUTION line=tp levers_executed=deadskip:41 "
        "levers_inert_under_tp=k2b_flash_triattention:0,trimul_core:0 env_only=lazy_init "
        "dropped_by_line=stackgraph,sampler_graph"
    )


def test_unit_is_carried_and_importable():
    assert "PTX_TP" in kits.KITS and os.path.isfile(os.path.join(tp.unit_dir(), "ptx_tp", "launch.py"))
    rels = tp.unit_rels()
    assert len(rels) == len(kits.tree_files(kits.kit_dir("PTX_TP"))) > 0 and all(
        r.startswith("forward/PTX_TP/") for r in rels
    ), len(rels)
    problems = kits.missing_kit_files(rels)
    assert problems == [], problems
    sm = tp.shard_map(1592, 2)
    assert sm == {
        "n_tokens": 1592,
        "world": 2,
        "block": 128,
        "replicated": False,
        "rows_per_rank": [[0, 896], [896, 1592]],
    }, "the row grid: 13 blocks of 128, 7 per rank"
    r = tp.shard_map(100, 4)
    assert r["replicated"] is True and r["rows_per_rank"] == [] and "cannot shard" in r["refused"]
    from opt_core.mem.rowpair import dist as core_dist

    assert tp._layout(1592, 2, 128).bounds == core_dist.Layout(1592, 2, 0, B=128).bounds


def test_preflight_names_the_gap_without_gpus(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    pf = tp.preflight(2)
    assert pf["n_gpu"] == 2 and pf["unit_files"] == len(tp.unit_rels()) and "selector" not in pf
    if pf["ok"]:
        pytest.skip("a box with >= 2 visible GPUs despite CUDA_VISIBLE_DEVICES='' (torch imported earlier)")
    assert any(w in pf["reason"] for w in ("visible", "torch", "NCCL", tp.AUTOLOAD_PTH)), pf["reason"]
    if "visible" in pf["reason"]:
        assert pf["reason"] == f"refused: not enough visible GPUs: n_gpu=2 visible={pf['visible_gpus']}", (
            "the shared core's sentence, byte for byte (never shrunk to the visible count)"
        )
    if tp.autoload_installed() is None:
        assert tp.AUTOLOAD_PTH in pf["reason"], (
            "a PYTHONPATH-only package (no .pth) is named as the gap before torch is consulted"
        )
    monkeypatch.setattr(tp, "autoload_installed", lambda executable=None: None)
    assert tp.AUTOLOAD_PTH in tp.preflight(2)["reason"]


def test_cli_n_gpu_above_one_with_another_mode_is_usage_and_one_is_every_modes_path(monkeypatch, capsys):
    monkeypatch.setattr(protenix_opt, "MODES", {"exact": ["a"], "fast": ["b"], "big": ["a"], "off": []}, raising=False)
    monkeypatch.delenv("PROTENIX_OPT", raising=False)
    monkeypatch.delenv(tp.ENV_NGPU, raising=False)
    for mode in ("fast", "exact", "off"):
        assert cli.main(["pred", "--mode", mode, "--n_gpu", "2", "--input", "x", "--out_dir", "o"]) == cli.EXIT_USAGE
        assert "refused: --n_gpu > 1 requires --mode big" in capsys.readouterr().err
    assert (
        cli.DEFAULT_MODE == "fast"
        and cli.main(["pred", "--n_gpu", "2", "--input", "x", "--out_dir", "o"]) == cli.EXIT_USAGE
    )
    assert "refused: --n_gpu > 1 requires --mode big" in capsys.readouterr().err and not os.path.exists("o")
    assert cli.main(["pred", "--mode", "big", "--n_gpu", "x", "--input", "x"]) == cli.EXIT_USAGE
    assert cli.main(["pred", "--mode", "big", "--n_gpu", "0", "--input", "x"]) == cli.EXIT_USAGE
    assert cli.main(["check", "--mode", "fast", "--n_gpu", "2"]) == cli.EXIT_USAGE
    assert "refused: --n_gpu > 1 requires --mode big" in capsys.readouterr().err


def test_cli_n_gpu_one_is_the_single_line_under_big(monkeypatch, capsys):
    monkeypatch.setattr(protenix_opt, "MODES", {"exact": ["a"], "fast": ["b"], "big": ["a"], "off": []}, raising=False)
    monkeypatch.delenv("PROTENIX_OPT", raising=False)
    monkeypatch.delenv(tp.ENV_NGPU, raising=False)
    called = {}
    monkeypatch.setattr(cli, "tp_check", lambda core, n, a: called.setdefault("tp", n) and 0)
    monkeypatch.setattr(cli.det, "plan", lambda: (_ for _ in ()).throw(cli.CliError("single-line check reached")))
    for argv in (["check", "--mode", "big", "--n_gpu", "1", "--det", "1"], ["check", "--mode", "big", "--det", "1"]):
        assert cli.main(argv) == cli.EXIT_USAGE and "single-line check reached" in capsys.readouterr().err
        assert "tp" not in called, argv


def test_cli_check_big_without_n_gpus_is_not_active_by_name(monkeypatch, capsys):
    monkeypatch.setattr(protenix_opt, "MODES", {"exact": ["a"], "fast": ["b"], "big": ["a"], "off": []}, raising=False)
    monkeypatch.delenv("PROTENIX_OPT", raising=False)
    monkeypatch.delenv(tp.ENV_NGPU, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(
        cli,
        "activate",
        lambda core, mode, dry_run=False, det_level=None: {
            "mode": mode,
            "dry_run": True,
            "active": False,
            "env": {"X": "1"},
            "levers_applied": ["b"],
            "levers_fallback": [],
            "partial": False,
        },
    )
    monkeypatch.setattr(
        tp,
        "preflight",
        lambda n: {
            "ok": False,
            "reason": "refused: n_gpu=2 visible=0",
            "n_gpu": n,
            "unit_files": len(tp.unit_rels()),
            "visible_gpus": 0,
        },
    )
    assert cli.main(["check", "--mode", "big", "--n_gpu", "2"]) == cli.EXIT_NOT_ACTIVE
    err = capsys.readouterr().err
    assert (
        "NOT ACTIVE: mode=big line=tp n_gpu=2 sharding=rowpair impl=ptx_tp base=fast" in err
        and "reason=refused: n_gpu=2 visible=0" in err
    )


def test_cli_pred_line_runs_the_launcher_and_gates_on_the_ranks(monkeypatch, tmp_path, capsys, fake_stock):
    from protenix_opt.tests import _stock_stub

    monkeypatch.setattr(protenix_opt, "MODES", {"exact": ["a"], "fast": ["b"], "big": ["a"], "off": []}, raising=False)
    monkeypatch.delenv("PROTENIX_OPT", raising=False)
    monkeypatch.delenv(tp.ENV_NGPU, raising=False)
    monkeypatch.delenv(tp.HASHSEED_ENV, raising=False)
    monkeypatch.setattr(
        cli,
        "activate",
        lambda core, mode, dry_run=False, det_level=None: {
            "mode": mode,
            "dry_run": True,
            "active": False,
            "env": {"PYTORCH_CUDA_ALLOC_CONF": "x"},
            "levers_applied": ["b"],
            "levers_fallback": [],
            "partial": False,
            "protenix_version": "2.0.0",
        },
    )
    monkeypatch.setattr(
        tp,
        "preflight",
        lambda n: {"ok": True, "reason": "", "n_gpu": n, "unit_files": 1, "visible_gpus": n, "nccl": "2.29.7"},
    )
    seen = {}

    def fake_run(n, rest, records, label=tp.LINE, env=None, lose_rank=False):
        seen.update(n=n, rest=list(rest), env=dict(env or {}), records=records)
        out_dir = rest[rest.index("--out_dir") + 1]
        assert not records.startswith(out_dir)
        tp_dir = os.path.join(records, tp.PHASE_LOG_DIR)
        os.makedirs(tp_dir, exist_ok=True)
        open(os.path.join(tp_dir, tp.LAUNCH_LOG), "w").write(
            BANNER.format(n=n)
            + "".join(RANK.format(r=r, n=n) + APPLIED.format(r=r, n=n) for r in range(n))
            + EFFECTIVE.format(n=n)
        )
        for r in range(n if not seen.get("lose") else n - 1):
            _phase_log(tp_dir, r)
        _records(
            env["PTX_LEVER_REPORT"],
            {100 + r: {"active": True, "levers_applied": ["b"], "levers_fallback": []} for r in range(n)},
        )
        params = {"input": "x", "out_dir": out_dir, "seeds": "101", "num_samples": 5, "model_name": "protenix-v2"}
        _stock_stub.write_outputs(params)
        return 0, os.path.join(tp_dir, tp.LAUNCH_LOG)

    monkeypatch.setattr(tp, "run", fake_run)
    monkeypatch.setenv("PROTENIX_REMOTE_MSA", "1")  # The test inputs do not specify an MSA file.
    out = tmp_path / "o"
    inp = tmp_path / "in.json"
    inp.write_text(json.dumps([{"name": "x", "sequences": [{"proteinChain": {"sequence": "A" * 800, "count": 2}}]}]))
    rc = cli.main(
        ["pred", "--mode", "big", "--n_gpu", "2", "--input", str(inp), "--out_dir", str(out), "--seeds", "101"]
    )
    err = capsys.readouterr().err
    assert rc == cli.EXIT_OK, err
    assert seen["n"] == 2 and seen["env"]["PROTENIX_OPT"] == "fast" and seen["env"]["PYTORCH_CUDA_ALLOC_CONF"] == "x"
    assert seen["env"][tp.HASHSEED_ENV] == "0", (
        "the environment handed to the launcher carries the run's one str-hash seed"
    )
    assert (
        "ACTIVE mode=big line=tp n_gpu=2 sharding=rowpair impl=ptx_tp "
        "routed=dist,blockreduce,bcast,contract->opt_core.mem.rowpair "
        "bound=trunk,template,diffusion,pairformer,msa->protenix_opt.tp_bind across_P=tier2(gemm_m=rows_per_rank) "
        "inplace_chunk=256 noise_sync=bcast launcher=torchrun_loopback hashseed=0 source=default ranks=2 base=fast"
        in err
        and "EXECUTION line=tp" in err
        and " diffusion_regime=tp,fp32 " in err
        and "TP-LAYOUT items=1 tokens_min=1600 tokens_max=1600 n_gpu=2 block=128" in err
    )
    assert seen["env"][tp.ENV_BLOCK] == "128" and not os.path.exists(out / tp.PHASE_LOG_DIR)
    small = tmp_path / "small.json"
    small.write_text(json.dumps([{"name": "s", "sequences": [{"proteinChain": {"sequence": "A" * 20, "count": 1}}]}]))
    assert (
        cli.main(
            [
                "pred", "--mode", "big", "--n_gpu", "2", "--input", str(small),
                "--out_dir", str(tmp_path / "q"), "--seeds", "101",
            ]
        )
        == cli.EXIT_NOT_ACTIVE
    )
    assert "no block size in 128/64/32/16 can shard every input" in capsys.readouterr().err
    finals = [l for l in err.splitlines() if "] FINAL " in l]
    assert (
        len(finals) == 1
        and finals[0].startswith("[protenix-opt] FINAL mode=big line=tp n_gpu=2 sharding=rowpair levers=")
        and " world_size=2 ranks=2 finished=2 backend=nccl" in finals[0]
        and "ok=true" in finals[0]
    ), finals
    assert " partial=false " in finals[0] and not [f for f in os.listdir(out) if f.endswith(".json")], (
        "no kit file at the output directory's root (the stand-in's stock tree only)"
    )
    seen["lose"] = True
    rc = cli.main(
        [
            "pred", "--mode", "big", "--n_gpu", "2", "--input", str(inp),
            "--out_dir", str(tmp_path / "p"), "--seeds", "101",
        ]
    )
    err = capsys.readouterr().err
    assert rc == cli.EXIT_FAIL and "ok=false" in err and "ranks without a phase log: [1]" in err


def test_env_route_refuses_the_line_in_process_and_n_gpu_above_one_beside_another_mode(tmp_path, monkeypatch):
    assert "big" in _autoload.MODES and tp.ENV_NGPU in _autoload.DECLARED
    monkeypatch.setenv(tp.ENV_NGPU, "2")
    rep = stack.activate("big")
    assert (
        rep["active"] is False
        and rep.get("refused") is True
        and "multi-GPU configuration" in rep["reason"]
        and "--n_gpu P" in rep["reason"]
    )
    with pytest.raises(protenix_opt.ActivationError):
        stack.activate("big", strict=True)
    monkeypatch.setenv(tp.ENV_NGPU, "two")
    rep = stack.activate("big")
    assert (
        rep["active"] is False
        and rep.get("refused") is True
        and "PROTENIX_OPT_N_GPU" in rep["reason"]
        and "positive" in rep["reason"]
    )
    monkeypatch.delenv(tp.ENV_NGPU)
    opt = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(_autoload.__file__))))
    env = {k: v for k, v in os.environ.items() if not k.startswith("PROTENIX_OPT")}
    env.update(
        PROTENIX_OPT="fast",
        PROTENIX_OPT_N_GPU="2",
        PYTHONPATH=os.pathsep.join([os.path.join(opt, "opt")] + [p for p in sys.path if p]),
    )
    r = subprocess.run(
        [sys.executable, "-c", "import protenix_opt._autoload as A; A.install(); print('INSTALLED')"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert (
        r.returncode == 3
        and "NOT ACTIVE: PROTENIX_OPT_N_GPU=2 set with PROTENIX_OPT=fast: refused: --n_gpu > 1 requires --mode big"
        in r.stderr
        and "INSTALLED" not in r.stdout
    ), r.stderr
    env["PROTENIX_OPT"] = "off"
    r = subprocess.run(
        [sys.executable, "-c", "import protenix_opt._autoload as A; A.install(); print('INSTALLED')"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 3, "the GPU count beside PROTENIX_OPT=off is a mistyped selection too"


def test_classification_reads_a_pre_exported_allocator_policy_as_in_effect():
    environ = {"PTX_FPF_XL": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    ok_note = (
        f"{stack.ALLOC_CONF}=expandable_segments:True was set by the launching process before CUDA initialization, so "
        "the allocator policy is in effect"
    )
    bad_note = f"CUDA was initialised before activation: {stack.ALLOC_CONF} cannot take effect in this process"
    on_ok, fb_ok, _, why_ok = stack._classify("fast", [], environ, notes=[ok_note])
    on_bad, fb_bad, _, why_bad = stack._classify("fast", [], environ, notes=[bad_note])
    assert "has no effect because it was set after CUDA was initialized" in why_bad.get("xl_policy", ""), why_bad
    assert "has no effect because it was set after CUDA was initialized" not in why_ok.get("xl_policy", ""), why_ok.get(
        "xl_policy"
    )


def test_block_rule_keeps_every_item_out_of_the_replicated_regime_and_every_rank_non_empty():
    """Check that the chosen block size leaves no item replicated and no rank empty."""
    assert tp.block_for([1592], 2)[0] == 128 and tp.block_for([400], 2)[0] == 128
    assert (
        tp.block_for([1956], 8)[0] == 128
        and tp.block_for([4076], 8)[0] == 128
        and tp.block_for([1592, 2500], 4)[0] == 128
        and tp.block_for([2956], 8)[0] == 128
    )
    assert tp.block_for([160, 200, 240], 2)[0] == 64, (
        "these items on 2 ranks: 128 would replicate (200 < 256); 64 keeps every item on the line"
    )
    assert (
        tp.block_for([1592], 8)[0] == 32
        and tp.block_for([600], 4)[0] == 64
        and tp.block_for([992], 8)[0] == 64
        and tp.block_for([1012], 8)[0] == 64
    )
    # Inputs that need the B=16 grid are rejected.
    b, why = tp.block_for([250], 8)
    assert b is None and "block size B=16" in why and "not supported" in why and "at least 256 tokens" in why, why
    assert tp.BLOCKS_SUPPORTED == (128, 64, 32)
    for N, P in ((1592, 8), (2500, 8), (600, 4), (1200, 8), (2049, 8), (513, 4)):
        B, why = tp.block_for([N], P)
        assert B is not None, (N, P, why)
        sm = tp.shard_map(N, P, B)
        assert not sm["replicated"] and all(b - a > 0 for a, b in sm["rows_per_rank"]), (N, P, B, sm)
    B, why = tp.block_for([120], 8)
    assert B is None and "cannot shard" in why and "no block size" in why
    B, why = tp.block_for([1025], 8)
    assert B is None and "block size B=16" in why and "not supported" in why
    assert tp.rows_line([1592], 8, 32).startswith("rows[1592]=0-224,224-448,")


def test_item_tokens_and_input_path(tmp_path):
    p = tmp_path / "in.json"
    p.write_text(
        json.dumps(
            [
                {
                    "name": "a",
                    "sequences": [{"proteinChain": {"sequence": "A" * 100, "count": 2}}, {"ligand": {"ligand": "CCO"}}],
                },
                {"name": "b", "sequences": [{"proteinChain": {"sequence": "A" * 300, "count": 1}}]},
            ]
        )
    )
    assert (
        tp.item_tokens(str(p)) == [200, 300]
        and tp.input_path(["pred", "--input", str(p), "--seeds", "1"]) == str(p)
        and tp.input_path(["pred"]) is None
    )


def test_execution_line_names_counts(tmp_path):
    rep = {
        "execution": {
            "executed": {"blk2_block_path": {"251": 80}, "deadskip": {"251": 41}},
            "inert_under_tp": {"trimul_core": {"251": 0}},
        },
        "levers_env_only": ["lazy_init"],
        "levers_dropped_by_line": ["stackgraph"],
    }
    line = tp.execution_line("[protenix-opt]", rep)
    assert (
        line == "[protenix-opt] EXECUTION line=tp levers_executed=blk2_block_path:80,deadskip:41 "
        "levers_inert_under_tp=trimul_core:0 env_only=lazy_init dropped_by_line=stackgraph"
    )


def test_per_rank_stderr_files_are_the_ledger_source_when_every_rank_has_one(tmp_path):
    """Check that per-rank log files are read instead of shared stderr when all ranks have them."""
    env = tp.rank_env(2, str(tmp_path / "o"))
    assert (
        env["PET_LOG_DIR"] == str(tmp_path / "o" / tp.RANK_LOG_DIR)
        and env["PET_REDIRECTS"] == "3"
        and env["PET_TEE"] == "3"
    )
    out = _run_dir(tmp_path / "a", 2, applied=[0])
    ev = tp.events(out, 2, block=128)
    assert (
        ev["ok"] is False
        and "ranks without a ptx_tp APPLIED line in the log: [1]" in ev["reason"]
        and ev["ledger_source"]["form"] == "shared_pipe"
    )
    for r in range(2):
        d = tmp_path / "a" / "out" / tp.RANK_LOG_DIR / "run0" / "attempt_0" / str(r)
        d.mkdir(parents=True)
        (d / "stderr.log").write_text(BANNER.format(n=2) + RANK.format(r=r, n=2) + APPLIED.format(r=r, n=2))
        (d / "stdout.log").write_text(EFFECTIVE.format(n=2) if r == 0 else "")  # The `EFFECTIVE` line goes to stdout.
    ev = tp.events(out, 2, block=128)
    assert (
        ev["ok"] is True
        and ev["ledger_source"]["form"] == "per_rank_files"
        and sorted(ev["ledger_source"]["files"]) == ["0", "1"]
    ), ev["reason"]
    assert all(len(ps) == 2 for ps in ev["ledger_source"]["files"].values())
    assert sorted(ev["seams_applied"]) == ["0", "1"]
    assert ev["seams_effective"] and ev["seams_effective"]["pairformer"] == "tp" and ev["shard_map"]["n_tokens"] > 0, (
        ev["seams_effective"],
        ev["shard_map"],
    )
    import shutil

    shutil.rmtree(tmp_path / "a" / "out" / tp.RANK_LOG_DIR / "run0" / "attempt_0" / "1")
    ev = tp.events(out, 2, block=128)
    assert (
        ev["ok"] is False
        and ev["ledger_source"]["form"] == "shared_pipe"
        and "ranks [0] of 2" in ev["ledger_source"]["note"]
    )


def test_absent_effective_line_fails_by_name(tmp_path):
    out = _run_dir(tmp_path, 2)
    tp_dir = os.path.join(out, tp.PHASE_LOG_DIR)
    text = open(os.path.join(tp_dir, tp.LAUNCH_LOG)).read()
    open(os.path.join(tp_dir, tp.LAUNCH_LOG), "w").write(text.replace(EFFECTIVE.format(n=2), ""))
    ev = tp.events(out, 2, block=128)
    assert ev["ok"] is False and ev["shard_map"] is None and "no shard map was recorded" in ev["reason"], ev["reason"]


def test_diffusion_regime_and_rank_labels_come_from_the_ranks_records(tmp_path):
    path = tmp_path / "lever_report.jsonl"

    def rec(pid, rank, mode="tp", skip_amp=True):
        return json.dumps(
            {
                "pid": pid,
                "protenix_opt": {
                    "active": True,
                    "levers_applied": ["deadskip"],
                    "levers_fallback": [],
                    "fallback_reasons": {},
                },
                "ptx_tp": {
                    "rank": str(rank),
                    "seams": "pairformer=tp",
                    "diffusion": {
                        "mode": mode,
                        "precision": "fp32" if skip_amp else "bf16",
                        "skip_amp": skip_amp,
                        "N": 1592,
                        "P": 2,
                    },
                },
            }
        )

    path.write_text(rec(551, 0) + "\n" + rec(552, 1) + "\n")
    r = tp.reconcile_ranks(
        {"levers_applied": ["deadskip"], "levers_fallback": [], "fallback_reasons": {}}, str(path), 2
    )
    assert r["reconciled"]["records"] == ["rank0:pid551", "rank1:pid552"]
    assert (
        r["diffusion_regime"]["mode"] == "tp"
        and r["diffusion_regime"]["precision"] == "fp32"
        and r["diffusion_regime"]["N"] == 1592
    )
    path.write_text(rec(551, 0) + "\n" + rec(552, 1, mode="tp", skip_amp=False) + "\n")
    r2 = tp.reconcile_ranks(
        {"levers_applied": ["deadskip"], "levers_fallback": [], "fallback_reasons": {}}, str(path), 2
    )
    assert r2["diffusion_regime"]["mode"] == "disagree" and set(r2["diffusion_regime"]["ranks"]) == {
        "rank0:pid551",
        "rank1:pid552",
    }
    assert (
        r2["partial"] is True
        and "diffusion_regime_disagree" in r2["levers_fallback"]
        and "got 'disagree'" in r2["fallback_reasons"]["diffusion_regime_disagree"]
    )
    assert r["partial"] is False and not [f for f in r["levers_fallback"] if f.startswith("diffusion_regime")]
    path.write_text(
        json.dumps(
            {
                "pid": 7,
                "protenix_opt": {"active": True, "levers_applied": [], "levers_fallback": [], "fallback_reasons": {}},
            }
        )
        + "\n"
    )
    r3 = tp.reconcile_ranks({"levers_applied": [], "levers_fallback": [], "fallback_reasons": {}}, str(path), 1)
    assert r3["diffusion_regime"]["mode"] == "unread" and r3["reconciled"]["records"] == ["rank?:pid7"]
    assert r3["partial"] is True and "diffusion_regime_unread" in r3["levers_fallback"]
    out = _run_dir(tmp_path / "ev", 2)
    ev = tp.events(out, 2, block=128)
    line = tp.final_line(
        "[protenix-opt]", dict(r, mode="big", levers_applied=["deadskip"], levers_fallback=[], partial=False), ev, 2
    )
    assert (
        " diffusion_regime=tp,fp32 " in line
        and " ledger=shared_pipe " in line
        and line.startswith("[protenix-opt] FINAL mode=big line=tp ")
    )
    path4 = tmp_path / "lever_report_replicated.jsonl"
    path4.write_text(rec(601, 0, mode="replicated") + "\n" + rec(602, 1, mode="replicated") + "\n")
    r4 = tp.reconcile_ranks(
        {"levers_applied": ["deadskip"], "levers_fallback": [], "fallback_reasons": {}}, str(path4), 2
    )
    assert (
        r4["diffusion_regime"]["mode"] == "replicated"
        and r4["partial"] is True
        and "diffusion_regime_replicated" in r4["levers_fallback"]
    )
    path5 = tmp_path / "lever_report_bf16.jsonl"
    path5.write_text(rec(701, 0, skip_amp=False) + "\n" + rec(702, 1, skip_amp=False) + "\n")
    r5 = tp.reconcile_ranks(
        {"levers_applied": ["deadskip"], "levers_fallback": [], "fallback_reasons": {}}, str(path5), 2
    )
    assert (r5["diffusion_regime"]["mode"], r5["diffusion_regime"]["precision"]) == ("tp", "bf16")
    assert (
        r5["partial"] is True
        and "diffusion_regime_bf16" in r5["levers_fallback"]
        and "bf16 autocast" in r5["fallback_reasons"]["diffusion_regime_bf16"]
    )
    assert line.count("diffusion=") == 1


def test_the_replicated_tensor_guards_are_the_det_recipe(monkeypatch, tmp_path):
    for base in ({"PATH": "/bin"}, {"PATH": "/bin", "PTX_DET": "1"}):
        env = tp.rank_env(2, str(tmp_path), base=base)
        assert env[tp.tp_route.ENV] == tp.tp_route.WORD and tp.DET_GUARDS == "PTX_DET" == det.DET_SWITCH
        assert not [k for k in env if k.startswith("PTX_TP_DEBUG")], sorted(env)
        assert env.get("PTX_DET") == base.get("PTX_DET")


def test_n_gpu_reaches_the_launcher_and_a_short_world_is_refused_by_name(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(protenix_opt, "MODES", {"exact": ["a"], "fast": ["b"], "big": ["a"], "off": []}, raising=False)
    monkeypatch.delenv("PROTENIX_OPT", raising=False)
    monkeypatch.delenv(tp.ENV_NGPU, raising=False)
    seen = {}

    def fake_route(core, n_gpu, rest, *a, **k):
        seen["n_gpu"] = n_gpu
        seen["argv"] = tp.command(n_gpu, rest, str(tmp_path))
        return cli.EXIT_NOT_ACTIVE

    monkeypatch.setattr(cli, "tp_pred_route", fake_route)
    for p in (2, 4, 8):
        cli.main(["pred", "--mode", "big", "--n_gpu", str(p), "--input", "x", "--out_dir", str(tmp_path)])
        assert seen["n_gpu"] == p and seen["argv"][seen["argv"].index("--nproc") + 1] == str(p), seen
    ev = tp.events(_run_dir(tmp_path / "w", 1), 2)
    assert ev["ok"] is False and ev["reason"].startswith("reason=n_gpu_mismatch requested=2 active=1"), ev["reason"]


def test_quiet_run_hides_only_the_multi_gpu_status_lines(monkeypatch, tmp_path, capsys):
    hidden = [
        "[default0]:[ptx_tp r0] APPLIED P=2",
        "[default1]:[protenix-opt] ACTIVE mode=fast (partial, unavailable: stackgraph)",
    ]
    shown = [
        "[default0]:[protenix-opt] STOPPED before sending your sequences",
        "[default0]:[ptx_tp r0] WARNING layout B=128",
    ]
    monkeypatch.delenv("MODEL_OPT_VERBOSE")
    monkeypatch.setattr(
        tp,
        "command",
        lambda *_: [
            sys.executable,
            "-c",
            "import os, sys; assert 'MODEL_OPT_VERBOSE' not in os.environ; print(*sys.argv[1:], sep='\\n')",
            *hidden,
            *shown,
        ],
    )
    rc, log_path = tp.run(2, [], str(tmp_path), env=dict(os.environ))
    assert rc == 0 and capsys.readouterr().err.splitlines()[1:] == shown
    with open(log_path, encoding="utf-8") as log:
        assert log.read().splitlines()[1:] == hidden + shown
