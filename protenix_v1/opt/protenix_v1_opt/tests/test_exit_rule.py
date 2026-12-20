"""Tests for exit codes and log lines on partial activation or failed items.

Runs without torch or Protenix by stubbing the upstream CLI and optimizations.
"""

import json
import os
import sys
import types

import pytest

import protenix_v1_opt
from protenix_v1_opt.tests._ditfast_account import DF_OK as _DF_OK
from protenix_v1_opt import cli, modes, report as R, stack

FAST = modes.resolve("fast")
EXACT = modes.resolve("exact")


def full_account(res):
    """Return synthetic kit statistics in which every optimization in `res` ran without fallback."""
    tri = "gflash" if "gflash" in res.levers else "gblock"
    tr = "ttr" if "ttr" in res.levers else "xtr"
    counts = {
        "trimul": {res.trimul: 12, "stock:path": 4},
        "triattn": {tri: 20, "stock:gate": 2},
        "transition": {tr + ":C=128": 40, "stock:C=384": 8},
        "dit": {"apb:fp16": 48},
        "pf": {"t2:pf@9.0": 96},
        "opm": {"t2:opm@9.0": 8},
        "pwa": {"t2:pwa@9.0": 6},
        "atom": {"apb:tf32rn": 12, "stock:bias_per_sample": 1},
    }
    counts.update(
        {"core:" + w: {r: 20} for w, r in (("triexact", "cueq"), ("tricuda", "cuda_sm90a")) if w in res.levers}
    )
    return {
        "cfg": {"trimul": res.trimul, **{lv: True for lv in res.levers}},
        "counts": counts,
        "keep_pool": {"installed": True, "skipped_total": 3, "passed_total": 1, "errors": 0},
        "summary_hostidx": {"installed": True, "samples": 5, "delegated": 0, "errors": 0},
        "lazy_init": {"installed": True, "constructs": 1, "lazy_construct_s": 3.9, "patched": 12},
        "ditfast": _DF_OK,
        "templ": {
            "template_dedupe": {"installed": True, "calls": 1, "evaluated": 2, "reused": 2, "stock": {}},
            "tmpl_triatt": {"on": True, "routed_total": 8, "stock": {}},
            "tmpl_trimul": {"on": True, "routed_total": 8, "stock": {}},
            "tmpl_trimul_exact": {"on": True, "routed_total": 8, "stock": {}},
            "tmpl_xtr": {"on": True, "routed_total": 4, "stock": {}, "fallback": {}},
            "tmpl_pairfused": {"on": True, "calls": 8},
        },
        "dit_attn_exact": {"installed": True, "calls": 72, "routes": {"kernel": 72}},
        "apb": {
            "dit": {"engaged": True, "fp16": True, "opd": "fp16", "cell_key": "9.0", "installed_on": 24, "calls": 48},
            "atom": {"engaged": True, "opd": "tf32rn", "cell_key": "9.0", "installed_on": 6, "calls": 12},
        },
        "trunk2": {
            "pf": {"engaged": True, "cell_key": "9.0", "installed_on": 52, "calls": 96},
            "opm": {"engaged": True, "cell_key": "9.0", "installed_on": 4, "calls": 8},
            "pwa": {"engaged": True, "cell_key": "9.0", "installed_on": 3, "calls": 6},
        },
        "sampler": {
            "graphs": True,
            "prep": {
                "on": True,
                "parts": "rot_async+keycheck+warmup1+poison_once+pool_chain+stepvec",
                "poison": "ok",
                "stats": {},
                "aside": None,
            },
            "hoist_installed": True,
            "fastln": {"how": "prebuilt"},
            "errors": [],
            "sampler": {"captures": 1, "replays": 199, "eager_steps": 0, "bypass": 0},
            "hoist": {"hits": 199, "records": 1, "bypass": 0},
        },
    }


@pytest.fixture(autouse=True)
def _fresh_stack():
    saved = (stack._REPORT, stack._LEVERS, dict(stack._RUNNERS))
    stack._REPORT, stack._LEVERS = None, None
    stack._RUNNERS.update(built=0, wrapped=False, hook_registered=False)
    yield
    stack._REPORT, stack._LEVERS = saved[0], saved[1]
    stack._RUNNERS.update(saved[2])


def test_partial_exit_line_is_the_family_grammar():
    line = R.partial_exit_line(["fast", "sg"], "fast fallback {'error:RuntimeError': 3}")
    assert (
        line == "[protenix-v1-opt] NOT ACTIVE: partial activation — fast,sg: fast fallback {'error:RuntimeError': 3}; "
        "exit 3 (--allow-partial records and proceeds)"
    )
    assert line.startswith(R.PREFIX + " NOT ACTIVE: partial activation — ") and line.endswith(
        "; exit 3 (--allow-partial records and proceeds)"
    )
    assert line == R.not_active_line(R.partial_exit_reason(["fast", "sg"], "fast fallback {'error:RuntimeError': 3}"))
    assert R.EXIT_NOT_ACTIVE == 3 and R.ALLOW_PARTIAL_FLAG == "--allow-partial"


def test_partial_allowed_line():
    line = R.partial_allowed_line(["sg"], "sg served 0 calls (gated {'bypass': 200})")
    assert (
        line == "[protenix-v1-opt] PARTIAL allowed: sg: sg served 0 calls (gated {'bypass': 200}) "
        "(--allow-partial, recorded)"
    )


def test_activation_line_names_the_partial_levers():
    rep = {
        "mode": "fast",
        "arm": FAST.arm,
        "cfg": {"trimul": "fast", "gflash": True},
        "levers": {},
        "partial": ["sg", "hoist"],
    }
    assert " partial=sg,hoist " in R.activation_line(rep)
    assert " partial=- " in R.activation_line(dict(rep, partial=[]))


def test_full_account_is_not_partial():
    ev = R.kit_evidence(full_account(FAST), FAST.trimul, FAST.levers)
    assert set(ev) == {
        "fast", "gflash", "tricuda", "ttr", "sg", "hoist", "keep_pool", "summary_hostidx", "ditattn", "ditattnfp16",
        "atomattn", "lazy_init", "template_dedupe", "tmpl_triatt", "sampler_prep", "pfattn", "opm_fused", "pwa_fused",
        "cond_dedupe", "dit_fused", "dit_lowp", "atom_fused", "tmpl_trimul", "tmpl_xtr", "tmpl_pairfused",
    }
    assert all(e["served"] and not e["fallback"] for e in ev.values())
    assert R.partial_of(ev) == ([], None)
    v = R.verdict({"active": True, "levers": full_account(FAST)}, FAST.trimul, FAST.levers, allow_partial=False)
    assert v["partial"] == [] and v["exit_code"] == R.EXIT_OK and v["allow_partial"] is False


@pytest.mark.parametrize("mutate, lever, key", [
    (lambda a: a["counts"]["trimul"].update({"error:RuntimeError": 2}), "fast", "error:RuntimeError"),
    (lambda a: a["counts"]["trimul"].update({"stock:unsupported:shape": 5}), "fast", "stock:unsupported:shape"),
    (lambda a: a["sampler"]["sampler"].update({"eager_steps": 7}), "sg", "eager_steps"),
    (lambda a: a["sampler"].update({"graphs": False}), "sg", "graphs"),
    (lambda a: a["sampler"].update({"hoist_installed": False}), "hoist", "hoist_installed"),
])
def test_a_fallback_counter_is_partial(mutate, lever, key):
    acc = full_account(FAST)
    mutate(acc)
    ev = R.kit_evidence(acc, FAST.trimul, FAST.levers)
    assert key in ev[lever]["fallback"]
    partial, reason = R.partial_of(ev)
    assert partial == [lever] and lever in reason and key in reason


def test_no_served_call_is_partial_with_the_gate_named():
    acc = full_account(FAST)
    acc["counts"]["triattn"] = {"stock:gate": 30}
    partial, reason = R.partial_of(R.kit_evidence(acc, FAST.trimul, FAST.levers))
    assert partial == ["gflash"] and "gflash served 0 calls (skipped by checks: {'stock:gate': 30})" == reason


def test_contig_retry_is_recorded_not_partial():
    acc = full_account(FAST)
    acc["counts"]["triattn"]["kernel-error->contig:RuntimeError"] = 1
    ev = R.kit_evidence(acc, FAST.trimul, FAST.levers)
    assert ev["gflash"]["retried"] == {"kernel-error->contig:RuntimeError": 1} and R.partial_of(ev) == ([], None)


def test_missing_account_is_partial_for_every_lever():
    for acc in (None, {"error": "RuntimeError('describe')"}):
        partial, reason = R.partial_of(R.kit_evidence(acc, EXACT.trimul, EXACT.levers))
        assert partial == [EXACT.trimul, *EXACT.levers] and "account" in reason


def test_verdict_joins_activation_partial_and_run_partial():
    acc = full_account(EXACT)
    acc["sampler"]["sampler"]["eager_steps"] = 1
    rep = {
        "active": True,
        "levers": acc,
        "partial": ["hoist"],
        "partial_reason": "the kit applied {...}: hoist=False expected True",
    }
    v = R.verdict(rep, EXACT.trimul, EXACT.levers, allow_partial=False)
    assert (
        v["partial"] == ["hoist", "sg"]
        and v["partial_reason"].startswith("the kit applied")
        and "eager_steps" in v["partial_reason"]
    )
    assert v["exit_code"] == R.EXIT_OK and list(v["lost"]) == v["partial"]
    assert R.verdict(rep, EXACT.trimul, EXACT.levers, allow_partial=True)["exit_code"] == R.EXIT_OK
    assert R.verdict(rep, EXACT.trimul, EXACT.levers, allow_partial=False, run_ok=False)["exit_code"] is None


def test_a_failed_item_is_the_exit_not_a_partial_verdict():
    """A failed item gives exit 1, regardless of partial activation."""
    acc = full_account(FAST)
    acc["sampler"]["sampler"] = {"captures": 0, "replays": 0, "eager_steps": 0, "bypass": 0}
    census = {"total": 1, "ok": 0, "failed": 1, "open": 0, "failed_items": ["n2000:OutOfMemoryError"]}
    rep = {"active": True, "levers": acc, "items_census": census}
    v = R.verdict(rep, FAST.trimul, FAST.levers, allow_partial=False, run_ok=True)
    assert (
        v["partial"] == ["sg", "sampler_prep"]
        and v["exit_code"] is None
        and v["items_failed"] == ["n2000:OutOfMemoryError"]
    )
    assert R.items_exit_code(R.EXIT_OK if v["exit_code"] is None else v["exit_code"], census) == R.EXIT_FAIL
    line = R.log_verdict(v, stream=open(os.devnull, "w"))
    assert line == (
        "[protenix-v1-opt] NOTE 1 input(s) failed or did not finish (n2000:OutOfMemoryError), so optimization usage "
        "was not checked. sg,sampler_prep did not run after the failure. Exiting with code 1."
    )
    assert R.verdict(rep, FAST.trimul, FAST.levers, allow_partial=True, run_ok=True)["exit_code"] is None
    open_only = R.verdict(
        dict(rep, items_census={"total": 1, "ok": 0, "failed": 0, "open": 1, "failed_items": []}),
        FAST.trimul,
        FAST.levers,
        False,
    )
    assert open_only["items_failed"] == ["?:open"] and open_only["exit_code"] is None
    full = R.verdict(
        {
            "active": True,
            "levers": full_account(FAST),
            "items_census": {"total": 1, "ok": 1, "failed": 0, "open": 0, "failed_items": []},
        },
        FAST.trimul,
        FAST.levers,
        False,
    )
    assert full["items_failed"] == [] and full["exit_code"] == R.EXIT_OK


class _FakeLevers:
    def __init__(self, cfg, account):
        self.cfg, self.account, self.calls = cfg, account, []

    def bind_model(self, model):
        self.calls.append(("bind", model))

    def apply(self, arm):
        self.calls.append(("apply", arm))
        return dict(self.cfg)

    def describe(self):
        return dict(self.account)


def _fake_runner_module(monkeypatch):
    mod = types.ModuleType(stack.RUNNER_MODULE)

    class InferenceRunner:
        def __init__(self, *a, **kw):
            self.model = types.SimpleNamespace(eval=lambda: None)

        def predict(self, data):
            return {"predicted": data.get("N_token")}

    mod.InferenceRunner = InferenceRunner
    monkeypatch.setitem(sys.modules, stack.RUNNER_MODULE, mod)
    return mod


def _armed(res, allow_partial, trigger=None):
    stack._REPORT = dict(
        stack._base(res.mode, trigger, False, allow_partial),
        armed=True,
        arm=res.arm,
        line=res.line,
        tier=res.tier,
        levers_requested=list(res.levers),
    )


def test_runner_wrap_refuses_a_lever_the_kit_did_not_apply_in_a_program(monkeypatch):
    mod = _fake_runner_module(monkeypatch)
    stack._LEVERS = _FakeLevers(
        {"trimul": "exact", **{lv: True for lv in EXACT.levers}, "hoist": False}, full_account(EXACT)
    )
    _armed(EXACT, allow_partial=False)
    stack._wrap_runner(EXACT)
    monkeypatch.setattr(stack.REMOTE_MSA.server_gate, "_command", False)
    with pytest.raises(protenix_v1_opt.ActivationError, match="partial activation — hoist"):
        mod.InferenceRunner()
    assert stack.status()["active"] is False and stack.status()["partial"] == ["hoist"]


def test_runner_wrap_warns_of_a_lever_the_kit_did_not_apply(monkeypatch, capsys):
    monkeypatch.setattr(stack.REMOTE_MSA.server_gate, "_command", True)
    mod = _fake_runner_module(monkeypatch)
    cfg = {"trimul": "exact", **{lv: True for lv in EXACT.levers}, "hoist": False}
    stack._LEVERS = _FakeLevers(cfg, full_account(EXACT))
    _armed(EXACT, allow_partial=False)
    stack._wrap_runner(EXACT)
    mod.InferenceRunner()
    assert "WARNING: exact mode couldn't use these optimizations: hoist." in capsys.readouterr().err
    assert stack.status()["active"] is True and stack.status()["partial"] == ["hoist"]


def test_runner_wrap_proceeds_with_the_allowance_recorded(monkeypatch, capsys):
    mod = _fake_runner_module(monkeypatch)
    cfg = {"trimul": "exact", **{lv: True for lv in EXACT.levers}, "hoist": False}
    stack._LEVERS = _FakeLevers(cfg, full_account(EXACT))
    _armed(EXACT, allow_partial=True)
    stack._wrap_runner(EXACT)
    mod.InferenceRunner()
    rep = stack.status()
    assert (
        rep["active"] is True
        and rep["partial"] == ["hoist"]
        and rep["allow_partial"] is True
        and "expected hoist=True, got False" in rep["partial_reason"]
    )
    lines = capsys.readouterr().err.splitlines()
    assert any(l.startswith("[protenix-v1-opt] ACTIVE ") and " partial=hoist " in l for l in lines)
    assert R.partial_allowed_line(["hoist"], rep["partial_reason"]) in lines


def test_runner_wrap_full_activation_has_no_partial(monkeypatch, capsys):
    mod = _fake_runner_module(monkeypatch)
    stack._LEVERS = _FakeLevers({"trimul": "fast", **{lv: True for lv in FAST.levers}}, full_account(FAST))
    _armed(FAST, allow_partial=False)
    stack._wrap_runner(FAST)
    mod.InferenceRunner()
    rep = stack.status()
    assert rep["active"] and rep["partial"] == [] and rep["partial_reason"] is None
    assert "PARTIAL" not in capsys.readouterr().err


def test_environment_route_exits_3_on_another_modes_lever(monkeypatch, capsys):
    mod = _fake_runner_module(monkeypatch)
    stack._LEVERS = _FakeLevers(
        {"trimul": "exact", **{lv: True for lv in EXACT.levers}, "gflash": True}, full_account(EXACT)
    )
    _armed(EXACT, allow_partial=False, trigger="runner")
    stack._wrap_runner(EXACT)
    with pytest.raises(SystemExit) as e:
        mod.InferenceRunner()
    assert e.value.code == R.EXIT_NOT_ACTIVE
    assert "[protenix-v1-opt] NOT ACTIVE: the kit applied " in capsys.readouterr().err


def test_the_flag_is_the_cli_opt_out_the_variable_is_the_environment_routes(monkeypatch, tmp_path):
    """`pred` ignores PROTENIX_V1_OPT_ALLOW_PARTIAL, which the .pth hook reads."""
    import protenix_v1_opt
    from protenix_v1_opt import _autoload as A

    assert (
        stack.ENV_ALLOW_PARTIAL == A.ENV_ALLOW_PARTIAL == "PROTENIX_V1_OPT_ALLOW_PARTIAL"
        and stack.ENV_ALLOW_PARTIAL in stack.PACKAGE_ENV
    )
    assert stack.stock_env_violations({"PROTENIX_V1_OPT_ALLOW_PARTIAL": "1"}) == ["PROTENIX_V1_OPT_ALLOW_PARTIAL"]
    acc = full_account(EXACT)
    acc["sampler"]["prep"]["poison"] = "failed"  # Mark sampler_prep as failed.
    _stub_pred(monkeypatch, EXACT, acc)
    monkeypatch.setenv("PROTENIX_V1_OPT_ALLOW_PARTIAL", "1")
    assert cli.main(["pred", "--mode", "exact", "--input", "x.json", "--out_dir", str(tmp_path / "o")]) == 3
    seen = {}
    for env, want in (
        ({A.ENV: "exact", A.ENV_ALLOW_PARTIAL: "1"}, True),
        ({A.ENV: "exact"}, False),
        ({A.ENV: "exact", A.ENV_ALLOW_PARTIAL: "true"}, False),
    ):
        f = A.install(dict(env), exit=lambda code: None)
        try:
            assert f is not None and f.allow_partial is want, (env, f and f.allow_partial)
            monkeypatch.setattr(protenix_v1_opt, "enable", lambda mode, **kw: seen.update(kw) or {})
            f._fire("runner")
            assert seen["allow_partial"] is want and seen["strict"] is True and seen["trigger"] == "runner"
        finally:
            if f in sys.meta_path:
                sys.meta_path.remove(f)


def test_items_line_grammar():
    assert (
        R.items_line({"total": 2, "ok": 1, "failed": 1, "open": 0, "failed_items": ["item_a:RuntimeError"]})
        == f"{R.PREFIX} ITEMS total=2 ok=1 failed=1 open=0 failed_items=item_a:RuntimeError"
    )
    assert R.items_line({"total": 1, "ok": 1, "failed": 0, "open": 0, "failed_items": []}).endswith("failed_items=-")
    assert R.items_line(None) == f"{R.PREFIX} ITEMS total=0 ok=0 failed=0 open=0 failed_items=-"


def test_items_exit_code_rule():
    assert R.items_exit_code(R.EXIT_OK, {"failed": 1, "open": 0}) == R.EXIT_FAIL == 1
    assert R.items_exit_code(R.EXIT_OK, {"failed": 0, "open": 1}) == R.EXIT_FAIL
    assert R.items_exit_code(R.EXIT_OK, {"failed": 0, "open": 0}) == R.EXIT_OK
    assert R.items_exit_code(R.EXIT_NOT_ACTIVE, {"failed": 1}) == R.EXIT_NOT_ACTIVE
    assert R.items_exit_code(R.EXIT_OK, None) == R.EXIT_OK


def test_predict_wrap_names_a_failed_item_and_reraises(monkeypatch, capsys):
    mod = types.ModuleType(stack.RUNNER_MODULE)

    class InferenceRunner:
        def __init__(self):
            self.configs = {"use_template": False}

        def predict(self, data):
            if data.get("boom"):
                raise RuntimeError("kernel exploded")
            return "ran"

    mod.InferenceRunner = InferenceRunner
    monkeypatch.setitem(sys.modules, "runner", sys.modules.get("runner") or types.ModuleType("runner"))
    monkeypatch.setitem(sys.modules, stack.RUNNER_MODULE, mod)
    monkeypatch.setattr(stack, "_RUNNERS", {"built": 0, "wrapped": False, "hook_registered": False})
    monkeypatch.setattr(stack, "_REPORT", {"active": True, "mode": "fast"})
    monkeypatch.setattr(stack, "_ITEMS", [])
    orig_init = InferenceRunner.__init__
    stack._wrap_runner(FAST)
    InferenceRunner.__init__ = orig_init
    r = InferenceRunner()
    assert r.predict({"sample_name": "fine", "N_token": 3}) == "ran"
    with pytest.raises(RuntimeError):
        r.predict({"sample_name": "item_a", "N_token": 1956, "boom": True})
    err = capsys.readouterr().err
    assert f"{R.PREFIX} ITEM event=failed item=item_a N_token=1956 error=RuntimeError:_kernel_exploded" in err
    c = stack.items_census()
    assert (c["total"], c["ok"], c["failed"], c["open"]) == (2, 1, 1, 0) and c["failed_items"] == [
        "item_a:RuntimeError"
    ]


def _stub_pred(monkeypatch, res, account, activation_partial=(), reason=None):
    """Stub `enable()` and the upstream CLI so `pred` runs without Protenix or torch."""

    def fake_enable(mode, *, strict=False, trigger=None, det=False, allow_partial=None, n_gpu=None):
        allow = bool(allow_partial)
        stack._LEVERS = _FakeLevers({}, account)
        stack._REPORT = dict(
            stack._base(mode, trigger, det, allow),
            armed=True,
            active=True,
            arm=res.arm,
            line=res.line,
            tier=res.tier,
            cfg={"trimul": res.trimul},
            partial=list(activation_partial),
            partial_reason=reason,
            levers={},
        )
        return dict(stack._REPORT)

    monkeypatch.setattr(protenix_v1_opt, "enable", fake_enable)
    # Skip the weights check so upstream need not be installed.
    monkeypatch.setattr(cli.K, "frozen_weights_check", lambda *a, **k: {})
    bi = types.ModuleType("runner.batch_inference")
    bi.protenix_cli = types.SimpleNamespace(main=lambda **kw: None)
    monkeypatch.setitem(sys.modules, "runner", types.ModuleType("runner"))
    monkeypatch.setitem(sys.modules, "runner.batch_inference", bi)


def test_pred_warns_of_a_lost_lever(monkeypatch, capsys, tmp_path):
    acc = full_account(FAST)
    acc["counts"]["trimul"]["error:RuntimeError"] = 2
    _stub_pred(monkeypatch, FAST, acc)
    # No inputs were predicted.
    assert cli.main(["pred", "--mode", "fast", "--input", "x.json", "--out_dir", str(tmp_path)]) == 3
    assert "NOT ACTIVE: partial activation" in capsys.readouterr().err
    stack._REPORT, stack._LEVERS = None, None
    monkeypatch.setattr(stack, "_ITEMS", [{"item": "x", "N_token": 705, "ok": True}])
    rc = cli.main(["pred", "--mode", "fast", "--input", "x.json", "--out_dir", str(tmp_path)])
    assert rc == 0
    err = capsys.readouterr().err
    assert (
        "WARNING: fast mode couldn't use these optimizations: trimul. Cause: some calls fell back to slower "
        "code (error:RuntimeError)"
        in err
        and "NOT ACTIVE" not in err
    )
    assert stack.refresh_levers()["levers"]["counts"]["trimul"]["error:RuntimeError"] == 2
    assert not (tmp_path / "opt_manifest.json").exists()


def test_pred_partial_with_allow_partial_exits_0_and_records_it(monkeypatch, capsys, tmp_path):
    acc = full_account(FAST)
    acc["counts"]["trimul"]["error:RuntimeError"] = 2
    _stub_pred(monkeypatch, FAST, acc)
    rc = cli.main(["pred", "--mode", "fast", "--allow-partial", "--input", "x.json", "--out_dir", str(tmp_path)])
    assert rc == 0
    err = capsys.readouterr().err.splitlines()
    assert (
        "[protenix-v1-opt] PARTIAL allowed: fast: fast fallback {'error:RuntimeError': 2} (--allow-partial, recorded)"
        in err
    )
    assert not any("NOT ACTIVE" in l for l in err)


def test_pred_with_a_failed_item_exits_1_and_does_not_print_the_partial_line(monkeypatch, capsys, tmp_path):
    acc = full_account(FAST)
    acc["sampler"]["sampler"] = {"captures": 0, "replays": 0, "eager_steps": 0, "bypass": 0}
    _stub_pred(monkeypatch, FAST, acc)
    monkeypatch.setattr(
        stack, "_ITEMS", [{"item": "n2000", "N_token": 2000, "failed": "OutOfMemoryError: CUDA out of memory."}]
    )
    rc = cli.main(["pred", "--mode", "fast", "--input", "x.json", "--out_dir", str(tmp_path)])
    assert rc == R.EXIT_FAIL == 1
    err = capsys.readouterr().err.splitlines()
    assert not any("NOT ACTIVE" in l for l in err), err
    assert (
        "[protenix-v1-opt] NOTE 1 input(s) failed or did not finish (n2000:OutOfMemoryError), so optimization usage "
        "was not checked. sg,sampler_prep did not run after the failure. Exiting with code 1." in err
    )
    assert "[protenix-v1-opt] ITEMS total=1 ok=0 failed=1 open=0 failed_items=n2000:OutOfMemoryError" in err
    assert lever_facts(err, "sg")["state"] == "skipped" and lever_facts(err, "sg")["reason"] == "served0"
    assert err[-1] == "[protenix-v1-opt] EXIT mode=fast rc=1 n_gpu=1 sharding=none"
    rc = cli.main(["pred", "--mode", "fast", "--allow-partial", "--input", "x.json", "--out_dir", str(tmp_path)])
    assert rc == 1 and not any("PARTIAL allowed" in l for l in capsys.readouterr().err.splitlines())


def lever_facts(err_lines, lever):
    """Return the key=value fields of the log line that reports on `lever`."""
    rows = [
        dict(kv.split("=", 1) for kv in l.split(" LEVER ", 1)[1].split())
        for l in err_lines
        if l.startswith(R.PREFIX + " LEVER ")
    ]
    hits = [r for r in rows if r.get("lever") == lever]
    assert len(hits) == 1, (lever, rows)
    return hits[0]


def test_pred_allow_partial_is_recorded_on_the_printed_lines(monkeypatch, capsys, tmp_path):
    acc = full_account(EXACT)
    acc["sampler"]["sampler"]["eager_steps"] = 4
    _stub_pred(monkeypatch, EXACT, acc)
    assert (
        cli.main(["pred", "--mode", "exact", "--allow-partial", "--input", "x.json", "--out_dir", str(tmp_path / "o")])
        == 0
    )
    err = capsys.readouterr().err.splitlines()
    assert "[protenix-v1-opt] PARTIAL allowed: sg: sg fallback {'eager_steps': 4} (--allow-partial, recorded)" in err
    assert not any("NOT ACTIVE" in l for l in err)
    sg = lever_facts(err, "sg")
    assert sg["state"] == "skipped" and sg["reason"] == "fallback"
    assert "[protenix-v1-opt] EXIT mode=exact rc=0 n_gpu=1 sharding=none" in err
    assert not (tmp_path / "o").exists() or list((tmp_path / "o").iterdir()) == []


def test_pred_full_activation_exits_0_without_a_partial_line(monkeypatch, capsys, tmp_path):
    _stub_pred(monkeypatch, FAST, full_account(FAST))
    assert cli.main(["pred", "--mode", "fast", "--input", "x.json", "--out_dir", str(tmp_path)]) == 0
    err = capsys.readouterr().err
    assert "PARTIAL" not in err and "NOT ACTIVE" not in err
    rep = stack.refresh_levers()
    res = modes.resolve("fast")
    v = R.verdict(rep, res.trimul, res.levers, False, run_ok=True)
    assert v["partial"] == [] and v["partial_reason"] is None and v["allow_partial"] is False and not v["exit_code"]
    assert set(v["evidence"]) == {
        "fast", "gflash", "tricuda", "ttr", "sg", "hoist", "keep_pool", "summary_hostidx", "ditattn", "ditattnfp16",
        "atomattn", "lazy_init", "template_dedupe", "tmpl_triatt", "sampler_prep", "pfattn", "opm_fused", "pwa_fused",
        "cond_dedupe", "dit_fused", "dit_lowp", "atom_fused", "tmpl_trimul", "tmpl_xtr", "tmpl_pairfused",
    }


def test_pred_activation_partial_admitted_is_on_the_printed_lines(monkeypatch, capsys, tmp_path):
    reason = "the kit applied {...}: hoist=False expected True"
    _stub_pred(monkeypatch, EXACT, full_account(EXACT), activation_partial=["hoist"], reason=reason)
    monkeypatch.setattr(stack, "_ITEMS", [{"item": "x", "N_token": 705, "ok": True}])
    assert cli.main(["pred", "--mode", "exact", "--input", "x.json", "--out_dir", str(tmp_path / "o")]) == 0
    err = capsys.readouterr().err.splitlines()
    assert any(l.startswith("[protenix-v1-opt] WARNING") and f"hoist. Cause: {reason}" in l for l in err)
    stack._REPORT, stack._LEVERS = None, None
    assert (
        cli.main(["pred", "--mode", "exact", "--allow-partial", "--input", "x.json", "--out_dir", str(tmp_path / "o")])
        == 0
    )
    err = capsys.readouterr().err.splitlines()
    assert f"[protenix-v1-opt] PARTIAL allowed: hoist: {reason} (--allow-partial, recorded)" in err
    assert (
        not any("NOT ACTIVE" in l for l in err)
        and "[protenix-v1-opt] EXIT mode=exact rc=0 n_gpu=1 sharding=none" in err
    )


def test_pred_printed_lines_carry_the_partial_lever(monkeypatch, capsys, tmp_path):
    acc = full_account(FAST)
    acc["sampler"]["sampler"]["eager_steps"] = 1
    _stub_pred(monkeypatch, FAST, acc)
    assert (
        cli.main(["pred", "--mode", "fast", "--allow-partial", "--input", "x.json", "--out_dir", str(tmp_path / "o")])
        == 0
    )
    err = capsys.readouterr().err.splitlines()
    assert "[protenix-v1-opt] PARTIAL allowed: sg: sg fallback {'eager_steps': 1} (--allow-partial, recorded)" in err
    sg = lever_facts(err, "sg")
    assert sg["state"] == "skipped" and sg["reason"] == "fallback"
    for lv in ("fast", "gflash", "ttr", "hoist"):
        assert lever_facts(err, lv)["state"] == "on", lv
    assert "[protenix-v1-opt] EXIT mode=fast rc=0 n_gpu=1 sharding=none" in err


def test_pred_refused_at_activation_exits_3_and_writes_nothing(monkeypatch, capsys, tmp_path):
    def refuse(mode, **kw):
        stack._REPORT = dict(stack._base(mode, None, False, bool(kw.get("allow_partial"))), reason="gate")
        raise protenix_v1_opt.ActivationError("gate")

    monkeypatch.setattr(protenix_v1_opt, "enable", refuse)
    monkeypatch.setattr(cli.K, "frozen_weights_check", lambda *a, **k: {})
    assert cli.main(["pred", "--mode", "fast", "--input", "x.json", "--out_dir", str(tmp_path / "o")]) == 3
    err = capsys.readouterr().err.splitlines()
    assert "[protenix-v1-opt] EXIT mode=fast rc=3 n_gpu=1 sharding=none" in err
    assert not any(" LEVER " in l or "PARTIAL" in l for l in err) and not (tmp_path / "o").exists()


def test_check_records_the_flag_and_has_no_partial_plan(capsys):
    rc = cli.main(["check", "--mode", "fast", "--allow-partial"])
    out = json.loads(capsys.readouterr().out)
    assert out["allow_partial"] is True and out["partial"] == [] and rc in (0, 3)
    cli.main(["check", "--mode", "off"])
    assert json.loads(capsys.readouterr().out)["allow_partial"] is False


def test_warm_always_proceeds_past_a_partial(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(cli, "cmd_pred", lambda argv: seen.update(argv=argv) or 0)
    assert cli.main(["warm", "--mode", "exact", "--allow-partial", "--out_dir", str(tmp_path)]) == 0
    assert seen["argv"].count("--allow-partial") == 1
    assert cli.main(["warm", "--mode", "exact", "--out_dir", str(tmp_path)]) == 0
    assert "--allow-partial" in seen["argv"]


def test_hook_exit_record_prints_the_lines(monkeypatch, capsys, tmp_path):
    acc = full_account(FAST)
    acc["sampler"]["prep"]["poison"] = "failed"
    stack._LEVERS = _FakeLevers({}, acc)
    stack._REPORT = dict(
        stack._base("fast", "runner", False, False),
        armed=True,
        active=True,
        arm=FAST.arm,
        line=FAST.line,
        tier=FAST.tier,
        cfg={},
        levers={},
    )
    monkeypatch.setattr(sys, "argv", ["protenix", "pred", "--input", "x.json", "--out_dir", str(tmp_path)])
    v = stack._hook_exit_record()
    assert v["partial"] == ["sampler_prep"] and v["exit_code"] is None
    err = capsys.readouterr().err.splitlines()
    assert (
        R.partial_exit_line(["sampler_prep"], v["partial_reason"]) in err
        and "[protenix-v1-opt] EXIT when the kit is enabled through the environment variable, the exit code is that "
        "of the original Protenix command. Use `pred` for an exit code that also checks the optimizations."
        in err
    )
    assert v["allow_partial"] is False and list(tmp_path.iterdir()) == []
