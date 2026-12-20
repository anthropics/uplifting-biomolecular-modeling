"""Test how `tmpl_dedup` is reported when templates bypass TemplateEmbedder.forward."""

from opendde_opt import modes, ran, registry


def test_tmpl_dedup_rides_the_tp_line_inert_by_design_on_every_rank():
    assert (
        "tmpl_dedup" not in modes.LINES["BIG_TP"].levers
        and "tmpl_dedup" in modes.BIG_TP_DROP
        and "tmpl_dedup" in ran.COUNTERS
    )
    e = registry.ENGAGEMENT["tmpl_dedup"]
    assert e.single_gpu and e.single_gpu.startswith("replaced_by=rowpair_tp")
    for rank in (0, 1):
        facts = {
            "det": True,
            "n_gpu": 2,
            "rank": rank,
            "token_floors": {"q": 612},
            "levers": list(modes.LINES["BIG_TP"].levers) + ["tmpl_dedup"],
        }
        ok, why = ran.engagement("tmpl_dedup", facts)
        assert ok is False and why.startswith("replaced_by=rowpair_tp")
        assert ran.inert_by_design(["tmpl_dedup"], facts) == {"tmpl_dedup": f"lever_inert_by_design:tmpl_dedup({why})"}
        assert ran.never_ran(["tmpl_dedup"], facts) == []


def test_tmpl_dedup_on_one_card_is_inside_its_domain():
    facts = {
        "det": True,
        "n_gpu": 1,
        "rank": None,
        "token_floors": {"q": 612},
        "levers": list(modes.LINES["S1"].levers),
    }
    assert ran.engagement("tmpl_dedup", facts) == (True, None)
    assert ran.never_ran(["tmpl_dedup"], facts) == ["lever_never_ran:tmpl_dedup"]


def test_a_rank_report_keeps_tmpl_dedup_inert_through_the_exit_fold(monkeypatch):
    from opendde_opt import report, stack, tmpldedup

    monkeypatch.setattr(tmpldedup, "kit_stats", lambda: {**tmpldedup.STATS, "installed": True, "calls": 0, "bypass": 0})
    why = "lever_inert_by_design:tmpl_dedup(replaced_by=rowpair_tp: ...)"
    rep = {
        "active": True,
        "mode": "big",
        "line": "BIG_TP",
        "levers_planned": ["tmpl_dedup"],
        "levers_applied": [],
        "levers_inert": ["tmpl_dedup"],
        "levers_inert_reasons": {"tmpl_dedup": why},
        "levers_fallback": [],
    }
    monkeypatch.setattr(stack, "_REPORT", rep)
    out = stack.refresh()
    assert "tmpl_dedup" in out["levers_inert"] and "tmpl_dedup" not in out["levers_applied"] and not out.get("partial")
    assert report.lever_state("tmpl_dedup", out) == ("off", why)


def test_the_offload_unit_turns_tmpl_dedup_off_by_name():
    assert "tmpl_dedup" in modes.BIG_KIT_ROWS_OFF["pair_offload"]
    off = modes.big_line("BIG_F", ("pair_offload",))
    assert "tmpl_dedup" not in off.levers and any(x.startswith("pair_offload") for x in off.levers)
    res = modes.big_line("BIG_F", ())
    assert "tmpl_dedup" in res.levers
