"""Tests for detecting declared templates that never reach the model."""

import importlib
import os
import sys

import pytest

Q_TEMPL = {
    "queries": {
        "q1": {
            "chains": [
                {
                    "molecule_type": "protein",
                    "chain_ids": ["A"],
                    "sequence": "AC",
                    "template_alignment_file_path": "/t/a.m8",
                }
            ]
        },
        "q2": {"chains": [{"molecule_type": "protein", "chain_ids": ["A"], "sequence": "AC"}]},
    }
}


def _live():
    """Return the modules now in sys.modules, since other tests re-import the package."""
    return tuple(importlib.import_module(f"openfold3_ob0_opt.{n}") for n in ("cli", "report", "templ_census"))


@pytest.fixture(autouse=True)
def _fresh():
    global cli, report, templ_census
    cli, report, templ_census = _live()
    templ_census.reset()
    yield
    templ_census.reset()


cli = report = templ_census = None


class _Mask:
    """Build a [1, slots, tokens] template mask whose first `real` slots are ones."""

    def __new__(cls, slots, tokens, real):
        np = pytest.importorskip("numpy")
        m = np.zeros((1, slots, tokens), dtype=float)
        m[:, :real, :] = 1.0
        return m


def test_declared_templated_and_dummy_only_is_dropped_by_name():
    templ_census.record(Q_TEMPL, stream=sys.stderr)
    assert templ_census.declared() == {"q1": 1}
    templ_census.observe("q1", {"template_pseudo_beta_mask": _Mask(4, 7, 0)})
    templ_census.observe("q2", {"template_pseudo_beta_mask": _Mask(4, 7, 0)})
    drops = templ_census.judge(templ_census.declared(), templ_census.featurised())
    assert [(d["query"], d["chains_templated"], d["slots"], d["real_slots"], d["reason"]) for d in drops] == [
        ("q1", 1, 4, 0, "dummy_only")
    ]
    line = templ_census.drop_lines(drops)[0]
    assert line.startswith(
        "[openfold3_ob0-opt] TEMPLATES DROPPED: query=q1 declared chains_templated=1 real_slots=0 slots=4 ("
    )
    assert templ_census.fallbacks() == {"dummy_only": 1} and "templates_dropped:dummy_only=1" in report.fallback_word()
    code, gate = cli.exit_rule("pred --mode off", 0, 5, 5, False, None, dropped=len(drops), allow_template_drop=False)
    assert code == cli.EXIT_TEMPLATES_DROPPED == templ_census.EXIT_TEMPLATES_DROPPED == 5
    assert (
        gate["templates_dropped"] == 1
        and gate["allow_template_drop"] is False
        and "TEMPLATES DROPPED" in gate["reason"]
    )


def test_real_slots_are_untouched():
    templ_census.record(Q_TEMPL)
    templ_census.observe("q1", {"template_backbone_frame_mask": _Mask(4, 7, 1)})
    assert templ_census.judge(templ_census.declared(), templ_census.featurised()) == []
    assert templ_census.fallbacks() == {} and "templates_dropped" not in report.fallback_word()
    assert cli.exit_rule("pred --mode exact", 0, 5, 5, False, True, dropped=0)[0] == cli.EXIT_OK


def test_an_untemplated_query_is_untouched_even_with_an_empty_stack():
    templ_census.record({"queries": {"q2": Q_TEMPL["queries"]["q2"]}})
    assert templ_census.declared() == {}
    # Upstream always allocates template slots.
    templ_census.observe("q2", {"template_pseudo_beta_mask": _Mask(4, 7, 0)})
    assert (
        templ_census.judge(templ_census.declared(), templ_census.featurised()) == [] and templ_census.fallbacks() == {}
    )


def test_the_opt_out_exits_zero_and_keeps_the_word():
    templ_census.record(Q_TEMPL)
    templ_census.observe("q1", {"template_pseudo_beta_mask": _Mask(4, 7, 0)})
    drops = templ_census.judge(templ_census.declared(), templ_census.featurised())
    code, gate = cli.exit_rule("pred --mode off", 0, 5, 5, False, None, dropped=len(drops), allow_template_drop=True)
    assert (
        code == cli.EXIT_OK
        and gate["templates_dropped"] == 1
        and gate["allow_template_drop"] is True
        and "--allow-template-drop" in gate["reason"]
    )
    assert "templates_dropped:dummy_only=1" in report.fallback_word()
    a = cli.build_parser().parse_args(
        ["pred", "--mode", "off", "--query-json", "q.json", "--output-dir", "/tmp/o", "--allow-template-drop"]
    )
    assert (
        a.allow_template_drop is True
        and cli.build_parser()
        .parse_args(["pred", "--mode", "off", "--query-json", "q.json", "--output-dir", "/tmp/o"])
        .allow_template_drop
        is False
    )


def test_a_declared_query_the_wrap_never_saw_is_dropped_as_unobserved():
    templ_census.record(Q_TEMPL)
    drops = templ_census.judge(templ_census.declared(), {})
    assert [(d["query"], d["reason"]) for d in drops] == [("q1", "unobserved")] and templ_census.fallbacks() == {
        "unobserved": 1
    }
    assert "slots=unknown" in templ_census.drop_lines(drops)[0]


def test_precedence_runner_rc_and_incomplete_come_first():
    assert cli.exit_rule("pred", 1, 5, 5, False, None, dropped=1)[0] == 1
    assert cli.exit_rule("pred", 0, 3, 5, False, None, dropped=1)[0] == cli.EXIT_FAIL
    assert cli.exit_rule("pred", 0, 5, 5, True, None, dropped=1)[0] == cli.EXIT_TEMPLATES_DROPPED


def test_the_forward_wrap_observes_and_the_stock_proof_hands_over(monkeypatch):
    class M:
        def forward(self, batch):
            return 0

    report.wrap_forward_timer(M, "kit")
    templ_census.record(Q_TEMPL)
    M().forward({"query_id": ["q1"], "seed": 42, "template_pseudo_beta_mask": _Mask(4, 5, 0)})
    assert templ_census.featurised()["q1"] == {"slots": 4, "real_slots": 0, "key": "template_pseudo_beta_mask"}
    g = cli.templates_guard(0)
    assert [d["query"] for d in g["dropped"]] == ["q1"] and g["judged"] is True
    g = cli.templates_guard(
        0, {"templates_featurised": {"q1": {"slots": 4, "real_slots": 2, "key": "template_pseudo_beta_mask"}}}
    )
    assert g["dropped"] == [] and g["featurised"]["q1"]["real_slots"] == 2
    assert cli.templates_guard(1)["judged"] is False and cli.templates_guard(1)["dropped"] == []


def test_the_positive_line_names_each_templated_query_that_kept_real_slots(capsys):
    templ_census.record(Q_TEMPL)
    templ_census.observe("q1", {"template_pseudo_beta_mask": _Mask(4, 7, 2)})
    templ_census.observe("q2", {"template_pseudo_beta_mask": _Mask(4, 7, 0)})
    assert templ_census.featurised_lines(templ_census.declared(), templ_census.featurised()) == [
        "[openfold3_ob0-opt] TEMPLATES FEATURISED query=q1 real_slots=2/4"
    ]
    capsys.readouterr()
    g = cli.templates_guard(0)
    err = capsys.readouterr().err
    assert (
        err.count("TEMPLATES FEATURISED query=q1 real_slots=2/4") == 1
        and "TEMPLATES DROPPED" not in err
        and "query=q2" not in err
        and g["dropped"] == []
    )
    templ_census.reset()
    templ_census.record(Q_TEMPL)
    templ_census.observe("q1", {"template_pseudo_beta_mask": _Mask(4, 7, 0)})
    capsys.readouterr()
    g = cli.templates_guard(0)
    err = capsys.readouterr().err
    assert (
        "TEMPLATES DROPPED: query=q1" in err
        and "TEMPLATES FEATURISED" not in err
        and [d["query"] for d in g["dropped"]] == ["q1"]
    )
    capsys.readouterr()
    cli.templates_guard(1)
    assert "TEMPLATES" not in capsys.readouterr().err


def test_the_tag_of_every_template_line_is_this_packages():
    assert templ_census.TAG == report.TAG == "openfold3_ob0-opt"
    templ_census.record(Q_TEMPL)
    templ_census.observe("q1", {"template_pseudo_beta_mask": _Mask(4, 7, 0)})
    assert templ_census.drop_lines(templ_census.judge(templ_census.declared(), templ_census.featurised()))[
        0
    ].startswith("[openfold3_ob0-opt] TEMPLATES DROPPED: query=q1 ")
    assert templ_census.line(templ_census.census(Q_TEMPL)).startswith("[openfold3_ob0-opt] TEMPLATES DECLARED ")


def test_templates_disabled_for_the_call_is_one_info_line_and_nothing_is_judged(capsys):
    capsys.readouterr()
    templ_census.record(Q_TEMPL, stream=sys.stderr, enabled=False)
    err = capsys.readouterr().err
    assert (
        err.count("[openfold3_ob0-opt] TEMPLATES DISABLED (--use-templates false): queries_with_template_paths=1") == 1
        and "TEMPLATES DECLARED" not in err
    )
    assert templ_census.declared() == {}
    templ_census.observe("q1", {"template_pseudo_beta_mask": _Mask(4, 7, 0)})
    g = cli.templates_guard(0)
    err = capsys.readouterr().err
    assert g["dropped"] == [] and "TEMPLATES DROPPED" not in err and "TEMPLATES FEATURISED" not in err
    assert templ_census.fallbacks() == {} and "templates_dropped" not in report.fallback_word()
    assert cli.exit_rule("pred --mode off", 0, 5, 5, False, None, dropped=len(g["dropped"]))[0] == cli.EXIT_OK
    assert templ_census.counters()["templ_declared"] == 0 and templ_census.counters()["templ_disabled_paths"] == 1
    on = cli.build_parser().parse_args(["pred", "--mode", "off", "--query-json", "q.json", "--output-dir", "/tmp/o"])
    off = cli.build_parser().parse_args(
        ["pred", "--mode", "off", "--query-json", "q.json", "--output-dir", "/tmp/o", "--use-templates", "false"]
    )
    last = cli.build_parser().parse_args(
        [
            "pred", "--mode", "off", "--query-json", "q.json", "--output-dir", "/tmp/o", "--use-templates", "false",
            "--use-templates", "true",
        ]
    )
    assert (cli.effective_use_templates(on), cli.effective_use_templates(off), cli.effective_use_templates(last)) == (
        "true",
        "false",
        "true",
    )


def test_featurised_line_names_the_row_born_form_on_the_tp_line():
    from openfold3_ob0_opt import templ_census

    src = open(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tp_rowpair", "data.py"),
        encoding="utf-8",
    ).read()
    # Read data.py as text so this test does not import torch.
    assert f'REAL_FLAG = "{templ_census.ROW_BORN_FLAG}"' in src
    templ_census.reset()
    templ_census.record({"queries": {"q1": Q_TEMPL["queries"]["q1"]}})
    templ_census.observe(
        "q1", {"template_pseudo_beta_mask": _Mask(4, 7, 2), templ_census.ROW_BORN_FLAG: _Mask(1, 1, 1)}
    )
    assert templ_census.featurised_lines(templ_census.declared(), templ_census.featurised()) == [
        "[openfold3_ob0-opt] TEMPLATES FEATURISED query=q1 real_slots=2/4 form=row_born"
    ]
    templ_census.reset()
    templ_census.record({"queries": {"q1": Q_TEMPL["queries"]["q1"]}})
    templ_census.observe(
        "q1", {"template_pseudo_beta_mask": _Mask(4, 7, 2), templ_census.ROW_BORN_FLAG: _Mask(1, 1, 0)}
    )
    assert templ_census.featurised_lines(templ_census.declared(), templ_census.featurised()) == [
        "[openfold3_ob0-opt] TEMPLATES FEATURISED query=q1 real_slots=2/4"
    ]


def _asym(tokens_per_chain):
    np = pytest.importorskip("numpy")
    # [1, tokens] asym_id, one id per chain instance.
    return np.concatenate([np.full((n,), i + 1) for i, n in enumerate(tokens_per_chain)])[None, :]


def test_a_declared_chain_left_untemplated_is_dropped_by_name_per_chain(capsys):
    np = pytest.importorskip("numpy")
    q = {
        "queries": {
            "q1": {
                "chains": [
                    {
                        "molecule_type": "protein",
                        "sequence": "AC",
                        "chain_ids": ["A", "B"],
                        "template_alignment_file_path": "/x/a.m8",
                    },
                    {"molecule_type": "ligand", "smiles": "C", "chain_ids": ["L"]},
                ]
            }
        }
    }
    templ_census.record(q, stream=open(os.devnull, "w"))
    assert templ_census.declared() == {"q1": 1} and templ_census.declared_instances() == {"q1": 2}
    m = np.zeros((1, 4, 9))
    m[:, 0, :4] = 1.0
    rec = templ_census.observe("q1", {"template_pseudo_beta_mask": m, "asym_id": _asym([4, 4, 1])})
    assert (rec["real_slots"], rec["chains_real"], rec["chains"]) == (1, 1, 3)
    drops = templ_census.judge(templ_census.declared(), templ_census.featurised())
    assert [(d["reason"], d["chain_instances"], d["chains_real"], d["real_slots"]) for d in drops] == [
        ("chain_untemplated", 2, 1, 1)
    ]
    line = templ_census.drop_lines(drops)[0]
    assert line.startswith(
        f"[{report.TAG}] TEMPLATES DROPPED: query=q1 declared chains_templated=1 chain_instances=2 "
        "chains_real=1 real_slots=1 slots=4 ("
    ), line
    assert templ_census.featurised_lines(templ_census.declared(), templ_census.featurised()) == [
        f"[{report.TAG}] TEMPLATES FEATURISED query=q1 real_slots=1/4"
    ]
    assert (
        templ_census.fallbacks() == {"chain_untemplated": 1}
        and "templates_dropped:chain_untemplated=1" in report.fallback_word()
    )
    code, gate = cli.exit_rule("pred --mode off", 0, 5, 5, False, None, dropped=len(drops), allow_template_drop=False)
    assert code == cli.EXIT_TEMPLATES_DROPPED
    m2 = np.zeros((1, 4, 9))
    m2[:, 0, :8] = 1.0
    templ_census.observe("q1", {"template_pseudo_beta_mask": m2, "asym_id": _asym([4, 4, 1])})
    assert templ_census.judge(templ_census.declared(), templ_census.featurised()) == []
    templ_census.reset()
    templ_census.record(q, stream=open(os.devnull, "w"))
    assert "chains_real" not in templ_census.observe("q1", {"template_pseudo_beta_mask": m})
    assert templ_census.judge(templ_census.declared(), templ_census.featurised()) == []
