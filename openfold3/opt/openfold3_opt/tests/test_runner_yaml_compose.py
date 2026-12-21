"""Tests for composing a user's `--runner-yaml` with the keys each mode requires."""

import os

import yaml

from openfold3_opt import cli, modes, runner_yaml, tp

HOME = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
EVAL = "model_update.custom.settings.memory.eval."


def test_deep_overlay_merges_mappings_replaces_leaves_and_names_both():
    base = {"a": {"x": 1, "y": [1, 2]}, "b": "keep", "c": None}
    top = {"a": {"x": 2, "z": {"q": True}}, "c": {"d": 1}, "e": 5}
    merged, overrides, added = runner_yaml.deep_overlay(base, top)
    assert merged == {"a": {"x": 2, "y": [1, 2], "z": {"q": True}}, "b": "keep", "c": {"d": 1}, "e": 5}
    assert overrides == [("a.x", 1, 2)] and sorted(added) == [("a.z.q", True), ("c.d", 1), ("e", 5)]
    assert base == {"a": {"x": 1, "y": [1, 2]}, "b": "keep", "c": None}  # The input dict is not mutated.
    m2, o2, a2 = runner_yaml.deep_overlay({"a": [1]}, {"a": {"k": 0}})  # A list is replaced whole by a mapping.
    assert m2 == {"a": {"k": 0}} and o2 == [("a", [1], {"k": 0})] and a2 == []


def test_line_pins_are_the_members_execution_keys_plus_the_graphed_lines_kernel_flags():
    M = lambda rel: os.path.join(HOME, rel)
    fast = runner_yaml.line_pins(modes.LINES[("fast", None)], M(modes.FAST_BF16_YAML))
    member = yaml.safe_load(open(M(modes.FAST_BF16_YAML)))
    assert fast["pl_trainer_args"] == member["pl_trainer_args"] == {"precision": "bf16-mixed"}
    ev = fast["model_update"]["custom"]["settings"]["memory"]["eval"]
    assert all(ev[f] is False for f in runner_yaml.KERNEL_EVAL_FLAGS)
    assert {
        k: v for k, v in ev.items() if k in member["model_update"]["custom"]["settings"]["memory"]["eval"]
    } == member["model_update"]["custom"]["settings"]["memory"]["eval"]
    for key, rel in (
        (("exact", "cueq"), modes.STOCK_DET_YAML),
        (("big", "resident"), modes.BIG_BF16_C16_YAML),
        (("big", "tp"), modes.BIG_BF16_C16_YAML),
    ):
        doc = yaml.safe_load(open(M(rel)))
        assert runner_yaml.line_pins(modes.LINES[key], M(rel)) == {
            s: doc[s] for s in ("pl_trainer_args", "model_update") if s in doc
        }, key


def test_a_callers_yaml_under_fast_keeps_its_workload_keys_and_gets_the_lines_keys(tmp_path, capsys):
    mine = tmp_path / "mine.yml"
    yaml.safe_dump(
        {
            "experiment_settings": {"seeds": [7, 8]},
            "template_preprocessor_settings": {"structure_directory": "/data/templ", "fetch_missing_structures": False},
            "pl_trainer_args": {"precision": "32-true", "devices": 1},
            "model_update": {
                "presets": ["predict"],
                "custom": {"settings": {"memory": {"eval": {"use_cueq_triangle_kernels": True, "chunk_size": 4}}}},
            },
        },
        open(mine, "w"),
        sort_keys=False,
    )
    got = cli.row_yaml(
        HOME,
        modes.LINES[("fast", None)],
        modes.FAST_PRECISION,
        out_dir=str(tmp_path / "o"),
        runner_yaml=str(mine),
        mode="fast",
    )
    err = capsys.readouterr().err
    doc = yaml.safe_load(open(got))
    assert got == str(tmp_path / "o" / ("runner_composed_" + mine.name))
    # Keys that the mode doesn't set are unchanged.
    assert (
        doc["experiment_settings"] == {"seeds": [7, 8]}
        and doc["template_preprocessor_settings"]["structure_directory"] == "/data/templ"
    )
    assert doc["pl_trainer_args"] == {"precision": "bf16-mixed", "devices": 1}
    ev = doc["model_update"]["custom"]["settings"]["memory"]["eval"]
    assert (
        ev["use_cueq_triangle_kernels"] is False
        and ev["chunk_size"] == 4
        and doc["model_update"]["presets"] == ["predict"]
    )
    assert (
        "[openfold3-opt] note: runner yaml" in err
        and "merged with the fast mode configuration (opt/openfold3_opt/fast_bf16_predict.yml), written to " + got
        in err
    )
    assert (
        "fast mode overrides runner-yaml keys: pl_trainer_args.precision ('32-true' -> 'bf16-mixed'); "
        + EVAL
        + "use_cueq_triangle_kernels (True -> False)"
        in err
    ), err
    assert (
        "fast mode sets runner-yaml keys that your yaml does not set: " + EVAL + "use_deepspeed_evo_attention=False"
        in err
    )
    assert (
        "keys in your runner yaml that differ from the mode's, kept as written: " in err
        and EVAL + "chunk_size=4 (mode's value: unset)" in err
        and "pl_trainer_args.devices=1 (mode's value: unset)" in err
    )
    rec = cli.COMPOSED[str(mine)]
    assert (
        rec["composed"] == got
        and ["pl_trainer_args.precision", "32-true", "bf16-mixed"] in rec["overrides"]
        and [EVAL + "chunk_size", 4, "unset"] in rec["kept"]
    )


def test_big_lays_its_precision_on_a_callers_fp32_yaml_and_a_member_copy_runs_as_is(tmp_path, capsys):
    c16 = os.path.join(HOME, modes.OFFLOAD_C16_YAML)
    got = cli.row_yaml(HOME, modes.LINES[("big", "resident")], None, out_dir=str(tmp_path), runner_yaml=c16, mode="big")
    err = capsys.readouterr().err
    assert os.path.basename(got) == "runner_composed_stock_predict_c16.yml" and yaml.safe_load(open(got))[
        "pl_trainer_args"
    ] == {"precision": "bf16-mixed"}
    assert (
        "merged with the big mode configuration (opt/openfold3_opt/big_bf16_c16_predict.yml), written to " in err
        and "big mode sets runner-yaml keys that your yaml does not set: pl_trainer_args.precision='bf16-mixed'" in err
    ), err
    seeded = tmp_path / "runner_42.yml"
    doc = yaml.safe_load(open(os.path.join(HOME, modes.BIG_BF16_C16_YAML)))
    doc["experiment_settings"] = {"seeds": [42]}
    yaml.safe_dump(doc, open(seeded, "w"), sort_keys=False)
    assert cli.row_yaml(
        HOME, modes.LINES[("big", "resident")], None, out_dir=str(tmp_path / "o"), runner_yaml=str(seeded), mode="big"
    ) == str(seeded)
    err = capsys.readouterr().err
    assert (
        "already sets every key of the big mode configuration "
        "(opt/openfold3_opt/big_bf16_c16_predict.yml) and is used unchanged"
        in err
        and "overrides" not in err
        and not (tmp_path / "o").exists()
    ), err


def test_off_composes_a_callers_yaml_under_the_stock_configuration_and_a_rank_takes_the_launchers(tmp_path, capsys):
    mine = tmp_path / "mine.yml"
    mine.write_text("pl_trainer_args:\n  precision: bf16-mixed\n")
    got = cli.row_yaml(HOME, None, None, out_dir=str(tmp_path), runner_yaml=str(mine), mode="off")
    # The user's only setting already matches the `off` mode's YAML.
    assert got == str(tmp_path / ("runner_composed_" + mine.name)) and yaml.safe_load(open(got)) == yaml.safe_load(
        open(os.path.join(HOME, modes.STOCK_YAML))
    )
    assert cli.row_yaml(
        HOME, modes.LINES[("big", "tp")], None, out_dir=str(tmp_path), runner_yaml=str(mine), mode="big", as_given=True
    ) == str(mine)
    err = capsys.readouterr().err  # Only the `off` call prints a note.
    assert (
        err.count("\n") == 1
        and "merged with the stock mode configuration (opt/openfold3_opt/stock_cueq_on_predict.yml), written to " + got
        in err
    ), err
    assert "overrides" not in err, err


def test_the_shipped_configuration_named_under_off_is_the_base_as_given(tmp_path, capsys):
    shipped = os.path.join(HOME, modes.SHIPPED_YAML)
    assert (
        cli.kit_base(HOME, shipped)
        and cli.kit_base(HOME, modes.SHIPPED_YAML)
        and not cli.kit_base(HOME, os.path.join(HOME, modes.STOCK_YAML))
    )
    assert cli.row_yaml(HOME, None, None, out_dir=str(tmp_path), runner_yaml=shipped, mode="off") == shipped
    assert cli.row_yaml(HOME, None, None, out_dir=str(tmp_path), runner_yaml=[shipped], mode="off") == shipped
    err = capsys.readouterr().err
    assert err.count("\n") == 2 and "used as given in off mode" in err and "mode configuration" not in err, err
    rec = tmp_path / "recycles.yml"
    rec.write_text("model_update:\n  custom:\n    architecture:\n      shared:\n        num_recycles: 10\n")
    got = cli.row_yaml(HOME, None, None, out_dir=str(tmp_path / "o"), runner_yaml=[shipped, str(rec)], mode="off")
    doc = yaml.safe_load(open(got))
    assert doc == {
        "model_update": {"presets": ["predict"], "custom": {"architecture": {"shared": {"num_recycles": 10}}}}
    }, doc


def test_the_fast_rows_kernels_off_base_composes_to_the_fast_members_configuration(tmp_path, capsys):
    got = cli.row_yaml(
        HOME,
        modes.LINES[("fast", None)],
        modes.FAST_PRECISION,
        out_dir=str(tmp_path),
        runner_yaml=os.path.join(HOME, modes.KERNELS_OFF_YAML),
        mode="fast",
    )
    doc, member = yaml.safe_load(open(got)), yaml.safe_load(open(os.path.join(HOME, modes.FAST_BF16_YAML)))
    assert doc["pl_trainer_args"] == member["pl_trainer_args"]
    ev = doc["model_update"]["custom"]["settings"]["memory"]["eval"]
    for f in ("use_cueq_triangle_kernels", "use_triton_triangle_kernels", "use_lma"):
        assert ev.pop(f) is False
    err = capsys.readouterr().err
    assert (
        doc["model_update"] == member["model_update"]
        and "overrides runner-yaml keys" not in err
        and "fast mode sets runner-yaml keys that your yaml does not set: pl_trainer_args.precision='bf16-mixed'" in err
    ), err


def test_the_row_sharded_launcher_lays_its_plan_on_a_callers_yaml_and_names_the_overrides(tmp_path, capsys):
    member = os.path.join(HOME, modes.BIG_BF16_C16_YAML)
    cal = tmp_path / "cal.yml"
    yaml.safe_dump(
        {
            "experiment_settings": {"seeds": [42]},
            "model_update": {
                "custom": {
                    "settings": {
                        "memory": {
                            "eval": {
                                "chunk_size": 4,
                                "offload_inference": {"confidence_heads": True},
                                "per_sample_token_cutoff": 750,
                            }
                        }
                    }
                }
            },
        },
        open(cal, "w"),
        sort_keys=False,
    )
    pins = tp.pinned_yaml(str(cal), 32, str(tmp_path / "tp_predict.yml"), member=member, home=HOME)
    err = capsys.readouterr().err
    doc = yaml.safe_load(open(tmp_path / "tp_predict.yml"))
    ev = doc["model_update"]["custom"]["settings"]["memory"]["eval"]
    assert (
        doc["experiment_settings"] == {"seeds": [42]}
        and ev["chunk_size"] == 32
        and ev["offload_inference"] == {"confidence_heads": False, "msa_module": False}
        and ev["per_sample_token_cutoff"] is None
    )
    assert (
        all(ev[f] is False for f in tp.KERNEL_FLAGS_OFF)
        and doc["model_update"]["custom"]["architecture"]["pairformer"]["tune_chunk_size"] is False
    )
    assert pins["chunk_size"] == 32 and pins["offload_inference"] is False and pins["base_yaml"] == str(cal)
    assert (
        "note: runner yaml " in err
        and "combined with the settings that tp mode requires (chunk_size 32, chunk tuners off, fused pair kernels "
        "off, offload off, per-sample cutoffs null) and the big mode configuration "
        "(opt/openfold3_opt/big_bf16_c16_predict.yml), written to "
        in err
    ), err
    assert (
        doc["pl_trainer_args"] == {"precision": "bf16-mixed"}
        and "tp mode sets runner-yaml keys that your yaml does not set: pl_trainer_args.precision='bf16-mixed'" in err
    ), err
    assert (
        "tp mode overrides runner-yaml keys: "
        + EVAL
        + "chunk_size (4 -> 32); "
        + EVAL
        + "offload_inference.confidence_heads (True -> False); "
        + EVAL
        + "per_sample_token_cutoff (750 -> null)"
        in err
    ), err
    # With no user YAML, nothing is printed to stderr.
    tp.pinned_yaml(member, 16, str(tmp_path / "tp2.yml"), member=member, home=HOME)
    assert capsys.readouterr().err == ""
    plan = yaml.safe_load(open(tmp_path / "tp2.yml"))["model_update"]["custom"]["settings"]["memory"]["eval"]
    assert (
        plan["chunk_size"] == 16
        and yaml.safe_load(open(member))["pl_trainer_args"]["precision"]
        == yaml.safe_load(open(tmp_path / "tp2.yml"))["pl_trainer_args"]["precision"]
        == "bf16-mixed"
    )
