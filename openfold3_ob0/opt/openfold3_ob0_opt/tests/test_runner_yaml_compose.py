"""Test merging a user's `--runner-yaml` with each mode's base configuration."""

import os

import yaml

from openfold3_ob0_opt import cli, modes
from openfold3_ob0_opt.tests import _stubs

HOME = _stubs.tree_home()
TEMPL = {
    "structure_directory": "/data/templates/structures",
    "structure_file_format": "cif",
    "fetch_missing_structures": False,
}


def _caller(tmp_path, **eval_flags):
    doc = {
        "template_preprocessor_settings": dict(TEMPL),
        "experiment_settings": {"seeds": [1, 2, 3]},
        "model_update": {"presets": ["predict"]},
    }
    if eval_flags:
        doc["model_update"]["custom"] = {"settings": {"memory": {"eval": dict(eval_flags)}}}
    p = tmp_path / "caller.yml"
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    return str(p)


def _flags(doc):
    node = doc
    for k in cli.KERNEL_FLAGS_PATH:
        node = (node or {}).get(k) or {}
    return {k: v for k, v in node.items() if k in cli.KERNEL_FLAG_DEFAULTS}


def test_the_fast_route_composes_the_caller_yaml_under_the_stock_member(tmp_path, capsys):
    own = _caller(tmp_path, use_deepspeed_evo_attention=True, use_cueq_triangle_kernels=False)
    for mode, det, member in (("fast", 0, modes.STOCK_YAML),):
        line = modes.LINES[("fast", None)]
        out = cli.row_yaml(HOME, line, runner_yaml=own, mode=mode, det=det)
        # The composed YAML is not written next to the user's file.
        assert not out.startswith(str(tmp_path)) and os.path.basename(out).startswith(cli.COMPOSED_PREFIX), out
        doc = yaml.safe_load(open(out))
        assert doc["template_preprocessor_settings"] == TEMPL and doc["experiment_settings"]["seeds"] == [1, 2, 3]
        assert _flags(doc) == cli.yaml_kernel_flags(os.path.join(HOME, member))
        mdoc = yaml.safe_load(open(os.path.join(HOME, member))) or {}
        want_prec = (mdoc.get("pl_trainer_args") or {}).get("precision", "32-true")
        assert doc["pl_trainer_args"]["precision"] == want_prec
        err = capsys.readouterr().err
        assert (
            err.count("merged into the") == 1
            and f"({member})" in err
            and "use_deepspeed_evo_attention (True -> False)" in err
        ), err


def test_nothing_overridden_is_named_none(tmp_path, capsys):
    own = _caller(tmp_path)
    out = cli.row_yaml(HOME, modes.LINES[("fast", None)], runner_yaml=own, mode="fast")
    doc = yaml.safe_load(open(out))
    assert doc["template_preprocessor_settings"] == TEMPL and _flags(doc) == cli.yaml_kernel_flags(
        os.path.join(HOME, modes.STOCK_YAML)
    )
    assert "Keys overridden by fast: none" in capsys.readouterr().err


def test_off_lays_a_callers_yaml_over_the_stock_member(tmp_path, capsys):
    own = _caller(tmp_path, use_deepspeed_evo_attention=True)
    stock = yaml.safe_load(open(os.path.join(HOME, modes.STOCK_YAML)))
    for det in (0, 1):
        got = cli.row_yaml(HOME, None, runner_yaml=own, mode="off", det=det)
        assert got != own and os.path.basename(got).startswith(cli.COMPOSED_PREFIX + "off_"), got
        doc = yaml.safe_load(open(got))
        assert doc["template_preprocessor_settings"] == TEMPL and doc["experiment_settings"]["seeds"] == [1, 2, 3]
        assert _flags(doc) == {**_flags(stock), "use_deepspeed_evo_attention": True}
        assert doc["pl_trainer_args"] == stock["pl_trainer_args"]
        err = capsys.readouterr().err
        assert (
            err.count("\n") == 1
            and f"note: runner yaml {own} applied over the base configuration ({modes.STOCK_YAML}) and written to"
            in err
            and "use_deepspeed_evo_attention (False -> True)" in err
            and "merged into the" not in err
        ), err
    tree_rel = modes.KERNELS_OFF_YAML
    assert yaml.safe_load(open(cli.row_yaml(HOME, None, runner_yaml=tree_rel, mode="off"))) == yaml.safe_load(
        open(cli.row_yaml(HOME, None, runner_yaml=os.path.join(HOME, tree_rel), mode="off"))
    )
    capsys.readouterr()


def test_the_kit_lines_compose_under_their_own_member(tmp_path, capsys):
    own = _caller(tmp_path, use_deepspeed_evo_attention=True)
    fast = modes.LINES[("fast", None)]
    for member in (modes.STOCK_YAML,):
        assert os.path.isfile(os.path.join(HOME, member)), member
        out = cli.row_yaml(HOME, fast, runner_yaml=own, mode="fast")
        doc = yaml.safe_load(open(out))
        assert (
            _flags(doc) == cli.yaml_kernel_flags(os.path.join(HOME, member))
            and doc["template_preprocessor_settings"] == TEMPL
        )
        assert cli.line_yaml_check(HOME, fast, out, "pred --mode fast") is None
    for bl in modes.BIG_LINES:
        ln = modes.LINES[("big", bl)]
        member = cli.line_member(ln, None, "big")
        assert member == ln.runner_yaml
        assert os.path.isfile(os.path.join(HOME, member)), member
        out = cli.row_yaml(HOME, ln, runner_yaml=own, mode="big")
        doc = yaml.safe_load(open(out))
        mdoc = yaml.safe_load(open(os.path.join(HOME, member))) or {}
        assert (
            _flags(doc) == cli.yaml_kernel_flags(os.path.join(HOME, member))
            and doc["template_preprocessor_settings"] == TEMPL
        )
        mem = (((mdoc.get("model_update") or {}).get("custom") or {}).get("settings") or {}).get("memory") or {}
        got = (((doc.get("model_update") or {}).get("custom") or {}).get("settings") or {}).get("memory") or {}
        assert all(got.get("eval", {}).get(k) == v for k, v in (mem.get("eval") or {}).items())
    capsys.readouterr()


def test_the_named_exceptions_run_a_file_as_given(tmp_path, capsys):
    ex = modes.LINES[("exact", modes.EXACT_LINE)]
    assert cli.row_yaml(
        HOME, ex, runner_yaml=os.path.join(HOME, modes.STOCK_YAML), mode="exact", det=1
    ) == os.path.join(HOME, modes.STOCK_DET_YAML)
    own = _caller(tmp_path, use_deepspeed_evo_attention=True)
    assert cli.row_yaml(HOME, modes.LINES[("big", "tp")], runner_yaml=own, mode="big", as_given=True) == own
    assert capsys.readouterr().err == ""


def test_without_a_caller_yaml_the_route_runs_its_member():
    assert cli.row_yaml(HOME, None, mode="off") == os.path.join(HOME, modes.STOCK_YAML)
    assert cli.row_yaml(HOME, None, mode="off", det=1) == os.path.join(HOME, modes.STOCK_DET_YAML)
    assert cli.row_yaml(HOME, modes.LINES[("fast", None)], mode="fast") == os.path.join(HOME, modes.STOCK_YAML)
    for bl in modes.BIG_LINES:
        ln = modes.LINES[("big", bl)]
        assert cli.row_yaml(HOME, ln, mode="big") == os.path.join(HOME, ln.runner_yaml)


def test_deep_overlay_names_every_changed_leaf():
    merged, changed = cli.deep_overlay({"a": {"b": 1, "c": 2}, "d": [1], "e": 5}, {"a": {"b": 9}, "d": [2], "f": 0})
    assert merged == {"a": {"b": 9, "c": 2}, "d": [2], "e": 5, "f": 0} and changed == ["a.b (1 -> 9)", "d ([1] -> [2])"]


def test_the_shipped_yaml_is_the_base_under_off_and_exact(tmp_path, capsys):
    import shutil

    shipped = os.path.join(HOME, modes.SHIPPED_YAML)
    for det in (0, 1):
        assert cli.row_yaml(HOME, None, runner_yaml=shipped, mode="off", det=det) == shipped
        assert (
            f"is the original OpenFold3 predict preset ({modes.SHIPPED_YAML}), so mode off uses "
            "it as the base configuration" in capsys.readouterr().err
        )
    copy = tmp_path / "elsewhere.yml"
    shutil.copy(shipped, copy)
    assert cli.named_configuration(HOME, str(copy)) == modes.SHIPPED_YAML and cli.row_yaml(
        HOME, None, runner_yaml=str(copy), mode="off"
    ) == str(copy)
    r10 = tmp_path / "recycles.yml"
    r10.write_text("model_update:\n  custom:\n    architecture:\n      shared:\n        num_recycles: 10\n")
    got = cli.row_yaml(HOME, None, runner_yaml=[shipped, str(r10)], mode="off")
    assert yaml.safe_load(open(got)) == {
        "model_update": {"presets": ["predict"], "custom": {"architecture": {"shared": {"num_recycles": 10}}}}
    }
    capsys.readouterr()
    ex = modes.LINES[("exact", modes.EXACT_LINE)]
    assert cli.row_yaml(HOME, ex, runner_yaml=shipped, mode="exact", det=1) == shipped
    assert cli.named_configuration(HOME, _caller(tmp_path)) is None


def test_presets_merge_as_an_ordered_union_everything_else_member_wins(tmp_path, capsys):
    import yaml
    from openfold3_ob0_opt import tp

    own = tmp_path / "lowmem.yml"
    own.write_text(
        "model_update:\n"
        "  presets:\n"
        "    - predict\n"
        "    - low_mem\n"
        "  custom:\n"
        "    settings:\n"
        "      memory:\n"
        "        eval:\n"
        "          offload_inference:\n"
        "            msa_module: true\n"
    )
    merged, changed = cli.deep_overlay(
        {"model_update": {"presets": ["predict", "low_mem"]}}, {"model_update": {"presets": ["predict"]}}
    )
    assert merged["model_update"]["presets"] == ["predict", "low_mem"] and changed == []
    merged, changed = cli.deep_overlay(
        {"model_update": {"presets": ["low_mem"]}}, {"model_update": {"presets": ["predict"]}}
    )
    assert merged["model_update"]["presets"] == ["predict", "low_mem"] and changed == [
        "model_update.presets (['low_mem'] -> ['predict', 'low_mem'])"
    ]
    ex = modes.LINES[("exact", modes.EXACT_LINE)]
    out = cli.row_yaml(HOME, ex, runner_yaml=str(own), mode="exact")
    doc = yaml.safe_load(open(out))
    assert doc["model_update"]["presets"] == ["predict", "low_mem"]
    assert _flags(doc) == cli.yaml_kernel_flags(os.path.join(HOME, modes.STOCK_YAML))
    assert doc["model_update"]["custom"]["settings"]["memory"]["eval"]["offload_inference"]["msa_module"] is True
    pins = tp.pinned_yaml(out, 128, str(tmp_path / "tp.yml"))
    tdoc = yaml.safe_load(open(tmp_path / "tp.yml"))
    assert tdoc["model_update"]["presets"] == ["predict", "low_mem"]
    ev = tdoc["model_update"]["custom"]["settings"]["memory"]["eval"]
    assert (
        ev["offload_inference"]["msa_module"] is False
        and ev["offload_inference"]["template_module"] is False
        and ev["chunk_size"] == 128
        and ev["tune_chunk_size"] is False
    )
    assert any(
        "offload_inference.msa_module (True -> False)" in o
        for o in (pins.get("overrides") or pins.get("overridden") or [])
    )
