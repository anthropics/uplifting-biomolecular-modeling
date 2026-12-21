"""Tests for selecting or composing the runner YAML for each mode."""

import os

import pytest

from openfold3_opt import cli, modes
from openfold3_opt.tests import _stubs

HOME = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def test_row_yaml_precedence(tmp_path):
    import yaml

    ex = modes.LINES[("exact", "cueq")]
    assert ex.runner_yaml is None and modes.LINES[("fast", None)].runner_yaml is None
    assert (
        cli.kernel_policy("off")
        == cli.kernel_policy("exact")
        == {"use_cueq_triangle_kernels": True, "use_deepspeed_evo_attention": True}
    )
    assert (
        cli.kernel_policy("off", 1)
        == cli.kernel_policy("exact", 2)
        == {"use_cueq_triangle_kernels": True, "use_deepspeed_evo_attention": False}
    )
    assert cli.kernel_policy("fast") is None and cli.kernel_policy("big", 1) is None and cli.kernel_policy(None) is None
    assert cli.row_yaml(HOME) == os.path.join(HOME, modes.KERNELS_OFF_YAML)
    assert (
        cli.row_yaml(HOME, ex, mode="exact") == os.path.join(HOME, modes.STOCK_YAML) == cli.row_yaml(HOME, mode="off")
    )
    assert (
        cli.row_yaml(HOME, ex, mode="exact", det=1)
        == os.path.join(HOME, modes.STOCK_DET_YAML)
        == cli.row_yaml(HOME, mode="off", det=2)
    )
    assert cli.row_yaml(HOME, modes.LINES[("fast", None)], "fp32", mode="fast", det=1) == os.path.join(
        HOME, modes.KERNELS_OFF_YAML
    )
    own = _stubs.caller_yaml(tmp_path)  # Merging a caller's --runner-yaml leaves the original file unmodified.
    off = cli.row_yaml(HOME, runner_yaml=own, out_dir=str(tmp_path / "o"), mode="off")
    assert off == str(tmp_path / "o" / ("runner_composed_" + os.path.basename(own))) and yaml.safe_load(
        open(own)
    ) == yaml.safe_load(open(_stubs.caller_yaml(tmp_path / "again")))
    off_doc, stock_doc = yaml.safe_load(open(off)), yaml.safe_load(open(os.path.join(HOME, modes.STOCK_YAML)))
    assert (
        off_doc["pl_trainer_args"] == stock_doc["pl_trainer_args"]
        and off_doc["model_update"]["custom"]["settings"]["memory"]["eval"]["use_cueq_triangle_kernels"] is True
    )
    assert (
        off_doc["experiment_settings"]["seeds"] == [1, 2, 3, 4, 5]
        and off_doc["model_update"]["custom"]["architecture"]["shared"]["num_recycles"] == 10
    )
    for kw, member in (
        (dict(line=ex, mode="exact", det=1), modes.STOCK_DET_YAML),
        (dict(line=modes.LINES[("big", "resident")], mode="big"), modes.BIG_BF16_C16_YAML),
        (dict(line=modes.LINES[("fast", None)], precision="bf16", mode="fast"), modes.FAST_BF16_YAML),
    ):
        got = cli.row_yaml(HOME, runner_yaml=own, out_dir=str(tmp_path / "o"), **kw)
        want = yaml.safe_load(open(os.path.join(HOME, member)))
        doc = yaml.safe_load(open(got))
        assert (
            os.path.basename(got) == "runner_composed_" + os.path.basename(own)
            and doc["pl_trainer_args"]["precision"] == want["pl_trainer_args"]["precision"]
        ), kw
        assert yaml.safe_load(open(own)) == yaml.safe_load(open(_stubs.caller_yaml(tmp_path / "again2")))
    assert cli.row_yaml(HOME, modes.LINES[("big", "resident")], mode="big") == os.path.join(
        HOME, modes.BIG_BF16_C16_YAML
    )


def test_yaml_kernel_flag_read():
    assert (
        cli.yaml_ds4sci_off(os.path.join(HOME, modes.KERNELS_OFF_YAML))
        and cli.yaml_ds4sci_off(os.path.join(HOME, modes.BIG_BF16_C16_YAML))
        and cli.yaml_ds4sci_off(os.path.join(HOME, modes.STOCK_DET_YAML))
    )
    assert not cli.yaml_ds4sci_off(os.path.join(HOME, modes.SHIPPED_YAML)) and not cli.yaml_ds4sci_off(
        os.path.join(HOME, modes.STOCK_YAML)
    )
    on = lambda p: tuple(f for f, v in cli.yaml_kernel_flags(os.path.join(HOME, p)).items() if v)
    assert (
        on(modes.STOCK_YAML) == ("use_deepspeed_evo_attention", "use_cueq_triangle_kernels")
        and on(modes.STOCK_DET_YAML) == ("use_cueq_triangle_kernels",)
        and on(modes.KERNELS_OFF_YAML) == ()
    )


def test_yaml_kernel_flag_every_spelling(tmp_path):
    """Any YAML spelling of false turns off `use_deepspeed_evo_attention`, and a non-boolean raises."""
    head = "model_update:\n  presets: [predict]\n  custom:\n    settings:\n      memory:\n        eval:\n"
    for i, spelled in enumerate(("false", "False", "FALSE", "no", "off", "No", "OFF")):
        p = tmp_path / f"off_{i}.yml"
        p.write_text(head + f"          use_deepspeed_evo_attention: {spelled}\n")
        assert cli.yaml_ds4sci_off(str(p)), spelled
    p = tmp_path / "flow.yml"
    p.write_text(
        "model_update: {presets: [predict], custom: {settings: {memory: {eval: "
        "{use_deepspeed_evo_attention: false}}}}}\n"
    )
    assert cli.yaml_ds4sci_off(str(p))
    for i, spelled in enumerate(("true", "True", "yes", "on")):
        p = tmp_path / f"on_{i}.yml"
        p.write_text(head + f"          use_deepspeed_evo_attention: {spelled}\n")
        assert not cli.yaml_ds4sci_off(str(p)), spelled
    p = tmp_path / "absent.yml"
    p.write_text("model_update:\n  presets: [predict]\n")
    assert not cli.yaml_ds4sci_off(str(p))
    p = tmp_path / "bad.yml"
    p.write_text(head + "          use_deepspeed_evo_attention: maybe\n")
    with pytest.raises(ValueError):
        cli.yaml_ds4sci_off(str(p))


def test_the_exact_line_takes_the_kits_yamls_as_off_does_and_the_fast_line_pins_the_kernels_off(tmp_path, capsys):
    import yaml

    ex = modes.LINES[("exact", "cueq")]
    fast = modes.LINES[("fast", None)]
    for yml in (modes.STOCK_DET_YAML, modes.KERNELS_OFF_YAML, modes.SHIPPED_YAML):
        p = os.path.join(HOME, yml)
        got = cli.row_yaml(HOME, ex, None, runner_yaml=p, out_dir=str(tmp_path), mode="exact", det=1)
        assert got == p == cli.row_yaml(HOME, runner_yaml=p, out_dir=str(tmp_path), mode="off", det=1)
    capsys.readouterr()
    for yml in (modes.STOCK_YAML, modes.STOCK_DET_YAML, modes.SHIPPED_YAML):
        got = cli.row_yaml(HOME, fast, "bf16", runner_yaml=os.path.join(HOME, yml), out_dir=str(tmp_path), mode="fast")
        err = capsys.readouterr().err
        doc = yaml.safe_load(open(got))
        ev = doc["model_update"]["custom"]["settings"]["memory"]["eval"]
        assert (
            os.path.basename(got) == "runner_composed_" + os.path.basename(yml)
            and doc["pl_trainer_args"]["precision"] == "bf16-mixed"
        ), yml
        assert all(
            ev[f] is False
            for f in (
                "use_deepspeed_evo_attention",
                "use_cueq_triangle_kernels",
                "use_triton_triangle_kernels",
                "use_lma",
            )
        ), (yml, ev)
        assert (
            "merged with the fast mode configuration (opt/openfold3_opt/fast_bf16_predict.yml), written to " in err
        ), err
        written = (
            (yaml.safe_load(open(os.path.join(HOME, yml))).get("model_update") or {})
            .get("custom", {})
            .get("settings", {})
            .get("memory", {})
            .get("eval", {})
        )
        for f in ("use_deepspeed_evo_attention", "use_cueq_triangle_kernels", "use_triton_triangle_kernels", "use_lma"):
            if written.get(f) is True:
                assert f"model_update.custom.settings.memory.eval.{f} (True -> False)" in err, (yml, f, err)
            elif f not in written:
                assert (
                    f"model_update.custom.settings.memory.eval.{f}=False" in err
                    and "fast mode sets runner-yaml keys that your yaml does not set:" in err
                ), (yml, f, err)
    own = cli.row_yaml(
        HOME, fast, "bf16", runner_yaml=os.path.join(HOME, modes.KERNELS_OFF_YAML), out_dir=str(tmp_path), mode="fast"
    )
    assert "overrides runner-yaml keys" not in capsys.readouterr().err and cli.yaml_kernel_flags(own) == {
        "use_deepspeed_evo_attention": False,
        "use_cueq_triangle_kernels": False,
    }


def test_a_runner_yaml_naming_either_stock_file_is_the_stock_family(tmp_path):
    import shutil

    ex = modes.LINES[("exact", "cueq")]
    for named in (modes.STOCK_YAML, modes.STOCK_DET_YAML):
        p = os.path.join(HOME, named)
        assert cli.stock_family(HOME, p) and cli.stock_family(HOME, named)
        assert cli.row_yaml(HOME, ex, runner_yaml=p, mode="exact", det=1) == os.path.join(HOME, modes.STOCK_DET_YAML)
        assert cli.row_yaml(HOME, ex, runner_yaml=p, mode="exact", det=0) == os.path.join(HOME, modes.STOCK_YAML)
        assert cli.row_yaml(HOME, runner_yaml=p, mode="off", det=2) == os.path.join(HOME, modes.STOCK_DET_YAML)
    copy = tmp_path / "staged_stock.yml"
    shutil.copy(os.path.join(HOME, modes.STOCK_YAML), copy)
    assert cli.stock_family(HOME, str(copy)) and cli.row_yaml(
        HOME, runner_yaml=str(copy), mode="off", det=1
    ) == os.path.join(HOME, modes.STOCK_DET_YAML)
    other = _stubs.caller_yaml(tmp_path)
    assert not cli.stock_family(HOME, other) and os.path.basename(
        cli.row_yaml(HOME, ex, runner_yaml=other, out_dir=str(tmp_path / "x"), mode="exact", det=1)
    ) == "runner_composed_" + os.path.basename(other)
    got = cli.row_yaml(
        HOME,
        modes.LINES[("fast", None)],
        "fp32",
        runner_yaml=os.path.join(HOME, modes.STOCK_YAML),
        out_dir=str(tmp_path / "f"),
        mode="fast",
        det=1,
    )
    assert os.path.basename(got) == "runner_composed_" + os.path.basename(modes.STOCK_YAML) and cli.yaml_kernel_flags(
        got
    ) == {"use_deepspeed_evo_attention": False, "use_cueq_triangle_kernels": False}
