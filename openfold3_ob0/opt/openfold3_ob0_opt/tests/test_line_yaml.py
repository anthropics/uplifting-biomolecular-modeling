"""Test runner YAML selection and validation."""

import os

import pytest
import yaml

from openfold3_ob0_opt.tests import _stubs
from openfold3_ob0_opt import cli, modes
from openfold3_ob0_opt.tests import _stubs

HOME = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def test_row_yaml_precedence(tmp_path):
    import yaml

    ex = modes.LINES[("exact", modes.EXACT_LINE)]
    assert ex.runner_yaml is None and modes.LINES[("fast", None)].runner_yaml == modes.STOCK_YAML
    assert cli.kernel_policy("off") == cli.kernel_policy("exact") == modes.STOCK_YAML
    assert cli.kernel_policy("off", 1) == cli.kernel_policy("exact", 2) == modes.STOCK_DET_YAML
    assert cli.kernel_policy("fast") is None and cli.kernel_policy("big", 1) is None and cli.kernel_policy(None) is None
    for kw in ({}, {"mode": "big"}):
        with pytest.raises(cli.UnnamedRoute):
            cli.row_yaml(HOME, **kw)
    assert (
        cli.row_yaml(HOME, ex, mode="exact") == os.path.join(HOME, modes.STOCK_YAML) == cli.row_yaml(HOME, mode="off")
    )
    assert (
        cli.row_yaml(HOME, ex, mode="exact", det=1)
        == os.path.join(HOME, modes.STOCK_DET_YAML)
        == cli.row_yaml(HOME, mode="off", det=2)
    )
    assert cli.row_yaml(HOME, modes.LINES[("fast", None)], mode="fast", det=1) == os.path.join(HOME, modes.STOCK_YAML)
    # A caller's --runner-yaml is merged with the mode's YAML into a new file, leaving the caller's file unchanged.
    own = _stubs.caller_yaml(tmp_path)
    got = cli.row_yaml(HOME, runner_yaml=own, mode="off")
    assert (
        got != own
        and os.path.basename(got).startswith(cli.COMPOSED_PREFIX)
        and yaml.safe_load(open(got))["pl_trainer_args"]
        == yaml.safe_load(open(os.path.join(HOME, modes.STOCK_YAML)))["pl_trainer_args"]
    )
    # `num_recycles` comes from the caller's YAML.
    assert yaml.safe_load(open(got))["model_update"]["custom"]["architecture"]["shared"]["num_recycles"] == 10
    for kw, member in ((dict(line=modes.LINES[("fast", None)], mode="fast"), modes.STOCK_YAML),):
        got = cli.row_yaml(HOME, runner_yaml=own, **kw)
        assert not got.startswith(str(tmp_path)) and os.path.basename(got).startswith(cli.COMPOSED_PREFIX), (kw, got)
        assert cli.yaml_kernel_flags(got) == cli.yaml_kernel_flags(os.path.join(HOME, member)), kw
        assert yaml.safe_load(open(own)) == yaml.safe_load(open(_stubs.caller_yaml(tmp_path / "again"))), kw
    assert cli.row_yaml(HOME, modes.LINES[("big", "resident")], mode="big") == os.path.join(
        HOME, modes.BIG_BF16_C16_YAML
    )


def test_yaml_kernel_flag_read(tmp_path):
    shipped_on = tuple(f for f, v in cli.KERNEL_FLAG_DEFAULTS.items() if v)
    assert (
        cli.yaml_ds4sci_off(os.path.join(HOME, modes.KERNELS_OFF_YAML))
        and cli.yaml_ds4sci_off(os.path.join(HOME, modes.SHIPPED_YAML))
        and cli.yaml_ds4sci_off(os.path.join(HOME, modes.STOCK_YAML))
    )
    ds4sci, all3, shipped32 = (
        _stubs.kernel_yaml(tmp_path, "d.yml", ds4sci=True),
        _stubs.kernel_yaml(tmp_path, "e.yml", cueq=True, ds4sci=True, precision="bf16-mixed"),
        _stubs.kernel_yaml(tmp_path, "s.yml", precision="32-true"),
    )
    assert not cli.yaml_ds4sci_off(ds4sci) and not cli.yaml_ds4sci_off(all3)
    assert cli.yaml_kernels_on(os.path.join(HOME, modes.SHIPPED_YAML)) == shipped_on == cli.yaml_kernels_on(shipped32)
    assert cli.yaml_kernels_on(os.path.join(HOME, modes.KERNELS_OFF_YAML)) == ()
    assert set(cli.yaml_kernels_on(all3)) == set(cli.KERNEL_FLAG_DEFAULTS)
    assert cli.yaml_kernels_on(os.path.join(HOME, modes.STOCK_YAML)) == (
        "use_triton_triangle_kernels",
        "use_cueq_triangle_kernels",
    ) or set(cli.yaml_kernels_on(os.path.join(HOME, modes.STOCK_YAML))) == {
        "use_triton_triangle_kernels",
        "use_cueq_triangle_kernels",
    }


def test_yaml_kernel_flag_every_spelling(tmp_path):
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
    assert cli.yaml_ds4sci_off(str(p))  # An absent flag means upstream's default, which is off.
    p = tmp_path / "bad.yml"
    p.write_text(head + "          use_deepspeed_evo_attention: maybe\n")
    with pytest.raises(ValueError):
        cli.yaml_ds4sci_off(str(p))


def test_the_exact_line_takes_every_yaml_and_the_fast_line_only_its_capture_safe_set(tmp_path):
    ex = modes.LINES[("exact", modes.EXACT_LINE)]
    fast = modes.LINES[("fast", None)]
    others = [
        _stubs.kernel_yaml(tmp_path, "c32.yml", cueq=True, precision="32-true"),
        _stubs.kernel_yaml(tmp_path, "dbf.yml", ds4sci=True, precision="bf16-mixed"),
        _stubs.kernel_yaml(tmp_path, "e32n.yml", cueq=True, ds4sci=True, pinned=True),
    ]
    for yml in (modes.STOCK_YAML, modes.STOCK_DET_YAML, modes.SHIPPED_YAML, modes.KERNELS_OFF_YAML, others[0]):
        assert cli.line_yaml_check(HOME, ex, os.path.join(HOME, yml), "pred --mode exact") is None
    for yml in (
        modes.SHIPPED_YAML,
        modes.STOCK_YAML,
        modes.STOCK_DET_YAML,
        modes.KERNELS_OFF_YAML,
        others[0],
        _stubs.kernel_yaml(tmp_path, "abf.yml", precision="bf16-mixed"),
    ):
        assert cli.line_yaml_check(HOME, fast, os.path.join(HOME, yml), "pred --mode fast") is None, yml
    refused = [y for y in others if "d" in os.path.basename(y) or "e32n" in os.path.basename(y)]
    assert len(refused) == 2
    for yml in refused:
        msg = cli.line_yaml_check(HOME, fast, yml, "pred --mode fast")
        assert (
            msg
            and cli.GRAPHS_YAML_REFUSED in msg
            and "--mode exact" in msg
            and modes.STOCK_YAML in msg
            and "use_triton_triangle_kernels" not in msg.split("CUDA graphs")[1].split("—")[0]
        ), yml


def test_a_runner_yaml_naming_either_stock_file_is_the_stock_family(tmp_path):
    import shutil

    ex = modes.LINES[("exact", modes.EXACT_LINE)]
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
    got = cli.row_yaml(HOME, ex, runner_yaml=other, mode="exact", det=1)
    assert (
        not cli.stock_family(HOME, other)
        and got != other
        and os.path.basename(got).startswith(cli.COMPOSED_PREFIX)
        and cli.yaml_kernel_flags(got)
        == cli.yaml_kernel_flags(cli.row_yaml(HOME, runner_yaml=other, mode="off", det=1))
    )
    got = cli.row_yaml(
        HOME, modes.LINES[("fast", None)], runner_yaml=os.path.join(HOME, modes.STOCK_YAML), mode="fast", det=1
    )
    assert cli.yaml_kernel_flags(got) == cli.yaml_kernel_flags(os.path.join(HOME, modes.STOCK_YAML))
