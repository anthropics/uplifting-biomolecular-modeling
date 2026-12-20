"""Test the presets and kernel settings of the baseline runner YAMLs."""

import os

import yaml

from openfold3_opt import cli, modes
from openfold3_opt.tests import _stubs

HOME = _stubs.tree_home()
CUEQ = "use_cueq_triangle_kernels"
FLAG = "use_deepspeed_evo_attention"


def _load(rel):
    with open(os.path.join(HOME, rel), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_pred_off_takes_the_shipped_yaml_as_the_runner_yaml():
    argv = cli.predict_argv("/w.pt", "q.json", "out", os.path.join(HOME, modes.SHIPPED_YAML))
    assert argv[argv.index("--runner-yaml") + 1] == os.path.join(HOME, modes.SHIPPED_YAML)
    assert cli.row_yaml(HOME, mode="off") == os.path.join(HOME, modes.STOCK_YAML)


def test_the_stock_yamls_are_the_shipped_configuration_plus_the_kernel_lines():
    shipped = _load(modes.SHIPPED_YAML)
    for yml, ev_want in (
        (modes.STOCK_YAML, {CUEQ: True}),
        (modes.STOCK_DET_YAML, {FLAG: False, CUEQ: True}),
        (modes.KERNELS_OFF_YAML, {FLAG: False}),
    ):
        doc = _load(yml)
        assert doc["model_update"]["custom"]["settings"]["memory"]["eval"] == ev_want, yml
        assert {"model_update": {k: v for k, v in doc["model_update"].items() if k != "custom"}} == shipped, yml
