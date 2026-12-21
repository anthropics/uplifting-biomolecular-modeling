"""Patch `ExperimentRunner.__init__` to set `fast` mode precision and `big` mode defaults."""

from __future__ import annotations

import functools
import sys

TAG = "openfold3_ob0-opt"
TARGET = "openfold3.entry_points.experiment_runner"
ATTR = "ExperimentRunner.__init__"
BF16_MIXED = "bf16-mixed"
PATCH = None


def _make_init(original):
    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        pl = getattr(self, "pl_trainer_args", None)
        if pl is None or not hasattr(pl, "precision"):  # Fail rather than run the fast mode in fp32.
            raise RuntimeError(
                f"[{TAG}] precision_bf16: {TARGET}.ExperimentRunner has no pl_trainer_args.precision after __init__"
            )
        was = pl.precision
        if str(was) != BF16_MIXED:
            sys.stderr.write(
                f"[{TAG}] fast: changing pl_trainer_args.precision from {was!r} to "
                f"{BF16_MIXED!r}, as fast mode requires\n"
            )
            sys.stderr.flush()
            pl.precision = BF16_MIXED

    return __init__


def install():
    """Force bf16-mixed precision in ExperimentRunner."""
    global PATCH
    from opt_core import autoload as _core_autoload

    PATCH = _core_autoload.patch_attr_at_import(TARGET, ATTR, _make_init, tag=TAG, name="precision_bf16")
    return PATCH


def _under(ours: dict, theirs: dict) -> dict:
    return ours | {
        key: _under(ours[key], x) if isinstance(x, dict) and isinstance(ours.get(key), dict) else x
        for key, x in theirs.items()
    }


def _with_defaults(runner_yaml: str, original):
    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        import yaml

        original(self, *args, **kwargs)
        with open(runner_yaml, encoding="utf-8") as file:
            ours = yaml.safe_load(file)
        self.model_update.custom = _under(ours["model_update"]["custom"], self.model_update.custom)
        if "precision" not in self.pl_trainer_args.model_fields_set:
            sys.stderr.write(
                f"[{TAG}] big: changing pl_trainer_args.precision from {self.pl_trainer_args.precision!r} to "
                f"{BF16_MIXED!r}, which big mode uses\n"
            )
            self.pl_trainer_args.precision = BF16_MIXED

    return __init__


def install_defaults(runner_yaml: str):
    """Make bf16-mixed and runner_yaml's model settings the defaults for `big` mode."""
    from opt_core import autoload as _core_autoload

    _core_autoload.patch_attr_at_import(
        TARGET, ATTR, functools.partial(_with_defaults, runner_yaml), tag=TAG, name="big_defaults"
    )
