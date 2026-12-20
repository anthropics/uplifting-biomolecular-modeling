"""Force bf16-mixed Lightning precision in `fast` mode by patching ExperimentRunner.__init__."""

from __future__ import annotations

import functools
import sys

TAG = "openfold3-opt"
TARGET = "openfold3.entry_points.experiment_runner"
ATTR = "ExperimentRunner.__init__"
BF16_MIXED = "bf16-mixed"
PATCH = None


def _make_init(original):
    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        pl = getattr(self, "pl_trainer_args", None)
        if pl is None or not hasattr(pl, "precision"):  # Raise rather than silently run `fast` mode in fp32.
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


def _by_default(original):
    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if "precision" not in self.pl_trainer_args.model_fields_set:
            self.pl_trainer_args.precision = BF16_MIXED

    return __init__


def install_default():
    """Use bf16-mixed, as `pred --mode big` does, unless the runner yaml sets a precision."""
    from opt_core import autoload

    autoload.patch_attr_at_import(TARGET, ATTR, _by_default, tag=TAG, name="big_precision")


def install():
    global PATCH
    from opt_core import autoload as _core_autoload

    PATCH = _core_autoload.patch_attr_at_import(TARGET, ATTR, _make_init, tag=TAG, name="precision_bf16")
    return PATCH
