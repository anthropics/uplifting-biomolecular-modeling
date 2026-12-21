"""Tests for `tp_conf.retire_after_embed`."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from rosettafold3_opt import tp_conf  # noqa: E402


class _Plan(object):
    def __init__(self, passes, parked=True):
        self.passes, self.parked, self.calls = passes, parked, []

    def retire(self, i):
        self.calls.append(int(i))
        if i != self.passes - 1:
            return "kept:not_last"
        return f"pass{i}@embed" if self.parked else "nothing_parked"


class _OldPlan(object):  # Plan without a `retire` method.
    passes = 1


def test_probe_pass_is_never_retired():
    plan = _Plan(passes=1, parked=True)
    assert tp_conf.retire_after_embed(plan, 0, False) == tp_conf.RETIRE_KEPT_PROBE == "kept:probe"
    assert plan.calls == []


def test_last_sample_pass_retires_and_earlier_passes_keep():
    plan = _Plan(passes=3, parked=True)
    assert tp_conf.retire_after_embed(plan, 0, None) == "kept:not_last"
    assert tp_conf.retire_after_embed(plan, 1, None) == "kept:not_last"
    assert tp_conf.retire_after_embed(plan, 2, None) == "pass2@embed"
    assert plan.calls == [0, 1, 2]
    single = _Plan(passes=1, parked=False)
    assert tp_conf.retire_after_embed(single, 0, None) == "nothing_parked"
    assert tp_conf.retire_after_embed(_Plan(passes=1, parked=True), 0, True) == "pass0@embed"


def test_core_without_retire_is_silent():
    assert tp_conf.retire_after_embed(_OldPlan(), 0, None) is None
    assert tp_conf.retire_after_embed(_OldPlan(), 0, False) is None


if __name__ == "__main__":
    for t in (
        test_probe_pass_is_never_retired,
        test_last_sample_pass_retires_and_earlier_passes_keep,
        test_core_without_retire_is_silent,
    ):
        t()
        print(f"RESULT {t.__name__} PASS")
