"""Check that the bundled optimization kit and its warm-up inputs are present."""

import json
import os

from pxdesign_opt import registry, warm
from pxdesign_opt.registry import list_kit_files as kit_files

KITS = {"forward/hoist": registry.KIT_RELPATH}
N_CARRIED = {"forward/hoist": 10}


def test_every_carried_kit_is_present_at_its_expected_size(tree):
    opt = os.path.join(tree, "opt")
    assert registry.CARRIED_KITS == (registry.KIT_RELPATH,)
    for kit, relpath in KITS.items():
        present = {f for f in kit_files(os.path.join(tree, relpath)) if os.path.basename(f) != "README.md"}
        assert len(present) == N_CARRIED[kit], (kit, len(present))
    assert not os.path.exists(os.path.join(opt, "forward", "SHA256SUMS"))
    assert sorted(os.listdir(os.path.join(opt, "forward"))) == ["hoist"]


def test_warm_inputs_are_vendored(tree):
    kit = os.path.join(tree, registry.KIT_RELPATH)
    tasks = json.load(open(os.path.join(kit, warm.TASKS_RELPATH), encoding="utf-8"))
    named = sorted({os.path.basename(x["condition"]["structure_file"]) for x in tasks})
    targets = os.path.join(kit, warm.TARGETS_RELPATH)
    assert named == ["1tnf.cif", "3di3.cif", "5o45.cif"]
    for name in named:
        assert os.path.isfile(os.path.join(targets, name)), name
    sources = json.load(open(os.path.join(targets, "SOURCES.json"), encoding="utf-8"))
    listed = sorted(e["file"] for e in (sources["files"] if isinstance(sources, dict) else sources))
    assert listed == named
