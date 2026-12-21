"""Check that patched modules keep their out-of-memory guard."""

import os


from openfold3_ob0_opt.tests import _stubs
from openfold3_ob0_opt.manifest import sha256_file

HOME = _stubs.tree_home()


def sha(p):
    return sha256_file(p, strict=True)


PATCHED = frozenset(
    {  # Modules whose fallbacks must re-raise OOM errors.
        "fast_inference/of3_levers/of3_graphs.py",
    }
)


def test_oom_guard_in_every_patched_module():
    import re

    root = os.path.join(HOME, "opt", "forward")
    present = [rel for rel in sorted(PATCHED) if os.path.isfile(os.path.join(root, rel))]
    assert present == sorted(PATCHED), [rel for rel in sorted(PATCHED) if rel not in present]
    for rel in present:
        src = open(os.path.join(root, rel), encoding="utf-8").read()
        assert "from opt_core.oom import is_oom" in src and re.search(r"^\s*if is_oom\(\w+\):", src, re.M), rel
