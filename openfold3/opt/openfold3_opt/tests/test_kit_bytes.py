"""Test bundled kit configs and patched OOM guards."""

import os

from openfold3_opt import modes
from openfold3_opt.tests import _stubs
from openfold3_opt.manifest import sha256_file

HOME = _stubs.tree_home()


def sha(p):
    return sha256_file(p, strict=True)


# Files patched to re-raise OOM errors before falling back.
PATCHED = frozenset(
    {
        "fast_inference/of3_levers/of3_graphs.py",
    }
)


def test_the_kits_ship_one_stock_configuration():
    import yaml

    ref = os.path.join(HOME, modes.KERNELS_OFF_YAML)
    text = {
        kit: open(os.path.join(HOME, modes.KITS[kit], "config", "stock_predict.yml"), encoding="utf-8").read()
        for kit in modes.KITS
        if kit not in modes.PORTS
    }
    assert all(yaml.safe_load(t) == yaml.safe_load(open(ref, encoding="utf-8")) for t in text.values())

    def body(t):
        return [l for l in t.splitlines() if not l.lstrip().startswith("#")]

    assert all(body(t) == body(open(ref, encoding="utf-8").read()) for t in text.values())
    byte_identical = {
        kit
        for kit, t in text.items()
        if sha(os.path.join(HOME, modes.KITS[kit], "config", "stock_predict.yml")) == sha(ref)
    }
    assert byte_identical == {"fast_inference"}, byte_identical


def test_patched_files_carry_the_oom_lines():
    root = os.path.join(HOME, "opt", "forward")
    for rel in sorted(PATCHED):
        p = os.path.join(root, rel)
        assert os.path.isfile(p), rel
        lines = open(p, encoding="utf-8").read().splitlines(keepends=True)
        oom = [l for l in lines if "is_oom" in l]
        assert oom and all(("import is_oom" in l) or l.strip().startswith("if is_oom(e): raise") for l in oom), rel
    served = sorted(PATCHED)
    assert (
        len(served) == 1
        and sum(open(os.path.join(root, r), encoding="utf-8").read().count("if is_oom(e):") for r in served) == 1
    )
    hook = os.path.join(HOME, modes.KITS["trunk_kernels"], "of3t_hook")
    assert "is_oom" not in open(os.path.join(hook, "of3t_levers.py"), encoding="utf-8").read()
