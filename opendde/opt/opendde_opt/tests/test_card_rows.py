"""Check that configs/a100.env differs from h100.env only in GPU-specific settings."""

import os
import re

from opendde_opt import big, stack

TREE = stack.tree_root()
OPT = os.path.join(TREE, "opt")
PAIR_KERNELS = os.path.join(OPT, "forward", "fast_inference", "levers", "PAIR_KERNELS")


def _exports(path):
    out = {}
    for line in open(path).read().splitlines():
        m = re.match(r"export ([A-Z_]+)=\$\{\1:-([^}]*)\}", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def test_a100_env_has_h100_envs_shape():
    h = _exports(os.path.join(TREE, "configs", "h100.env"))
    a = _exports(os.path.join(TREE, "configs", "a100.env"))
    gates = {var for var, _default in big.SIZE_GATES.values()}
    # a100.env omits the `big` mode size thresholds and lets the package choose them.
    assert h and gates <= set(h) and set(a) == set(h) - gates
    assert {k for k in a if a[k] != h[k]} == {"MODEL_OPT_TARGET_GPU"} and (
        h["MODEL_OPT_TARGET_GPU"],
        a["MODEL_OPT_TARGET_GPU"],
    ) == ("H100", "A100")
    assert {var: h[var] for var in gates} == {var: default for var, default in big.SIZE_GATES.values()}
    body = lambda p: [
        l
        for l in open(p).read().splitlines()
        if l.strip() and not l.lstrip().startswith("#") and not l.startswith("export ")
    ]
    assert body(os.path.join(TREE, "configs", "a100.env")) == body(os.path.join(TREE, "configs", "h100.env"))


def test_no_config_probes_the_card_the_package_sizes_bigs_gates():
    for f in ("a100.env", "h100.env"):
        code = [l for l in open(os.path.join(TREE, "configs", f)).read().splitlines() if not l.lstrip().startswith("#")]
        assert not any("gpu_info" in l or "nvidia-smi" in l or "_CARD_MIB" in l for l in code), f
    a100 = open(os.path.join(TREE, "configs", "a100.env")).read()
    assert not any(
        l.startswith(f"export {var}=") or f"{var}:=" in l
        for l in a100.splitlines()
        for var, _d in big.SIZE_GATES.values()
    )
    assert callable(stack.gpu_info) and "memory_mib" in stack.gpu_info()
    assert big.SMALL_CARD_MIB == 64 * 1024 and all(
        0 < int(big.SMALL_CARD_GATES[lv]) < int(d) for lv, (_v, d) in big.SIZE_GATES.items()
    )
