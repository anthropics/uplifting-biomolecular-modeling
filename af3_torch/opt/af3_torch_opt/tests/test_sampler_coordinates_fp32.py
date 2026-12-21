"""Check that diffusion sampler coordinate math stays fp32 under bfloat16 autocast.

Covers xfold's code and two kit functions that restate it: the API's external-randomness sampler and
the `--n_gpu` denoiser.
"""

import ast
import os
import sys

import pytest

from af3_torch_opt import stack

# Read as source because importing the module would import torch.
ROWPAIR_XFOLD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rowpair_xfold.py")

PORT_DH = "af3t/af3_torch/xfold/nn/diffusion_head.py"
API = "af3t/af3_torch/af3_torch_api.py"
WIDENED_UPDATE = "skip_scaling * positions_noisy + out_scaling * position_update.to(torch.float32)"


def _src(rel):
    return open(os.path.join(stack.forward_dir(), *rel.split("/")), encoding="utf-8").read()


def _func(src, qual):
    tree = ast.parse(src)
    node = tree
    for part in qual.split("."):
        node = next(n for n in node.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part)
    return node


def _is_autocast_disabled(with_node):
    for item in with_node.items:
        c = item.context_expr
        if (
            isinstance(c, ast.Call)
            and ast.unparse(c.func) == "torch.autocast"
            and any(k.arg == "enabled" and ast.unparse(k.value) == "False" for k in c.keywords)
        ):
            return True
    return False


def _einsums(node):
    return {id(n) for n in ast.walk(node) if isinstance(n, ast.Call) and ast.unparse(n.func) == "torch.einsum"}


def _function_source(path, name):
    src = open(path).read()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.get_source_segment(src, node)
    raise AssertionError(f"{name} is not defined in {path}")


def test_every_rotation_einsum_sits_in_an_autocast_disabled_block():
    for rel, qual in ((PORT_DH, "random_augmentation"), (API, "run_diffusion")):
        fn = _func(_src(rel), qual)
        inside = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.With) and _is_autocast_disabled(n):
                inside |= _einsums(n)
        every = _einsums(fn)
        assert every and every <= inside, (rel, qual, len(every), len(inside))


def test_denoised_update_is_widened_in_the_port_and_its_restatement():
    ret = [n for n in ast.walk(_func(_src(PORT_DH), "DiffusionHead.forward")) if isinstance(n, ast.Return)][-1]
    assert WIDENED_UPDATE in ast.unparse(ret), ast.unparse(ret)
    sharded = _function_source(ROWPAIR_XFOLD, "_dh_forward_sharded")
    assert WIDENED_UPDATE in sharded, (
        "rowpair_xfold._dh_forward_sharded restates DiffusionHead.forward's return statement"
    )


def test_random_augmentation_is_fp32_under_autocast():
    torch = pytest.importorskip("torch")
    pytest.importorskip("einops")
    pytest.importorskip("triton")
    # Stub out Triton's decorators, since `triton.autotune` probes a GPU driver at import.
    if not torch.cuda.is_available():
        import triton

        triton.autotune = lambda *a, **kw: (lambda fn: fn)
        triton.heuristics = lambda *a, **kw: (lambda fn: fn)
    kit = os.path.join(stack.forward_dir(), "af3t", "af3_torch")
    if kit not in sys.path:
        sys.path.insert(0, kit)
    from xfold.nn import diffusion_head as DH

    g = torch.Generator().manual_seed(0)
    positions = (torch.rand((37, 24, 3), generator=g) - 0.5) * 90.0
    mask = (torch.rand((37, 24), generator=g) > 0.2).to(torch.float32)
    torch.manual_seed(5)
    plain = DH.random_augmentation(positions=positions, mask=mask)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        lowered = torch.einsum('...i,ij->...j', positions, torch.eye(3))
        if lowered.dtype != torch.bfloat16:
            pytest.skip("this torch build's CPU autocast does not lower einsum; the CUDA policy the runner uses does")
        torch.manual_seed(5)
        under = DH.random_augmentation(positions=positions, mask=mask)
    assert under.dtype == torch.float32 and torch.equal(under, plain)
