"""Tests for tp_route.BIND, which maps bundled modules to the kit's bindings. CPU only."""

import ast
import importlib
import os

import pytest

from protenix_opt import tp, tp_route

HERE = os.path.dirname(os.path.abspath(__file__))
BIND_DIR = os.path.join(os.path.dirname(HERE), "tp_bind")
UNIT_PKG = os.path.join(tp.unit_dir(), "ptx_tp")
ALLOWED_TOP = ("os", "time", "typing", "torch", "opt_core.mem.rowpair", "protenix", "protenix_opt.tp_bind")
ALLOWED_LOCAL = {
    "trunk": {"ptx_tp", "ptx_tp.trunk", "ptx_tp.template_real", "protenix.model", "protenix.utils.torch_utils"},
    "template": set(),
    "relpos": set(),
    "__init__": set(),
}
FORBIDDEN_CALLS = (
    "torch.distributed",
    "all_gather_rows(",
    "transpose_shards(",
    "alltoall_window(",
    "all_gather(",
    "broadcast(",
    "allreduce_(",
)


def _defs(path):
    tree = ast.parse(open(path).read())
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))} | {
        t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)
    }


def test_bind_targets_are_binding_modules_and_define_every_name():
    assert tp_route.BIND and set(tp_route.BOUND) == {"trunk", "template", "diffusion", "pairformer", "msa"}
    for carried, (target, names) in tp_route.BIND.items():
        assert carried.startswith("ptx_tp.") and target.startswith(tp_route.BIND_PKG + "."), (carried, target)
        defs = _defs(os.path.join(BIND_DIR, target.rsplit(".", 1)[1] + ".py"))
        missing = [n for n in names if n not in defs]
        assert not missing, (target, missing)


def test_every_bound_name_is_a_public_definition_of_the_carried_module():
    if not os.path.isdir(UNIT_PKG):
        pytest.skip("carried unit not in this tree")
    for carried, (_target, names) in tp_route.BIND.items():
        defs = _defs(os.path.join(UNIT_PKG, carried.split(".", 1)[1] + ".py"))
        missing = [n for n in names if n not in defs]
        assert not missing, (carried, missing)


def test_bind_rows_equal_the_bindings_route_rows():
    """Check that tp_route.BIND matches the ROUTE_ROWS tables in the binding modules.

    Parse their source instead of importing them, because they import torch.
    """
    rows = {}
    for mod in ("trunk", "template", "pairstack"):
        tree = ast.parse(open(os.path.join(BIND_DIR, mod + ".py")).read())
        node = next(
            n
            for n in tree.body
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ROUTE_ROWS" for t in n.targets)
        )
        rows.update(ast.literal_eval(node.value))
    rows["ptx_tp.diffusion"] = ("protenix_opt.tp_bind.diffusion", ("tp_prepare_cache", "tp_sample_diffusion", "report"))
    assert {k: (v[0], tuple(v[1])) for k, v in rows.items()} == {
        k: (v[0], tuple(v[1])) for k, v in tp_route.BIND.items()
    }


def test_routes_and_bind_do_not_overlap_and_lines_differ():
    assert not set(tp_route.ROUTES) & set(tp_route.BIND)
    assert tp_route.LINE != tp_route.BIND_LINE == "TP-BIND"
    text = (
        "[protenix-opt] TP-BIND ptx_tp.trunk -> protenix_opt.tp_bind.trunk names=7 core=?\n"
        "[protenix-opt] TP-ROUTE ptx_tp.dist -> x names=1\n"
    )
    assert tp_route.bind_lines(text) == ["ptx_tp.trunk"] and tp_route.route_lines(text) == ["ptx_tp.dist"]


@pytest.mark.parametrize("mod", ["__init__", "relpos", "trunk", "template"])
def test_binding_imports_only_the_core_and_holds_no_collective(mod):
    src = open(os.path.join(BIND_DIR, mod + ".py")).read()
    tree = ast.parse(src)
    top, local = [], []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if isinstance(node, ast.ImportFrom) and node.level > 0:
                names = ["protenix_opt.tp_bind"]
            (top if node.col_offset == 0 else local).extend(names)
    bad_top = [n for n in top if not any(n == a or n.startswith(a + ".") for a in ALLOWED_TOP)]
    assert not bad_top, (mod, bad_top)
    bad_local = [n for n in local if n not in ALLOWED_LOCAL[mod]]
    assert not bad_local, (mod, bad_local)
    hits = [c for c in FORBIDDEN_CALLS if c in src]
    assert not hits, (mod, hits)
    assert "Layout(" not in src.replace("Layout(N", "")


def test_binding_modules_import_with_the_core_alone():
    try:
        import torch  # noqa: F401
        import opt_core.mem.rowpair  # noqa: F401
    except ImportError:
        pytest.skip("torch + the shared core required")
    for mod in ("relpos", "template", "trunk"):
        importlib.import_module(f"protenix_opt.tp_bind.{mod}")
