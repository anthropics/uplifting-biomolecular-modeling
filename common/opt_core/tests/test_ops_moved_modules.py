"""Static checks on the shared modules in opt_core.ops and opt_core.tools."""

import ast
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, os.pardir, "opt_core")
OPS = os.path.join(PKG, "ops")
MODULES = {"msa_fused": "msa_triton.py"}
DIT_CARRY = os.path.join(PKG, "kernels", "apb", "ditfast")  # Directory of the shared DiT and atom kernels.
TOOLS = os.path.join(PKG, "tools")
AUDIT = os.path.join(TOOLS, "graph_audit", "audit.py")
TRITON_MODULES = ("msa_fused/msa_triton.py",)
STDLIB_OK = {
    "__future__", "collections", "contextlib", "hashlib", "os", "sys", "json", "math", "time", "typing",
    "functools", "itertools", "dataclasses", "threading", "traceback", "warnings", "weakref", "inspect", "types",
    "atexit", "random", "struct", "io", "re",
}


def _src(rel):
    with open(os.path.join(OPS, rel), encoding="utf-8") as f:
        return f.read()


def test_the_moved_modules_are_present_under_neutral_package_names():
    assert os.path.isfile(os.path.join(OPS, "__init__.py")) and os.path.isfile(os.path.join(TOOLS, "__init__.py"))
    assert os.path.isfile(AUDIT) and os.path.isfile(os.path.join(TOOLS, "graph_audit", "__init__.py"))
    for pkg, mod in MODULES.items():
        d = os.path.join(OPS, pkg)
        assert os.path.isfile(os.path.join(d, "__init__.py")), pkg
        assert os.path.isfile(os.path.join(d, mod)), (pkg, mod)


def test_packages_import_nothing_at_package_level():
    inits = (
        [os.path.join(OPS, "__init__.py")]
        + [os.path.join(OPS, p, "__init__.py") for p in MODULES]
        + [os.path.join(TOOLS, "__init__.py"), os.path.join(TOOLS, "graph_audit", "__init__.py")]
    )
    for rel in inits:
        with open(rel, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        body = [
            n
            for n in tree.body
            if not (isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant))
        ]
        assert body == [], "%s must be a docstring only (found %s)" % (rel, [type(n).__name__ for n in body])


def test_modules_import_only_torch_triton_and_the_standard_library():
    for pkg, mod in MODULES.items():
        tree = ast.parse(_src(os.path.join(pkg, mod)))
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                roots = {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                assert n.level == 0, "%s/%s: relative import (the module must stand alone)" % (pkg, mod)
                roots = {n.module.split(".")[0]}
            else:
                continue
            assert roots <= STDLIB_OK | {"torch", "triton"}, "%s/%s imports %s" % (
                pkg,
                mod,
                sorted(roots - STDLIB_OK - {"torch", "triton"}),
            )


def test_graph_audit_imports_torch_on_first_use_only():
    with open(AUDIT, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    roots = {a.name.split(".")[0] for n in top if isinstance(n, ast.Import) for a in n.names} | {
        n.module.split(".")[0] for n in top if isinstance(n, ast.ImportFrom)
    }
    assert roots <= STDLIB_OK, (
        "graph_audit/audit.py imports %s at module top level (torch / numpy belong inside the functions that use them)"
        % sorted(roots - STDLIB_OK)
    )


def test_triton_row_kernels_are_plain_jit_with_int64_row_addressing():
    for rel in TRITON_MODULES:
        s = _src(rel)
        assert "@triton.jit" in s and "@triton.autotune" not in s, rel
        assert ".to(tl.int64)" in s, rel  # Row offsets can exceed 2^31.


def test_dit_row_kernels_are_the_pair_bias_providers_carry_and_not_duplicated_here():
    for name in ("kernels.py", "atom_kernels.py"):
        assert os.path.isfile(os.path.join(DIT_CARRY, name)), name
    assert not os.path.isdir(os.path.join(OPS, "dit_fused")) and not os.path.isdir(os.path.join(OPS, "dit_atom")), (
        "one copy inside the core"
    )
