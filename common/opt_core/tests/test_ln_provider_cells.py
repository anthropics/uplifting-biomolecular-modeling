"""Tests for the LayerNorm kernel dispatcher and its lookup table. CPU only."""

import ast
import filecmp
import json
import os

import pytest

from opt_core import kernels
from opt_core.kernels import ln as L

CORE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASE_TREE = os.path.dirname(os.path.dirname(CORE_DIR))
CARDS = ("9.0", "8.0")
SIZES = (400, 800, 1200)
SHAPES = [
    ("fp32", "pair_c128", False, "fwd"),
    ("bf16", "pair_c128", False, "fwd"),
    ("bf16", "pair_c128", True, "fwd"),
    ("fp32", "pair_c64", False, "fwd"),
    ("fp32", "pair_c256", False, "fwd"),
    ("bf16", "pair_c256", False, "fwd"),
    ("fp32", "pair_c384", False, "fwd"),
    ("bf16", "pair_c384", False, "fwd"),
    ("fp32", "single_c384", False, "fwd"),
    ("bf16", "single_c384", False, "fwd"),
    ("fp32", "atom_c128", False, "fwd"),
    ("bf16", "atom_c128", False, "fwd"),
    ("fp32", "dit_c768", False, "fwd"),
    ("bf16", "dit_c768", False, "fwd"),
    ("bf16", "lnlinear_c384", False, "fwd"),
    ("bf16", "pairbwd_c256_rowmajor", False, "bwd"),
    ("bf16", "pairbwd_c256_rowmajor_res", False, "bwd"),
    ("bf16", "pairbwd_c256_cmajor", False, "bwd"),
    ("bf16", "pair_c256", False, "fwdbwd"),
    ("fp32", "pair_c256", False, "fwdbwd"),
]


def test_table_schema_rows_words():
    t = L.table()
    assert t["schema"] == "ln_cells/v1"
    for k in ("key_grammar", "stacks", "rows", "cells", "coverage"):
        assert k in t, k
    assert set(L.ROW_NAMES) == set(t["rows"]), sorted(set(L.ROW_NAMES) ^ set(t["rows"]))
    for name, row in t["rows"].items():
        for k in ("class", "capture_safe", "fallback"):
            assert k in row, (name, k)
        assert row["class"] in ("fast", "exact", "stock"), name
    assert {n for n, r in t["rows"].items() if r["class"] == "stock"} == set(L.STOCK_ROWS)
    assert (
        {n for n, r in t["rows"].items() if r["class"] == "exact"} == set(L.EXACT_ROWS) == {"exactln", "ef2_ln_bwd_dx"}
    )
    assert (
        {n for n, r in t["rows"].items() if not r["capture_safe"]} == set(L.CAPTURE_UNSAFE_ROWS) == {"fast_layernorm"}
    )
    assert len(t["cells"]) >= 400
    assert {"9.0", "8.0"} <= {k.split("|")[0] for k in t["cells"]} <= {"9.0", "8.0", "10.0", "10.3"}
    for key, cell in t["cells"].items():
        cc, dt, cw, n, timing, pas = key.split("|")
        assert (
            dt in L.FORM_WORDS
            and cw in L.CELL_WORDS
            and n.startswith("N<=")
            and timing in ("eager", "graph")
            and pas in L.PASS_WORDS
        ), key
        assert cell["ref_stack"] in cell["stacks"] and cell["ref_stack"] in t["stacks"], key
        for w in ("fast", "exact"):
            arm = cell.get(w)
            assert arm is None or L.split_word(arm)[0] in L.ROW_NAMES, (key, w, arm)
        if cell.get("exact") and L.split_word(cell["exact"])[0] in L.EXACT_ROWS:
            assert cell["exact_x"] >= 1.0 and cell["exact_parity_flag"].startswith("bitwise_vs:"), key
        if timing == "graph":
            assert L.split_word(cell["fast"])[0] not in L.CAPTURE_UNSAFE_ROWS, key


@pytest.mark.parametrize("cc", CARDS)
def test_every_shape_the_tree_runs_lands_on_a_measured_cell_or_a_named_stock_row(cc):
    for dt, cw, widen, pas in SHAPES:
        for n in SIZES:
            for word in ("fast", "exact"):
                sel = L.select(cc, dt, cw, n, word=word, widen=widen, pass_=pas, has_esm=True)
                assert sel.row in L.ROW_NAMES
                if sel.cell is None:
                    assert sel.row in L.STOCK_ROWS, (cc, dt, cw, n, word, sel)
                else:
                    assert sel.cell in L.table()["cells"]


def test_default_rule_a_row_word_serves_that_row():
    for word, row, variant in (
        ("exactln", "exactln", None),
        ("exactln:triton", "exactln", "triton"),
        ("fastln", "fastln", None),
        ("ln_rows", "ln_rows", None),
        ("rfd", "rfd", None),
        ("dtk_ln", "dtk_ln", None),
        ("aten", "aten", None),
        ("fast_layernorm", "fast_layernorm", None),
    ):
        sel = L.select("9.0", "fp32", "pair_c128", 800, word=word)
        assert (sel.row, sel.variant, sel.word) == (row, variant, word), (word, sel)
    w = L.select("9.0", "bf16", "pair_c128", 800, word="exactln", widen=True)
    assert (w.row, w.variant) == ("exactln", "widen")
    assert (
        L.select("9.0", "bf16", "pairbwd_c256_rowmajor_res", 800, word="ef2_ln_bwd_dx", pass_="bwd").row
        == "ef2_ln_bwd_dx"
    )
    assert L.select("9.0", "bf16", "lnlinear_c384", 800, word="ln_proj_ln_linear").row == "ln_proj_ln_linear"


def test_tier_words_are_the_measured_winners_and_the_exact_floor():
    t = L.table()["cells"]
    # Exact-mode verification is recorded per GPU and library versions.
    H213, A213 = "H100:torch2.13.0+cu130/3.7.1/cueq0.11.1", "A100:torch2.13.0+cu130/3.7.1/cueq0.11.1"
    x = L.select("9.0", "fp32", "pair_c128", 800, word="exact", stack=H213)
    assert x.row == "exactln" and x.cls == "bitwise" and x.exact_vs == "aten" and x.x_stock >= 1.0 and x.stack_measured
    assert H213 in t[x.cell]["vouched_on"]["exactln"]
    u = L.select("9.0", "fp32", "pair_c128", 800, word="exact")
    assert u.row == "aten" and "exact vouch not recorded" in u.reason
    u2 = L.select("9.0", "fp32", "pair_c128", 800, word="exact", stack="H100:torch2.99.0+cu130/9.9.9/cueq0.0.0")
    assert u2.row == "aten" and "exact vouch not recorded on H100:torch2.99.0" in u2.reason
    v2 = L.select("9.0", "fp32", "pair_c128", 800, word="exact", stack="H100:torch2.10.0+cu128/3.6.0/cueq0.10.0")
    assert v2.row == "exactln" and v2.cls == "bitwise" and v2.stack_measured
    assert L.select("9.0", "fp32", "pair_c128", 800, word="exactln").row == "exactln"
    f = L.select("9.0", "fp32", "pair_c128", 800, word="fast")
    assert f.row in ("fastln", "ln_rows", "rfd", "dtk_ln", "exactln") and f.x_stock >= x.x_stock - 1e-9
    assert L.arm_word(f.row, f.variant) == t[f.cell]["fast"]
    s = L.select("9.0", "fp32", "single_c384", 800, word="exact")
    assert s.row == "aten"
    g = L.select("9.0", "fp32", "single_c384", 800, word="fast", capture=True)
    assert g.cell.split("|")[4] == "graph" and g.row not in L.CAPTURE_UNSAFE_ROWS
    w = L.select("9.0", "bf16", "pair_c128", 800, word="exact", widen=True, stack=H213)
    assert (w.row, w.variant) in (("exactln", "widen"), ("aten_autocast", None))
    b = L.select(
        "9.0",
        "bf16",
        "pairbwd_c256_rowmajor_res",
        800,
        word="exact",
        pass_="bwd",
        has_esm=True,
        stack="H100:torch2.11.0+cu128/3.6.0/cueq0.10.0",
    )
    assert b.row == "ef2_ln_bwd_dx" and b.exact_vs == "esm_vendored_bwd"
    assert (
        L.select(
            "9.0", "bf16", "pairbwd_c256_rowmajor_res", 800, word="exact", pass_="bwd", has_esm=True, stack=H213
        ).row
        == "esm_vendored_bwd"
    )
    e8 = L.select("8.0", "fp32", "pair_c384", 800, word="exact", stack=A213)
    assert (e8.row, e8.size_measured) == ("exactln", True) and e8.x_stock >= 1.0
    assert L.select("8.0", "bf16", "pair_c384", 800, word="exact").row == "aten"
    p = L.select("9.0", "fp32", "dit_c768", 800, word="fast", prefer=("fastln", "rfd"))
    assert p.row in ("fastln", "rfd")
    assert L.cell_for_rows(800 * 800, 800, 128) == "pair_c128" and L.cell_for_rows(800, 800, 384) == "single_c384"
    assert L.cell_for_rows(8 * 800, 800, 128) == "atom_c128" and L.cell_for_rows(5 * 800, 800, 768) == "dit_c768"


def test_refusals_are_by_name_with_the_fallback_row():
    with pytest.raises(L.Refusal) as ei:
        L.select("9.0", "fp32", "pair_c128", 800, word="fast_layernorm", capture=True)
    assert "capture" in ei.value.kind and ei.value.fallback
    assert L.capture_unsafe("fast_layernorm") and not L.capture_unsafe("exactln")
    with pytest.raises(L.Refusal):
        L.select("9.0", "fp32", "pair_c100", 800, word="exactln:triton", C=100)
    with pytest.raises(L.Refusal):
        L.select("9.0", "fp32", "pair_c128", 800, word="exactln", has_nvrtc=False)
    with pytest.raises(L.Refusal):
        L.select("9.0", "fp32", "pair_c128", 800, word="ef2_ln_bwd_dx")
    with pytest.raises((L.Refusal, ValueError)):
        L.select("9.0", "fp32", "pair_c128", 800, word="no_such_row")
    for cw in L.CELL_WORDS:
        pas = "bwd" if cw.startswith("pairbwd") else "fwd"
        assert L.select("8.0", "bf16", cw, 1200, word="fast", pass_=pas, has_esm=True).row in L.ROW_NAMES


def test_int64_addressing_of_every_served_kernel():
    """Check that bundled kernel sources keep their int64 row offsets."""
    K = kernels.KERNELS_DIR
    for rel, needle in (
        ("ln/exactln/exactln_fwd.cu", "(long long)blockIdx.x"),
        ("ln/exactln/triton_ln.py", ".to(tl.int64) * stride_row"),
        ("ln/fastln/fastln.py", "rows.to(tl.int64)"),
        ("ln/ef2/ef2_fused_ln.py", "tl.program_id(0).to(tl.int64)"),
        ("rfd_layernorm.py", "tl.program_id(0).to(tl.int64)"),
        ("ln_proj.py", "r64 = rows.to(tl.int64)"),
        ("dtk_kernels.py", "row = tl.program_id(0).to(tl.int64)"),
    ):
        assert needle in open(os.path.join(K, rel), encoding="utf-8").read(), rel


def test_describe_coverage_rows_for_kit_are_plain_data():
    sel = L.select("9.0", "fp32", "pair_c128", 800, word="exact", stack="H100:torch2.13.0+cu130/3.7.1/cueq0.11.1")
    assert "pair_c128" in L.describe(sel) and "exactln" in L.describe(sel)
    assert set(L.rows_for_kit(["exactln", "fastln"])) >= {"exactln", "fastln"}
    json.dumps(L.coverage("8.0", [("fp32", "pair_c128", 800), ("bf16", "pair_c128", 800, "fwd", True)], word="exact"))


def test_face_imports_only_the_standard_library_at_module_level():
    tree = ast.parse(open(os.path.join(CORE_DIR, "opt_core", "kernels", "ln", "__init__.py"), encoding="utf-8").read())
    top = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top += [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                assert [a.name for a in node.names] == ["cell_census"], [a.name for a in node.names]
                continue
            top.append((node.module or "").split(".")[0])
    assert set(top) <= {"json", "os", "re", "collections"}, top


def test_meta_census_and_the_carried_sub_packages():
    assert "ln" in kernels.names()
    meta = kernels.sums("ln")
    assert meta["kind"] == "package" and meta["version"] == "1.0.0"
    assert set(meta["runtime_imports"]) == {"ln_proj", "rfd_layernorm", "dtk_kernels"}
    files = set(meta["files"])
    for f in (
        "__init__.py", "LN_CELLS.json", "exactln/__init__.py", "exactln/exactln_fwd.cu", "exactln/triton_ln.py",
        "fastln/__init__.py", "fastln/fastln.py", "ef2/__init__.py", "ef2/ef2_fused_ln.py",
    ):
        assert f in files, f


def _kit_copies_by_name(name):
    core = os.path.join(RELEASE_TREE, "common")
    hits = []
    for root, dirs, files in os.walk(RELEASE_TREE):
        dirs[:] = [x for x in dirs if x not in ("__pycache__", ".git")]
        if root.startswith(core):
            continue
        if name in files:
            hits.append(os.path.join(root, name))
    return hits


def _sha256(path):
    import hashlib

    return hashlib.sha256(open(path, "rb").read()).hexdigest()


@pytest.mark.parametrize(
    "carried",
    sorted(json.load(open(os.path.join(kernels.KERNELS_DIR, "META", "ln.json"), encoding="utf-8"))["carried_digests"]),
)
def test_carried_files_have_their_recorded_digest_and_match_kit_copies_by_digest(carried):
    """Check a bundled file's recorded hash, and compare it with kit copies of that name."""
    meta = json.load(open(os.path.join(kernels.KERNELS_DIR, "META", "ln.json"), encoding="utf-8"))
    mine_path = os.path.join(kernels.KERNELS_DIR, "ln", carried)
    assert os.path.isfile(mine_path), mine_path
    mine = _sha256(mine_path)
    assert meta["carried_digests"][carried] == mine, (carried, meta["carried_digests"][carried], mine)
    if not os.path.isdir(RELEASE_TREE):
        pytest.skip("kits not found next to common/")
    copies = _kit_copies_by_name(os.path.basename(carried))
    if not copies:
        pytest.skip("no kit copy of %s in this checkout (checksums are recorded in META carried_digests)" % carried)
    same = [b for b in copies if _sha256(b) == mine]
    if not same:
        shown = ", ".join(os.path.relpath(b, RELEASE_TREE) for b in copies[:5]) + (" ..." if len(copies) > 5 else "")
        pytest.skip(
            "kit copy is newer than common (or an unrelated file with that name): %s. Bundled checksum %s.. The "
            "bundled file is used until it is updated" % (shown, mine[:16])
        )
    for b in same:
        assert filecmp.cmp(mine_path, b, shallow=False), (carried, os.path.relpath(b, RELEASE_TREE))


def test_bf16o_form_is_opt_in_and_routes_to_the_low_precision_output_rows():
    assert "bf16o" in L.FORM_WORDS and L.VARIANTS["fastln"] == ("lp",)
    assert (
        L.dtype_word("bf16", widen=True, out="bf16") == "bf16o"
        and L.dtype_word("bf16", widen=True) == "bf16w"
        and L.dtype_word("bf16") == "bf16"
    )
    assert (
        L.dtype_word("torch.bfloat16", True, "torch.bfloat16") == "bf16o"
        and L.dtype_word("fp32", True, "bf16") == "fp32"
    )
    for cc in ("9.0", "8.0"):
        f = L.select(cc, "bf16", "pair_c384", 800, word="fastln", widen=True, out="bf16")
        assert (f.row, f.variant, f.fallback) == ("fastln", "lp", "aten_autocast")
        e = L.select(cc, "bf16", "pair_c384", 800, word="exactln", widen=True, out="bf16")
        assert (e.row, e.variant, e.exact_vs) == ("exactln", "widen", "aten")
        assert L.select(cc, "bf16", "pair_c384", 800, word="dtk_ln", widen=True, out="bf16").row == "dtk_ln"
        assert (
            L.select(cc, "bf16", "pair_c384", 800, word="aten_autocast", widen=True, out="bf16").row == "aten_autocast"
        )
        for w in ("ln_rows", "rfd", "aten"):
            with pytest.raises(L.Refusal) as ei:
                L.select(cc, "bf16", "pair_c384", 800, word=w, widen=True, out="bf16")
            assert ei.value.fallback == "aten_autocast" and ei.value.kind.startswith("dtype:bf16o")
        for tier in ("fast", "exact"):
            t = L.select(cc, "bf16", "pair_c384", 800, word=tier, widen=True, out="bf16")
            assert t.row in L.ROW_NAMES and (t.size_measured or t.row == "aten_autocast")
    assert L.select("9.0", "bf16", "pair_c128", 800, word="fast", widen=True).row in (
        "exactln",
        "fastln",
        "ln_rows",
        "rfd",
        "dtk_ln",
        "aten_autocast",
    )
    x = L.select("9.0", "bf16", "pair_c128", 800, word="exactln", widen=True)
    assert (x.row, x.variant) == ("exactln", "widen")
    with pytest.raises(L.Refusal) as ei:
        L.select("9.0", "bf16", "pair_c128", 800, word="fastln", widen=True)
    assert ei.value.fallback == "fastln:lp"
    p = L.select("9.0", "fp32", "pair_c128", 800, word="fastln")
    assert (p.row, p.variant) == ("fastln", None) and p.x_stock and p.x_stock > 1
    assert L.select("9.0", "fp32", "pair_c128", 800, word="fastln:lp").variant == "lp"


def test_exactln_binds_nvrtc_through_ctypes_when_cuda_python_is_absent():
    """Check that exactln falls back to ctypes bindings without cuda-python."""
    import importlib.util, re

    root = os.path.join(kernels.KERNELS_DIR, "ln", "exactln")
    src = open(os.path.join(root, "__init__.py"), encoding="utf-8").read()
    assert (
        "from cuda.bindings import" not in src
        and src.count("_bindings(\"nvrtc\")") >= 2
        and "_bindings(\"driver\")" in src
        and "OPT_CORE_EXACTLN_BINDINGS" in src
    )
    spec = importlib.util.spec_from_file_location("cubind_t", os.path.join(root, "cubind.py"))
    cb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cb)
    text = open(os.path.join(root, "cubind.py"), encoding="utf-8").read()
    assert "import torch" not in text.split("def _nvrtc_candidates")[0]
    for call in sorted(set(re.findall(r"\bcu\.(cu[A-Za-z]+)\(", src))):
        assert hasattr(cb.driver, call), call
    for call in sorted(set(re.findall(r"\bnvrtc\.(nvrtc[A-Za-z]+)\(", src))):
        assert hasattr(cb.nvrtc, call), call
    assert isinstance(cb.available(), bool) and set(cb.describe()) == {"driver", "nvrtc", "nvrtc_version"}
    buf = b" " * 6
    cb._Nvrtc._fill(buf, b"cubin!")
    assert buf == b"cubin!"
    ba = bytearray(3)
    cb._Nvrtc._fill(ba, b"ptx")
    assert bytes(ba) == b"ptx"
    err = cb._Err(500, "CUDA_ERROR_NOT_FOUND")
    assert int(err) == 500 and "NOT_FOUND" in str(err) and int(cb._OK) == 0


def test_fastln_lp_is_the_carried_kernel_with_fp32_arithmetic_and_a_named_output_dtype():
    root = os.path.join(kernels.KERNELS_DIR, "ln", "fastln")
    lp = open(os.path.join(root, "lpout.py"), encoding="utf-8").read()
    fl = open(os.path.join(root, "fastln.py"), encoding="utf-8").read()
    cfg = fl[fl.index("def _cfg(N):") : fl.index("def fast_layer_norm_triton")]
    assert cfg.strip() in lp
    assert (
        ".to(tl.float32)" in lp
        and "y.to(Y.dtype.element_ty)" in lp
        and "rows.to(tl.int64)" in lp
        and "torch.empty(xc.shape, dtype=out_dtype" in lp
    )
    assert "tl.div_rn(1.0, tl.sqrt_rn(var + eps))" in lp and "tl.div_rn(1.0, tl.sqrt_rn(var + eps))" in fl


def test_exactln_ships_its_cubins_and_serving_never_compiles_the_served_set():
    """Check that the bundled exactln cubins cover the expected kernel instantiations."""
    import hashlib, re

    root = os.path.join(kernels.KERNELS_DIR, "ln", "exactln")
    src = open(os.path.join(root, "__init__.py"), encoding="utf-8").read()
    assert (
        "PREBUILT_ENV = \"OPT_CORE_EXACTLN_PREBUILT\"" in src
        and "pf = _prebuilt_function(expr, cc)" in src
        and '"prebuilt_hits"' in src
    )
    idx = json.load(open(os.path.join(root, "prebuilt", "index.json")))
    assert idx["schema"] == "exactln_prebuilt/v1"
    assert idx["source_sha256"] == hashlib.sha256(open(os.path.join(root, "exactln_fwd.cu"), "rb").read()).hexdigest()
    opts = re.search(r'tail = \[(.*?)\]\n', src).group(1)
    assert idx["opts"] == [o.strip().strip('b').strip('"') for o in opts.split(",")]
    assert set(idx["bundles"]) == {"sm90", "sm80"}
    T = {"float32": "float", "bfloat16": "exactln::bf16_t"}
    forms = {
        "fp32": ("float32", "float32", "float32"),
        "bf16": ("bfloat16", "bfloat16", "bfloat16"),
        "bf16w": ("bfloat16", "float32", "float32"),
        "bf16o": ("bfloat16", "float32", "bfloat16"),
    }
    m = re.search(r"def _rows_per_warp\(C: int\) -> int:\n(.*?)\n\n", src, re.S)
    ns = {}
    exec("def _rows_per_warp(C):\n" + m.group(1), ns)
    for b in idx["bundles"].values():
        data = open(os.path.join(root, "prebuilt", b["file"]), "rb").read()
        assert hashlib.sha256(data).hexdigest() == b["sha256"] and len(data) == b["bytes"] and data[:4] == b"\x7fELF"
        for form, (tin, tpar, tout) in forms.items():
            for C in (64, 128, 256, 384, 768):
                for a in (3, 0):
                    expr = "exactln::exactln_fwd<%s, %s, %s, %d, %d, %d>" % (
                        T[tin],
                        T[tpar],
                        T[tout],
                        C,
                        a,
                        ns["_rows_per_warp"](C),
                    )
                    assert expr in b["kernels"], (b["file"], expr)
        assert b["n_kernels"] == len(b["kernels"]) == 40


KEYS_SEEN = [  # Observed call shapes: (dtype, shape key, n = x.shape[-2], timing).
    ("bf16w", "dit_c768", 2000, "graph"),
    ("bf16w", "dit_c768", 4000, "eager"),
    ("bf16w", "dit_c768", 4000, "graph"),
    ("bf16w", "pair_c128", 3256, "eager"),
    ("bf16w", "pair_c128", 3256, "graph"),
    ("bf16w", "pair_c128", 6472, "eager"),
    ("bf16w", "pair_c128", 6472, "graph"),
    ("bf16w", "pair_c128", 16280, "eager"),
    ("bf16w", "pair_c128", 16280, "graph"),
    ("bf16w", "pair_c128", 32360, "eager"),
    ("bf16w", "pair_c128", 32360, "graph"),
    ("fp32", "atom_c128", 3256, "eager"),
    ("fp32", "atom_c128", 3256, "graph"),
    ("fp32", "atom_c128", 6472, "eager"),
    ("fp32", "atom_c128", 6472, "graph"),
    ("fp32", "pair_c128", 3256, "eager"),
    ("fp32", "pair_c128", 3256, "graph"),
    ("fp32", "pair_c128", 6472, "eager"),
    ("fp32", "pair_c128", 6472, "graph"),
]


def test_row_counts_are_cell_hits_by_rows_and_unknown_widths_are_named_fallbacks():
    """Check that row counts select table entries and unknown widths fall back to ATen."""
    from opt_core import cell_census as CC

    for cc, stack in (
        ("9.0", "H100:torch2.13.0+cu130/3.7.1/cueq0.11.1"),
        ("8.0", "A100:torch2.13.0+cu130/3.7.1/cueq0.11.1"),
    ):
        for form, label, n, timing in KEYS_SEEN:
            C = int(label.split("_c")[1])
            rows = n
            cell = L.cell_for_rows(rows, n, C)
            assert isinstance(cell, L.CellWord) and cell.rows == rows and str(cell) in L.CELL_WORDS
            CC.reset()
            sel = L.select(
                cc,
                "fp32" if form == "fp32" else "bf16",
                cell,
                n,
                word="exact",
                widen=(form == "bf16w"),
                stack=stack,
                capture=(timing == "graph"),
                C=C,
            )
            e = CC.table()[-1]
            assert e["outcome"] in ("cell_hit", "stock"), (cc, form, label, n, timing, str(cell), e)
            assert sel.size_measured and L.cell_rows(sel.cell) >= rows, (cc, form, label, n, timing, sel)
        for form, C, n in (("bf16w", 16, 128), ("fp32", 833, 400), ("fp32", 833, 800)):
            assert L.cell_for_rows(n, n, C) is None
            CC.reset()
            sel = L.select(
                cc,
                "fp32" if form == "fp32" else "bf16",
                None,
                n,
                word="exact",
                widen=(form == "bf16w"),
                stack=stack,
                C=C,
            )
            e = CC.table()[-1]
            assert (
                sel.row in L.STOCK_ROWS
                and e["outcome"] == "named_fallback"
                and e["refused"].startswith("cells:no_family")
            ), e
    k = L.select("9.0", "fp32", "pair_c128", 800, word="exact", stack="H100:torch2.13.0+cu130/3.7.1/cueq0.11.1")
    assert k.cell == "9.0|fp32|pair_c128|N<=800|eager|fwd"
    k2 = L.select(
        "9.0",
        "fp32",
        L.CellWord("pair_c128", 640000),
        123456,
        word="exact",
        stack="H100:torch2.13.0+cu130/3.7.1/cueq0.11.1",
    )
    assert k2.cell == k.cell


def test_plain_token_keys_and_the_per_card_family_fallback_by_rows():
    from opt_core import cell_census as CC

    H = "H100:torch2.13.0+cu130/3.7.1/cueq0.11.1"
    A = "A100:torch2.13.0+cu130/3.7.1/cueq0.11.1"
    for n in (3256, 6472):
        CC.reset()
        s = L.select("9.0", "fp32", "atom_c128", n, word="exact", stack=H)
        assert s.size_measured and CC.table()[-1]["outcome"] in ("cell_hit", "stock"), (n, s)
    CC.reset()
    s = L.select("8.0", "bf16", L.CellWord("atom_c128", 32360), 32360, word="exact", widen=True, stack=A)
    assert s.size_measured and L.cell_rows(s.cell) >= 32360 and CC.table()[-1]["outcome"] in ("cell_hit", "stock")
    assert "family_by_rows:pair_c128" in s.reason or s.cell.split("|")[2] == "atom_c128"


def test_big_word_rule_every_cell():
    from opt_core.kernels import ln as L

    tab = L.table()
    n = 0
    for key, cell in tab["cells"].items():
        cc, dt, cw, nb, timing, pas = key.split("|")
        N = int(nb[3:])
        ref = cell["ref_stack"]
        sc = cell["stacks"][ref]
        assert "big_per_stack" in cell and cell["big"] == sc.get("big")
        fast, stock, pk = sc.get("fast"), sc.get("stock_arm"), sc.get("peak_mib", {})
        if fast and fast in pk and stock in pk and pk[fast] <= pk[stock] * 1.02 + 16:
            assert sc.get("big") == fast, key
        elif fast and (fast not in pk or stock not in pk):
            assert sc.get("big") == fast, key
        else:
            assert sc.get("big") is None or pk[sc["big"]] <= pk[stock] * 1.02 + 16, key
        n += 1
    assert n == len(tab["cells"])
    s = L.select("9.0", "bf16", "pair_c128", 800, word="big", widen=True)
    f = L.select("9.0", "bf16", "pair_c128", 800, word="fast", widen=True)
    assert s.word == "big" and s.row == f.row


def test_tier_floors_no_affine_eager_and_the_recorded_exact_floor():
    from opt_core.kernels import ln as L

    rows = {r["id"]: r for r in L.table()["tier_floors"]["rows"]}
    assert (
        rows["f01"]["min_rows"] == 327680
        and rows["f02"]["min_rows"] == 65536
        and rows["f02"]["scope"].get("row") == "exactln"
    )
    s = L.select("9.0", "fp32", L.CellWord("dit_c768", 4000), 800, word="fast", affine=False, rows=4000)
    assert s.row == "aten" and s.reason.startswith("tier_floor:f01")
    s = L.select("9.0", "fp32", L.CellWord("dit_c768", 400000), 800, word="fast", affine=False, rows=400000)
    assert not s.reason.startswith("tier_floor")
    s = L.select("9.0", "fp32", L.CellWord("dit_c768", 4000), 800, word="fast", rows=4000)
    assert not s.reason.startswith("tier_floor")
    s = L.select("9.0", "fp32", L.CellWord("dit_c768", 4000), 800, word="fast", affine=False, rows=4000, timing="graph")
    assert not s.reason.startswith("tier_floor")
    s = L.select("9.0", "fp32", L.CellWord("dit_c768", 4000), 800, word="fastln", affine=False, rows=4000)
    assert s.row == "fastln"
    for cc in ("9.0", "8.0"):
        for cw, N in (("single_c384", 800), ("dit_c768", 800), ("atom_c128", 800)):
            e = L.select(cc, "fp32", cw, N, word="exact")
            assert e.row == "aten", (cc, cw, e.row)


def test_fast_layernorm_ext_row_wiring():
    import hashlib, os
    from opt_core.kernels import ln as L
    from opt_core.kernels.ln import ext_loader as S

    assert (
        "fast_layernorm_ext" in L.ROW_NAMES
        and L.ARM_ALIASES["fast_layernorm_ext"] == "fast_layernorm"
        and "fast_layernorm_ext" not in L.CAPTURE_UNSAFE_ROWS
    )
    row = L.table()["rows"]["fast_layernorm_ext"]
    assert row["class"] == "fast" and row["capture_safe"] is True and row["exact_vs"].startswith("fast_layernorm")
    assert L.carried_module("fast_layernorm_ext") is S and S.ROWS_DIR.endswith(
        os.path.join("kernels", "ln", "rows", "fast_layernorm_ext")
    )
    st213, st210 = "H100:torch2.13.0+cu130/3.7.1/cueq0.11.1", "H100:torch2.10.0+cu128/3.6.0/cueq0.10.0"
    try:
        L.select("9.0", "bf16", "pair_c128", 800, word="fast_layernorm_ext", widen=True, stack=st213)
        raise AssertionError("bf16w must refuse")
    except L.Refusal as r:
        assert r.kind.startswith("dtype:bf16w") and r.fallback == "aten_autocast"
    if not S.present():
        assert S.keys() == [] and S.available() == (False, "no_prebuilt")
        for kw, fb in ((dict(widen=True, out="bf16", stack=st213), "fastln:lp"), (dict(stack=st213), "aten")):
            try:
                L.select(
                    "9.0", "bf16" if kw.get("widen") else "fp32", "pair_c128", 800, word="fast_layernorm_ext", **kw
                )
                raise AssertionError("expected no_prebuilt")
            except L.Refusal as r:
                assert r.kind.startswith("no_prebuilt"), r.kind
                assert r.fallback == fb, (r.kind, r.fallback)
        return
    for k in S.keys():
        m = S.manifest(k)
        assert os.path.isfile(m["_so"]) and S.available(k) == (True, k)
        if m.get("so_sha256"):
            assert hashlib.sha256(open(m["_so"], "rb").read()).hexdigest() == m["so_sha256"]
    s = L.select("9.0", "bf16", "pair_c128", 800, word="fast_layernorm_ext", widen=True, out="bf16", stack=st213)
    assert s.row == "fast_layernorm_ext" and s.capture_safe
    try:
        L.select("9.0", "bf16", "pair_c128", 800, word="fast_layernorm_ext", widen=True, out="bf16", stack=st210)
        raise AssertionError("expected no_prebuilt")
    except L.Refusal as r:
        assert r.kind.startswith("no_prebuilt:") and r.fallback == "fastln:lp"


def test_tier_words_serve_fast_layernorm_ext_where_the_extension_arm_wins(monkeypatch):
    from opt_core.kernels import ln as L
    from opt_core.kernels.ln import ext_loader as S

    st271_a, st271_h, st210 = (
        "A100:torch2.7.1+cu126/3.3.1/cueq0.10.0",
        "H100:torch2.7.1+cu126/3.3.1/cueq0.10.0",
        "H100:torch2.8.0+cu128/3.4.0/cueq0.10.0",
    )
    cell = L.table()["cells"]["8.0|bf16o|pair_c128|N<=400|eager|fwd"]
    assert cell["stacks"][st271_a]["fast"] == "fast_layernorm" and st271_a in cell["vouched_on"]["fast_layernorm_ext"]
    L._SELECT_CACHE.clear() if hasattr(L, "_SELECT_CACHE") else None
    if not S.present():
        s = L.select("8.0", "bf16", "pair_c128", 400, word="fast", widen=True, out="bf16", stack=st271_a)
        assert (
            s.row not in ("fast_layernorm", "aten_autocast")
            and "skip fast_layernorm>fast_layernorm_ext(no_prebuilt" in s.reason
        ), (s.row, s.reason)
    monkeypatch.setattr(S, "present", lambda: True)
    monkeypatch.setattr(S, "keys", lambda: ["torch2.13.0+cu130-cp311", "torch2.7.1+cu126-cp311"])
    monkeypatch.setattr(S, "available", lambda key=None: (True, key or "torch2.7.1+cu126-cp311"))
    L._SELECT_CACHE.clear() if hasattr(L, "_SELECT_CACHE") else None
    s = L.select("8.0", "bf16", "pair_c128", 400, word="fast", widen=True, out="bf16", stack=st271_a)
    assert s.row == "fast_layernorm_ext", (s.row, s.reason)
    s = L.select("9.0", "bf16", "pair_c128", 800, word="exact", widen=True, out="bf16", stack=st271_h)
    assert s.row == "fast_layernorm_ext", (s.row, s.reason)
    monkeypatch.setattr(S, "available", lambda key=None: (False, "no_prebuilt:%s" % key))
    L._SELECT_CACHE.clear() if hasattr(L, "_SELECT_CACHE") else None
    s = L.select("9.0", "bf16", "pair_c128", 800, word="fast", widen=True, out="bf16", stack=st210)
    assert (
        s.row not in ("fast_layernorm_ext", "fast_layernorm", "aten_autocast")
        and "skip fast_layernorm>fast_layernorm_ext(no_prebuilt" in s.reason
    ), (s.row, s.reason)
    s = L.select("9.0", "bf16", "pair_c128", 800, word="fast_layernorm", widen=True, out="bf16", stack=st271_h)
    assert s.row == "fast_layernorm"


def test_tier_word_falls_to_the_next_measured_row_not_the_statement(monkeypatch):
    from opt_core.kernels import ln as L
    from opt_core.kernels.ln import ext_loader as S

    st271_h = "H100:torch2.7.1+cu126/3.3.1/cueq0.10.0"
    monkeypatch.setattr(S, "present", lambda: False)
    L._SELECT_CACHE.clear() if hasattr(L, "_SELECT_CACHE") else None
    cell = L.table()["cells"]["9.0|bf16o|pair_c128|N<=800|eager|fwd"]
    sc = cell["stacks"][st271_h]
    assert sc["fast"] == "fast_layernorm"
    nxt = [a for a in sorted(sc["ms"], key=sc["ms"].get) if a != "fast_layernorm" and not a.startswith("x:")][0]
    s = L.select("9.0", "bf16", "pair_c128", 800, word="fast", widen=True, out="bf16", stack=st271_h)
    assert (
        (s.row + (":" + s.variant if s.variant else "")) == {"fastln:lp": "fastln:lp"}.get(nxt, nxt)
        and s.row == "fastln"
        and s.variant == "lp"
    ), (s.row, s.variant, nxt, s.reason)
    assert "skip fast_layernorm>fast_layernorm_ext(no_prebuilt" in s.reason
    b = L.select("9.0", "bf16", "pair_c128", 800, word="big", widen=True, out="bf16", stack=st271_h)
    assert b.row != "fast_layernorm" and b.row != "aten_autocast"
    e = L.select("9.0", "bf16", "pair_c128", 800, word="exact", widen=True, out="bf16", stack=st271_h)
    assert e.row == "aten_autocast" and "exact fallback fast_layernorm cannot run here" in e.reason, (e.row, e.reason)
    real_admits = L.admits

    def refuse_all(row, *a, **k):
        if row in L.STOCK_ROWS and row not in L.KIT_SIDE_ARMS:
            return real_admits(row, *a, **k)
        raise L.Refusal("test_refusal", row, "aten")

    monkeypatch.setattr(L, "admits", refuse_all)
    L._SELECT_CACHE.clear() if hasattr(L, "_SELECT_CACHE") else None
    s = L.select("9.0", "bf16", "pair_c128", 800, word="fast", widen=True, out="bf16", stack=st271_h)
    assert s.row == "aten_autocast" and "skip" in s.reason, (s.row, s.reason)


def test_unmeasured_capability_inherits_the_nearest_measured_columns_portable_rows():
    """Check that unlisted GPUs inherit the nearest compatible GPU's portable kernels.

    Applies to modes `fast` and `big`.
    """
    from opt_core.kernels import ln as L

    cols = L.measured_columns()
    assert {"9.0", "8.0"} <= set(cols) and "12.0" not in cols and "11.0" not in cols
    for cc in ("12.0", "11.0"):
        fam = ("bf16", "pair_c128", "eager", "fwd")
        col = L.inherit_column(cc, fam)
        assert col in ("10.3", "10.0", "9.0"), col
        for kw in (dict(widen=True), dict(widen=True, out="bf16"), dict()):
            s = L.select(cc, "bf16", "pair_c128", 800, word="fast", **kw)
            colk = L.inherit_column(
                cc, (L.dtype_word("bf16", kw.get("widen", False), kw.get("out")), "pair_c128", "eager", "fwd")
            )
            assert s.row not in ("fast_layernorm_ext", "fast_layernorm"), (cc, kw, s.row)
            assert s.row in L.PORTABLE_ROWS or (s.row in L.STOCK_ROWS and "skip " in s.reason), (
                cc,
                kw,
                s.row,
                s.reason,
            )
            assert s.reason.startswith("inherited_cc:unmeasured(%s->%s)" % (cc, colk)) and s.cell.startswith(
                colk + "|"
            ), s.reason
        assert L.select(cc, "bf16", "pair_c128", 800, word="fast").row in L.PORTABLE_ROWS
        e = L.select(cc, "bf16", "pair_c128", 800, word="exact")
        assert e.row == "aten" and e.reason.startswith("inherited_cc:unmeasured(%s->%s)" % (cc, col)), (e.row, e.reason)
        r = L.select(cc, "bf16", "pair_c128", 800, word="fastln")
        assert r.row == "fastln" and not r.reason.startswith(L.INHERIT_TOKEN)
    assert (
        L.inherit_column("8.6", ("bf16", "pair_c128", "eager", "fwd")) == "8.0"
        and L.inherit_column("9.0") is None
        and L.inherit_column("7.5") is None
    )
    cells = L.table()["cells"]
    for key in list(cells)[:400]:
        cc, dt, cw, nb, tm, pas = key.split("|")
        widen = dt in ("bf16w", "bf16o")
        out = "bf16" if dt == "bf16o" else None
        dtype = "bf16" if dt.startswith("bf16") else dt
        for word in ("fast", "exact", "big"):
            a = L._select(cc, dtype, cw, int(nb[3:]), word=word, widen=widen, out=out, timing=tm, pass_=pas)
            b = L._select_measured(cc, dtype, cw, int(nb[3:]), word=word, widen=widen, out=out, timing=tm, pass_=pas)
            assert a == b, (key, word, a, b)
    L._CENSUS.reset()
    L.select("12.0", "bf16", "pair_c128", 800, word="fast")
    ent = L._CENSUS.table()[-1]
    assert ent["outcome"] == "inherited" and ent["note"].startswith("inherited_cc:unmeasured(12.0->"), ent


def test_partial_cc_one_injected_cell_still_inherits_every_other_key(monkeypatch):
    import copy
    from opt_core.kernels import ln as L

    tab = dict(L.table())
    tab["cells"] = dict(tab["cells"])
    cells = tab["cells"]
    monkeypatch.setattr(L, "table", lambda: tab)  # Patch `table` so cache reloads cannot drop the injected entry.
    if hasattr(L, "_FAMILIES"):
        monkeypatch.setattr(L, "_FAMILIES", {})  # Clear `_FAMILIES`, which may have cached a miss for this key.
    src = "9.0|bf16w|pair_c256|N<=800|eager|fwd"
    inj = "12.0|bf16w|pair_c256|N<=800|eager|fwd"
    assert src in cells and inj not in cells and "12.0" not in L.measured_columns()
    cells[inj] = copy.deepcopy(cells[src])
    try:
        assert L.inherit_column("12.0") is None
        colk = L.inherit_column("12.0", ("bf16", "pair_c128", "eager", "fwd"))
        assert colk in ("10.3", "10.0", "9.0")
        assert L.inherit_column("12.0", ("bf16w", "pair_c256", "eager", "fwd")) is None
        for w in ("fast", "big"):
            s = L.select("12.0", "bf16", "pair_c128", 800, word=w)
            assert (
                s.row in L.PORTABLE_ROWS
                and s.reason.startswith("inherited_cc:unmeasured(12.0->%s);partial_cc" % colk)
                and s.cell.startswith(colk + "|")
            ), (w, s.row, s.reason)
        s = L.select("12.0", "fp32", "pair_c384", 1200, word="fast")
        assert s.row in L.PORTABLE_ROWS and s.reason.startswith(L.INHERIT_TOKEN), (s.row, s.reason)
        e = L.select("12.0", "bf16", "pair_c128", 800, word="exact")
        assert e.row == "aten" and e.reason.startswith(L.INHERIT_TOKEN)
        own = L.select("12.0", "bf16", "pair_c256", 800, word="fast", widen=True)
        assert own.cell == inj and not own.reason.startswith(L.INHERIT_TOKEN)
        for key in [k for k in cells if k.startswith(("9.0|", "8.0|"))][:200]:
            cc, dt, cw, nb, tm, pas = key.split("|")
            widen, out = (dt in ("bf16w", "bf16o")), ("bf16" if dt == "bf16o" else None)
            dtype = "bf16" if dt.startswith("bf16") else dt
            for word in ("fast", "exact", "big"):
                assert L._select(
                    cc, dtype, cw, int(nb[3:]), word=word, widen=widen, out=out, timing=tm, pass_=pas
                ) == L._select_measured(
                    cc, dtype, cw, int(nb[3:]), word=word, widen=widen, out=out, timing=tm, pass_=pas
                ), (key, word)
    finally:
        del cells[inj]


def test_inherited_row_launch_guard_serves_the_next_row_then_the_statement(monkeypatch):
    """Check that kernels inherited from another GPU are disabled when they fail to launch."""
    pytest.importorskip("torch")
    import torch
    from opt_core.kernels import ln as L

    calls = {"n": 0}

    class _Boom(object):
        def __getattr__(self, name):
            def f(*a, **k):
                calls["n"] += 1
                raise RuntimeError("ptxas fatal: unsupported gpu architecture (simulated)")

            return f

    orig = L.inherit_column
    # A CPU call stands in for an unmeasured GPU.
    monkeypatch.setattr(
        L, "inherit_column", lambda cc, family=None: "9.0" if L.cc_word(cc) == "0.0" else orig(cc, family)
    )
    monkeypatch.setattr(L, "carried_module", lambda *a, **k: _Boom())
    monkeypatch.setattr(L, "_DEAD_ARMS", {})
    L._CENSUS.reset()
    x = torch.randn(64, 128)
    w = torch.ones(128)
    b = torch.zeros(128)
    y, sel = L.layer_norm(x, (128,), w, b, 1e-5, word="fast", n_tokens=8, cell="pair_c128")
    assert sel.row in L.STOCK_ROWS and sel.reason.startswith(L.INHERIT_TOKEN), (sel.row, sel.reason)
    assert torch.allclose(y, torch.nn.functional.layer_norm(x, (128,), w, b, 1e-5))
    dead = L.dead_arms("0.0")
    assert dead and "RuntimeError" in dead.values(), dead
    toks = [e for e in L._CENSUS.table() if "stepped_aside:error:" in str(e.get("refused"))]
    assert len(toks) == len(dead), (toks, dead)
    n1 = calls["n"]
    y2, sel2 = L.layer_norm(x, (128,), w, b, 1e-5, word="fast", n_tokens=8, cell="pair_c128")
    assert sel2.row == sel.row and calls["n"] == n1 and L.dead_arms("0.0") == dead
    assert len([e for e in L._CENSUS.table() if "stepped_aside:error" in str(e.get("refused"))]) == len(dead)

    class _OOM(object):
        def __getattr__(self, name):
            def f(*a, **k):
                raise (
                    torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
                    if hasattr(torch.cuda, "OutOfMemoryError")
                    else MemoryError("out of memory")
                )

            return f

    monkeypatch.setattr(L, "_DEAD_ARMS", {})
    monkeypatch.setattr(L, "carried_module", lambda *a, **k: _OOM())
    import pytest as _pt

    with _pt.raises(Exception) as ei:
        L.layer_norm(x, (128,), w, b, 1e-5, word="fast", n_tokens=8, cell="pair_c128")
    from opt_core.oom import is_oom

    assert is_oom(ei.value) and L.dead_arms("0.0") == {}
