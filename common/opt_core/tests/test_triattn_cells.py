"""Tests for the triangle-attention kernel table and selection rules, without a GPU."""

import ast
import hashlib
import json
import os, sys

import pytest

from opt_core import kernels
from opt_core.kernels import triattn as T

CUDA_STACK = "torch2.13.0+cu130-cpython-311-x86_64-linux-gnu-sm90"
CUDA_STACKS = [
    "torch2.10.0+cu128-cpython-311-x86_64-linux-gnu-sm90",
    "torch2.11.0+cu128-cpython-312-x86_64-linux-gnu-sm90",
    "torch2.12.0+cu130-cpython-311-x86_64-linux-gnu-sm90",
    "torch2.13.0+cu130-cpython-311-x86_64-linux-gnu-sm90",
    "torch2.13.0+cu130-cpython-312-x86_64-linux-gnu-sm90",
    "torch2.7.1+cu126-cpython-311-x86_64-linux-gnu-sm90",
    "torch2.7.1+cu128-cpython-311-x86_64-linux-gnu-sm90",
]

# Triangle-attention (dtype, head_dim, heads) shapes that the kits run.
SHAPES = [
    ("bf16", 32, 2), ("fp32", 32, 2), ("bf16", 16, 4), ("bf16", 32, 4), ("fp32", 32, 4), ("bf16", 64, 4),
    ("bf16", 32, 8), ("bf16", 32, 12), ("fp32", 32, 12),
]
SIZES = (400, 800, 1200)
CARDS = tuple(T.measured_ccs())  # Compute capabilities that have entries in the kernel table.


def test_table_schema_rows_words():
    t = T.table()
    assert t["schema"].startswith("triattn_cells/v1")
    assert tuple(t["words"]["rows"]) == T.ROW_NAMES
    assert set(t["rows"]) == set(T.ROW_NAMES)
    for name, row in t["rows"].items():
        assert row["class"] in ("fast", "exact", "stock"), name
        assert "backward" in row and "capture_safe" in row, name
    assert t["rows"]["ds4sci"]["capture_safe"] is False
    assert t["rows"]["cuda_sm90a"]["fallback"] == "k2b"
    assert t["rows"]["cuda_sm90a"]["cc"] == ["9.0"]
    assert t["buckets"]["sizes"] == sorted({int(k.split("|")[4][3:]) for k in t["cells"]}) and t["buckets"]["sizes"][
        :8
    ] == [256, 400, 511, 800, 1200, 1536, 2048, 2560]
    for key, cell in t["cells"].items():
        cc, dt, d, h, n, direction = key.split("|")
        assert (
            cc in CARDS
            and dt in ("bf16", "fp32")
            and d[0] == "D"
            and h[0] == "H"
            and n.startswith("N<=")
            and direction == "fwd"
        ), key
        assert cell["fast"] == cell["fast_order"][0] and cell["fast_order"][-1] in ("cueq", "stock"), key
        assert cell["exact"] in ("exact_headsplit", "triattn_exact", "cueq", "stock"), key
        for r in cell["fast_order"][:-1]:
            assert cell["x_stock"][r] >= 1.0, (key, r)
        best_exact = max((cell["x_stock"][r] for r in ("exact_headsplit",) if r in cell["x_stock"]), default=None)
        if cell["exact"] == "triattn_exact":
            assert (cell.get("vouched_on") or {}).get("triattn_exact"), key
        elif cell["exact"] not in ("cueq", "stock"):
            assert cell["x_stock"][cell["exact"]] >= 1.0 and cell["x_stock"][cell["exact"]] == best_exact, key
            assert cell["exact_x_per_stack"] and all(
                isinstance(v, float) for v in cell["exact_x_per_stack"].values()
            ), key
        else:
            assert cell["exact"] in ("cueq", "stock"), key
        for role, text in cell.get("parity", {}).items():
            if role == "exact" and cell["exact"] == "triattn_exact":
                continue
            assert (
                role in ("fast", "exact")
                and text.startswith(cell[role] + " x")
                and 0.97 <= cell["x_stock"][cell[role]] <= 1.03
            ), key
        for role in ("fast", "exact"):
            r = cell[role]
            if r not in ("cueq", "stock") and r in cell["x_stock"] and 0.97 <= cell["x_stock"][r] <= 1.03:
                assert role in cell.get("parity", {}), (key, role)
        for r in cell["fast_order"][:-1] + (
            [cell["exact"]] if cell["exact"] not in ("cueq", "stock", "triattn_exact") else []
        ):
            assert cell["ms"].get(r), (key, r)
        if cc == "8.0":
            assert "cuda_sm90a" not in cell["fast_order"], key


@pytest.mark.parametrize("cc", CARDS)
def test_every_shape_the_tree_runs_lands_on_a_measured_cell_or_a_named_nearest(cc):
    cov = T.coverage(cc, SHAPES, SIZES)
    assert len(cov) == len(SHAPES) * len(SIZES)
    for tag, verdict in cov.items():
        assert not verdict.startswith("n/a"), (tag, verdict)
    assert (
        "N<=800" in cov[f"{cc}|fp32|D32|H2|N400"]
        and "above the largest measured size" in cov[f"{cc}|fp32|D32|H2|N1200"]
    )
    unmeasured = [t for t, v in cov.items() if "(" in v]
    assert unmeasured == [f"{cc}|fp32|D32|H2|N1200"], unmeasured


def test_default_rule_a_row_word_serves_that_row_with_its_own_cell():
    for cc in CARDS:
        for dt, d, h in SHAPES:
            for n in SIZES:
                for row in ("k2b", "k2", "flash"):
                    s = T.select(cc, dt, d, h, n, word=row)
                    assert s.row == row and s.config is None and s.input_precision is None and s.cls == "fast"
                s = T.select(cc, dt, d, h, n, word="cueq")
                assert s.row == "cueq" and s.cls == "stock" and s.backward is True
    s = T.select("9.0", "bf16", 32, 4, 800, word="cuda_sm90a", stack=CUDA_STACK)
    assert s.row == "cuda_sm90a" and s.config is None


def test_tier_words_are_the_measured_winners(only_the_table):
    s = T.select("9.0", "bf16", 32, 4, 1200, word="fast", stack=CUDA_STACK)
    assert s.row == "triattn_native" and s.measured and s.x_stock > 3
    s = T.select("9.0", "bf16", 32, 4, 1200, word="fast", stack="torch2.9.0+cu128-cpython-311-x86_64-linux-gnu-sm90")
    assert s.row == "k2b" and "no_prebuilt" in s.reason
    s = T.select("9.0", "bf16", 32, 4, 1200, word="fast", stack="torch2.9.0+cu128-cpython-311-x86_64-linux-gnu-sm90")
    assert s.row == "k2b" and "no_prebuilt" in s.reason
    s = T.select("9.0", "bf16", 32, 4, 400, word="fast", prefer=("k2b", "flash"))
    assert s.row == "k2b"
    s = T.select("9.0", "bf16", 32, 4, 1536, word="exact")
    assert s.row == "triattn_exact" and s.cls == "exact"
    s = T.select("8.0", "bf16", 32, 4, 1536, word="exact")
    assert s.row == "triattn_exact" and s.cls == "exact"
    s = T.select("8.0", "bf16", 32, 4, 400, word="exact")
    assert s.row == "triattn_exact"
    s = T.select("8.0", "bf16", 32, 4, 1200, word="exact")
    assert s.row == "triattn_exact" and s.cls == "exact"
    assert (
        min(T.cells()[s.cell]["exact_x_per_stack"].values())
        < 1.0
        < max(T.cells()[s.cell]["exact_x_per_stack"].values())
    )
    s = T.select("9.0", "fp32", 32, 4, 1200, word="exact")
    assert s.row == "exact_headsplit" and "parity (exact)" in s.reason
    s = T.select("8.0", "bf16", 32, 4, 800, word="fast")
    assert s.row == "triattn_native" and s.measured and s.x_stock >= 1.5
    s = T.select("8.0", "bf16", 32, 4, 800, word="fast", stack="torch2.9.0+cu128-cpython-311-x86_64-linux-gnu")
    assert s.row == "k2b" and "no_prebuilt" in s.reason
    s = T.select("8.0", "bf16", 32, 12, 1200, word="k2b@m128r2")
    assert s.row == "k2b" and s.config == {
        "BLOCK_M": 128,
        "BLOCK_N": 32,
        "ROWS": 2,
        "num_warps": 4,
        "num_stages": 3,
        "ORDER": 0,
    }
    assert T.select("8.0", "bf16", 32, 12, 800, word="fast").row == "triattn_native"
    s = T.select("8.0", "bf16", 32, 12, 800, word="fast", stack="torch2.9.0+cu128-cpython-311-x86_64-linux-gnu")
    assert (
        s.row == "k2b"
        and s.config == T.table()["words"]["config_words"]["k2b@m128r2"]["config"]
        and "tuned launch configuration k2b@m128r2" in s.reason
    )
    s = T.select("8.0", "bf16", 32, 12, 800, word="k2b")
    assert s.row == "k2b" and s.config is None
    assert T.select("8.0", "bf16", 32, 12, 200, word="fast").config is None
    assert (
        T.select("8.0", "bf16", 32, 12, 256, word="fast", stack="torch2.9.0+cu128-cpython-311-x86_64-linux-gnu").config
        is not None
        and T.select("9.0", "bf16", 32, 12, 800, word="fast", prefer=("k2b",)).config is None
    )
    for key, cell in T.cells().items():
        for row, tuned in cell.get("tuned", {}).items():
            assert (
                tuned["config_word"] in T.table()["words"]["config_words"]
                and tuned["config"] == T.table()["words"]["config_words"][tuned["config_word"]]["config"]
            ), key
    s = T.select("9.0", "fp32", 32, 4, 800, word="tf32x3")
    assert s.row == "flash" and s.input_precision == "tf32x3" and s.x_stock > 1
    s = T.select("9.0", "fp32", 32, 12, 800, word="tf32")
    assert s.row in ("k2b", "k2") and s.input_precision is None
    mx = max(int(k.split("|")[4][3:]) for k in T.cells() if k.startswith("9.0|bf16|D32|H4|"))
    s = T.select("9.0", "bf16", 32, 4, 100000, word="fast", stack=CUDA_STACK)
    assert s.row == "triattn_native" and not s.measured and f"above the largest measured size {mx}" in s.reason
    s = T.select("9.0", "fp16", 32, 4, 800, word="k2b")
    assert s.row == "k2b" and "fp16 takes the bf16 configuration" in s.reason
    with pytest.raises(T.Refusal) as e:
        T.select("9.0", "bf16", 32, 6, 800, word="fast", prefer=("k2b",))
    assert e.value.kind == "no_cell:heads=6" and e.value.row == "fast" and e.value.fallback == "cueq"
    with pytest.raises(T.Refusal) as e:
        T.select("9.0", "fp16", 32, 4, 800, word="fast")
    assert e.value.kind == "no_cell:dtype=fp16" and e.value.fallback == "cueq"
    assert T.select("9.0", "bf16", 32, 6, 800, word="k2b").row == "k2b"


def test_refusals_are_by_name_with_the_fallback_row():
    def refusal(*a, **k):
        with pytest.raises(T.Refusal) as e:
            T.select(*a, **k)
        return e.value

    r = refusal("8.0", "bf16", 32, 4, 800, word="cuda_sm90a")
    assert r.kind == "cc 8.0: built for sm_90a only" and r.row == "cuda_sm90a" and r.fallback == "k2b"
    r = refusal("10.0", "bf16", 32, 4, 800, word="cuda_sm90a")
    assert r.fallback == "k2b" and "sm_90a" in r.kind
    r = refusal(
        "9.0", "bf16", 32, 4, 800, word="cuda_sm90a", stack="torch2.12.0+cu130-cpython-312-x86_64-linux-gnu-sm90"
    )
    assert r.kind.startswith("no_prebuilt:") and r.fallback == "k2b"
    r = refusal("9.0", "fp32", 32, 4, 800, word="cuda_sm90a", stack=CUDA_STACK)
    assert r.kind == "dtype_fp32" and r.fallback == "k2b"
    r = refusal("9.0", "bf16", 64, 4, 800, word="cuda_sm90a", stack=CUDA_STACK)
    assert r.kind == "head_dim_64" and r.fallback == "k2b"
    r = refusal("9.0", "bf16", 32, 4, 800, "fwdbwd", word="k2b")
    assert r.kind == "no_backward" and r.fallback == "cueq"
    r = refusal("9.0", "bf16", 32, 1, 800, word="exact_headsplit")
    assert r.kind == "single_head"
    r = refusal("7.5", "bf16", 32, 4, 800, word="k2b")
    assert r.kind == "cc<8.0:sm_75"
    r = refusal("9.0", "bf16", 32, 4, 800, word="tf32x3")
    assert r.kind == "fp32_word_on_bf16"
    r = refusal("9.0", "bf16", 32, 4, 800, word="nonsense")
    assert r.kind == "unknown_word:nonsense"
    r = refusal("9.0", "bf16", 32, 4, 800, word="exact", prefer=("k2b",))
    assert r.kind == "prefer_has_no_exact_row"
    with pytest.raises(TypeError):
        T.select("9.0", "bf16", 32, 4, 800, word=None)


def test_stock_rows_need_the_kit_callable_and_ds4sci_is_capture_unsafe():
    s = T.select("9.0", "bf16", 32, 4, 800, "fwdbwd", word="fast")
    assert s.row == "cueq" and s.backward
    s = T.select("9.0", "bf16", 32, 4, 800, word="ds4sci")
    assert s.capture_safe is False and "capture_safe=NO" in T.describe(s)
    s = T.select("8.0", "bf16", 32, 8, 1200, word="exact_headsplit")
    assert s.row == "exact_headsplit" and s.tested and T.rows()["exact_headsplit"]["tested_cc"] == ["9.0", "8.0"]


def test_describe_is_one_line():
    s = T.select("9.0", "fp32", 32, 4, 800, word="tf32x3")
    line = T.describe(s)
    assert "\n" not in line and line.startswith("row=flash word=tf32x3 class=fast") and "ip=tf32x3" in line


def test_face_imports_only_the_standard_library_at_module_level():
    tree = ast.parse(open(os.path.join(T.HERE, "__init__.py"), encoding="utf-8").read())
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            top.add(node.module.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert [a.name for a in node.names] == ["cell_census"], [a.name for a in node.names]
    assert top <= {"json", "math", "os", "re", "sys", "typing"}, top


def test_meta_census_and_the_carried_sub_packages():
    doc = kernels.sums("triattn")
    files = set(doc["files"])
    assert doc["kind"] == "package" and doc["version"]
    for f in [
        "__init__.py",
        "TRIATTN_CELLS.json",
        "cuda_sm90a/__init__.py",
        "cuda_sm90a/NOTICE.md",
        "cuda_sm90a/build_prebuilt.py",
        "cuda_sm90a/csrc/triattn_mw.cu",
        "cuda_sm90a/csrc/mw_ptx.h",
        "headsplit/__init__.py",
        "headsplit/prologue_hm.py",
    ] + [
        f"cuda_sm90a/prebuilt/{k}/{n}"
        for k in CUDA_STACKS
        for n in ("manifest.json", "triattn_cuda_sm90.so", "loadcheck.pt")
    ]:
        assert f in files, f
    assert T.stacks_built() == CUDA_STACKS
    assert "prebuilt" not in doc and "sha256\": \"" not in json.dumps(doc)
    loadchecks, sources = set(), set()
    for key in CUDA_STACKS:
        man = json.load(open(os.path.join(T.PREBUILT_DIR, key, "manifest.json")))
        assert man["stack_key"] == key and man["capability"] == [9, 0] and man["so"] == "triattn_cuda_sm90.so"
        so_sha = hashlib.sha256(open(os.path.join(T.PREBUILT_DIR, key, man["so"]), "rb").read()).hexdigest()
        assert so_sha == man["so_sha256"], key
        sources.add(json.dumps(man["source_sha256"], sort_keys=True))
        loadchecks.add(json.dumps(man["loadcheck_sha256_16"], sort_keys=True))
        assert T.select("9.0", "bf16", 32, 4, 800, word="cuda_sm90a", stack=key).row == "cuda_sm90a"
    assert len(loadchecks) == 1
    assert len(sources) == 1
    with pytest.raises(T.Refusal) as e:
        T.select(
            "9.0", "bf16", 32, 4, 800, word="cuda_sm90a", stack="torch2.9.0+cu128-cpython-311-x86_64-linux-gnu-sm90"
        )
    assert (
        e.value.kind == "no_prebuilt:torch2.9.0+cu128-cpython-311-x86_64-linux-gnu-sm90" and e.value.fallback == "k2b"
    )
    assert (
        T.select(
            "9.0", "bf16", 32, 4, 800, word="cuda_sm90a", stack="torch2.13.0+cu130-cpython-312-x86_64-linux-gnu-sm90"
        ).row
        == "cuda_sm90a"
    )
    src = open(os.path.join(T.HERE, "headsplit", "__init__.py"), encoding="utf-8").read()
    assert "N_SPLIT_FLOOR = 1024" in src and "TESTED_CC = ((9, 0),)" in src


def test_int32_in_row_offset_bound_by_name():
    """Check that selection rejects Triton kernels whose offsets overflow int32."""
    L = T.INT32_OFFSET_LIMIT
    assert L == 2**31 and T.TRITON_ROWS == ("k2b", "k2", "flash")
    for n, d in ((2048, 64), (8192, 64), (46000, 32)):
        terms = T.int32_offset_terms(
            n, n, d, q_pos_stride=d, k_pos_stride=d, v_pos_stride=d, mask_key_stride=1, bias_q_stride=n, bias_k_stride=1
        )
        assert T.int32_offsets_ok(terms) == (True, "ok"), (n, d, terms)
    assert T.int32_offsets_ok(
        T.int32_offset_terms(46341, 46341, 32, q_pos_stride=32, k_pos_stride=32, v_pos_stride=32)
    )[1].startswith("int32_offset:bias_staged=")

    def first_bad(h, d):
        n = 2
        while (n - 1) * (n * h * d) + d < L:
            n += 1
        return n

    assert (first_bad(16, 64), first_bad(4, 64), first_bad(4, 32)) == (1449, 2897, 4097)
    for h, d, n_ok, n_bad in ((16, 64, 1448, 1449), (16, 64, 1024, 1536), (4, 64, 2896, 2897), (4, 32, 4096, 4097)):
        assert T.admits("k2b", "9.0", "bf16", d, h, n_ok, position_stride=n_ok * h * d) == (True, "ok")
        ok, why = T.admits("k2b", "9.0", "bf16", d, h, n_bad, position_stride=n_bad * h * d)
        assert not ok and why.startswith("int32_offset:q_pos=") and why.endswith(">=2**31"), why
        for row in ("k2", "flash"):
            assert T.admits(row, "8.0", "bf16", d, h, n_bad, position_stride=n_bad * h * d)[1] == why
    assert (
        T.position_stride_bound(1536, 64) == (L - 65) // 1535
        and 1024 * 1536 > T.position_stride_bound(1536, 64) >= 1024 * 1365
    )
    with pytest.raises(T.Refusal) as e:
        T.select("9.0", "bf16", 64, 16, 1536, word="k2b", position_stride=1536 * 16 * 64)
    assert e.value.kind.startswith("int32_offset:") and e.value.row == "k2b" and e.value.fallback not in T.TRITON_ROWS
    s = T.select("9.0", "bf16", 64, 4, 1536, word="fast", position_stride=2**31 // 1024)
    assert s.row not in T.TRITON_ROWS
    s = T.select("9.0", "bf16", 32, 4, 4097, word="fast", position_stride=4097 * 4 * 32, stack=CUDA_STACK)
    assert s.row in ("triattn_native", "cuda_sm90a")
    assert T.select("9.0", "bf16", 64, 16, 1536, word="k2b").row == "k2b"
    assert T.select("8.0", "bf16", 64, 4, 2048, word="fast", position_stride=64).row in ("triattn_native", "k2b")
    assert (
        T.select(
            "8.0",
            "bf16",
            64,
            4,
            2048,
            word="fast",
            position_stride=64,
            stack="torch2.9.0+cu128-cpython-311-x86_64-linux-gnu",
        ).row
        in T.TRITON_ROWS
    )


def test_d64_cells_and_tuned_launch_settings_from_the_sdpa_stock_kit():
    W = T.table()["words"]["config_words"]
    for cc in ("9.0", "8.0"):
        for n in (1536, 2048):
            key = f"{cc}|bf16|D64|H4|N<={n}|fwd"
            c = T.cells()[key]
            assert (
                c["stock_row"] == "sdpa"
                and c["fast_order"][0] in ("k2b", "triattn_native@v10", "triattn_native@v11")
                and c["x_stock"]["k2b"] >= 1.0
                and c["ms"]["k2b"]
            ), key
            assert (c["exact"], c["fast_order"][-1]) in (("stock", "stock"), ("cueq", "cueq")), key
            assert (
                T.select(cc, "bf16", 64, 4, n, word="fast").cell == key
                and T.select(cc, "bf16", 64, 4, n, word="fast").measured
            )
    exp = {
        ("9.0", 1024): "k2b@m128n32s3r168",
        ("9.0", 1536): "k2b@m128n64s2",
        ("8.0", 512): "k2b@m128n64s2r255",
        ("8.0", 1024): "k2b@m128n64s2r255",
        ("8.0", 1536): "k2b@m128n64s2",
    }
    for (cc, n), word in exp.items():
        if cc == "8.0":
            assert T.select(cc, "bf16", 64, 4, n, word="fast").row in ("triattn_native", "k2b")
        s = T.select(
            cc,
            "bf16",
            64,
            4,
            n,
            word="fast",
            **({"stack": "torch2.9.0+cu128-cpython-311-x86_64-linux-gnu"} if cc == "8.0" else {}),
        )
        assert s.row == "k2b" and s.config == W[word]["config"] and f"tuned launch configuration {word}" in s.reason, (
            cc,
            n,
            s.reason,
        )
        assert T.select(cc, "bf16", 64, 4, n, word="k2b").config is None
    s = T.select("9.0", "bf16", 64, 4, 2048, word="fast", stack=CUDA_STACK)
    assert s.row == "triattn_native"
    s = T.select("9.0", "bf16", 64, 4, 2048, word="fast", prefer=("k2b", "cueq"))
    assert s.row == "k2b" and s.config == W["k2b@m64n64r2r255"]["config"]
    assert T.select("8.0", "bf16", 64, 4, 2048, word="fast").config is None
    assert (
        T.select("9.0", "bf16", 64, 4, 800, word="fast").config is None
        and T.select("8.0", "bf16", 64, 4, 400, word="fast").config is None
    )


def test_triattn_native_payload_manifests_and_words():
    from opt_core.kernels.triattn import triattn_native as CC

    assert (
        CC.ACTIVE_PKG == "v11"
        and T.rows()["triattn_native"]["pkg"] == CC.ACTIVE_PKG
        and "triattn_native@" + CC.ACTIVE_PKG in T.rows()["triattn_native"]["words"]
    )
    assert (
        T.rows()["triattn_native"]["cc"] == ["9.0", "8.0"]
        and CC.honours("v10", (9, 0))[0]
        and not CC.honours("v10", (8, 0))[0]
        and "triattn_native@v10" in T.rows()["triattn_native"]["words"]
    )
    pay = CC.payload_dir()
    for rel in (
        "__init__.py", "_face.py", "dispatch/candidate.py", "dispatch/pins.py", "dispatch/kernels/k13.py",
        "triton/triattn/k10.py", "cuda/csrc/triattn_sm90.cuh", "cuda_b/csrc/m1/triattn_m1_sm90.cuh",
        "cuda_c/csrc/triattn_mw.cu", "prebuilt/INDEX.json",
    ):
        assert os.path.isfile(os.path.join(pay, rel)), rel
    man = json.load(open(os.path.join(CC.pkg_dir(), "testvectors", "manifest.json")))
    c90 = [c for c in man["cases"] if "9.0" in c.get("cc", ["9.0"])]
    c80 = [c for c in man["cases"] if "8.0" in c.get("cc", [])]
    assert len(c90) == 17 and len(c80) == 22 and all(c["id"].startswith("a80_") for c in c80)
    assert all(
        os.path.isfile(os.path.join(CC.pkg_dir(), "testvectors", c["id"] + ".expected.pt")) for c in man["cases"]
    )
    built = CC.stacks_built()
    KEYS = {
        "torch2.7.1+cu126-cpython-311-x86_64-linux-gnu",
        "torch2.7.1+cu128-cpython-311-x86_64-linux-gnu",
        "torch2.10.0+cu128-cpython-311-x86_64-linux-gnu",
        "torch2.12.0+cu130-cpython-311-x86_64-linux-gnu",
        "torch2.12.0+cu130-cpython-312-x86_64-linux-gnu",
        "torch2.13.0+cu130-cpython-311-x86_64-linux-gnu",
        "torch2.13.0+cu130-cpython-312-x86_64-linux-gnu",
    }
    assert set(built) == KEYS, sorted(KEYS ^ set(built))
    assert all(set(v) == set(CC.extensions()) for v in built.values()) and len(CC.extensions()) == 4
    for key, exts in built.items():
        for ext in exts:
            rec = CC.record(key, ext)
            so = os.path.join(pay, "prebuilt", key, ext + ".so")
            if "so_sha256" in rec:
                assert rec["so_sha256"] == hashlib.sha256(open(so, "rb").read()).hexdigest(), (key, ext)
                assert rec["source_sha256"] == CC.source_sha256(ext) and set(rec["loadcheck"]) == set(
                    CC.LOADCHECK_CASES[ext]
                ), (key, ext)
    assert CC.admits("bf16", 32, 1024, key="torch2.13.0+cu130-cpython-311-x86_64-linux-gnu-sm90") == (
        True,
        "prebuilt triattn_m1_ext",
    )
    assert CC.admits("bf16", 32, 1024, key="torch2.9.0+cu128-cpython-311-x86_64-linux-gnu")[1].startswith(
        "no_prebuilt:v11@"
    )
    assert (
        CC.admits("fp32", 32, 1024)[1] == "dtype:fp32"
        and CC.admits("bf16", 48, 1024)[1] == "head_dim:D48"
        and CC.route_extension("bf16", 32, 384, strided=True) == "triattn_sm90_ext"
    )
    with pytest.raises(T.Refusal) as e:
        T.select("9.0", "bf16", 32, 4, 1024, word="triattn_native@v9")
    assert e.value.kind.startswith("pkg_version:v9") and e.value.fallback == "cuda_sm90a"
    assert T.select("8.0", "bf16", 32, 4, 1024, word="triattn_native").row == "triattn_native"
    with pytest.raises(T.Refusal) as e:
        T.select("8.6", "bf16", 32, 4, 1024, word="triattn_native")
    assert e.value.kind.startswith("cc 8.6") and e.value.row == "triattn_native"
    # With a GPU, select() loads the payload.
    if not ("torch" in sys.modules and sys.modules["torch"].cuda.is_available()):
        assert not any(m.startswith("opt_core.kernels.triattn.triattn_native._payload") for m in sys.modules)


def test_triattn_native_cells_on_9_0():
    from opt_core.kernels.triattn import triattn_native as CC

    w = "triattn_native@" + CC.ACTIVE_PKG
    for key, c in T.cells().items():
        named = [r for r in c["fast_order"] if r.startswith("triattn_native")]
        if key.startswith("8.0|"):
            assert all(r in (w, "triattn_native@v10") for r in named), key
            if w in named:
                assert (
                    c["numerics"]["rows"][w]["excess_rms_vs_cueq"] <= 1.2 and c["ms"][w] and c["x_stock"][w] >= 1.0
                ), key
            continue
        if named:
            w9 = named[0]
            assert w9 in (w, "triattn_native@v10") and CC.honours(w9.split("@")[1], (9, 0))[0], key
            assert (
                key.startswith("9.0|")
                and c["ms"][w9]
                and c["x_stock"][w9]
                and "numerics" in c
                and c["numerics"]["rows"][w9]["excess_rms_vs_cueq"] <= 1.2
            ), key
    for H in (4, 2, 12, 8, 16):
        for n in (512, 800, 1024, 1536, 2048):
            s = T.select("9.0", "bf16", 32, H, n, word="fast", stack=CUDA_STACK)
            assert s.row == "triattn_native" and s.x_stock >= 2.0, (H, n, s.reason)
        st = T.cells()[f"9.0|bf16|D32|H{H}|N<=400|fwd"]["strided"]
        w9 = st["fast"]
        assert w9 in (w, "triattn_native@v10") and st["route"] == "cuda" and st["x_stock"][w9] >= 2.0
        # Strided inputs at this size skip triattn_native.
        assert T.select("9.0", "bf16", 32, H, 384, word="fast", stack=CUDA_STACK, position_stride=384 * H * 32).row in (
            "cuda_sm90a",
            "k2b",
        )
    assert T.select("9.0", "bf16", 32, 4, 384, word="fast", stack=CUDA_STACK).row == "cuda_sm90a"
    s = T.select("9.0", "bf16", 64, 4, 1536, word="fast", stack=CUDA_STACK)
    assert (
        s.row == "k2b"
        and s.config is not None
        and T.select(
            "9.0", "bf16", 64, 4, 1536, word="fast", stack=CUDA_STACK, prefer=("triattn_native@v10", "cueq")
        ).row
        == "triattn_native"
    )


def test_call_forms_on_9_0():
    for H in (4, 8):
        c = T.cells()[f"9.0|bf16|D32|H{H}|N<=511|fwd"]
        assert set(c["forms"]) == {"bias_only", "keypad", "mask_bias"} and c["forms"]["keypad"]["measured_at"] == 448
        assert T.select("9.0", "bf16", 32, H, 448, word="fast", stack=CUDA_STACK, form="keypad").row == "cuda_sm90a"
        assert T.select("9.0", "bf16", 32, H, 448, word="fast", stack=CUDA_STACK, form="bias_only").row == "cuda_sm90a"
        assert T.select("9.0", "bf16", 32, H, 448, word="fast", stack=CUDA_STACK, form="mask_bias").row == "k2b"
        assert T.select("9.0", "bf16", 32, H, 448, word="fast", stack=CUDA_STACK).row == c["fast"] == "k2b"
        assert (
            T.select(
                "9.0", "bf16", 32, H, 448, word="fast", stack=CUDA_STACK, form="keypad", position_stride=448 * H * 32
            ).row
            == "cuda_sm90a"
        )
        for n in (832, 1216, 2048):
            for form in ("bias_only", "keypad", "mask_bias"):
                assert (
                    T.select("9.0", "bf16", 32, H, n, word="fast", stack=CUDA_STACK, form=form).row == "triattn_native"
                ), (H, n, form)
            f = T.cell_for("9.0", "bf16", 32, H, n)[1]["forms"]
            r = f["keypad"]["contiguous"]["ms"]
            assert 1.0 <= r["cuda_sm90a"] / r["triattn_native@v10"] < 1.08, (H, n)
            r = f["mask_bias"]["contiguous"]["ms"]
            assert r["cuda_sm90a"] / r["triattn_native@v10"] > 1.3, (H, n)
    for n in (832, 1216, 2048):
        for form in ("bias_only", "keypad"):
            r = T.cell_for("9.0", "bf16", 16, 4, n)[1]["forms"][form]["contiguous"]
            assert (
                r["fast"] == "triattn_native@v10" and r["ms"]["flash"] > r["ms"]["k2b"] > r["ms"]["triattn_native@v10"]
            ), (n, form)
    # Unknown call forms fall back to the default kernel choice.
    assert T.select("9.0", "bf16", 32, 4, 448, word="fast", stack=CUDA_STACK, form="no_such_form").row == "k2b"


def test_select_is_memoised_and_refusals_replay_by_name():
    """Check that select() memoizes results and re-raises the same rejection."""
    T.select_cache_clear()
    a = T.select("9.0", "bf16", 32, 4, 1024, word="fast", stack=CUDA_STACK)
    b = T.select("9.0", "bf16", 32, 4, 1024, word="fast", stack=CUDA_STACK)
    assert a is b and a.row == "triattn_native"
    assert T.select((9, 0), "bf16", 32, 4, 1024, word="fast", stack=CUDA_STACK) is a
    for _ in range(2):
        with pytest.raises(T.Refusal) as e:
            T.select(
                "9.0",
                "bf16",
                32,
                4,
                1024,
                word="cuda_sm90a",
                stack="torch9.9.9+cu999-cpython-399-x86_64-linux-gnu-sm90",
            )
        assert e.value.kind.startswith("no_prebuilt") and e.value.row == "cuda_sm90a" and e.value.fallback == "k2b"
    n = len(T._SELECT_MEMO)
    assert n >= 2
    T.select_cache_clear()
    assert len(T._SELECT_MEMO) == 0 and T._STACKS_BUILT is None
    assert T.stacks_built() == CUDA_STACKS and T._STACKS_BUILT is not None
    from opt_core.kernels.triattn import triattn_native as CC

    assert CC.stacks_built() is CC.stacks_built()


def test_kernel_choice_at_448_tokens():
    assert T.select("9.0", "bf16", 32, 4, 448, word="fast", stack=CUDA_STACK, form="keypad").row == "cuda_sm90a"
    assert T.select("9.0", "bf16", 32, 4, 448, word="triattn_native", stack=CUDA_STACK).row == "triattn_native"


def test_warm_hook_reports_by_name_without_a_gpu():
    """Check that warm() reports each kernel's readiness without raising load errors."""
    from opt_core.kernels.triattn import triattn_native as CC

    rep = T.warm(rows=("triattn_native", "cuda_sm90a", "k2b"))
    assert set(rep) == {"triattn_native", "cuda_sm90a", "k2b"} and all(
        "seconds" in r and "ready" in r for r in rep.values()
    )
    assert rep["k2b"]["ready"] and rep["k2b"]["report"] == {"nothing_to_warm": True}
    assert callable(CC.warm) and callable(CC._verdict_key) and CC._verdict_dir.__doc__


def test_cc_8_0_sm80_member_by_call_form():
    """Check kernel choice per call form on compute capability 8.0."""
    t = T.table()
    W = "triattn_native@v11"
    T.select_cache_clear()
    assert t["rows"]["triattn_native"]["cc"] == ["9.0", "8.0"]
    assert (
        T.admits("triattn_native", (8, 0), "bf16", 32, 4, 1024)[0]
        and not T.admits("triattn_native", (8, 6), "bf16", 32, 4, 1024)[0]
    )
    n_cells = 0
    for key, c in T.cells().items():
        if not key.startswith("8.0|bf16") or "forms" not in c:
            continue
        _, _, Dd, Hh, Nn, _ = key.split("|")
        D, H, n = int(Dd[1:]), int(Hh[1:]), int(Nn[3:])
        top = c["forms"].get("mask_bias", {}).get("contiguous")
        if not (isinstance(top, dict) and W in top.get("ms", {})):
            continue
        n_cells += 1
        won = top["verdict"]["result"] == "WIN"
        assert (c["fast"] == W) == won and (c["fast_order"][0] == W) == won, key
        assert T.select("8.0", "bf16", D, H, min(n, top["measured_at"]), word="fast").row == (
            "triattn_native" if won else c["fast"].split("@")[0]
        ), key
        for form, fr in c["forms"].items():
            if not isinstance(fr, dict):
                continue
            for lay in ("contiguous", "strided"):
                r = fr.get(lay)
                if not (isinstance(r, dict) and W in r.get("ms", {})):
                    continue
                v = r["verdict"]
                first = r["fast_order"][0]
                ex = r["excess_rms_vs_cueq"][W]
                # Relative RMS is undefined on padded rows.
                assert (
                    r["x_stock"][W] >= 1.0
                    and (ex is None and form == "padrows" and "numerics_note" in r or ex is not None and ex <= 1.2)
                    and r["fast"] == first
                ), (key, form, lay)
                if v["result"] == "WIN":
                    assert first == W and v["inc_over_pkg"] >= 1.05 and v["iqr_disjoint"], (key, form, lay)
                else:
                    assert first == v["vs"] and first != W and W in r["fast_order"], (key, form, lay)
    assert n_cells >= 24
    for D, H in ((16, 4), (32, 4), (64, 4)):
        for n in (400, 800, 1200):
            assert T.select("8.0", "bf16", D, H, n, word="fast", form="keypad").row == "triattn_native", (D, H, n)
    assert T.select("8.0", "bf16", 32, 4, 1024, word="exact").row in ("triattn_exact", "exact_headsplit", "cueq")
    with pytest.raises(T.Refusal) as e:
        T.select("8.0", "bf16", 32, 4, 1024, word="triattn_native@v10")
    assert (
        e.value.kind.startswith("pkg_version:")
        and T.select("9.0", "bf16", 32, 4, 1024, word="triattn_native@v10", stack=CUDA_STACK).row == "triattn_native"
    )


def test_a_head_dim_no_kernel_row_carries_is_named_not_uncovered():
    """Check that head_dim 24 falls back to cueq."""
    T.select_cache_clear()
    for w in ("exact", "fast"):
        s = T.select("9.0", "bf16", 24, 16, 400, word=w, stack="torch2.10.0+cu128-cpython-311-x86_64-linux-gnu-sm90")
        assert s.row == "cueq" and not s.measured and "no_row:head_dim24" in s.reason, (w, s.reason)
    assert "'k2b:head_dim_24', 'no_row:head_dim24'" in T.select("9.0", "bf16", 24, 16, 800, word="fast").reason
    assert T.select("8.0", "bf16", 24, 16, 400, word="exact").row == "cueq"
    for w in ("fast", "exact"):
        with pytest.raises(T.Refusal) as e:
            T.select("9.0", "fp32", 16, 4, 400, word=w)
        assert e.value.kind == "no_cell:fp32_D16" and e.value.fallback == "cueq"
    assert T.select("9.0", "fp32", 16, 4, 400, word="k2b").row == "k2b"


def test_offline_select_accepts_cell_style_stack_words_for_the_prebuilt_gate():
    from opt_core.kernels.triattn import triattn_native as CC

    T.select_cache_clear()
    abi = CUDA_STACK
    words = (
        "H100:2.13.0+cu130/3.7.1/cueq0.11.1",
        "H100-80GB:torch2.13.0+cu130/triton3.7.1/cueq0.11.1/ragged",
        "h100:torch2.13.0+cu130",
    )
    assert T.stack_key_candidates(None, ["a"]) is None
    assert T.stack_key_candidates(abi, T.stacks_built()) == [abi]
    cands = T.stack_key_candidates(words[0], T.stacks_built())
    assert abi in cands and all(k.startswith("torch2.13.0+cu130-cpython-") for k in cands) and len(cands) >= 2
    assert T.stack_key_candidates("H100:2.9.0+cu128/3.3.0/cueq0.10.0", T.stacks_built()) == []
    for w in words + (abi,):
        ok, why = T.admits("cuda_sm90a", "9.0", "bf16", 32, 4, 1200, stack=w)
        assert ok, (w, why)
        ok, why = T.admits("triattn_native", "9.0", "bf16", 32, 4, 1200, stack=w)
        assert ok, (w, why)
        s = T.select("9.0", "bf16", 32, 4, 1200, word="fast", stack=w)
        assert s.row == "triattn_native" and "no_prebuilt" not in s.reason, (w, s.reason)
        assert (
            T.select("9.0", "bf16", 32, 4, 1200, word=f"triattn_native@{CC.ACTIVE_PKG}", stack=w).row
            == "triattn_native"
        )
        assert T.select("9.0", "bf16", 32, 4, 1200, word="cuda_sm90a", stack=w).row == "cuda_sm90a"
    assert "prebuilt: any-of" in T.select("9.0", "bf16", 32, 4, 1200, word="fast", stack=words[0]).reason
    assert "prebuilt: any-of" not in T.select("9.0", "bf16", 32, 4, 1200, word="fast", stack=abi).reason
    s = T.select("9.0", "bf16", 32, 4, 1200, word="fast", stack="H100:2.9.0+cu128/3.3.0/cueq0.10.0")
    assert s.row not in ("triattn_native", "cuda_sm90a") and "no_prebuilt" in s.reason
    with pytest.raises(T.Refusal) as e:
        T.select("9.0", "bf16", 32, 4, 1200, word="cuda_sm90a", stack="H100:2.9.0+cu128/3.3.0/cueq0.10.0")
    assert e.value.kind.startswith("no_prebuilt:")
    a100 = T.select(
        "8.0", "bf16", 32, 4, 1200, word="fast", stack="A100-SXM4-80GB:torch2.13.0+cu130/triton3.7.1/cueq0.11.1"
    )
    assert a100.row == T.select("8.0", "bf16", 32, 4, 1200, word="fast").row and "no_prebuilt" not in a100.reason


def test_provider_key_arch_suffix_strip_is_generic():
    from opt_core.kernels.triattn import triattn_native as CC

    base = "torch2.13.0+cu130-cpython-311-x86_64-linux-gnu"
    for suf in ("-sm90", "-sm80", "-sm90a", "-sm_80", ""):
        assert CC.provider_key_to_pkg_key(base + suf) == base, suf
    assert CC.provider_key_to_pkg_key(None) is None and CC.provider_key_to_pkg_key("") == ""
    assert (
        CC.admits("bf16", 32, 1200, key=base + "-sm80", cc=(8, 0))[0]
        == CC.admits("bf16", 32, 1200, key=base + "-sm90", cc=(8, 0))[0]
        == CC.admits("bf16", 32, 1200, key=base, cc=(8, 0))[0]
    )
    assert T.stack_key_candidates(base + "-sm80", T.stacks_built()) == [base + "-sm90"]


def test_runtime_admission_and_load_path_normalize_the_provider_key_alike():
    """Check that -sm80 and -sm90 keys resolve to the same prebuilt files."""
    from opt_core.kernels.triattn import triattn_native as CC

    T.select_cache_clear()
    for abi in ("cpython-311-x86_64-linux-gnu", "cpython-312-x86_64-linux-gnu"):
        base = f"torch2.13.0+cu130-{abi}"
        assert "triattn_sm80_ext" in CC.stacks_built()[base], base
        so = os.path.join(CC.payload_dir(), "prebuilt", base, "triattn_sm80_ext.so")
        assert os.path.isfile(so)
        for key in (base + "-sm80", base + "-sm90", base):
            assert CC.provider_key_to_pkg_key(key) == base
            ok, why = T.admits("triattn_native", "8.0", "bf16", 32, 4, 1024, stack=key)
            assert ok, (key, why)
            assert T.select("8.0", "bf16", 32, 4, 1024, word="fast", stack=key).row == "triattn_native", key
            rec = CC.record(key, "triattn_sm80_ext")
            assert rec and rec["so_sha256"], key
            man = CC.verify_manifests(key)
            assert "triattn_sm80_ext" in man, (key, sorted(man))


def test_active_pkg_compares_equal_to_the_generations_it_honours():
    """Check that `ACTIVE_PKG` compares equal to the versions listed in `HONOURED`."""
    import json as _json
    from opt_core.kernels.triattn import triattn_native as CC

    A = CC.ACTIVE_PKG
    assert (
        str(A) == "v11"
        and f"{A}" == "v11"
        and "%s" % A == "v11"
        and _json.dumps(A) == '"v11"'
        and hash(A) == hash("v11")
    )
    assert A == "v11" and not (A != "v11")
    for hon in CC.HONOURED.get(str(A), {}):
        assert A == hon and hon == A and not (A != hon) and not (hon != A), hon
    assert A != "v9" and A != "v12" and A != "" and A is not None and (A != None)  # noqa: E711
    assert CC.honours("v10", (9, 0))[0] and not CC.honours("v10", (8, 0))[0] and CC.honours("v11", (8, 0))[0]
    assert {"v11": 1}[A] == 1 and CC.HONOURED.get(A) == CC.HONOURED["v11"]
    T.select_cache_clear()
    s = T.select(
        "9.0", "bf16", 32, 4, 800, word="fast", prefer=("triattn_native@v10", "cuda_sm90a", "k2b"), stack=CUDA_STACK
    )
    assert s.row == "triattn_native", s.reason


def test_tier_word_big_is_fast_minus_rows_with_a_recorded_memory_cost():
    """Check that `big` matches `fast` unless the winner's recorded peak memory exceeds upstream's."""
    import copy

    assert "big" in T.TIER_WORDS
    T.select_cache_clear()
    n_checked = 0
    for key, c in T.cells().items():
        cc, dt, D, H, N = key.split("|")[:5]
        D, H, N = int(D[1:]), int(H[1:]), int(N[3:])
        n = min(N, 2048) if N < 60000 else 4096
        stack = CUDA_STACK if cc == "9.0" else None
        forms = [None] + [f for f in (c.get("forms") or {}) if isinstance((c.get("forms") or {}).get(f), dict)]
        for form in forms:
            for ps in (None,) + ((n * H * D,) if "strided" in c else ()):
                try:
                    f = T.select(cc, dt, D, H, n, word="fast", stack=stack, form=form, position_stride=ps)
                except T.Refusal as r:
                    with pytest.raises(T.Refusal) as rb:
                        T.select(cc, dt, D, H, n, word="big", stack=stack, form=form, position_stride=ps)
                    assert rb.value.kind == r.kind, (key, form, ps)
                    continue
                b = T.select(cc, dt, D, H, n, word="big", stack=stack, form=form, position_stride=ps)
                assert (
                    (b.row, b.config, b.input_precision) == (f.row, f.config, f.input_precision)
                    and b.word == "big"
                    and b.reason.startswith("mode big")
                ), (key, form, ps, f.row, b.row)
                n_checked += 1
    assert n_checked >= len(T.cells())
    assert T.cell_peaks({"peak_mib": {"rows": {"triattn_native@v10": 23.7, "k2b": 23.7, "cueq": 24.9}}}) == {
        "triattn_native": 23.7,
        "k2b": 23.7,
        "cueq": 24.9,
    }
    assert T.cell_peaks(
        {
            "peak_mib": {
                "at": {"800": {"k2b": 1.0, "cueq": 2.0}, "1200": {"k2b": 384.5, "cueq": 395.5, "cueq(0.10.0)": 396.4}}
            }
        }
    ) == {"k2b": 384.5, "cueq": 395.5}
    # Make the winner use 100 MiB more than upstream, so `big` skips it.
    key = "9.0|bf16|D32|H4|N<=1200|fwd"
    live = T.cells()[key]
    saved = copy.deepcopy(live)
    try:
        f = T.select("9.0", "bf16", 32, 4, 1024, word="fast", stack=CUDA_STACK)
        assert f.row == "triattn_native"
        peaks = T.cell_peaks(live)
        stock = T._stock_of(live)
        assert stock in peaks, (stock, peaks)
        live["peak_mib"] = {
            "rows": dict(peaks, **{"triattn_native@v11": peaks[stock] + 100.0, "cuda_sm90a": peaks[stock] + 100.0})
        }
        T.select_cache_clear()
        b = T.select("9.0", "bf16", 32, 4, 1024, word="big", stack=CUDA_STACK)
        assert b.row not in ("triattn_native", "cuda_sm90a") and b.row == next(
            r.split("@")[0]
            for r in live["fast_order"]
            if r.split("@")[0] not in ("triattn_native", "cuda_sm90a")
            and T.admits(r.split("@")[0], "9.0", "bf16", 32, 4, 1024, stack=CUDA_STACK)[0]
            and not T.peak_exceeds_stock(live, r)
        ), b
        assert "triattn_native:peak:" in b.reason and "cuda_sm90a:peak:" in b.reason, b.reason
        assert T.select("9.0", "bf16", 32, 4, 1024, word="fast", stack=CUDA_STACK).row == "triattn_native"
        live["peak_mib"] = {"rows": dict(peaks, **{"triattn_native@v11": peaks[stock] + 4.0})}  # Within the noise band.
        T.select_cache_clear()
        assert T.select("9.0", "bf16", 32, 4, 1024, word="big", stack=CUDA_STACK).row == "triattn_native"
    finally:
        live.clear()
        live.update(saved)
        T.select_cache_clear()
    with pytest.raises(T.Refusal) as e:
        T.select("9.0", "bf16", 32, 4, 1024, word="bigger")
    assert e.value.kind == "unknown_word:bigger"


def test_retired_kit_tables_are_cells_words_and_floors(only_the_table):
    W = T.table()["words"]
    CW = W["config_words"]
    assert (
        CW["flash@m64n64s3"]["config"]
        == {"BLOCK_M": 64, "BLOCK_N": 64, "ROWS": 1, "num_warps": 4, "num_stages": 3, "ORDER": 0}
        and CW["flash@m64n64s3"]["cc"] == "8.0"
    )
    assert CW["flash@m64n32r2s3"]["config"] == {
        "BLOCK_M": 64,
        "BLOCK_N": 32,
        "ROWS": 2,
        "num_warps": 4,
        "num_stages": 3,
        "ORDER": 0,
    }
    T.select_cache_clear()
    s = T.select("8.0", "bf16", 32, 4, 1024, word="flash@m64n64s3")
    assert s.row == "flash" and s.config == CW["flash@m64n64s3"]["config"]
    assert T.select("8.0", "bf16", 32, 4, 1024, word="flash").config is None
    K271, K13 = "torch2.7.1+cu128-cpython-311-x86_64-linux-gnu-sm90", CUDA_STACK
    V271, V13 = "9.0|torch2.7.1+cu128|cueq0.10.0", "9.0|torch2.13.0+cu130|cueq0.11.1"
    for n in (200, 256, 400, 448, 512, 639):
        e = T.select("9.0", "bf16", 32, 4, n, word="exact", stack=K271, exact_stack=V271)
        assert e.row in ("cueq", "triattn_exact") and e.row != "exact_headsplit" and "exact mode on" not in e.reason, (
            n,
            e.row,
            e.reason,
        )
    assert T.select("9.0", "bf16", 32, 4, 640, word="exact", stack=K271, exact_stack=V271).row in (
        "cueq",
        "triattn_exact",
    )
    assert T.select("9.0", "bf16", 32, 4, 896, word="exact", stack=K271, exact_stack=V271).row in (
        "cueq",
        "triattn_exact",
    )
    for n in (256, 400, 512):
        assert (
            T.select("9.0", "bf16", 32, 4, n, word="exact", stack=K13, exact_stack=V13).row
            == T.cells()[T.select("9.0", "bf16", 32, 4, n, word="exact", stack=K13, exact_stack=V13).cell]["exact"]
        )
    assert T.select("9.0", "bf16", 32, 4, 400, word="fast", stack=K271).row != "cueq"
    assert (
        T.exact_floor_for(T.cells()["9.0|bf16|D32|H4|N<=400|fwd"], K271) is None
        and T.exact_floor_for(T.cells()["9.0|bf16|D32|H4|N<=400|fwd"], K13) is None
    )
    assert (
        T.exact_floor_for(
            {"exact_floor": {"torch2.7.1+cu128": {"below_tokens": 640, "row": "cueq"}}},
            "H100-80GB:torch2.7.1+cu128/triton3.3.1/cueq0.10.0",
        )["row"]
        == "cueq"
    )
    ks = "torch2.13.0+cu130-cpython-312-x86_64-linux-gnu-sm90"
    assert [
        T.select("9.0", "bf16", 32, 4, n, word="fast", stack=ks, form="keypad").row for n in (256, 448, 512, 832)
    ] == ["cuda_sm90a", "cuda_sm90a", "triattn_native", "triattn_native"]
    assert T.select("9.0", "bf16", 16, 4, 832, word="fast", stack=ks, form="keypad").row == "triattn_native"


def test_unmeasured_cc_inherits_the_nearest_columns_portable_triton_rows():
    """Check that `fast` and `big` on an unmeasured GPU use Triton kernels from the nearest one."""
    import opt_core.cell_census as CC

    T.select_cache_clear()
    assert (
        T.measured_ccs() == ["8.0", "9.0", "10.0", "10.3"]
        and T.donor_cc("12.0") == "10.3"
        and T.donor_cc((12, 0)) == "10.3"
        and T.donor_cc("8.6") == "8.0"
        and T.donor_cc("7.5") == "8.0"
    )
    ARCH_ROWS = ("cuda_sm90a", "triattn_native", "exact_headsplit")
    for cc in ("12.0", "11.0", (12, 0)):
        for D, H, n in (
            (32, 4, 256), (32, 4, 1024), (32, 4, 2560), (32, 4, 5000), (32, 8, 1536), (32, 2, 448),
            (16, 4, 1024), (64, 4, 1536),
        ):
            for wd in ("fast", "big"):
                s = T.select(cc, "bf16", D, H, n, word=wd, stack=CUDA_STACK)
                assert s.row in T.TRITON_ROWS and s.row not in ARCH_ROWS and not s.measured and s.config is None, (
                    cc,
                    D,
                    H,
                    n,
                    wd,
                    s,
                )
                dn = T.donor_cc(cc, "bf16", D, H)
                assert (
                    T.INHERITED_CC in s.reason
                    and f"using the cc {dn} configurations" in s.reason
                    and "no tuned configurations for this cc" in s.reason
                    and s.cell
                    and s.cell.startswith(dn + "|")
                ), s.reason
            e = T.select(
                cc,
                "bf16",
                D,
                H,
                n,
                word="exact",
                stack=CUDA_STACK,
                exact_stack=f"{T.cc_word(cc)}|torch2.13.0+cu130|cueq0.11.1",
            )
            assert e.row in T.STOCK_ROWS and e.cls == "stock" and T.INHERITED_CC in e.reason, (cc, D, H, n, e)
        assert (
            T.select(
                cc,
                "bf16",
                32,
                4,
                1024,
                word="fast",
                prefer=("triattn_native@v11", "cuda_sm90a", "k2b"),
                stack=CUDA_STACK,
            ).row
            == "k2b"
        )
        assert T.select(cc, "bf16", 32, 4, 1024, word="fast", form="keypad", stack=CUDA_STACK).row in T.TRITON_ROWS
        assert T.select(cc, "bf16", 32, 4, 1024, word="fast", position_stride=1024 * 4 * 32).row in T.TRITON_ROWS
        assert T.select(cc, "fp32", 32, 4, 1024, word="fast").row in T.TRITON_ROWS
        with pytest.raises(T.Refusal):
            T.select(cc, "bf16", 32, 4, 1024, word="cuda_sm90a", stack=CUDA_STACK)
    s86 = T.select("8.6", "bf16", 32, 4, 1024, word="fast")
    assert (
        s86.row in T.TRITON_ROWS
        and s86.config is None
        and "using the cc 8.0 configurations" in s86.reason
        and s86.cell.startswith("8.0|")
    )
    with pytest.raises(T.Refusal) as r:
        T.select("7.5", "bf16", 32, 4, 1024, word="fast")
    assert r.value.kind == "no_cell:cc=7.5" and r.value.fallback == "cueq"
    T.select_cache_clear()
    T.select("12.0", "bf16", 32, 4, 1024, word="fast")
    es = [
        t
        for t in CC.table()
        if t.get("provider") == "triattn"
        and t.get("cc") == "12.0"
        and t.get("shape") == "D32H4"
        and t.get("word") == "fast"
        and t.get("bucket") == "N=1024"
        and t.get("form") == "fwd"
    ]
    dn = T.donor_cc("12.0", "bf16", 32, 4)
    assert es and all(
        e["outcome"] == "inherited"
        and str(e["note"]).startswith("inherited_cc:unmeasured(from")
        and dn in str(e["note"])
        and str(e["cell"]).startswith(dn + "|")
        for e in es
    ), es
    assert (
        T.select("9.0", "bf16", 32, 4, 1024, word="fast", stack=CUDA_STACK).row == "triattn_native"
        and T.select("8.0", "bf16", 32, 4, 1024, word="fast").row == "triattn_native"
    )
    assert T.select("9.0", "bf16", 32, 4, 256, word="fast", stack=CUDA_STACK, form="keypad").row == "cuda_sm90a"


def test_cc_10_3_with_one_injected_cell_still_inherits_the_portable_row_for_every_other_key():
    import copy, json
    import opt_core.cell_census as CC

    K = "torch2.13.0+cu130-cpython-312-x86_64-linux-gnu-sm100"
    before = json.dumps(
        {k: T.cells()[k] for k in T.cells() if k.startswith(("9.0|", "8.0|", "10.0|", "10.3|"))}, sort_keys=True
    )
    ref = {
        (cc, D, H, n, w): (T.select(cc, "bf16", D, H, n, word=w, stack=CUDA_STACK if cc == "9.0" else None).row)
        for cc in ("9.0", "8.0")
        for D, H in ((32, 4), (32, 8), (16, 4), (64, 4))
        for n in (256, 1024, 2048)
        for w in ("fast", "big")
    }
    inj = "12.0|bf16|D32|H4|N<=1200|fwd"
    T.cells()[inj] = copy.deepcopy(T.cells()["9.0|bf16|D32|H4|N<=1200|fwd"])
    T.select_cache_clear()
    try:
        assert (
            T.measured_ccs() == ["8.0", "9.0", "10.0", "10.3", "12.0"]
            and T.group_measured("12.0", "bf16", 32, 4)
            and not T.group_measured("12.0", "bf16", 32, 8)
        )
        assert (
            T.donor_cc("12.0", "bf16", 32, 8) == "10.3"
            and T.donor_cc("12.0", "bf16", 16, 4) == "10.3"
            and T.donor_cc("11.0") == "10.3"
        )
        own = T.select("12.0", "bf16", 32, 4, 1024, word="fast", stack=K)
        assert own.cell == inj and own.row in T.TRITON_ROWS and T.INHERITED_CC not in own.reason
        for D, H, n in ((32, 8, 1024), (32, 2, 448), (32, 12, 1536), (16, 4, 1024), (64, 4, 1536), (32, 8, 6000)):
            for wd in ("fast", "big"):
                s = T.select("12.0", "bf16", D, H, n, word=wd, stack=K)
                assert (
                    s.row in T.TRITON_ROWS
                    and not s.measured
                    and T.INHERITED_CC in s.reason
                    and "partial_cc" in s.reason
                    and s.cell.startswith(T.donor_cc("12.0", "bf16", D, H) + "|")
                ), (D, H, n, wd, s.reason)
            e = T.select(
                "12.0", "bf16", D, H, n, word="exact", stack=K, exact_stack="12.0|torch2.13.0+cu130|cueq0.11.1"
            )
            assert e.row in T.STOCK_ROWS, (D, H, n, e)
        assert T.select("12.0", "fp32", 32, 4, 1024, word="fast").row in T.TRITON_ROWS
        T.select_cache_clear()
        T.select("12.0", "bf16", 32, 8, 1024, word="fast", stack=K)
        es = [
            t
            for t in CC.table()
            if t.get("provider") == "triattn"
            and t.get("cc") == "12.0"
            and t.get("shape") == "D32H8"
            and t.get("word") == "fast"
        ]
        assert (
            es
            and all(e_["outcome"] == "inherited" and "inherited_cc:unmeasured(from" in str(e_["note"]) for e_ in es)
            and any("partial_cc" in str(e_["note"]) for e_ in es)
        ), es
        with pytest.raises(T.Refusal):
            T.select("12.0", "bf16", 32, 7, 300, word="fast")
    finally:
        del T.cells()[inj]
        T.select_cache_clear()
    assert (
        json.dumps(
            {k: T.cells()[k] for k in T.cells() if k.startswith(("9.0|", "8.0|", "10.0|", "10.3|"))}, sort_keys=True
        )
        == before
    )
    assert ref == {
        (cc, D, H, n, w): (T.select(cc, "bf16", D, H, n, word=w, stack=CUDA_STACK if cc == "9.0" else None).row)
        for cc in ("9.0", "8.0")
        for D, H in ((32, 4), (32, 8), (16, 4), (64, 4))
        for n in (256, 1024, 2048)
        for w in ("fast", "big")
    }
    s16 = T.select("8.0", "bf16", 32, 16, 1024, word="fast")
    assert (
        s16.row in T.TRITON_ROWS
        and T.INHERITED_CC in s16.reason
        and "partial_cc" in s16.reason
        and s16.config is None
        and s16.cell.startswith("9.0|bf16|D32|H16|")
    )


def test_beyond_2048_buckets(only_the_table):
    T.select_cache_clear()
    big = {k: c for k, c in T.cells().items() if int(k.split("|")[4][3:]) > 2560}
    assert big, "no configuration for sizes beyond 2048"
    for key, c in big.items():
        cc, dt, D, H, N, _ = key.split("|")
        n = int(N[3:]) - 100
        st = CUDA_STACK if cc == "9.0" else None
        s = T.select(cc, dt, int(D[1:]), int(H[1:]), n, word="fast", stack=st)
        assert s.cell == key and s.measured and c["measured_sizes"] == [int(N[3:])], key
        want = c["fast_order"][0].split("@")[0]
        assert s.row == want or (want == "triattn_native" and s.row == "triattn_native"), (key, s.row, c["fast_order"])
        assert c["x_stock"][c["fast_order"][0]] >= 1.0 or c["fast_order"][0] in T.STOCK_ROWS, key
        e = T.select(
            cc, dt, int(D[1:]), int(H[1:]), n, word="exact", stack=st, exact_stack=f"{cc}|torch2.13.0+cu130|cueq0.11.1"
        )
        assert e.row == (c["exact"] if c["exact"] not in T.STOCK_ROWS else e.row) and (
            c["exact"] in T.STOCK_ROWS or c["vouched_on"][c["exact"]]
        ), key
        if c.get("rows_measured"):
            assert c["rows_measured"] < int(N[3:]) and "variant_note" in c, key


def test_stack_probes_degrade_by_name_under_a_stubbed_torch():
    import sys, types

    real = sys.modules.get("torch")
    sys.modules["torch"] = types.SimpleNamespace(__version__=None, bfloat16="bf16", float32="fp32", float16="fp16")
    T.select_cache_clear()
    try:
        k = T.exact_stack_key("10.3")
        assert k.startswith("10.3|") and "cueq" in k
        k0 = T.exact_stack_key(None)
        assert k0.startswith("?.?|torch?|"), k0
        for cc in ("10.3", "9.0", "8.0"):
            assert T.select(cc, "bf16", 32, 4, 1024, word="fast").row in T.ROW_NAMES
            e = T.select(cc, "bf16", 32, 4, 1024, word="exact", exact_stack=T.exact_stack_key(cc))
            assert e.row in T.STOCK_ROWS or cc in ("9.0", "8.0"), (cc, e)
    finally:
        if real is not None:
            sys.modules["torch"] = real
        else:
            sys.modules.pop("torch", None)
        T.select_cache_clear()


def test_inherited_row_launch_guard_steps_aside_by_name_and_never_retries_the_dead_row():
    """Check that a kernel inherited from another compute capability is not retried after a launch failure."""
    import types
    import opt_core.cell_census as CC

    calls = {"k2b": 0, "k2": 0, "flash": 0, "stock": 0}

    class Boom(RuntimeError):
        pass

    def mk(name, exc=None):
        def f(q, k, v, bias, mask=None, scale=None, **kw):
            calls[name] += 1
            if exc is not None:
                raise exc
            return ("served", name)

        return f

    fake_k2b = types.SimpleNamespace(
        attn_k2b=mk("k2b", Boom("ptxas: sm_103 not supported")), attn_k2=mk("k2", Boom("compile failed"))
    )
    fake_flash = types.SimpleNamespace(flash_triangle_attention=mk("flash"))
    real_route = T._route
    T._route = lambda name: fake_k2b if name == "fpf_triatt_k2b" else fake_flash
    T._DEAD_INHERITED.clear()
    T.select_cache_clear()
    args = ("12.0", "bf16", 32, 4, 1024, "fwd")
    try:
        sel = T.select(*args[:5], word="fast")
        assert sel.row == "k2b" and T.INHERITED_CC in sel.reason
        out = T._serve_inherited(sel, None, None, None, None, None, 0.176, None, args, "fast", None, None, None, None)
        assert out == ("served", "flash") and calls["k2b"] == 1 and T.inherited_row_dead("12.0", "k2b") == "Boom"
        es = [
            t
            for t in CC.table()
            if t.get("provider") == "triattn"
            and t.get("cc") == "12.0"
            and "stepped_aside:error:Boom" in str(t.get("note"))
        ]
        assert es, "statistics token not found"
        sel2 = T.select(*args[:5], word="fast")
        assert sel2.row != "k2b" and sel2.row in T.TRITON_ROWS and "stepped_aside:error:Boom" in sel2.reason
        T._serve_inherited(sel2, None, None, None, None, None, 0.176, None, args, "fast", None, None, None, None)
        assert calls["k2b"] == 1
        fake_flash.flash_triangle_attention = mk("flash", Boom("launch failed"))
        T.select_cache_clear()
        sel3 = T.select(*args[:5], word="fast")
        assert T._serve_inherited(
            sel3, None, None, None, None, None, 0.176, mk("stock"), args, "fast", None, None, None, None
        ) == ("served", "stock")
        with pytest.raises(T.Refusal) as r:
            T.select(*args[:5], word="fast")
        assert r.value.fallback == "cueq"
        T._DEAD_INHERITED.clear()
        T.select_cache_clear()
        fake_k2b.attn_k2b = mk("k2b", MemoryError("CUDA out of memory"))
        sel4 = T.select(*args[:5], word="fast")
        with pytest.raises(MemoryError):
            T._serve_inherited(sel4, None, None, None, None, None, 0.176, None, args, "fast", None, None, None, None)
        assert T.inherited_row_dead("12.0", "k2b") is None
    finally:
        T._route = real_route
        T._DEAD_INHERITED.clear()
        T.select_cache_clear()


def test_parts_columns_blackwell_cells_and_device_tagged_exact_vouches(only_the_table):
    T.select_cache_clear()
    K = CUDA_STACK
    V9 = "9.0|torch2.13.0+cu130|cueq0.11.1"
    V8 = "8.0|torch2.13.0+cu130|cueq0.11.1"
    n10 = {cc: [k for k in T.cells() if k.startswith(cc + "|")] for cc in ("10.0", "10.3")}
    assert len(n10["10.0"]) >= 35 and len(n10["10.3"]) >= 35
    for cc in ("10.0", "10.3"):
        for key in n10[cc]:
            c = T.cells()[key]
            _, dt, D, H, N, _d = key.split("|")
            assert (
                c["fast"] in T.TRITON_ROWS + ("cueq",)
                and c["fast_order"][-1] == "cueq"
                and c["exact"] == "cueq"
                and c["stock_ms"]
            ), key
            f = T.select(cc, dt, int(D[1:]), int(H[1:]), int(N[3:]), word="fast", stack=K)
            assert f.row == c["fast"] and f.measured and T.INHERITED_CC not in f.reason, (key, f)
            b = T.select(cc, dt, int(D[1:]), int(H[1:]), int(N[3:]), word="big", stack=K)
            assert b.row == f.row, (key, b)
            e = T.select(
                cc,
                dt,
                int(D[1:]),
                int(H[1:]),
                int(N[3:]),
                word="exact",
                stack=K,
                exact_stack=f"{cc}|torch2.13.0+cu130|cueq0.11.1|{'B200' if cc == '10.0' else 'B300'}",
            )
            assert e.row == "cueq", (key, e)
        with pytest.raises(T.Refusal) as r:
            T.select(cc, "bf16", 32, 4, 1024, word="triattn_native@v11", stack=K)
        assert r.value.kind.startswith("cc "), r.value.kind
    dt_ = T.table()["words"]["exact_vouch"]["device_tags"]
    assert T.device_tag("9.0", "NVIDIA H100 80GB HBM3") == "" and T.device_tag("8.0", "NVIDIA A100-SXM4-80GB") == ""
    assert (
        T.device_tag("9.0", "NVIDIA H200") == "H200"
        and T.device_tag("8.0", "NVIDIA A100-SXM4-40GB") == "A100-40GB"
        and T.device_tag("9.0", "NVIDIA H100 PCIe") == "NVIDIA_H100_PCIe"
    )
    k9 = "9.0|bf16|D32|H4|N<=1200|fwd"
    c9 = T.cells()[k9]
    assert (
        c9["exact"] == "triattn_exact"
        and V9 + "|H200" in c9["vouched_on"]["exact_headsplit"]
        and any(v.endswith("|H200") for v in c9["vouched_on"]["triattn_exact"])
    )
    assert T.select("9.0", "bf16", 32, 4, 1024, word="exact", stack=K, exact_stack=V9).row == "triattn_exact"
    eh = T.select("9.0", "bf16", 32, 4, 1024, word="exact", stack=K, exact_stack=V9 + "|H200")
    assert eh.row == "triattn_exact", eh
    assert (
        T.select("9.0", "bf16", 32, 4, 1024, word="exact", stack=K, exact_stack=V9 + "|NVIDIA_H100_PCIe").row == "cueq"
    )
    assert (
        T.select("9.0", "bf16", 32, 4, 1024, word="exact_headsplit", stack=K, exact_stack=V9 + "|H200").row
        == "exact_headsplit"
    )
    k8 = "8.0|bf16|D32|H4|N<=2048|fwd"
    c8 = T.cells()[k8]
    assert (
        c8["exact"] == "triattn_exact"
        and V8 + "|A100-40GB" in c8["vouched_on"]["exact_headsplit"]
        and not any("A100-40GB" in v for v in c8["vouched_on"]["triattn_exact"])
    )
    assert T.select("8.0", "bf16", 32, 4, 2048, word="exact", exact_stack=V8 + "|A100-40GB").row == "cueq"
    assert (
        T.select("8.0", "bf16", 32, 4, 2048, word="exact_headsplit", exact_stack=V8 + "|A100-40GB").row
        == "exact_headsplit"
    )
    assert T.select("8.0", "bf16", 32, 4, 2048, word="exact", exact_stack=V8 + "|SomeOtherPart").row == "cueq"


def test_cc_10_0_verdict_by_stock_library_version():
    T.select_cache_clear()
    c = T.cells()["10.0|bf16|D32|H4|N<=1200|fwd"]
    assert (
        set(c["fast_by_lib"]) == {"cueq0.11.1", "cueq0.10.0"}
        and c["fast_by_lib"]["cueq0.10.0"]["fast"] == "cueq"
        and c["fast_by_lib"]["cueq0.11.1"]["fast"] in T.TRITON_ROWS
    )
    assert len(c["stock_ms"]) == 2 and c["fast"] == c["fast_by_lib"]["cueq0.11.1"]["fast"]
    for n in (800, 1200, 1536, 2048):
        assert T.select("10.0", "bf16", 32, 4, n, word="fast", lib="cueq0.10.0").row == "cueq"
        assert T.select("10.0", "bf16", 32, 4, n, word="big", lib="cueq0.10.0").row == "cueq"
        assert T.select("10.0", "bf16", 32, 4, n, word="fast", lib="cueq0.11.1").row in T.TRITON_ROWS
        assert T.select("10.0", "bf16", 32, 4, n, word="fast").row in T.TRITON_ROWS
        assert T.select("10.0", "bf16", 16, 4, n, word="fast", lib="cueq0.10.0").row == "cueq"
    b = T.select("10.0", "bf16", 32, 4, 256, word="fast")
    assert b.cell == "10.0|bf16|D32|H4|N<=256|fwd" and b.row == "cueq" and b.measured
    assert (
        T.select("10.0", "bf16", 32, 4, 480, word="fast", lib="cueq0.10.0").row
        == T.cells()["10.0|bf16|D32|H4|N<=511|fwd"]["fast_by_lib"]["cueq0.10.0"]["fast"]
    )
    assert T.select("10.3", "bf16", 32, 4, 1200, word="fast", lib="cueq0.10.0").row in T.TRITON_ROWS
    assert T.stock_lib_key() is None or T.stock_lib_key().startswith("cueq")
