"""Tests for the A100 (sm_80) entries in the kernel config tables."""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = os.path.join(os.path.dirname(HERE), "opt_core", "kernels")
SM80_SMEM = 163 * 1024  # A100 opt-in dynamic shared memory per block.


def test_flash_triattn_cc_triton_rows():
    """Check the per-compute-capability Triton configs in flash_triattn.py.

    The 8.0|2.3 entry uses single-stage configs because Triton 2.3 can abort on sm_80 with
    num_stages >= 2.
    """
    import ast

    src = open(os.path.join(KERNELS, "flash_triattn.py")).read()
    mod = ast.parse(src)

    def _table(name):
        node = next(n for n in mod.body if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == name)
        return node.value

    safe = _table("_SAFE_SINGLE_STAGE")
    bycc = _table("_CONFIG_TABLE_BY_CC")
    keys = [k.value for k in bycc.keys]
    assert keys == ["8.0|*", "8.0|2.3", "10.0|*", "10.3|*"], keys
    assert not any(k.startswith("9.0") for k in keys)
    for row in bycc.values[2:]:
        assert [k.value for k in row.keys] == ["16bit", "fp32"] and all(
            [k.value for k in sub.keys] == [32, 16] for sub in row.values
        )
        cfg = {kw.arg: kw.value.value for kw in row.values[0].values[0].elts[0].elts[1].keywords}
        assert cfg == {"BLOCK_M": 128, "BLOCK_N": 32, "ROWS": 2, "num_warps": 4, "num_stages": 3, "ORDER": 0}, cfg
    assert getattr(bycc.values[1], "id", None) == "_SAFE_SINGLE_STAGE"
    for cls_node, dmap in zip(safe.keys, safe.values):
        assert cls_node.value in ("16bit", "fp32")
        assert sorted(k.value for k in dmap.keys) == [16, 32, 64, 128]
        for lst in dmap.values:
            (tup,) = lst.elts
            cfg = {kw.arg: kw.value.value for kw in tup.elts[1].keywords}
            assert cfg["num_stages"] == 1 and set(cfg) == {
                "BLOCK_M",
                "BLOCK_N",
                "ROWS",
                "num_warps",
                "num_stages",
                "ORDER",
            }, cfg
    wild = bycc.values[0]
    assert [k.value for k in wild.keys] == ["16bit"] and sorted(k.value for k in wild.values[0].keys) == [16, 32]
    stages = {
        k.value: {kw.arg: kw.value.value for kw in lst.elts[0].elts[1].keywords}["num_stages"]
        for k, lst in zip(wild.values[0].keys, wild.values[0].values)
    }
    assert stages == {32: 3, 16: 2}
    assert (
        "pick_config(D, SQ, SK, H, q.dtype, q.device)" in src
        and "def _launch_or_safe(" in src
        and "class BuildFailed(" in src
        and src.count("if is_oom(e):") == 2
    )


def test_fpf_transition_sm80_pinned_cells():
    import ast

    src = open(os.path.join(KERNELS, "fpf_transition", "transition.py")).read()
    node = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PINNED_CONFIGS"
    )
    table = {tuple(ast.literal_eval(k)): ast.literal_eval(v) for k, v in zip(node.value.keys, node.value.values)}
    assert {(256, 1024, "sm90"), (128, 512, "sm90"), (384, 1536, "sm90")} <= set(table)
    assert table[(128, 512, "sm80")] == {"BM": 64, "BH": 32, "num_warps": 4, "num_stages": 2, "IL": 1}
    assert (384, 1536, "sm80") not in table and (256, 1024, "sm80") not in table
    c = table[(128, 512, "sm80")]
    assert (
        c["BM"] * 128 * 2 + (2 * 128 * c["BH"] * 2 + c["BH"] * 128 * 2) * c["num_stages"] + c["BM"] * c["BH"] * 2
        <= SM80_SMEM
    )


def test_k2b_cells_sm80_entry_is_the_package_default_cell():
    tab = json.load(open(os.path.join(KERNELS, "fpf_triatt_k2b", "K2B_CELLS.json")))
    assert tab["by_cc"]["8.0"] == "sm80" and tab["by_cc"]["9.0"] == "sm90"
    assert tab.get("by_name", {}).get("A100") == "sm80"
    e80, e90 = tab["entries"]["sm80"], tab["entries"]["sm90"]
    assert e80["status"].startswith("verified:") and "A100" in e80["status"]
    assert e80["bf16"]["32"] == e90["bf16"]["32"]
    ((max_seq, cell),) = e80["bf16"]["32"]
    assert max_seq == 1 << 30 and cell == {
        "BLOCK_M": 64,
        "BLOCK_N": 32,
        "ROWS": 2,
        "num_warps": 4,
        "num_stages": 3,
        "ORDER": 0,
        "MAXNREG": 128,
    }


def test_lnl_fused_tiles_by_arch_8_0_row_covers_the_9_0_keys():
    tab = json.load(open(os.path.join(KERNELS, "lnl_fused.tiles_by_arch.json")))
    assert {"8.0", "9.0"} <= set(tab)
    for kern, keys90 in tab["9.0"].items():
        keys80 = tab["8.0"][kern]
        assert set(keys90) <= set(keys80), (kern, sorted(set(keys90) - set(keys80))[:3])
        for cfg in keys80.values():
            assert {"num_warps", "num_stages"} <= set(cfg) and set(cfg) <= {"BM", "BH", "num_warps", "num_stages"}, cfg
    src = open(os.path.join(KERNELS, "lnl_fused.py")).read()
    assert "PF_LNL_TILES" in src and "lnl_fused.tiles_by_arch.json" in src


def _module_tables(fname, names):
    """Return ({name: value}, source) for the named top-level literals in a kernel module."""
    import ast

    src = open(os.path.join(KERNELS, fname), encoding="utf-8").read()

    class _Fold(ast.NodeTransformer):
        def visit_BinOp(self, node):
            self.generic_visit(node)
            if (
                isinstance(node.op, ast.LShift)
                and isinstance(node.left, ast.Constant)
                and isinstance(node.right, ast.Constant)
            ):
                return ast.copy_location(ast.Constant(node.left.value << node.right.value), node)
            return node

    out = {}
    for node in ast.parse(src).body:
        target, value = None, None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target, value = node.target.id, node.value
        if target in names and value is not None:
            out[target] = ast.literal_eval(_Fold().visit(value))
    assert set(out) == set(names), (fname, sorted(set(names) - set(out)))
    return out, src


def _cc_keys_ok(table):
    assert "8.0|*" in table, sorted(table)
    for key in table:
        cc, _, mm = key.partition("|")
        assert cc == "8.0" and (mm == "*" or all(part.isdigit() for part in mm.split("."))), key


def _warps_pairs_ok(pairs, widest):
    assert isinstance(pairs, tuple) and pairs and all(isinstance(p, tuple) and len(p) == 2 for p in pairs), pairs
    blocks = [b for b, _ in pairs]
    assert blocks == sorted(blocks) and blocks[-1] >= widest, pairs
    assert all(w in (1, 2, 4, 8, 16) for _, w in pairs), pairs


def test_dtk_row_kernels_cc_rows():
    t, src = _module_tables("dtk_kernels.py", ("_ROW_WARPS", "_ROW_WARPS_BY_CC"))
    assert t["_ROW_WARPS"] == {
        "ln_modulate": ((1024, 4), (1 << 30, 8)),
        "swiglu": ((1 << 30, 4),),
        "gate_residual": ((1024, 4), (1 << 30, 8)),
    }
    _cc_keys_ok(t["_ROW_WARPS_BY_CC"])
    for key, row in t["_ROW_WARPS_BY_CC"].items():
        assert set(row) == {"ln_modulate", "swiglu", "gate_residual"}, (key, sorted(row))
        for pairs in row.values():
            _warps_pairs_ok(pairs, 1 << 20)
    for call in (
        'row_warps("ln_modulate", BC, x2.device)',
        'row_warps("swiglu", BH, ab.device)',
        'row_warps("gate_residual", BC, x.device)',
    ):
        assert call in src, call
    import re

    assert 'nw = row_warps("ln_modulate", BC, x2.device)' in src
    for kern, arg in (
        ("_ln_mod_kernel", "num_warps=nw)"),
        ("_swiglu_kernel", 'num_warps=row_warps("swiglu", BH, ab.device))'),
        ("_gate_res_kernel", 'num_warps=row_warps("gate_residual", BC, x.device))'),
    ):
        launch = src[src.index(kern + "[(") :]
        launch = launch[: launch.index(")\n") + 2]
        assert re.search(r"num_warps=\d", launch) is None and launch.rstrip().endswith(arg), (kern, launch[-120:])


def test_rfd_layernorm_cc_rows():
    t, src = _module_tables("rfd_layernorm.py", ("_SETTINGS", "_SETTINGS_BY_CC", "_MIN_NUMEL"))
    assert t["_SETTINGS"] == {"min_numel": 1 << 18, "warps": ((64, 1), (128, 2), (512, 4), (1024, 8))}
    assert t["_MIN_NUMEL"] is None
    _cc_keys_ok(t["_SETTINGS_BY_CC"])
    for key, row in t["_SETTINGS_BY_CC"].items():
        assert set(row) == {"min_numel", "warps"}, (key, sorted(row))
        assert isinstance(row["min_numel"], int) and 0 <= row["min_numel"] <= 1 << 24, (key, row["min_numel"])
        _warps_pairs_ok(row["warps"], 1024)  # Warps table must cover 1024-wide rows.
    assert "RFD_TRITON_LN_MIN_NUMEL" not in src and "os.environ.get('RFD_TRITON_LN'" in src
    assert "input.numel() < min_numel(input.device)" in src and "nw = num_warps(BLOCK, input.device)" in src


def test_gather_attn_cc_rows():
    t, src = _module_tables("gather_attn.py", ("CELLS", "CONFIGS", "ROWS_BY_CC", "KERNEL_VERSION"))
    assert t["CELLS"] == {(32, 128, "bfloat16"): "certified", (48, 32, "bfloat16"): "certified"}
    assert t["CONFIGS"] == {32: (8, 16, 4), 64: (4, 16, 4), 128: (4, 16, 4)}
    assert t["KERNEL_VERSION"] == "gather_attn/1.0"
    _cc_keys_ok(t["ROWS_BY_CC"])
    for key, row in t["ROWS_BY_CC"].items():
        assert set(row) == {"cells", "configs"} and row["cells"] and row["configs"], (key, sorted(row))
        for (dh, k, dtype), status in row["cells"].items():
            assert (
                1 <= dh <= 128 and k >= 1 and dtype in ("bfloat16", "float16") and status in ("certified", "candidate")
            ), (key, dh, k, dtype, status)
        assert set(row["configs"]) <= {32, 64, 128}, (key, sorted(row["configs"]))
        for cls, (kc, bq, nw) in row["configs"].items():
            assert kc >= 1 and kc & (kc - 1) == 0 and bq >= 16 and bq & (bq - 1) == 0 and nw in (1, 2, 4, 8), (
                key,
                cls,
                (kc, bq, nw),
            )
        for dh, k, _dtype in row["cells"]:
            assert (32 if dh <= 32 else 64 if dh <= 64 else 128) in row["configs"], (key, dh)
    assert t["ROWS_BY_CC"]["8.0|*"]["configs"] == t["CONFIGS"]
    assert (
        'cell_status(dh, idx.shape[2], v.dtype, q.device)' in src and "KC, BQ, NW = launch_config(dh, q.device)" in src
    )
    assert "KC, BQ, NW = CONFIGS[" not in src
