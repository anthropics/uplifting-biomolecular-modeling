"""Tests for the mode table and resolver in modes.py."""

import os
import re

import pytest

from openfold3_ob0_opt import modes, registry
from openfold3_ob0_opt.tests import _stubs

HOME = _stubs.tree_home()


def test_mode_table_shape():
    assert modes.MODES == ("off", "exact", "fast", "big")
    # One GPU selects `resident`, more than one selects `tp`.
    assert modes.BIG_LINES == ("resident", "tp") and modes.BIG_RESIDENT == "resident"
    assert (
        modes.LINE_PARAMS[("big", "tp")].values == ("2", "4", "8")
        and modes.LINE_PARAMS[("big", "tp")].env == "OPENFOLD3_OB0_OPT_N_GPU"
    )
    assert modes.DEFAULT_MODE == "fast"
    EXL = modes.EXACT_LINE
    assert EXL == "cueq" and modes.line_for("exact") == EXL
    assert (
        ("exact", EXL) not in modes.LINE_TIER
        and modes.tier("exact", EXL) == "exact"
        and modes.tier("fast") == "tolerance"
    )
    assert modes.graphed("exact", EXL) and modes.graphed("fast")
    assert set(modes.LINES) == {("exact", EXL), ("fast", None), ("off", None)} | {("big", b) for b in modes.BIG_LINES}
    assert set(modes.KITS) == set(modes.HOOK_DIR) == {"fast_inference", "trunk_kernels", "offload"}
    assert set(modes.PORTS) == {"offload"}
    assert modes.ERRATA == {}
    for rel in (modes.STOCK_YAML, modes.STOCK_DET_YAML, modes.SHIPPED_YAML, modes.KERNELS_OFF_YAML):
        assert os.path.isfile(os.path.join(HOME, rel)), rel
    assert modes.STOCK_DET_YAML == modes.STOCK_YAML != modes.SHIPPED_YAML
    assert (
        modes.LINES[("big", "tp")].runner_yaml
        == modes.LINES[("big", "resident")].runner_yaml
        == modes.BIG_BF16_C16_YAML
    )
    assert os.path.isfile(os.path.join(HOME, modes.BIG_BF16_C16_YAML))
    assert modes.LINES[("fast", None)].runner_yaml == modes.STOCK_YAML and modes.CUEQ_CAPTURES is True
    assert ("use_cueq_triangle_kernels" in modes.CAPTURE_SAFE_KERNEL_FLAGS) == bool(modes.CUEQ_CAPTURES)
    assert modes.LINES[("off", None)].env == {} and modes.LINES[("off", None)].hooks == ()


def test_no_tolerance_lever_in_exact():
    for key, ln in modes.LINES.items():
        tiers = {registry.LEVERS[n].tier for n in ln.levers}
        if key[0] == "exact":
            assert tiers <= {registry.EXACT}, key
            assert not any(k in ln.env for k in ("OF3T_TRIMUL", "OF3T_TRIATT", "OF3T_FLASH_IP")), key
        if key[0] == "fast":
            assert registry.TOLERANCE in tiers
        if key[0] == "big":
            assert modes.tier(*key) in ("exact", "tolerance", "pending"), key
            if modes.tier(*key) == "exact":
                assert tiers <= {registry.EXACT}, key
            assert not any(k in ln.env for k in ("OF3_CUDA_GRAPHS", "OF3T_TRIMUL")), key
            if "offload" in ln.hooks:
                assert ln.env["OF3O_PIN_POLICY"] == "census", key
                assert (
                    ln.env["OF3O_CONF_MODE"] == "chunked"
                    and ln.env["OF3O_CONF_TM_BACKEND"] == "blockreduce"
                    and "conf_chunked" in ln.levers
                ), key
            if key == ("big", "resident"):
                assert (
                    ln.hooks == ("confhead", "offload", "cells", "trunk_kernels", "fast_inference")
                    and ln.env["OPENFOLD3_OB0_OPT_CONFHEAD"] == "1"
                    and "confhead" in ln.levers
                    and ln.env["OF3O_LAYER"] == "1"
                ), key
                # On one GPU, big mode omits only the fast-mode optimizations that cost memory.
                fast = modes.LINES[("fast", None)]
                assert {l for l in fast.levers if l not in ln.levers} == {
                    "cuda_graphs",
                    "graphs_strict",
                    "paircache",
                    "dit_glue",
                    "atom_hoist",
                    "castcache",
                    "trunk_graph",
                }, key
                assert all(
                    ln.env[k] == v
                    for k, v in fast.env.items()
                    if k in ln.env
                    and k
                    not in (
                        "OPENFOLD3_OB0_OPT_TRIMUL_TIER",
                        "OPENFOLD3_OB0_OPT_PAIR_CORE",
                        "OPENFOLD3_OB0_OPT_LN_TIER",
                        modes.APB_WORD_ENVS[0],
                    )
                ), key
                assert (
                    ln.env.get("OPENFOLD3_OB0_OPT_TRIMUL_TIER") == "big"
                    and fast.env.get("OPENFOLD3_OB0_OPT_TRIMUL_TIER") == "fast"
                ), key
                assert (
                    ln.env["OPENFOLD3_OB0_OPT_PAIR_CORE"] == "provider:big"
                    and fast.env["OPENFOLD3_OB0_OPT_PAIR_CORE"] == "provider"
                ), key
                assert ln.env["OPENFOLD3_OB0_OPT_PAIR"] == fast.env["OPENFOLD3_OB0_OPT_PAIR"], key
                assert {"OF3_CUDA_GRAPHS", "OF3_GRAPHS_STRICT", "OF3T_PAIRCACHE"} <= set(
                    ln.unset
                ) and ln.kit_levers is None, key
            if key == ("big", "tp"):
                assert "OF3T_TRIATT" not in ln.env, key
                assert ln.env["OF3TP_TRIMUL_SUB"] == "128" and not any(k.startswith("OF3O_") for k in ln.env), key


def test_resolver_exports_and_conflicts():
    EXL = modes.EXACT_LINE
    r = modes.resolve("fast", HOME, environ={})
    fast = modes.LINES[("fast", None)]
    assert (
        r.exports[modes.KIT_LEVERS_ENV]
        == modes.hook_dir(HOME, "fast_inference", line=fast)
        == os.path.join(HOME, modes.KITS["fast_inference"], modes.HOOK_DIR["fast_inference"])
    )
    assert (
        r.entry_hook
        == os.path.join(modes.hook_dir(HOME, "cells", line=fast), "sitecustomize.py")
        == os.path.join(HOME, modes.CELLS_HOOK_DIR, "sitecustomize.py")
    )
    assert (
        r.exports[modes.PAIRFUSED_CHAIN_ENV]
        == modes.hook_dir(HOME, "trunk_kernels", line=fast)
        == os.path.join(HOME, modes.KITS["trunk_kernels"], modes.HOOK_DIR["trunk_kernels"])
    )
    assert modes.hook_spellings(r) == ["opt/openfold3_ob0_opt/hooks/cells", "of3t_hook", "of3_levers"]
    r = modes.resolve("exact", HOME, environ={})
    assert r.exports[modes.KIT_LEVERS_ENV] == modes.hook_dir(HOME, "fast_inference")
    assert [os.path.basename(d) for d in r.hook_dirs] == ["cells", "of3t_hook", "of3_levers"] and r.exports[
        "OPENFOLD3_OB0_OPT_ATOM_HOIST"
    ] == "1"
    assert r.line == EXL
    r = modes.resolve("fast", HOME, environ={"OF3T_TRIATT": "stock"})
    assert r.conflicts and "OF3T_TRIATT" in r.conflicts[0]
    r = modes.resolve("exact", HOME, environ={"OF3T_TRIMUL": "cueq"})
    assert r.conflicts and "requires it to be unset" in r.conflicts[0]
    with pytest.raises(ValueError):
        modes.resolve("faster", HOME)
    assert modes.describe_line(modes.resolve("off", HOME, environ={})) == "off"
    for mode, line in modes.LINES:
        environ = (
            {"OF3TP_RANK": "0", "OF3TP_WORLD": "2", "OPENFOLD3_OB0_OPT_N_GPU": "2"} if line in modes.TP_LINES else {}
        )
        res = modes.resolve(mode, HOME, environ=environ, n_gpu=2 if line in modes.TP_LINES else None)
        spelled = modes.describe_line(res)
        kv = spelled.split(" @ ")[0]
        assert "/" not in kv and not any(k + "=" in kv for k in modes.KIT_LEVERS_ENVS), (mode, line, spelled)
    fast = modes.describe_line(modes.resolve("fast", HOME, environ={}))
    assert "OPENFOLD3_OB0_OPT_PAIR_CHAIN" not in fast and fast.split(" @ ")[1].startswith(
        "opt/openfold3_ob0_opt/hooks/cells(cells)>"
    )


def test_graphed_follows_the_line_switches():
    assert (
        modes.graphed("fast")
        and modes.graphed("exact", modes.EXACT_LINE)
        and "OF3_CUDA_GRAPHS" not in modes.LINES[("exact", modes.EXACT_LINE)].unset
    )
    assert not modes.graphed("off")
    for ln in modes.BIG_LINES:
        assert not modes.graphed("big", ln), ln
        assert "OF3_GRAPHS_STRICT" in modes.LINES[("big", ln)].unset, ln


def test_big_compositions_declare_no_late_rebinding_of_the_sampler():
    for ln in modes.BIG_LINES:
        line = modes.LINES[("big", ln)]
        assert {"OF3_CUDA_GRAPHS", "OF3_GRAPHS_STRICT"} <= set(line.unset), ln
        assert "OF3_CUDA_GRAPHS" not in line.env, ln


def test_the_tp_parameter_slot_is_spelled():
    p = modes.LINE_PARAMS[("big", "tp")]
    assert (p.name, p.flag, p.env, p.values, p.default) == (
        "n_gpu",
        "--n_gpu",
        "OPENFOLD3_OB0_OPT_N_GPU",
        ("2", "4", "8"),
        "1",
    )
    assert (
        "tp" in modes.BIG_LINES
        and modes.line_for("big", n_gpu="2") == "tp"
        and modes.line_for("big") == modes.BIG_RESIDENT
    )


def test_every_switch_is_read_by_a_carried_hook():
    HOME = _stubs.tree_home()
    reads = {}
    for kit in list(modes.KITS) + list(modes.PACKAGE_HOOKS):
        text = ""
        if kit in modes.PACKAGE_HOOKS:
            mod = os.path.join(HOME, "opt", "openfold3_ob0_opt", kit)
            for py in (
                [mod + ".py"]
                if os.path.isfile(mod + ".py")
                else [os.path.join(r, f) for r, _, fs in os.walk(mod) for f in fs if f.endswith(".py")]
            ):
                text += open(py, encoding="utf-8").read()
        for root, _, files in os.walk(
            os.path.join(HOME, modes.KITS[kit]) if kit in modes.KITS else modes.hook_dir(HOME, kit)
        ):
            for f in files:
                if f.endswith(".py"):
                    with open(os.path.join(root, f), encoding="utf-8", errors="replace") as fh:
                        text += fh.read()
        reads[kit] = set(
            re.findall(r'\b((?:OF3|OF3T|OF3O|OF3TP|CUBLAS|PYTORCH_CUDA|OPENFOLD3_OB0_OPT)_[A-Z0-9_]+)\b', text)
        )
        assert os.path.isfile(os.path.join(modes.hook_dir(HOME, kit), modes.HOOK_FILE)), kit
    runtime_reads = {"PYTORCH_CUDA_ALLOC_CONF"}  # Read by torch itself.
    from openfold3_ob0_opt import stack

    text = ""  # The package installs these modules in every active process, so variables they read need no hook.
    for name in stack.ACTIVATION_MODULES:
        text += open(os.path.join(HOME, "opt", "openfold3_ob0_opt", name + ".py"), encoding="utf-8").read()
    reads[stack.PACKAGE] = set(
        re.findall(r'\b((?:OF3|OF3T|OF3O|OF3TP|CUBLAS|PYTORCH_CUDA|OPENFOLD3_OB0_OPT)_[A-Z0-9_]+)\b', text)
    )
    for key, ln in modes.LINES.items():
        kits = set(ln.hooks) | ({ln.kit_levers} if ln.kit_levers else set()) | {stack.PACKAGE}
        union = set().union(*(reads[k] for k in kits)) if kits else set()
        for k in ln.env:
            assert k in union or k in runtime_reads, (key, k)
    for name, lv in registry.LEVERS.items():
        for k in lv.env_keys:
            assert k in reads[lv.kit], (name, k)


def test_offload_unit_switches_are_read_by_the_hook():
    HOME = _stubs.tree_home()
    src = open(
        os.path.join(HOME, modes.KITS["offload"], modes.HOOK_DIR["offload"], "of3_offload.py"), encoding="utf-8"
    ).read()
    for k in modes.OFFLOAD_UNIT_SWITCHES:
        assert f'env_int("{k}", 1)' in src, k


def test_exact_line_is_the_trunk_kernels_exact_levers_on_the_stock_configuration():
    from openfold3_ob0_opt import cli

    ln = modes.LINES[("exact", modes.EXACT_LINE)]
    assert dict(ln.env) == {
        "OF3_FAST_INIT": "1",
        "OF3T_TEMPL_DISTINCT": "1",
        "OF3T_PAIRCACHE": "1",
        "OF3_CUDA_GRAPHS": "1",
        "OF3_GRAPHS_STRICT": "1",
        modes.ENV_CONF_DTYPE: "fp32",
        modes.ENV_Z_DTYPE: "fp32",
        "OPENFOLD3_OB0_OPT_ATOM_HOIST": "1",
        "OPENFOLD3_OB0_OPT_CASTCACHE": "1",
        "OPENFOLD3_OB0_OPT_EXACTLN": "1",
        "OPENFOLD3_OB0_OPT_APB_HOIST": "1",
        "OPENFOLD3_OB0_OPT_POST_RELEASE": "1",
        "OPENFOLD3_OB0_OPT_FASTJSON": "1",
        "OPENFOLD3_OB0_OPT_POSTFWD_MEM": "1",
        "OPENFOLD3_OB0_OPT_LOADER_WORKERS": "1",
        "OPENFOLD3_OB0_OPT_WRITER_OVERLAP": "1",
        "OPENFOLD3_OB0_OPT_HOSTFEAT": "1",
        "OPENFOLD3_OB0_OPT_CKPT_MMAP": "1",
        "OPENFOLD3_OB0_OPT_TRIATT_EXACT": "1",
        "OPENFOLD3_OB0_OPT_TRIMUL_EXACT": "1",
        "OPENFOLD3_OB0_OPT_TRANSITION_EXACT": "1",
    }
    assert ln.levers == (
        "fast_init", "cuda_graphs", "graphs_strict", "templ_distinct", "paircache", "atom_hoist", "castcache",
        "exactln", "apb_hoist", "triatt_exact", "trimul_exact", "transition_exact", "post_release", "postfwd_mem",
        "loader_workers", "fastjson", "writer_overlap", "hostfeat", "ckpt_mmap",
    )
    assert (
        ln.hooks == ("cells", "trunk_kernels", "fast_inference")
        and ln.kit_levers == "fast_inference"
        and ln.runner_yaml is None
    )
    assert {"OF3T_TRIATT", "OF3T_TRIMUL", "OF3T_APB"} <= set(ln.unset) and "OF3_CUDA_GRAPHS" not in ln.unset
    assert (
        cli.kernel_policy("exact") == modes.STOCK_YAML
        and cli.kernel_policy("exact", 1) == modes.STOCK_DET_YAML
        and cli.kernel_policy("off") == modes.STOCK_YAML
    )
    assert cli.kernel_policy("fast") is None and cli.kernel_policy("big") is None


def test_a_preset_addon_variable_the_line_does_not_set_is_refused_by_name():
    for env in (
        {"OF3T_TRIAT": "flash"},
        {"OF3T_PAIRCACHE_SCOPE": "cond"},
        {"OF3O_CPU_THREADS": "8"},
        {"OF3_GRAPHS_MAX_GEN": "2"},
    ):
        r = modes.resolve("fast", HOME, environ=env, n_tokens=612)
        ((k, v),) = env.items()
        assert any(
            c.startswith(f"{k}={v!r} is set in the environment but is not used by fast mode") for c in r.conflicts
        ), (env, r.conflicts)
        assert not r.notes, r.notes
    r = modes.resolve("exact", HOME, environ={"OF3T_UNKNOWN": "8"}, n_tokens=612)
    assert r.conflicts == [
        (
            f"OF3T_UNKNOWN='8' is set in the environment but is not used by exact/{modes.EXACT_LINE} mode. Unset it, "
            "since each mode sets its own variables"
        )
    ], r.conflicts
    # An empty value counts as unset.
    assert modes.resolve("fast", HOME, environ={"OF3T_TRIAT": ""}, n_tokens=612).conflicts == []
    assert modes.resolve("exact", HOME, environ={"OF3_DETERMINISTIC": "1"}, n_tokens=612).conflicts == []
    assert modes.resolve("off", HOME, environ={"OF3T_UNKNOWN": "8"}).conflicts == []
    from openfold3_ob0_opt.tp_rowpair import env as tpenv

    rank = {"OF3TP_RANK": "0", "OF3TP_WORLD": "2", "OPENFOLD3_OB0_OPT_N_GPU": "2"}
    base = modes.resolve("big", HOME, environ=rank, n_tokens=2565, n_gpu="2")
    assert base.line in modes.TP_LINES and base.conflicts == [], base.conflicts
    budget = next(k for k in tpenv.ENV_MAP if k.endswith("_GB") and k not in base.exports)
    assert modes.resolve("big", HOME, environ={**rank, budget: "20"}, n_tokens=2565, n_gpu="2").conflicts == [], budget
    r = modes.resolve("big", HOME, environ={**rank, "OF3T_PAIRCACHE_SCOPE": "cond"}, n_tokens=2565, n_gpu="2")
    assert any("OF3T_PAIRCACHE_SCOPE='cond' is set in the environment" in c for c in r.conflicts), r.conflicts
    r = modes.resolve("big", HOME, environ={budget: "20"}, n_tokens=2565)
    assert r.conflicts == [
        (
            f"{budget}='20' is set in the environment but is not used by big/{modes.BIG_RESIDENT} mode. Unset it, "
            "since each mode sets its own variables"
        )
    ], r.conflicts
