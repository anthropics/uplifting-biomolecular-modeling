"""Tests for the mode table and its agreement with hoist.py and run.sh."""

import os
import re

import pytest

from pxdesign_opt import modes, registry
from pxdesign_opt.modes import DEFAULT_MODE, FAST_MODE, KIT_MODES, MODES, kit_switch_defaults, lever_table, resolve


def test_modes_and_default():
    assert MODES == ("off", "exact", "fast", "big")
    assert FAST_MODE == "fast"
    assert DEFAULT_MODE == FAST_MODE == "fast"
    assert set(KIT_MODES) == set(MODES) and tuple(modes.TABLE.modes) == MODES
    assert KIT_MODES["off"].levers == () and KIT_MODES["off"].env == {}
    assert KIT_MODES["exact"].tier == "1" and KIT_MODES["exact"].package_levers == ()
    big = KIT_MODES["big"]
    assert (
        big.tier == "2"
        and big.levers == KIT_MODES["exact"].levers
        and big.env
        == dict(KIT_MODES["exact"].env, PXD_HOIST_MODE=modes.ROWS_VALUE)
        == dict(KIT_MODES["exact"].env, PXD_HOIST_MODE="rows")
    )
    assert big.package_levers == (
        "featdiet",
        "padmask",
        "rowpipe",
        "tf32",
        "sdedup",
    ) == modes.BIG_LEVERS == modes.SIZE_LEVERS + ("tf32", "sdedup") and tuple(registry.PACKAGE_LEVERS) == (
        "featdiet",
        "padmask",
        "rowpipe",
        "tf32",
        "sdedup",
    )
    assert all(lv.switch == "package_levers" for lv in registry.PACKAGE_LEVERS.values()) and [
        lv.tier for lv in registry.PACKAGE_LEVERS.values()
    ] == ["1", "1", "2", "2", "2"]
    assert (
        "lower memory use for larger inputs" in big.promise
        and "differs numerically from the original PXDesign" in big.promise
    )
    fast = KIT_MODES["fast"]
    assert fast.tier == "2" and fast.levers == KIT_MODES["exact"].levers and fast.env == big.env
    assert fast.package_levers == ("featdiet", "padmask", "tf32", "sdedup") == modes.FAST_LEVERS
    assert (
        "output that differs numerically" in fast.promise
        and "differs numerically from the original PXDesign" in fast.promise
        and "faster inference" in fast.promise
        and "(the default)" in fast.promise
        and DEFAULT_MODE == "fast"
    )


ROWS_SENTENCE = "unknown mode 'rows'; expected one of off|exact|fast|big"


def test_a_lever_value_is_not_a_mode():
    """Check that `rows`, a PXD_HOIST_MODE value, is rejected as a mode."""
    assert modes.unknown_message("rows") == ROWS_SENTENCE
    assert modes.unknown_message("turbo") == "unknown mode 'turbo'; expected one of off|exact|fast|big"
    for call in (modes.check_mode, resolve):
        with pytest.raises(ValueError) as e:
            call("rows")
        assert str(e.value) == ROWS_SENTENCE, (call, str(e.value))
    assert (
        resolve("big").package_levers == ("featdiet", "padmask", "rowpipe", "tf32", "sdedup")
        and resolve("big").env["PXD_HOIST_MODE"] == "rows"
    )
    assert (
        resolve("fast").package_levers == ("featdiet", "padmask", "tf32", "sdedup")
        and resolve("fast").env["PXD_HOIST_MODE"] == "rows"
        and modes.check_mode("Fast") == "fast"
    )
    with pytest.raises(ValueError) as e:
        modes.check_mode("Turbo")
    assert str(e.value) == "unknown mode 'Turbo'; expected one of off|exact|fast|big"
    with pytest.raises(ValueError) as e:
        modes.check_mode(None)
    assert str(e.value) == "unknown mode None; expected one of off|exact|fast|big"
    assert [r["mode"] for r in modes.mode_table()] == list(KIT_MODES) and all(
        "composition" not in r for r in modes.mode_table()
    )


def test_run_sh_refusal_carries_the_tables_bytes(tree):
    """Check that run.sh, which cannot import modes.py, accepts exactly MODES."""
    src = open(os.path.join(tree, "run.sh"), encoding="utf-8").read()
    assert f'case "$MODE" in {"|".join(MODES)}) ;;' in src
    assert f'*) echo "[pxdesign-opt] unknown --mode $MODE (modes: {"|".join(MODES)})" >&2; exit 2 ;;' in src


def test_exact_env_is_the_registry_defaults_one_copy():
    assert KIT_MODES["exact"].env == {k: registry.KIT_SWITCHES[k][0] for k in modes.EXACT_SWITCHES}
    assert KIT_MODES["exact"].env == {"PXD_HOIST": "1", "PXD_HOIST_MODE": "shape", "PXD_HOIST_MASK": "1"}


def test_jit_cache_key_shape():
    from pxdesign_opt.modes import jit_cache_key

    assert jit_cache_key("2.3.1+cu121", cc="9.0") == "torch2.3.1-cu121-sm90"
    assert jit_cache_key("2.3.1+cu121", cuda="121", cc="9.0") == "torch2.3.1-cu121-sm90"
    assert jit_cache_key("2.7.1+cu128", cc="9.0") == "torch2.7.1-cu128-sm90"
    assert jit_cache_key("2.3.1", cuda="121", cc="unknown") == "torch2.3.1-cu121-smunknown"


def test_exact_is_the_kit_default_line(tree):
    defaults = kit_switch_defaults(os.path.join(tree, registry.KIT_RELPATH))
    assert defaults, "no os.environ.get literals found in hoist.py"
    for k, v in KIT_MODES["exact"].env.items():
        assert defaults.get(k) == v, (k, v, defaults.get(k))
    for k, (v, where, _) in registry.KIT_SWITCHES.items():
        assert defaults.get(k) == v, (k, v, defaults.get(k), where)
    assert set(KIT_MODES["exact"].env) == {"PXD_HOIST", "PXD_HOIST_MODE", "PXD_HOIST_MASK"}


def test_levers_tier1_forward_and_switches():
    assert tuple(registry.LEVERS) == ("h1", "h2", "h3", "h4", "h5")
    for lv in registry.LEVERS.values():
        assert lv.cls == "forward" and lv.tier == "1"
        assert lv.switch in registry.KIT_SWITCHES
        assert re.search(r"hoist\.py", lv.code)
    assert KIT_MODES["exact"].levers == tuple(registry.LEVERS)
    rows = lever_table()
    assert [r["lever"] for r in rows] == list(registry.LEVERS) + list(registry.PACKAGE_LEVERS)


def test_resolve_drops_caller_switches(monkeypatch):
    monkeypatch.setenv("PXD_HOIST_MODE", "rows")
    res = resolve("exact")
    assert res.env["PXD_HOIST_MODE"] == "shape"
    assert set(res.dropped) == {"PXD_HOIST_MODE"}
    assert res.levers_planned == ["h1", "h2", "h3", "h4", "h5"]
    off = resolve("off")
    assert off.is_stock and off.env == {} and off.levers_planned == []


def test_unknown_mode_and_variant_refused():
    import pytest

    with pytest.raises(ValueError):
        resolve("turbo")
    with pytest.raises(ValueError):
        modes.check_mode("exact+fast")
    with pytest.raises(ValueError):
        modes.check_mode("tf32")
    with pytest.raises(ValueError):
        modes.check_mode("rows")


def test_the_rows_switch_is_wired_by_big(tree):
    assert KIT_MODES["big"].env["PXD_HOIST_MODE"] == "rows" and KIT_MODES["fast"].env["PXD_HOIST_MODE"] == "rows"
    assert "tf32" in registry.PACKAGE_LEVERS


def test_table_lives_in_modes_only(tree):
    pkg = os.path.join(tree, "opt", "pxdesign_opt")
    for fn in os.listdir(pkg):
        if fn.endswith(".py") and fn not in ("modes.py", "registry.py"):
            src = open(os.path.join(pkg, fn), encoding="utf-8").read()
            assert "KIT_MODES = " not in src and '"PXD_HOIST_MODE": "shape"' not in src, fn
    for fn in os.listdir(os.path.join(tree, "configs")):
        src = open(os.path.join(tree, "configs", fn), encoding="utf-8").read()
        for line in src.splitlines():
            if line.startswith("export"):
                assert not re.search(r"\bPXD_|\bPXDESIGN_OPT\b|PXDESIGN_HOIST", line.split("#")[0]), (fn, line)
