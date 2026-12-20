"""Check source strings and formats that other code relies on."""

import os
import re

from af3_torch_opt import report

HERE = os.path.dirname(os.path.abspath(__file__))
OPT = os.path.dirname(os.path.dirname(HERE))
HOME = os.path.dirname(OPT)


def _read(*rel):
    with open(os.path.join(HOME, *rel), encoding="utf-8") as f:
        return f.read()


def test_arch_fields_from_the_census():
    assert report.arch_fields(None) == {}
    assert report.arch_fields({"arch": "not-a-dict"}) == {}
    tuned = {"arch": {"cc": "10.0", "notices": []}}
    assert report.arch_fields(tuned) == {"arch": "10.0", "cells": "tuned"}
    builtin = {"arch": {"cc": "9.0", "notices": ["flash_triattn: FALLBACK CONFIG (no tuned cell for cc 9.0)"]}}
    assert report.arch_fields(builtin) == {"arch": "9.0", "cells": "builtin"}
    text = report.kernels_line(
        {
            "fpf_trimul_v4": {
                "imported_from": "/c/k/fpf_trimul_v4/__init__.py",
                "core_copy": "/c/k",
                "version": "4.1.0",
                "ok": True,
            }
        },
        ["fpf_trimul_v4"],
        builtin,
    )
    assert text.endswith("arch=9.0 cells=builtin"), text
    assert " ok=1 " in text


def test_pin_table_is_bare():
    text = _read("opt", "pyproject.toml")
    i = text.index("[tool.opt_core]")
    block = text[i:].split("\n\n")[0].splitlines()
    assert block[0] == "[tool.opt_core]"
    keys = []
    for line in block[1:]:
        assert "#" not in line, line
        k, _, v = line.partition(" = ")
        assert v.startswith('"') and v.endswith('"'), line
        keys.append(k)
    assert keys == ["path", "version"], keys
    assert re.search(r'^requires = \["setuptools>=64", "wheel"\]$', text, re.M)


def test_triattn_served_dtype_fallback_is_unexpected():
    """Check that a fallback for missing bf16 autocast counts as unexpected."""
    import os, re
    from af3_torch_opt import registry, stack

    for lever in ("triattn", "trimul"):
        assert "fallback:no-bf16-autocast" not in registry.EXPECTED_FALLBACKS.get(lever, ()), lever
        exp, unexp = registry.fallback_split({lever: {"fallback:no-bf16-autocast": 1}})
        assert exp == {} and unexp == {lever: {"fallback:no-bf16-autocast": 1}}, (exp, unexp)
    exp, unexp = registry.fallback_split({"triattn": {"kernel_error:RuntimeError": 1}, "trimul": {"fallback:c=64": 40}})
    assert exp == {"trimul": {"fallback:c=64": 40}} and unexp == {"triattn": {"kernel_error:RuntimeError": 1}}, (
        exp,
        unexp,
    )
    assert registry.EXPECTED_FALLBACKS == {
        "trimul": ("fallback:c=64", "fallback:N<{lt}", "fallback:stock_row:{row}"),
        "tmpl_trimul": ("fallback:stock_row:{row}",),
        "triattn": ("fallback:N<{lt}", "fallback:refused:{row}:stock_row"),
        "transition": (
            "fallback:c=384,stock-row",
            "fallback:c=128,stock-row",
            "fallback:c=64,stock-row",
            "fallback:c=64,no_cell",
        ),
        "glu_proj": (
            "fallback:c=384",
            "fallback:c=128,rows<16384",
            "fallback:c=64,rows<16384",
            "fallback:c=64,card-off",
            "fallback:superseded:transition",
        ),
        "trimul_exact": ("fallback:unvouched", "fallback:superseded:trimul", "fallback:stock_row:{row}"),
        "opm": ("fallback:arch=sm_{sm}",),
    }
    src = open(os.path.join(stack.forward_dir(), "af3t", "kernels", "af3_kernels.py"), encoding="utf-8").read()
    assert len(re.findall(r'_fallback\(lever, "no-bf16-autocast"\)', src)) >= 2, (
        "af3_kernels.py no longer counts no-bf16-autocast the way registry.EXPECTED_FALLBACKS judges it"
    )
    cli_src = open(os.path.join(os.path.dirname(registry.__file__), "cli.py"), encoding="utf-8").read()
    assert 'if unexpected or rep["dead"]:' in cli_src and '"kind": "fallback"' in cli_src


def test_pth_and_pyproject():
    pth = open(os.path.join(HOME, "opt", "af3_torch_opt_autoload.pth")).read()
    import importlib.util as _ilu

    spec = _ilu.spec_from_file_location("_bb", os.path.join(HOME, "opt", "_build_backend.py"))
    bb = _ilu.module_from_spec(spec)
    spec.loader.exec_module(bb)
    if hasattr(bb, "pth_fields"):
        assert bb.pth_fields(pth) == ("af3_torch_opt", "AF3_TORCH_OPT", "af3-torch-opt", 3), pth
    else:
        assert pth.strip().splitlines() == ["import af3_torch_opt._autoload"], pth
    py = open(os.path.join(HOME, "opt", "pyproject.toml"), encoding="utf-8").read()
    assert 'name = "af3_torch_opt"' in py and 'packages = ["af3_torch_opt", "af3_torch_opt.tests"]' in py


def test_featurise_default_buckets_is_no_padding():
    src = open(os.path.join(HOME, "opt", "af3_torch_opt", "featurise.py"), encoding="utf-8").read()
    assert re.search(r'^NO_BUCKETS = "none"', src, re.M) and 'add_argument("--buckets", default=NO_BUCKETS' in src
    assert "DEFAULT_BUCKETS" not in src and re.search(r'^TILE_BUCKETS = "tile:"', src, re.M)


def test_size_gate_words_are_the_kernels_spellings():
    """Check the small-N fallback names that the registry parses."""
    import os
    import opt_core
    from af3_torch_opt import registry, stack

    gen = open(
        os.path.join(os.path.dirname(opt_core.__file__), "kernels", "fpf_trimul_v4", "generic.py"), encoding="utf-8"
    ).read()
    assert (
        'nmin = N_MIN if n_min is None else int(n_min)' in gen
        and 'if N < nmin:' in gen
        and 'raise TrimulUnsupported("N<%d" % nmin, "N=%d" % N)' in gen
    ), "fpf_trimul_v4 generic.py no longer spells its small-N gate N<%d — registry.EXPECTED_FALLBACKS trimul size gate"
    assert 'N_MIN = int(os.environ.get("FPF_TRIMUL_V4_NMIN", "101"))' in gen
    ak = open(os.path.join(stack.forward_dir(), "af3t", "kernels", "af3_kernels.py"), encoding="utf-8").read()
    assert 'if N < 16:\n        _fallback(lever, "N<16")' in ak, (
        "af3_kernels.py no longer spells triattn's small-N gate N<16 — registry.EXPECTED_FALLBACKS triattn size gate"
    )
    assert 'sel = _trimul_select(lever_c, word, N, C, direction, prec)' in ak
    assert (
        registry.size_gate_threshold("trimul", "fallback:N<101") == 101
        and registry.size_gate_threshold("triattn", "fallback:N<16") == 16
    )
