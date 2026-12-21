"""CPU-only tests that TriMul kernels are selected by mode through opt_core's dispatcher."""

import ast
import os
import types

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
AK_PATH = os.path.join(KIT, "opt", "forward", "af3t", "kernels", "af3_kernels.py")


def _read(*parts):
    with open(os.path.join(KIT, *parts)) as f:
        return f.read()


def _functions(names):
    """Return source of named top-level functions in af3_kernels.py."""
    src = _read("opt", "forward", "af3t", "kernels", "af3_kernels.py")
    tree = ast.parse(src)
    segs = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            segs.append(ast.get_source_segment(src, node))
    assert len(segs) == len(names), [n for n in names]
    return "\n\n".join(segs)


class _Refusal(Exception):
    def __init__(self, kind, row=None, fallback=None):
        super().__init__(kind)
        self.kind, self.row, self.fallback = kind, row, fallback


class _Sel:
    def __init__(self, row, word):
        self.row, self.word = row, word


def _namespace(rows_by_word, cc=(9, 0)):
    """Load `set_tier` and `_trimul_select` with a mocked TriMul dispatcher and stub torch."""
    calls = []

    def select(cc_, dtype, c_z, c_hidden, n, direction, **kw):
        calls.append(dict(cc=cc_, dtype=dtype, c_z=c_z, c_hidden=c_hidden, n=n, direction=direction, **kw))
        row = rows_by_word.get(kw["word"])
        if row is None:
            raise _Refusal(
                "form_vouch_not_recorded(shape=...)" if kw["word"] == "exact" else "no_row",
                "af3t_form" if kw["word"] == "exact" else None,
                "torch_math",
            )
        return _Sel(row, kw["word"])

    TPm = types.SimpleNamespace(select=select, Refusal=_Refusal, STOCK_ROWS=("cueq", "torch_math"))
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(get_device_capability=lambda: cc))
    counts = {}
    ns = {
        "torch": torch,
        "_TIER": {"word": "fast"},
        "_EXACT_FORM": "af3t_module",
        "_count": lambda lever, w: counts.__setitem__((lever, w), counts.get((lever, w), 0) + 1),
        "_TRIMUL_PROV": {
            "mod": TPm,
            "stack": "H100:2.13.0+cu130/3.7.1/nocueq",
            "sel": {},
            "refused": None,
            "cache": {},
            "has_cueq": False,
            "why": None,
        },
    }
    exec(compile(_functions(["set_tier", "_trimul_select"]), AK_PATH, "exec"), ns)
    return ns, calls, counts


def test_the_tier_word_is_the_modes_and_naming_it_drops_memoised_selections():
    ns, calls, _ = _namespace({"fast": "native", "big": "v4", "exact": "af3t_form"})
    assert ns["_TIER"]["word"] == "fast"
    sel = ns["_trimul_select"]("trimul", ns["_TIER"]["word"], 448, 128, "outgoing")
    assert (
        calls[-1]["word"] == "fast"
        and calls[-1]["cc"] == "9.0"
        and calls[-1]["dtype"] == "bf16"
        and calls[-1]["residency"] is None
        and calls[-1]["form"] is None
    )
    assert (calls[-1]["c_z"], calls[-1]["c_hidden"], calls[-1]["stack"], calls[-1]["has_cueq"]) == (
        128,
        128,
        "H100:2.13.0+cu130/3.7.1/nocueq",
        False,
    )
    assert sel.row == "native"
    for word in ("big", "exact", "fast"):
        assert ns["set_tier"](word) == word and ns["_TIER"]["word"] == word and ns["_TRIMUL_PROV"]["sel"] == {}
    ns["set_tier"]("big")
    sel = ns["_trimul_select"]("trimul", ns["_TIER"]["word"], 448, 128, "outgoing")
    assert calls[-1]["word"] == "big" and sel.row == "v4"
    n = len(calls)
    ns["_trimul_select"]("trimul", "big", 448, 128, "outgoing")
    assert len(calls) == n
    ns["_trimul_select"]("trimul", "big", 448, 128, "outgoing", "f32z_bf16")
    assert len(calls) == n + 1 and calls[-1]["residency"] == "fp32" and calls[-1]["dtype"] == "bf16"
    ns["_trimul_select"]("tmpl_trimul", "big", 448, 64, "incoming")
    assert (calls[-1]["word"], calls[-1]["c_z"], calls[-1]["c_hidden"], calls[-1]["direction"]) == (
        "big",
        64,
        64,
        "incoming",
    )


def test_set_tier_refuses_anything_but_a_provider_tier_word():
    ns, _, _ = _namespace({"fast": "native"})
    for bad in ("off", "native", "v4", "tier", "", None):
        try:
            ns["set_tier"](bad)
        except ValueError:
            continue
        raise AssertionError("set_tier accepted %r" % (bad,))


def test_the_exact_word_is_asked_in_the_module_form_and_a_refusal_is_none_counted_once():
    ns, calls, counts = _namespace({"exact": "af3t_form", "fast": "native"})
    sel = ns["_trimul_select"]("trimul_exact", "exact", 800, 128, "outgoing")
    assert calls[-1]["word"] == "exact" and calls[-1]["form"] == "af3t_module" and sel.row == "af3t_form"
    ns8, calls8, counts8 = _namespace({"fast": "v4"}, cc=(8, 0))
    assert ns8["_trimul_select"]("trimul_exact", "exact", 800, 128, "outgoing") is None
    assert (
        counts8 == {("trimul_exact", "refused:af3t_form:form_vouch_not_recorded"): 1}
        and ns8["_TRIMUL_PROV"]["refused"] == "af3t_form:form_vouch_not_recorded"
    )
    assert ns8["_trimul_select"]("trimul_exact", "exact", 800, 128, "outgoing") is None and len(calls8) == 1
    assert ns8["_trimul_select"]("trimul", "fast", 800, 128, "outgoing").row == "v4" and calls8[-1]["form"] is None


def test_no_provider_is_no_selection():
    ns, calls, _ = _namespace({"fast": "native"})
    ns["_TRIMUL_PROV"]["mod"] = None
    assert ns["_trimul_select"]("trimul", "fast", 448, 128, "outgoing") is None and calls == []


def test_the_forward_serves_every_row_through_the_face_and_steps_aside_by_name():
    ak = _read("opt", "forward", "af3t", "kernels", "af3_kernels.py")
    body = ak.split("def _trimul_serve")[1].split("\ndef _trimul_forward")[0]
    assert (
        'prec = "bf16" if z.dtype == torch.bfloat16 else "f32z_bf16"' in body
        and "sel = _trimul_select(lever_c, word, N, C, direction, prec)" in body
    )
    assert "TPm.triangle_multiplication(z, mask, direction=direction, weights=w10, selection=sel" in body
    assert "fpf_trimul_v4" not in ak and "G.trimul(" not in ak and "trimul_v4_forward" not in ak
    assert 'if sel.row in TPm.STOCK_ROWS:' in body and '_fallback(lever_c, "stock_row:%s" % sel.row)' in body
    assert '_fallback(lever_c, "unvouched" if word == "exact" else "refused")' in body
    assert (
        '_count(lever_c, "served:%s:%s" % (served, direction))' in body
        and '_count(lever_c, "stepaside:%s->%s" % (sel.row, served))' in body
    )
    assert "except TPm.Refusal as r:" in body
    fwd = ak.split("def _trimul_forward")[1].split("\ndef ")[0]
    ex = ak.split("def _trimul_exact_forward")[1].split("\ndef ")[0]
    assert 'return _trimul_serve("trimul", _TIER["word"], self, pair, mask, residual)' in fwd
    assert 'return _trimul_serve("trimul_exact", "exact", self, pair, mask, residual)' in ex
    aside = ak.split("def _trimul_forward_exact_aside")[1].split("\ndef ")[0]
    assert '_count("trimul_exact", "fallback:superseded:trimul")' in aside
    install = ak.split("def _install():")[1].split("\ndef ")[0]
    assert '(_trimul_forward_exact_aside if "trimul_exact" in _ON else _trimul_forward) if "trimul" in _ON' in install
    assert '(_trimul_exact_forward if "trimul_exact" in _ON else _ORIG["trimul"])' in install


def test_the_model_process_names_the_tier_before_build_model_and_the_api_hands_it_to_the_adapter():
    fwd = _read("opt", "af3_torch_opt", "forward.py")
    i = fwd.index('A.set_provider_tier("big" if big_levers else "fast")')
    j = fwd.index("model = A.build_model(a.params, levers=levers, **kw)")
    assert fwd.index("big_levers = [t.strip()") < i < j
    api = _read("opt", "forward", "af3t", "af3_torch", "af3_torch_api.py")
    assert (
        "def set_provider_tier(word):" in api
        and "return K.set_tier(word)" in api.split("def set_provider_tier(word):")[1].split("\ndef ")[0]
    )


def test_the_kit_carries_no_trimul_cell_table_and_names_no_row():
    from af3_torch_opt import registry

    assert not os.path.exists(os.path.join(KIT, "opt", "forward", "af3t", "kernels", "third_party", "fpf_trimul_v4"))
    assert "fpf_trimul_v4" not in registry.KERNEL_ROUTES
    ak = _read("opt", "forward", "af3t", "kernels", "af3_kernels.py")
    for word in ("fpf_trimul_v4", "FPF_TRIMUL_V4_CELLS"):
        assert word not in ak, word
    assert registry.IMPL["trimul"] == ("opt_core.kernels.trimul", "core") and registry.IMPL["tmpl_trimul"] == (
        "opt_core.kernels.trimul",
        "core",
    )
    assert (
        registry.IMPL["trimul_exact"] == ("opt_core.kernels.trimul:exact+af3t_module", "core")
        and registry.STRATEGY["trimul_exact"] == "F2.fpf_trimul_exact"
    )
    assert (
        "trimul_exact" in registry.EXACT
        and "trimul_exact" not in registry.NOT_BITWISE
        and {"trimul", "tmpl_trimul"} <= set(registry.NOT_BITWISE)
    )
    assert registry.EXPECTED_FALLBACKS["trimul_exact"] == (
        "fallback:unvouched",
        "fallback:superseded:trimul",
        "fallback:stock_row:{row}",
    )
    sel = ak.split("def _trimul_select")[1].split("\ndef ")[0]
    assert (
        'word=word' in sel
        and 'form=(_EXACT_FORM if word == "exact" else None)' in sel
        and '_EXACT_FORM = "af3t_module"' in ak
    )
