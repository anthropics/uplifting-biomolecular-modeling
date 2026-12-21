"""Test fpf_glue_v2 and fpf_mkpf config lookup by compute capability and Triton version."""

import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")


def _routed(name):
    from opt_core import kernels as CK

    core_copy = os.path.join(os.path.dirname(CK.__file__), name)
    top = sys.modules.get(name)
    if top is not None and not os.path.abspath(getattr(top, "__file__", "") or "").startswith(
        os.path.abspath(core_copy)
    ):
        for m in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
            del sys.modules[m]
    CK.route(name)
    import importlib

    return importlib.import_module(name)


@pytest.fixture(scope="module")
def G():
    return _routed("fpf_glue_v2")


@pytest.fixture(scope="module")
def M():
    return _routed("fpf_mkpf")


@pytest.fixture(autouse=True)
def _env():
    yield
    for v in ("FPF_GLUE_V2_ALLOW_TRITON", "FPF_MKPF_ALLOW_TRITON"):
        os.environ.pop(v, None)


def test_glue_exact_entries_resolve_as_recorded(G, capfd):
    for cc, tt, ent in (
        ("10.0", "3.7", "sm100_t37"),
        ("9.0", "3.7", "sm90_t37"),
        ("9.0", "3.3", "sm90_t33"),
        ("10.0", "3.6", "sm100_t36"),
        ("8.0", "3.7", "sm80_t37"),
    ):
        cells = G.resolve_cells(cc=cc, triton=tt)
        assert (
            set(cells) >= {"prologue", "epilogue"}
            and G._STATE["why"] == f"cc {cc}, triton {tt}: using configuration '{ent}'"
        )
    assert capfd.readouterr().err == ""


def test_glue_untested_triton_applies_the_capabilitys_cells_named(G, capfd):
    cells = G.resolve_cells(cc="9.0", triton="3.9")
    assert (
        set(cells) >= {"prologue", "epilogue"}
        and G._STATE["why"] == "cc 9.0, triton 3.9: using configuration 'sm90_t37' (not verified on triton 3.9)"
    )
    assert "WARNING: tuned configurations for cc 9.0 were verified on triton" in capfd.readouterr().err
    os.environ["FPF_GLUE_V2_ALLOW_TRITON"] = "0"
    assert (
        G.resolve_cells(cc="9.0", triton="3.9") == {}
        and G._STATE["why"] == "triton 3.9 unverified, opted out (FPF_GLUE_V2_ALLOW_TRITON=0)"
    )
    assert "Falling back to the default kernels" in capfd.readouterr().err


@pytest.mark.parametrize("cc", ["10.3"])  # No kernel configs for this capability.
def test_glue_measured_off_capability_is_named(G, cc):
    assert G.resolve_cells(cc=cc, triton="3.7") == {} and G._STATE["why"].startswith(
        f"no tuned configurations for cc {cc} ("
    )


def test_glue_unknown_capability_is_named(G):
    assert G.resolve_cells(cc="12.0", triton="3.7") == {} and G._STATE["why"].startswith(
        "no tuned configurations for cc 12.0 (available for cc"
    )


def test_mkpf_resolution(M, capfd):
    assert "f1" in M.resolve_cells(cc="9.0", triton="3.3") and M._STATE["why"] == "9.0|3.3 -> 'sm90_t33'"
    assert "f1" in M.resolve_cells(cc="10.0", triton="3.7") and M._STATE["why"] == "10.0|3.7 -> 'sm100_t37'"
    assert capfd.readouterr().err == ""
    assert (
        "f1" in M.resolve_cells(cc="10.0", triton="3.9")
        and M._STATE["why"] == "10.0|3.9 -> 'sm100_t37' (not verified on triton 3.9)"
    )
    assert "WARNING: no tuned configurations for 10.0|3.9" in capfd.readouterr().err
    os.environ["FPF_MKPF_ALLOW_TRITON"] = "0"
    assert M.resolve_cells(cc="10.0", triton="3.9") == {} and "FPF_MKPF_ALLOW_TRITON=0 disables" in M._STATE["why"]
    os.environ.pop("FPF_MKPF_ALLOW_TRITON")
    assert M.resolve_cells(cc="10.3", triton="3.7") == {} and M._STATE["why"].startswith(
        "no tuned MKPF configurations for cc 10.3 ("
    )
    assert M.resolve_cells(cc="8.6", triton="3.7") == {} and M._STATE["why"].startswith(
        "no MKPF configurations for cc 8.6 (available for cc"
    )
