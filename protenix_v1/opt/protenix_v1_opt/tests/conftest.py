"""Shared paths and fixtures for CPU tests."""

import json
import shutil
import tempfile
import os
import sys

import pytest

sys.dont_write_bytecode = True  # Keep bytecode caches out of the kit directory.
OPT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TREE = os.path.dirname(OPT)
KIT = os.path.join(OPT, "forward", "protenix_addon")
PINS = os.path.join(TREE, "stock", "PINS.json")


def pins() -> dict:
    with open(PINS, encoding="utf-8") as fh:
        return json.load(fh)


def n_kit_files() -> int:
    from protenix_v1_opt import kit as K

    return len(K.tree_files(KIT))


@pytest.fixture(autouse=True)
def _no_earlier_warnings():
    import importlib

    # Reload `opt_core.lost` so its once-per-process warning can fire again in each test.
    importlib.reload(importlib.import_module("opt_core.lost"))


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    from opt_core import kernels as KR
    from protenix_v1_opt import stack

    exports = {v for name in stack.ROUTED_KERNELS for v in (KR.sums(name).get("exports") or {})}
    for k in (
        "PROTENIX_V1_OPT",
        "PROTENIX_V1_OPT_DET",
        "PROTENIX_V1_OPT_KIT",
        "MODEL_OPT",
        "PYTHONPATH",
        *sorted(exports),
    ):
        monkeypatch.delenv(k, raising=False)
    from protenix_v1_opt import kit as K

    memo_root = tempfile.mkdtemp(prefix="ptx1-digest-memo-")
    monkeypatch.setenv(K.DIGEST_MEMO_ENV, memo_root)
    monkeypatch.delenv(K.WEIGHTS_MEMO_ENV, raising=False)
    monkeypatch.setattr(K, "_DIGESTS", {})
    yield
    shutil.rmtree(memo_root, ignore_errors=True)


@pytest.fixture(autouse=True)
def weights_root(tmp_path_factory, monkeypatch):
    st = pins()["stock"]
    root = tmp_path_factory.mktemp("weights")
    ck = root / st["checkpoint"]
    ck.parent.mkdir(parents=True, exist_ok=True)
    if not ck.exists():
        with open(ck, "wb") as fh:
            fh.truncate(4096)
    (root / "common").mkdir(exist_ok=True)
    try:
        import importlib.util
        from protenix_v1_opt import kit as _K

        p = _K.stock_url_module()
        if os.path.isfile(p):
            ms = importlib.util.spec_from_file_location("u", p)
            m = importlib.util.module_from_spec(ms)
            ms.loader.exec_module(m)
            for n in st["data_files"]:
                if n in m.URL:
                    (root / "common" / os.path.basename(m.URL[n])).write_bytes(b"x")
    except Exception:
        pass
    monkeypatch.setenv(st["root_env"], str(root))
    yield str(root)


@pytest.fixture(autouse=True)
def _entry_gate_isolated(monkeypatch):
    """Record calls to the opt_core version check instead of running it."""
    from protenix_v1_opt import _core_gate

    calls = []
    monkeypatch.setattr(
        _core_gate,
        "gate",
        lambda anchor, tag=None, stream=None: calls.append((anchor, tag))
        or {"pinned": None, "installed": None, "tag": tag},
    )
    return calls


os.environ["MODEL_OPT_VERBOSE"] = "1"  # Tests check the printed status lines.
