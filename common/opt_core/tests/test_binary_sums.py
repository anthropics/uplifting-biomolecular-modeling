"""Test that shipped binaries match their SHA256SUMS before loaders use them."""

import hashlib
import importlib.util
import json
import os
import shutil
import sys

import pytest

from opt_core import gates

CORE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(CORE_DIR, "opt_core")
TOOL = os.path.join(CORE_DIR, "tools", "binary_sums.py")


def _tool():
    spec = importlib.util.spec_from_file_location("binary_sums_tool", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture()
def fresh(monkeypatch):
    """Reset the binary checksum caches for one test."""
    monkeypatch.setattr(gates, "_BINARY_VERDICTS", {})
    monkeypatch.setattr(gates, "_SUMS_READ", {})
    monkeypatch.setattr(gates, "BINARIES_HELD", [])
    return gates


@pytest.fixture()
def fakepkg(tmp_path, monkeypatch, fresh):
    """Create a fake package root that bounds the upward SHA256SUMS search."""
    pkg = tmp_path / "pkg"
    (pkg / "a" / "b").mkdir(parents=True)
    monkeypatch.setattr(gates, "_PACKAGE_DIR", str(pkg))
    return pkg


def test_every_shipped_binary_is_a_sha256sums_line_with_its_digest(fresh):
    tool = _tool()
    bins = tool.binaries(PKG)
    assert len(bins) > 0
    assert tool.check(PKG) == [], "\n".join(tool.check(PKG))
    refused = [(os.path.relpath(p, PKG), gates.binary_refusal(p)) for p in bins if gates.binary_refusal(p) is not None]
    assert refused == []
    assert len(gates.BINARIES_HELD) == len(bins)
    for p in bins:
        sums_path, key = gates.binary_sums_for(p)
        assert sums_path.startswith(PKG + os.sep) and "/" + key == "/" + os.path.relpath(
            p, os.path.dirname(sums_path)
        ).replace(os.sep, "/")


def test_every_sha256sums_beside_a_binary_is_in_sha256sum_format():
    tool = _tool()
    for s in tool.sums_files(PKG):
        for n, line in enumerate(open(s, encoding="utf-8"), 1):
            if not line.strip() or line.startswith("#"):
                continue
            digest, rel = line.rstrip("\n").split(None, 1)
            assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), (s, n)
            assert not rel.startswith("/") and ".." not in rel.split("/"), (s, n)


def test_listed_and_equal_passes_and_is_held(fakepkg, capsys):
    so = fakepkg / "a" / "b" / "x.so"
    so.write_bytes(b"\x7fELF-x")
    (fakepkg / "a" / "b" / "SHA256SUMS").write_text("%s  x.so\n" % _sha(b"\x7fELF-x"))
    assert gates.binary_refusal(str(so)) is None
    assert gates.BINARIES_HELD == [("a/b/x.so", _sha(b"\x7fELF-x")[:16])]
    assert capsys.readouterr().err == ""


def test_the_nearest_sha256sums_above_the_binary_covers_it(fakepkg):
    cub = fakepkg / "a" / "b" / "k.cubin"
    cub.write_bytes(b"cubin-bytes")
    (fakepkg / "a" / "SHA256SUMS").write_text("%s  b/k.cubin\n" % _sha(b"cubin-bytes"))
    assert gates.binary_sums_for(str(cub)) == (str(fakepkg / "a" / "SHA256SUMS"), "b/k.cubin")
    assert gates.binary_refusal(str(cub)) is None


def test_a_sha256sums_that_does_not_list_the_binary_does_not_shadow_one_above_that_does(fakepkg):
    cub = fakepkg / "a" / "b" / "k.cubin"
    cub.write_bytes(b"k")
    (fakepkg / "a" / "b" / "SHA256SUMS").write_text("%s  other.so\n" % _sha(b"o"))
    (fakepkg / "a" / "SHA256SUMS").write_text("%s  b/k.cubin\n" % _sha(b"k"))
    assert gates.binary_sums_for(str(cub)) == (str(fakepkg / "a" / "SHA256SUMS"), "b/k.cubin")
    assert gates.binary_refusal(str(cub)) is None
    so = fakepkg / "a" / "b" / "u.so"
    so.write_bytes(b"u")
    assert gates.binary_sums_for(str(so)) == (str(fakepkg / "a" / "b" / "SHA256SUMS"), None)
    assert gates.binary_refusal(str(so)) == "not listed in a/b/SHA256SUMS"


def test_altered_bytes_are_refused_by_name_once_on_stderr(fakepkg, capsys):
    so = fakepkg / "a" / "x.so"
    so.write_bytes(b"altered")
    (fakepkg / "a" / "SHA256SUMS").write_text("%s  x.so\n" % _sha(b"original"))
    why = gates.binary_refusal(str(so))
    assert why == "sha256 %s != a/SHA256SUMS %s" % (_sha(b"altered")[:16], _sha(b"original")[:16])
    assert gates.binary_refusal(str(so)) == why
    err = capsys.readouterr().err
    assert err == "[opt_core] SHA256SUMS: not loading a/x.so: %s\n" % why
    assert gates.BINARIES_HELD == []


def test_unlisted_binary_beside_a_sha256sums_is_refused(fakepkg, capsys):
    so = fakepkg / "a" / "y.so"
    so.write_bytes(b"y")
    (fakepkg / "a" / "SHA256SUMS").write_text("%s  x.so\n" % _sha(b"x"))
    assert gates.binary_refusal(str(so)) == "not listed in a/SHA256SUMS"
    assert "not loading a/y.so: not listed" in capsys.readouterr().err


def test_a_binary_with_no_sha256sums_inside_the_package_is_refused(fakepkg, tmp_path):
    so = fakepkg / "a" / "b" / "z.so"
    so.write_bytes(b"z")
    (tmp_path / "SHA256SUMS").write_text("%s  pkg/a/b/z.so\n" % _sha(b"z"))  # Above the package root, so never read.
    assert gates.binary_sums_for(str(so)) is None
    assert gates.binary_refusal(str(so)) == "not listed in any SHA256SUMS in its directory or above"


def test_the_bytes_already_read_are_what_is_hashed(fakepkg):
    so = fakepkg / "a" / "x.so"
    so.write_bytes(b"on-disk")
    (fakepkg / "a" / "SHA256SUMS").write_text("%s  x.so\n" % _sha(b"on-disk"))
    assert gates.binary_refusal(str(so), data=b"in-hand") == "sha256 %s != a/SHA256SUMS %s" % (
        _sha(b"in-hand")[:16],
        _sha(b"on-disk")[:16],
    )


def test_a_path_outside_the_package_is_checked_only_when_its_directory_carries_sums(fakepkg, tmp_path, capsys):
    out = tmp_path / "elsewhere"
    out.mkdir()
    so = out / "jit.so"
    so.write_bytes(b"jit")
    assert gates.binary_refusal(str(so)) is None and gates.BINARIES_HELD == []
    so2 = out / "dev.so"
    so2.write_bytes(b"dev")
    (out / "SHA256SUMS").write_text("%s  dev.so\n%s  jit2.so\n" % (_sha(b"dev"), "0" * 64))
    assert gates.binary_refusal(str(so2)) is None
    so3 = out / "jit2.so"
    so3.write_bytes(b"jit2")
    assert gates.binary_refusal(str(so3)).startswith("sha256 ")
    assert "not loading %s: sha256" % so3 in capsys.readouterr().err


def test_the_tool_writes_sums_only_where_no_sha256sums_above_lists_the_binary(tmp_path):
    tool = _tool()
    pkg = tmp_path / "pkg"
    (pkg / "k" / "prebuilt" / "s1").mkdir(parents=True)
    (pkg / "p" / "v1" / "build").mkdir(parents=True)
    (pkg / "k" / "prebuilt" / "s1" / "e.so").write_bytes(b"e")
    (pkg / "k" / "prebuilt" / "s1" / "manifest.json").write_text("{}")
    (pkg / "p" / "v1" / "build" / "u.cubin").write_bytes(b"u")
    (pkg / "p" / "v1" / "SHA256SUMS").write_text("%s  build/u.cubin\n%s  README.md\n" % (_sha(b"u"), "0" * 64))
    assert [os.path.relpath(p, str(pkg)) for p, n in tool.write(str(pkg))] == ["k/prebuilt/s1/SHA256SUMS"]
    assert (pkg / "k" / "prebuilt" / "s1" / "SHA256SUMS").read_text() == "%s  e.so\n" % _sha(b"e")
    assert tool.check(str(pkg)) == []
    (pkg / "p" / "v1" / "build" / "u.cubin").write_bytes(b"u2")
    assert tool.check(str(pkg)) == ["p/v1/build/u.cubin: sha256 differs from p/v1/SHA256SUMS"]


# Loaders treat a checksum mismatch like a missing binary.


def _refuse(monkeypatch, path, why="sha256 0000000000000000 != SHA256SUMS ffffffffffffffff"):
    """Cache a checksum mismatch result for one path."""
    monkeypatch.setitem(gates._BINARY_VERDICTS, os.path.abspath(path), why)
    return why


def test_triattn_native_wrapper_holds_every_extension_of_a_stack(fresh, monkeypatch):
    from opt_core.kernels.triattn import triattn_native as W

    key = sorted(W.stacks_built())[0]
    rep = W.verify_manifests(key)
    held = {rel for rel, _ in gates.BINARIES_HELD}
    for ext in rep:
        assert (
            os.path.relpath(os.path.join(W.payload_dir(), "prebuilt", key, ext + ".so"), PKG).replace(os.sep, "/")
            in held
        )
    ext = sorted(rep)[0]
    why = _refuse(monkeypatch, os.path.join(W.payload_dir(), "prebuilt", key, ext + ".so"))
    with pytest.raises(W.Unavailable) as ei:
        W.verify_manifests(key)
    assert ei.value.kind == "digest:%s:SHA256SUMS" % ext and why in str(ei.value)


def test_esm_v61_wrapper_holds_the_payload_cubins(fresh, monkeypatch):
    from opt_core.kernels.trimul import esm_v61 as E

    E.verify_digests()
    cubins = sorted(rel for rel in E.DIGESTS if rel.endswith(".cubin"))
    assert cubins and {os.path.relpath(os.path.join(E.pkg_dir(""), rel), PKG) for rel in cubins} <= {
        rel for rel, _ in gates.BINARIES_HELD
    }
    _refuse(monkeypatch, os.path.join(E.pkg_dir(""), cubins[0]))
    with pytest.raises(E.Unavailable) as ei:
        E.verify_digests()
    assert str(ei.value.kind if hasattr(ei.value, "kind") else ei.value).startswith("digest:%s(" % cubins[0]) or (
        "digest:%s(" % cubins[0]
    ) in str(ei.value)


def test_ln_ext_loader_refuses_before_its_manifest_digest(fakepkg):
    from opt_core.kernels.ln import ext_loader as L

    so = fakepkg / "a" / "fast_layernorm_ext.so"
    so.write_bytes(b"so-bytes")
    m = {"_so": str(so), "_key": "torch9.9.9+cu130-cp311", "so_sha256": _sha(b"so-bytes")}
    (fakepkg / "a" / "SHA256SUMS").write_text("%s  fast_layernorm_ext.so\n" % ("0" * 64))
    with pytest.raises(L.Unavailable) as ei:
        L._check_digest(m)
    assert "so_refused:torch9.9.9+cu130-cp311(sha256 " in str(ei.value)
    gates._BINARY_VERDICTS.clear()
    gates._SUMS_READ.clear()
    (fakepkg / "a" / "SHA256SUMS").write_text("%s  fast_layernorm_ext.so\n" % _sha(b"so-bytes"))
    L._check_digest(m)


def test_flash_transition_steps_past_a_refused_sealed_prebuilt_to_its_store(fresh, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from opt_core.kernels import transition as TR

    FT = TR.carried_module("flash_sm90a")
    src = os.path.join(PKG, "kernels", "transition", "flash_sm90a", "prebuilt")
    key = sorted(d for d in os.listdir(src) if os.path.isfile(os.path.join(src, d, "manifest.json")))[0]
    dst = tmp_path / "prebuilt" / key
    shutil.copytree(os.path.join(src, key), str(dst))
    monkeypatch.setattr(FT, "prebuilt_dir", lambda: str(dst))
    man = json.load(open(dst / "manifest.json"))
    assert TR._sealed_prebuilt_refusal(FT) is None
    gates._BINARY_VERDICTS.clear()
    gates._SUMS_READ.clear()
    (dst / "SHA256SUMS").write_text("%s  %s\n" % ("0" * 64, man["so"]))
    why = TR._sealed_prebuilt_refusal(FT)
    assert why.startswith("prebuilt %s failed verification: sha256 " % man["so"])
    monkeypatch.setattr(
        FT,
        "load",
        lambda *a, **k: pytest.fail(
            "the sealed loader must not be called for a prebuilt binary that failed verification"
        ),
    )
    monkeypatch.setattr(TR, "_FLASH_EXT", {})
    monkeypatch.setattr(TR, "FLASH_STORE", "flash_prebuilt_none")
    with pytest.raises(RuntimeError) as ei:
        TR._flash_ext()
    assert str(ei.value) == "flash_transition: no prebuilt for %s (bundled loader: %s)" % (TR.flash_abi_key(), why)
    monkeypatch.undo()
    monkeypatch.setattr(FT, "prebuilt_dir", lambda: str(dst))
    monkeypatch.setattr(
        FT,
        "load",
        lambda *a, **k: pytest.fail(
            "the sealed loader must not be called for a prebuilt binary that failed verification"
        ),
    )
    monkeypatch.setattr(TR, "_FLASH_EXT", {})
    monkeypatch.setattr(gates, "_BINARY_VERDICTS", {})
    monkeypatch.setattr(gates, "_SUMS_READ", {})
    monkeypatch.setattr(gates, "BINARIES_HELD", [])
    ent = (TR.flash_store_manifest().get("binaries") or {}).get(TR.flash_abi_key())
    if ent is not None and ent.get("torch") == torch.__version__ and ent.get("cuda") == torch.version.cuda:
        try:
            mod = TR._flash_ext()
        except Exception as e:  # noqa: BLE001
            assert "no prebuilt for" not in str(e) and why not in str(e), str(e)
        else:
            assert hasattr(mod, "flash_transition")
            assert any(rel.endswith(ent["so"]) for rel, _ in gates.BINARIES_HELD)
    else:
        with pytest.raises(RuntimeError) as ei:
            TR._flash_ext()
        msg = str(ei.value)
        assert msg.startswith("flash_transition:") and (why in msg or "prebuilt binary" in msg), msg


def test_cuda_sm90a_refuses_an_altered_prebuilt_by_name(fresh, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from opt_core.kernels.triattn import cuda_sm90a as C

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (9, 0))
    monkeypatch.setattr(C, "_EXT", None, raising=False)
    src = os.path.join(PKG, "kernels", "triattn", "cuda_sm90a", "prebuilt")
    akey = sorted(d for d in os.listdir(src) if os.path.isfile(os.path.join(src, d, "manifest.json")))[0]
    root = tmp_path / "root"
    dst = root / os.path.basename(C.prebuilt_dir(str(root)))
    shutil.copytree(os.path.join(src, akey), str(dst))
    man = json.load(open(dst / "manifest.json"))
    (dst / "SHA256SUMS").write_text("%s  %s\n" % ("0" * 64, man["so"]))
    with pytest.raises(C.Refused) as ei:
        C.install(prebuilt_root=str(root))
    assert ": sha256 " in str(ei.value)


def test_exactln_steps_aside_from_a_refused_bundle_as_from_an_absent_one(fresh, monkeypatch):
    pytest.importorskip("torch")
    from opt_core.kernels.ln import exactln as X

    idx = X._prebuilt_index()
    if not idx or not idx.get("bundles"):
        pytest.skip("no exactln bundle index in this checkout")
    cc = sorted(idx["bundles"])[0][2:]
    b = idx["bundles"]["sm" + cc]
    expr = sorted(b["kernels"])[0]
    monkeypatch.setattr(X, "_cu", lambda: None)
    monkeypatch.setitem(X._STATE, "prebuilt_modules", {})
    why = _refuse(monkeypatch, os.path.join(X.PREBUILT_DIR, b["file"]))
    assert X._prebuilt_function(expr, cc) is None
    assert X._STATE["prebuilt_off"] == "cannot load bundle %s: %s" % (b["file"], why)


def test_triattn_xla_prechecks_report_a_refused_binary_as_they_report_a_missing_one(fresh, monkeypatch):
    K = pytest.importorskip("opt_core.kernels.triattn_xla._k2b")
    idx = K.cubin_index()
    if not idx:
        pytest.skip("no k2b cubins in this checkout")
    akey = sorted(idx)[0]
    arch, key = akey.split("/", 1)
    why = _refuse(monkeypatch, os.path.join(K.PKG_DIR, idx[akey]["file"]))
    with pytest.raises(K.Refused) as ei:
        K._load_cubin(arch, key)
    assert "cannot be used: %s; fallback:" % why in str(ei.value)
