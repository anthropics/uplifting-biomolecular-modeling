"""Test that the kit's compiled libraries are checked against SHA256SUMS before loading."""

import hashlib
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))  # opt/forward
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
pytest.importorskip("torch")  # ext imports torch.

from progen2_engines.progen2.kits.fused_ops import ext  # noqa: E402

KIT_DIR = os.path.dirname(HERE)
OPT_DIR = os.path.dirname(ROOT)
BINARY_SUFFIXES = (".so", ".cubin", ".xz", ".ptx", ".fatbin")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _shipped_binaries():
    out = []
    for root, dirs, files in os.walk(OPT_DIR):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        out += [os.path.join(root, f) for f in sorted(files) if f.endswith(BINARY_SUFFIXES)]
    return out


@pytest.fixture()
def fresh(monkeypatch):
    """Give the test empty checksum caches."""
    monkeypatch.setattr(ext, "_SUMS_VERDICTS", {})
    monkeypatch.setattr(ext, "BINARIES_HELD", {})
    return ext


@pytest.fixture()
def fakekit(tmp_path, monkeypatch, fresh):
    kit = tmp_path / "fused_ops"
    kit.mkdir()
    monkeypatch.setattr(ext, "HERE", str(kit))
    return kit


def test_every_shipped_binary_is_a_sha256sums_line_with_its_digest(fresh):
    bins = _shipped_binaries()
    assert os.path.basename(OPT_DIR) == "opt" and os.path.join(KIT_DIR, ext.BINARY) in bins
    for p in bins:
        sums = os.path.join(os.path.dirname(p), ext.SUMS)
        assert os.path.isfile(sums), p
        assert ext._read_sums(sums).get(os.path.basename(p)) == ext._sha256_file(p), p
    assert ext.sums_refusal(os.path.join(KIT_DIR, ext.BINARY)) is None
    assert ext.BINARIES_HELD == {os.path.join(KIT_DIR, ext.BINARY): ext._sha256_file(os.path.join(KIT_DIR, ext.BINARY))}


def test_the_sha256sums_beside_the_library_is_in_sha256sum_format():
    for n, line in enumerate(open(os.path.join(KIT_DIR, ext.SUMS), encoding="utf-8"), 1):
        if not line.strip() or line.startswith("#"):
            continue
        digest, name = line.rstrip("\n").split(None, 1)
        assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), n
        assert "/" not in name and name == name.strip(), n


def test_listed_and_equal_passes_and_is_held(fakekit, capsys):
    so = fakekit / ext.BINARY
    so.write_bytes(b"\x7fELF-x")
    (fakekit / "SHA256SUMS").write_text("%s  %s\n" % (_sha(b"\x7fELF-x"), ext.BINARY))
    assert ext.sums_refusal(str(so)) is None
    assert ext.BINARIES_HELD == {str(so): _sha(b"\x7fELF-x")}
    assert capsys.readouterr().err == ""


def test_altered_bytes_are_refused_by_name_once_on_stderr(fakekit, capsys):
    so = fakekit / ext.BINARY
    so.write_bytes(b"altered")
    (fakekit / "SHA256SUMS").write_text("%s  %s\n" % (_sha(b"original"), ext.BINARY))
    why = ext.sums_refusal(str(so))
    assert why == "sha256 is %s, but SHA256SUMS lists %s" % (_sha(b"altered")[:16], _sha(b"original")[:16])
    assert ext.sums_refusal(str(so)) == why
    assert capsys.readouterr().err == "[progen2-opt] cannot verify %s: %s\n" % (ext.BINARY, why)
    assert ext.BINARIES_HELD == {}


def test_a_zeroed_digest_refuses(fakekit, capsys):
    so = fakekit / ext.BINARY
    so.write_bytes(b"bytes")
    (fakekit / "SHA256SUMS").write_text("%s  %s\n" % ("0" * 64, ext.BINARY))
    assert ext.sums_refusal(str(so)) == "sha256 is %s, but SHA256SUMS lists %s" % (_sha(b"bytes")[:16], "0" * 16)
    assert "cannot verify %s: sha256 " % ext.BINARY in capsys.readouterr().err


def test_unlisted_library_beside_a_sha256sums_is_refused(fakekit, capsys):
    so = fakekit / ext.BINARY
    so.write_bytes(b"y")
    (fakekit / "SHA256SUMS").write_text("%s  other.so\n" % _sha(b"o"))
    assert ext.sums_refusal(str(so)) == "not listed in SHA256SUMS"
    assert "cannot verify %s: not listed" % ext.BINARY in capsys.readouterr().err


def test_a_malformed_sha256sums_lists_nothing(fakekit):
    so = fakekit / ext.BINARY
    so.write_bytes(b"y")
    (fakekit / "SHA256SUMS").write_text("not-a-digest  %s\n" % ext.BINARY)
    assert ext.sums_refusal(str(so)) == "not listed in SHA256SUMS"


def test_the_shipped_library_with_no_sha256sums_beside_it_is_refused(fakekit, capsys):
    so = fakekit / ext.BINARY
    so.write_bytes(b"z")
    (fakekit.parent / "SHA256SUMS").write_text("%s  fused_ops/%s\n" % (_sha(b"z"), ext.BINARY))
    assert ext.sums_refusal(str(so)) == "no SHA256SUMS file next to it"
    assert "cannot verify %s: no SHA256SUMS file next to it" % ext.BINARY in capsys.readouterr().err


def test_a_library_outside_the_kit_is_checked_only_when_its_directory_carries_sums(fakekit, tmp_path, capsys):
    out = tmp_path / "elsewhere"
    out.mkdir()
    so = out / ext.BINARY
    so.write_bytes(b"own build")
    assert ext.sums_refusal(str(so)) is None and ext.BINARIES_HELD == {}
    assert capsys.readouterr().err == ""
    out2 = tmp_path / "another"
    out2.mkdir()
    so2 = out2 / ext.BINARY
    so2.write_bytes(b"own build 2")
    (out2 / "SHA256SUMS").write_text("%s  %s\n" % ("0" * 64, ext.BINARY))
    assert ext.sums_refusal(str(so2)).startswith("sha256 ")
    assert "cannot verify %s: sha256 " % so2 in capsys.readouterr().err


def test_load_refuses_an_altered_library_by_name_and_maps_nothing(fakekit, monkeypatch):
    so = fakekit / ext.BINARY
    so.write_bytes(b"not the shipped bytes")
    (fakekit / "SHA256SUMS").write_text("%s  %s\n" % ("0" * 64, ext.BINARY))
    monkeypatch.setattr(ext, "_lib", None)
    monkeypatch.setattr(ext, "_record", None)
    monkeypatch.setattr(
        ext.ctypes, "CDLL", lambda *a, **k: pytest.fail("a library that failed verification must not be loaded")
    )
    monkeypatch.setattr(
        ext, "cuda_major_of_torch", lambda: pytest.fail("the checksum must be verified before the CUDA version")
    )
    with pytest.raises(ext.KitRefused) as ei:
        ext.load(path=str(so))
    assert str(ei.value) == "%s at %s failed verification (sha256 is %s, but SHA256SUMS lists %s); %s" % (
        ext.BINARY,
        so,
        _sha(b"not the shipped bytes")[:16],
        "0" * 16,
        ext.REBUILD,
    )
    assert ext._lib is None
    with pytest.raises(ext.KitRefused, match="library is not loaded"):
        ext.record()
    so.unlink()
    with pytest.raises(ext.KitRefused, match="missing"):
        ext.load(path=str(so))


def test_load_of_a_listed_library_goes_on_to_the_stack_check_and_records_the_digest(fakekit, monkeypatch):
    so = fakekit / ext.BINARY
    so.write_bytes(b"fake library bytes")
    (fakekit / "SHA256SUMS").write_text("%s  %s\n" % (_sha(b"fake library bytes"), ext.BINARY))
    monkeypatch.setattr(ext, "_lib", None)
    monkeypatch.setattr(ext, "_record", None)
    monkeypatch.setattr(ext, "cuda_major_of_torch", lambda: 12)
    (fakekit / "BUILD.json").write_text(
        '{"torch": "2.4.1+cu118", "nvcc": ["Cuda compilation tools, release 11.8, V11.8.89"]}'
    )
    with pytest.raises(ext.KitRefused, match="needs CUDA 11 "):
        ext.load(path=str(so))
    assert ext.BINARIES_HELD == {str(so): _sha(b"fake library bytes")}

    class _Lib:
        def __getattr__(self, name):
            f = lambda *a, **k: 1  # noqa: E731
            setattr(self, name, f)
            return f

    (fakekit / "BUILD.json").write_text(
        '{"torch": "2.9.1+cu128", "nvcc": ["Cuda compilation tools, release 12.8, V12.8.93"]}'
    )
    monkeypatch.setattr(ext, "_cudart_preload", lambda: None)
    monkeypatch.setattr(ext.ctypes, "CDLL", lambda *a, **k: _Lib())
    ext.load(path=str(so))
    assert ext.record()["sha256"] == _sha(b"fake library bytes") and ext.record()["path"] == str(so)


def test_build_writes_the_sha256sums_line_of_the_library_it_built(tmp_path, monkeypatch):
    from progen2_engines.progen2.kits.fused_ops import build as B

    class _Run:
        def __init__(self, cmd, **k):
            self.returncode, self.stderr = 0, ""
            self.stdout = "nvcc: fake\nCuda compilation tools, release 12.8, V12.8.93\nBuild fake"
            if "-o" in cmd:
                open(cmd[cmd.index("-o") + 1], "wb").write(b"built bytes")

    monkeypatch.setattr(B.subprocess, "run", _Run)
    monkeypatch.setattr(B.shutil, "which", lambda n: "/fake/nvcc")
    assert B.main(["--out", str(tmp_path)]) == 0
    assert (tmp_path / "SHA256SUMS").read_text() == "%s  %s\n" % (_sha(b"built bytes"), B.BINARY)
    monkeypatch.setattr(ext, "_SUMS_VERDICTS", {})
    monkeypatch.setattr(ext, "BINARIES_HELD", {})
    assert ext.sums_refusal(str(tmp_path / B.BINARY)) is None
