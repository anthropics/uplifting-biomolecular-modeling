"""Tests for the on-disk cache of weight checksums."""

import hashlib
import os

import pytest

from protenix_v1_opt import digest_memo as DM
from protenix_v1_opt import kit as K
from protenix_v1_opt import modes as M
from protenix_v1_opt import report as R
from protenix_v1_opt import stack
from protenix_v1_opt.tests.test_frozen_weights import _pin, _root


def test_the_memo_lives_in_the_kits_cache_root(monkeypatch):
    monkeypatch.setenv(K.DIGEST_MEMO_ENV, "/x/cache")
    assert (
        K.digest_memo_dir() == "/x/cache"
        and K.DIGEST_MEMO_ENV == "TRITON_CACHE_DIR"
        and DM.MEMO_NAME == "weights_digests.json"
    )
    monkeypatch.delenv(K.DIGEST_MEMO_ENV)
    assert (
        K.digest_memo_dir()
        == K.DIGEST_MEMO_DEFAULT
        == os.path.join(os.path.expanduser("~"), ".cache", "protenix_v1_opt")
    )
    assert not K.DIGEST_MEMO_DEFAULT.startswith("/tmp/")


def _record_digest_calls(monkeypatch):
    calls = []

    def fake(path, memo_dir, refresh=False, hasher=None):
        calls.append({"refresh": refresh, "memo_dir": memo_dir, "path": path})
        return "ab" * 32, None

    monkeypatch.setattr(DM, "digest", fake)
    return calls


def test_check_hashes_afresh(tmp_path, monkeypatch):
    from protenix_v1_opt import cli

    monkeypatch.setattr(K, "_ANNOUNCED", set())
    monkeypatch.setenv(_pin()["root_env"], _root(tmp_path))
    calls = _record_digest_calls(monkeypatch)
    cli.dry_run_report("exact")
    assert [c["refresh"] for c in calls] == [True] and calls[0]["memo_dir"] == K.digest_memo_dir()


def test_pred_and_the_activation_gate_read_the_memo(tmp_path, monkeypatch):
    from protenix_v1_opt import cli

    monkeypatch.setattr(K, "_ANNOUNCED", set())
    monkeypatch.setenv(_pin()["root_env"], _root(tmp_path))
    calls = _record_digest_calls(monkeypatch)
    monkeypatch.setattr(cli, "_run_stock", lambda stock_args, det: 0)
    assert cli.main(["pred", "--mode", "off", "--input", "x.json", "--out_dir", str(tmp_path / "o")]) == 0
    monkeypatch.setattr(K, "_DIGESTS", {})
    stack.gates(M.resolve("exact"), False)
    assert [c["refresh"] for c in calls] == [False, False]


def test_a_second_process_reads_the_memo_and_the_line_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(K, "_ANNOUNCED", set())
    root = _root(tmp_path, ckpt_bytes=777)
    w1 = K.frozen_weights_check(root)
    assert w1["cached_utc"] is None and len(w1["sha256"]) == 64
    memo = os.path.join(K.digest_memo_dir(), DM.MEMO_NAME)
    assert os.path.isfile(memo)
    monkeypatch.setattr(K, "_DIGESTS", {})
    monkeypatch.setattr(K, "_ANNOUNCED", set())
    w2 = K.frozen_weights_check(root)
    assert w2["sha256"] == w1["sha256"] and w2["cached_utc"] is not None
    err = capsys.readouterr().err.splitlines()
    assert (
        err[-1]
        == f"{R.PREFIX} weights sha256={w1['sha256'][:12]} {K.NOT_PINNED_WORDS} (checksum cached at {w2['cached_utc']})"
    )
    w3 = K.frozen_weights_check(root, refresh=True)
    assert w3["cached_utc"] is None and w3["sha256"] == w1["sha256"]


def test_the_digest_decides_not_the_stat_fields(tmp_path, monkeypatch):
    """Check that a stale cached hash is used until `refresh=True` recomputes it."""
    import json

    monkeypatch.setattr(K, "_ANNOUNCED", set())
    payload = b"pinned weights for this test"
    monkeypatch.setitem(_pin(), "checkpoint_sha256", hashlib.sha256(payload).hexdigest())
    root = _root(tmp_path, payload=payload)
    ckpt = K.stock_checkpoint(root, [])
    memo = os.path.join(K.digest_memo_dir(), DM.MEMO_NAME)
    os.makedirs(os.path.dirname(memo), exist_ok=True)
    with open(memo, "w") as fh:
        json.dump({DM.stat_key(ckpt): {"sha256": "0" * 64, "utc": "2000-01-01T00:00:00Z"}}, fh)
    assert K.frozen_weights_check(root)["pinned"] is False
    monkeypatch.setattr(K, "_DIGESTS", {})
    w = K.frozen_weights_check(root, refresh=True)
    assert (
        w["pinned"] is True
        and json.load(open(memo))[DM.stat_key(ckpt)]["sha256"] == hashlib.sha256(payload).hexdigest()
    )


def test_rank_processes_never_hash(tmp_path, monkeypatch):
    """Check that rank processes use the hash cache and never hash the weights."""
    from opt_core.mem.rowpair import launch as L

    monkeypatch.setattr(K, "_ANNOUNCED", set())
    root = _root(tmp_path, ckpt_bytes=555)
    monkeypatch.setenv(L.ENV_WORLD, "2")
    monkeypatch.setenv(L.ENV_RANK, "1")
    with pytest.raises(RuntimeError, match="cached checksum not found for weights file"):
        K.frozen_weights_check(root)
    monkeypatch.delenv(L.ENV_WORLD)
    monkeypatch.delenv(L.ENV_RANK)
    monkeypatch.setattr(K, "_DIGESTS", {})
    w0 = K.frozen_weights_check(root)
    monkeypatch.setenv(L.ENV_WORLD, "2")
    monkeypatch.setenv(L.ENV_RANK, "1")
    monkeypatch.setattr(K, "_DIGESTS", {})
    hashed = []
    monkeypatch.setattr(K, "sha256_file", lambda p: hashed.append(p) or "0" * 64)
    w1 = K.frozen_weights_check(root)
    assert w1["sha256"] == w0["sha256"] and hashed == [] and w1["cached_utc"] is not None


def _uncreatable_dir(tmp_path):
    """Return a directory path whose parent is a regular file.

    Unlike a read-only directory, it cannot be created even by root.
    """
    blocker = tmp_path / "not_a_dir"
    blocker.write_bytes(b"")
    return str(blocker / "memo")


def test_an_unwritable_memo_dir_is_named_once_and_the_run_proceeds(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(K, "_ANNOUNCED", set())
    monkeypatch.delenv(K.WEIGHTS_MEMO_ENV, raising=False)
    bad = _uncreatable_dir(tmp_path)
    monkeypatch.setenv(K.DIGEST_MEMO_ENV, bad)
    hashed = []
    real = K.sha256_file
    monkeypatch.setattr(K, "sha256_file", lambda p: hashed.append(p) or real(p))
    root = _root(tmp_path, ckpt_bytes=333)
    w = K.frozen_weights_check(root)
    err = capsys.readouterr().err
    assert w["cached_utc"] is None and len(w["sha256"]) == 64 and len(hashed) == 1
    assert err.count("Cannot write the weights checksum cache at %s" % bad) == 1 and "NOT PINNED" in err
    private = os.environ[K.WEIGHTS_MEMO_ENV]
    assert private != bad and os.path.isfile(os.path.join(private, DM.MEMO_NAME)) and K.digest_memo_dir() == private
    monkeypatch.setattr(K, "_DIGESTS", {})
    monkeypatch.delenv(K.WEIGHTS_MEMO_ENV)
    w2 = K.frozen_weights_check(root, refresh=True)
    assert w2["sha256"] == w["sha256"] and w2["cached_utc"] is None and len(hashed) == 2
    assert capsys.readouterr().err.count("Cannot write the weights checksum cache") == 1


def test_ranks_read_the_launchers_private_memo_when_the_configured_dir_is_unwritable(tmp_path, monkeypatch, capsys):
    from opt_core.mem.rowpair import launch as L

    monkeypatch.setattr(K, "_ANNOUNCED", set())
    monkeypatch.delenv(K.WEIGHTS_MEMO_ENV, raising=False)
    monkeypatch.setenv(K.DIGEST_MEMO_ENV, _uncreatable_dir(tmp_path))
    root = _root(tmp_path, ckpt_bytes=444)
    w0 = K.frozen_weights_check(root)
    assert K.WEIGHTS_MEMO_ENV in os.environ
    monkeypatch.setenv(L.ENV_WORLD, "2")
    monkeypatch.setenv(L.ENV_RANK, "1")
    monkeypatch.setattr(K, "_DIGESTS", {})
    monkeypatch.setattr(K, "sha256_file", lambda p: pytest.fail("a rank process hashed the weights"))
    w1 = K.frozen_weights_check(root)
    assert w1["sha256"] == w0["sha256"] and w1["cached_utc"] is not None
    other = _root(tmp_path / "other", ckpt_bytes=445)
    monkeypatch.setattr(K, "_DIGESTS", {})
    with pytest.raises(RuntimeError, match="cached checksum not found for weights file"):
        K.frozen_weights_check(other)


def test_the_memo_dir_precedence(monkeypatch):
    monkeypatch.setenv(K.DIGEST_MEMO_ENV, "/cache/root")
    monkeypatch.delenv(K.WEIGHTS_MEMO_ENV, raising=False)
    assert K.digest_memo_dir() == "/cache/root"
    monkeypatch.setenv(K.WEIGHTS_MEMO_ENV, "/explicit/memo")
    assert K.digest_memo_dir() == "/explicit/memo"
