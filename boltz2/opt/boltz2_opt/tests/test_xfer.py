"""Tests for sending large CPU tensor storages through files, and for prefetch timeouts."""

import multiprocessing as mp
import os
import pickle
import time

import pytest

torch = pytest.importorskip("torch")

from .. import prefetch as PF  # noqa: E402
from .. import xfer as XF  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    XF.reset_for_tests()
    for k in (XF.ENV_WORD, XF.ENV_MIN_MIB, XF.ENV_DIR, PF.HELPER_TIMEOUT_ENV, PF.LOADER_TIMEOUT_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(XF.ENV_DIR, str(tmp_path / "xfer"))
    yield
    XF.reset_for_tests()


def _dumps(obj) -> bytes:
    from multiprocessing.reduction import ForkingPickler

    return bytes(ForkingPickler.dumps(obj))


def _tree():
    base = torch.arange(2 * 3 * 4, dtype=torch.float32).view(2, 3, 4)
    return {
        "f32_view": base[:, 1:, ::2],
        "i64": torch.arange(10_000, dtype=torch.int64).view(100, 100),
        "bool": torch.tensor([True, False, True, True]),
        "u8": torch.full((7,), 200, dtype=torch.uint8),
        "empty": torch.empty(0, dtype=torch.float32),
        "nested": [torch.ones(3, dtype=torch.float64) * 2.5, {"k": torch.zeros(2, 2, dtype=torch.int32)}],
        "plain": {"name": "rec", "n": 3},
    }


def _same(x, y, path="t"):
    if isinstance(x, dict):
        assert isinstance(y, dict) and set(x) == set(y), path
        for k in x:
            _same(x[k], y[k], f"{path}.{k}")
    elif isinstance(x, (list, tuple)):
        assert type(x) is type(y) and len(x) == len(y), path
        for i, (a, b) in enumerate(zip(x, y)):
            _same(a, b, f"{path}[{i}]")
    elif isinstance(x, torch.Tensor):
        assert isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape, path
        assert x.stride() == y.stride() and x.storage_offset() == y.storage_offset(), (
            path,
            x.stride(),
            y.stride(),
            x.storage_offset(),
            y.storage_offset(),
        )
        assert torch.equal(x, y), path
    else:
        assert x == y, path


def test_words_floor_and_directory(monkeypatch, tmp_path):
    assert (
        XF.word({}) == "auto" and XF.word({XF.ENV_WORD: " FILE "}) == "file" and XF.word({XF.ENV_WORD: "shm"}) == "shm"
    )
    with pytest.raises(XF.Refused):
        XF.word({XF.ENV_WORD: "disk"})
    assert XF.min_bytes({}) == XF.MIN_BYTES_DEFAULT == 4 << 30 and XF.min_bytes({XF.ENV_MIN_MIB: "16"}) == 16 << 20
    with pytest.raises(XF.Refused):
        XF.min_bytes({XF.ENV_MIN_MIB: "lots"})
    assert XF.xfer_dir({XF.ENV_DIR: str(tmp_path / "d")}) == str(tmp_path / "d")
    wd = tmp_path / "kit"
    wd.mkdir()
    assert XF.xfer_dir({XF.WORKDIR_ENV: str(wd)}) == str(wd / XF.SUBDIR)
    assert os.path.basename(XF.xfer_dir({})).startswith("bz2xfer_")
    assert "invalid value" not in " ".join(PF.problems({PF.SWITCH: "persistent", XF.ENV_WORD: "disk"})) and PF.problems(
        {PF.SWITCH: "persistent", XF.ENV_WORD: "disk"}
    )
    assert PF.problems({PF.SWITCH: "persistent"}) == []
    monkeypatch.setenv(XF.ENV_WORD, "shm")
    assert XF.install() is False and not XF.installed() and XF.describe()["word"] == "shm"
    from multiprocessing.reduction import ForkingPickler
    from torch.multiprocessing import reductions as TR

    assert ForkingPickler._extra_reducers[torch.UntypedStorage] is TR.reduce_storage
    assert not XF.goes_by_file(1 << 40)


def test_file_word_round_trip_in_one_process(monkeypatch, tmp_path):
    monkeypatch.setenv(XF.ENV_WORD, "file")
    assert XF.install() is True and XF.describe()["word"] == "file" and XF.describe()["min_mib"] == 0
    tree = _tree()
    blob = _dumps(tree)
    d = tmp_path / "xfer"
    files = sorted(os.listdir(d))
    st = XF.stats()
    assert st["files_written"] == len(files) == 6 and st["delegated"] == 1, (st, files)
    want = sum(
        t.untyped_storage().nbytes()
        for t in (tree["f32_view"], tree["i64"], tree["bool"], tree["u8"], tree["nested"][0], tree["nested"][1]["k"])
    )
    assert st["bytes_written"] == want == PF.batch_bytes(tree) and all(
        f.startswith(f"st_{os.getpid()}_") for f in files
    ), (st, want)
    back = pickle.loads(blob)
    _same(tree, back)
    assert os.listdir(d) == [] and XF.stats()["files_read"] == 6 and XF.stats()["bytes_read"] == want
    assert back["f32_view"].untyped_storage().nbytes() == tree["f32_view"].untyped_storage().nbytes() == 2 * 3 * 4 * 4
    assert XF.cleanup() is None and d.exists()


def test_auto_floor_splits_by_size(monkeypatch, tmp_path):
    monkeypatch.setenv(XF.ENV_MIN_MIB, "1")
    assert XF.install() is True and XF.describe() == {
        "word": "auto",
        "min_mib": 1,
        "dir": str(tmp_path / "xfer"),
        "installed": True,
    }
    small, big = torch.ones(1000, dtype=torch.float32), torch.ones((2 << 20) // 4 + 3, dtype=torch.float32)
    assert (
        not XF.goes_by_file(small.untyped_storage().nbytes())
        and XF.goes_by_file(big.untyped_storage().nbytes())
        and not XF.goes_by_file(1 << 30, "cuda")
    )
    blob = _dumps({"small": small, "big": big})
    st = XF.stats()
    assert (
        st["files_written"] == 1
        and st["delegated"] == 1
        and st["bytes_written"] == big.untyped_storage().nbytes() == (2 << 20) + 12
    )
    back = pickle.loads(blob)
    assert torch.equal(back["big"], big) and torch.equal(back["small"], small)
    assert XF.stats()["files_read"] == 1
    keep = {k: PF.STATE[k] for k in ("installed", "feats_bytes_max", "helper_xfer")}
    PF.STATE.update(installed=True, feats_bytes_max=3 << 30, helper_xfer="auto")
    try:
        xl = PF.xfer_line()
        assert (
            xl.startswith(
                "[boltz2-opt] XFER lever=prefetch word=auto min_mib=1 feats_gib_max=3.00 files_read=1 gib_read="
            )
            and " helper=auto helper_timeout_s=3600 loader_timeout_s=1800 dir=" in xl
        ), xl
        assert "xfer" not in PF.line() and "feats_gib" not in PF.line(), PF.line()
        from .. import report as REP

        ev = {"prefetch_report": dict(PF.report())}
        lines = REP.xfer_lines(ev)
        assert (
            len(lines) == 1
            and lines[0].startswith(
                "[boltz2-opt] XFER lever=prefetch word=auto min_mib=1 feats_gib_max=3.0 files_read=1 "
            )
            and "helper=auto helper_timeout_s=3600.0 loader_timeout_s=1800.0" in lines[0]
        ), lines
        assert (
            REP.xfer_lines({"prefetch_report": {k: v for k, v in ev["prefetch_report"].items() if k != "xfer"}})
            == []
            == REP.xfer_lines({})
        )
    finally:
        PF.STATE.update(keep)


BOUND = 1 << 20  # Simulated /dev/shm capacity in bytes.


def _tiny_shm(storage):
    """Pickle a storage as torch does, failing as if /dev/shm were full above BOUND."""
    from torch.multiprocessing import reductions as TR

    if storage.nbytes() > BOUND:
        raise RuntimeError(
            f"unable to allocate shared memory(shm) for file </torch_{os.getpid()}_0_0>: No space left on device (28)"
        )
    return TR.reduce_storage(storage)


def _child_send(q, word, min_mib, xdir):
    torch.set_num_threads(1)  # OpenMP thread pools do not survive fork.
    os.environ[XF.ENV_WORD] = word
    os.environ[XF.ENV_MIN_MIB] = str(min_mib)
    os.environ[XF.ENV_DIR] = xdir
    XF.reset_for_tests()
    XF.install()
    from multiprocessing.reduction import ForkingPickler

    if word == "shm":
        ForkingPickler.register(torch.UntypedStorage, _tiny_shm)
    else:
        XF._STATE["orig"] = _tiny_shm
    big = torch.arange((8 << 20) // 8, dtype=torch.int64)
    q.put({"big": big, "small": torch.arange(64, dtype=torch.int32), "tag": word})
    time.sleep(30)  # Stay alive so the parent must rely on a bounded wait.


@pytest.mark.parametrize("word", ["auto", "shm"])
def test_storage_bigger_than_the_shm_bound_across_processes(word, tmp_path, monkeypatch):
    monkeypatch.setenv(XF.ENV_MIN_MIB, "1")
    XF.install()
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_child_send, args=(q, word, 1, str(tmp_path / "xfer")), daemon=True)
    p.start()
    try:
        t0 = time.monotonic()
        if word == "auto":
            got = q.get(timeout=20)
            assert (
                got["tag"] == "auto"
                and torch.equal(got["big"], torch.arange((8 << 20) // 8, dtype=torch.int64))
                and got["small"].tolist() == list(range(64))
            )
            assert XF.stats()["files_read"] == 1 and os.listdir(tmp_path / "xfer") == []
        else:
            import queue as _queue

            with pytest.raises(_queue.Empty):
                q.get(timeout=5)
            assert p.is_alive() and time.monotonic() - t0 < 20
    finally:
        p.kill()
        p.join(5)


def test_helper_that_never_answers_is_helper_timeout():
    a, b = mp.Pipe()
    h = PF.Helper.__new__(PF.Helper)
    h.conn, h.pid, h.alive = a, os.getpid(), (lambda: True)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match=r"^helper_timeout:1s$"):
        h.result(seq=1, poll_s=0.2, timeout_s=1.0)
    assert time.monotonic() - t0 < 5
    h.alive = lambda: False
    with pytest.raises(RuntimeError, match=r"^helper_died:gone$"):
        h.result(seq=1, poll_s=0.1, timeout_s=60.0)
    b.close()
    a.close()


def test_deadline_seconds_from_the_environment(monkeypatch):
    assert (
        PF.helper_timeout_s() == PF.HELPER_TIMEOUT_S == 3600.0
        and PF.loader_timeout_s() == PF.LOADER_TIMEOUT_S == 1800.0
    )
    monkeypatch.setenv(PF.LOADER_TIMEOUT_ENV, "2.5")
    monkeypatch.setenv(PF.HELPER_TIMEOUT_ENV, "nope")
    assert PF.loader_timeout_s() == 2.5 and PF.helper_timeout_s() == 3600.0


class _NeverDelivers(torch.utils.data.Dataset):
    def __len__(self):
        return 1

    def __getitem__(self, i):
        time.sleep(60)
        return {"i": i}


class _DeadHelper:
    pid = 0

    def alive(self):
        return True

    def submit(self, kwargs, base_seed, num_workers, states=None):
        return 1

    def result(self, seq, **_):
        raise RuntimeError("helper_died:exitcode=-9")


def test_fallback_loader_that_never_delivers_fails_by_name(monkeypatch):
    monkeypatch.setenv(PF.LOADER_TIMEOUT_ENV, "2")
    keep = {k: PF.STATE[k] for k in ("helper", "refused", "fallback", "fallback_by", "base_seed_draws", "pin")}
    PF.STATE.update(helper=_DeadHelper(), refused=None, pin=False)
    try:
        loader = PF.PrefetchLoader(_NeverDelivers(), (lambda xs: xs[0]), {}, num_workers=1, pin=False)
        it = iter(loader)
        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as ei:
            next(it)
        msg = str(ei.value)
        assert msg.startswith(
            "[boltz2-opt prefetch] FAILED: the original DataLoader this input fell back to "
            "(fallback_by=helper_died:exitcode=-9) delivered no batch"
        ), msg
        assert "BOLTZ_OPT_LOADER_TIMEOUT_S=2s" in msg and time.monotonic() - t0 < 30, (msg, time.monotonic() - t0)
        assert PF.STATE["fallback_by"].get("helper_died:exitcode=-9") == 1
    finally:
        it.fallback_iter = None
        PF.STATE.update(keep)
