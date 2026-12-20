"""Test that `host_wait_refusal` distinguishes a store timeout from a lost connection."""

from __future__ import annotations

import datetime
import os
import select
import signal
import socket
import subprocess
import sys
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from opt_core.mem.rowpair import dist as D  # noqa: E402


class DistStoreError(RuntimeError):  # Stubs with torch's exception names, which `host_wait_refusal` reads.
    pass


class DistNetworkError(RuntimeError):
    pass


@pytest.mark.parametrize(
    "exc,timeout_s,waited_s,expect",
    [
        (
            DistStoreError("wait timeout after 10000ms, keys: /rowpair/host/feats/0"),
            10.0,
            10.02,
            "no rank signalled it within 10.0s (DistStoreError)",
        ),
        (RuntimeError("Socket Timeout"), 1800.0, 1799.5, "no rank signalled it within 1800.0s (RuntimeError)"),
        (
            DistStoreError("wait timeout after 300000ms"),
            1800.0,
            300.0,
            "no rank signalled it within 1800.0s (DistStoreError)",
        ),
        (RuntimeError("Broken pipe"), 60.0, 59.0, "no rank signalled it within 60.0s (RuntimeError)"),
        (
            DistNetworkError("Connection reset by peer"),
            1800.0,
            1.2,
            (
                "the store became unreachable after 1.2s, before the 1800.0s timeout. With a tcp:// rendezvous, this "
                "means the rank hosting the store exited (DistNetworkError: Connection reset by peer)"
            ),
        ),
        (
            RuntimeError("failed to recv, got 0 bytes"),
            600.0,
            42.0,
            (
                "the store became unreachable after 42.0s, before the 600.0s timeout. With a tcp:// rendezvous, this "
                "means the rank hosting the store exited (RuntimeError: failed to recv, got 0 bytes)"
            ),
        ),
    ],
)
def test_host_wait_refusal_words(exc, timeout_s, waited_s, expect):
    words = D.host_wait_refusal("feats/0", timeout_s, waited_s, exc)
    assert words == f"host_wait('feats/0'): {expect}", words


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_a_killed_store_master_is_worded_as_a_lost_store_not_a_timeout():
    torch = pytest.importorskip("torch")
    import torch.distributed as td

    if not td.is_available():
        pytest.skip("torch.distributed not available")
    port = _free_port()
    master = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import datetime, sys, time, torch.distributed as td; "
            f"s = td.TCPStore('127.0.0.1', {port}, 2, True, datetime.timedelta(seconds=120), wait_for_workers=False); "
            "print('up', flush=True); time.sleep(120)",
        ],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        # Time out so a stalled master fails the test instead of hanging it.
        ready, _, _ = select.select([master.stdout], [], [], 60.0)
        assert ready and master.stdout.readline().strip() == "up"
        client = td.TCPStore("127.0.0.1", port, 2, False, datetime.timedelta(seconds=60))
        t0 = time.monotonic()
        with pytest.raises(Exception) as ei:
            client.wait(["rowpair/host/never"], datetime.timedelta(seconds=3.0))
        waited = time.monotonic() - t0
        words = D.host_wait_refusal("never", 3.0, 0.0, ei.value)
        assert "no rank signalled it within 3.0s" in words and waited >= 2.5, (words, waited, repr(ei.value))
        os.killpg(master.pid, signal.SIGKILL)
        master.wait(10)
        t0 = time.monotonic()
        with pytest.raises(Exception) as ei:
            client.wait(["rowpair/host/feats/0"], datetime.timedelta(seconds=30.0))
        waited = time.monotonic() - t0
        words = D.host_wait_refusal("feats/0", 30.0, waited, ei.value)
        assert (
            waited < 20.0
            and "the store became unreachable after" in words
            and "before the 30.0s timeout" in words
            and "the rank hosting the store exited" in words
        ), (words, waited)
    finally:
        if master.poll() is None:
            os.killpg(master.pid, signal.SIGKILL)
            master.wait(10)
