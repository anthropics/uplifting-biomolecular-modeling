"""Run ChromBPNet's counts and JSD plots for `-bw` in helper processes.

Helpers are started with subprocess.Popen because forking a threaded process can deadlock, and
multiprocessing's spawn method re-imports the CLI script.
"""

import os, sys, pickle, select, struct, subprocess

KINDS = ("counts", "jsd")
STATE = {"workers": None, "note": None}
_HERE = os.path.dirname(os.path.abspath(__file__))


def _write_all(fd, data):
    view = memoryview(data)
    n = 0
    while n < len(view):
        n += os.write(fd, view[n:])


def _read_exact(fd, n):
    chunks = []
    got = 0
    while got < n:
        b = os.read(fd, n - got)
        if not b:
            raise EOFError
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


def send_frame(fd, obj):
    """Write one frame: an 8-byte big-endian length, then the pickled object."""
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    _write_all(fd, struct.pack("!Q", len(data)) + data)


def recv_frame(fd):
    (n,) = struct.unpack("!Q", _read_exact(fd, 8))
    return pickle.loads(_read_exact(fd, n))


def helper_main(kind, fd_in, fd_out):
    """Run plot jobs from fd_in and write replies to fd_out until stopped."""
    try:
        os.nice(5)
    except Exception:
        pass
    try:
        sys.stdin = open(os.devnull, "r")
    except Exception:
        pass
    reply = lambda obj: send_frame(fd_out, obj)
    try:
        import chrombpnet.training.metrics as metrics
        from matplotlib import pyplot
    except BaseException as e:  # noqa: BLE001  # Report the error to the main process, which raises.
        reply(("err", "could not import ChromBPNet's metrics module: %s: %s" % (type(e).__name__, str(e)[:200])))
        return
    reply(("ready", kind))
    while True:
        try:
            job = recv_frame(fd_in)
        except EOFError:
            os._exit(0)
        if job is None:
            os._exit(0)
        try:
            if kind == "counts":
                labels, preds, output_prefix, title = job
                sp, pe, mse = metrics.counts_metrics(labels, preds, output_prefix, title)
                reply(("ok", (float(sp), float(pe), float(mse))))
            else:
                jsd_pw, jsd_rnd, output_prefix, title = job
                metrics.plot_histogram(jsd_pw, jsd_rnd, output_prefix, title)
                reply(("ok", None))
        except BaseException as e:  # noqa: BLE001
            reply(("err", "%s: %s" % (type(e).__name__, str(e)[:300])))
        pyplot.close("all")  # Upstream leaves figures open, so close them between jobs.


class _Helper:
    def __init__(self, kind, env):
        self.kind = kind
        r_job, w_job = os.pipe()
        r_rep, w_rep = os.pipe()
        code = (
            "import sys; sys.path[:] = [%r, *filter(None, sys.path)]; from chrombpnet_fastkit import png_workers; "
            "png_workers.helper_main(%r, %d, %d)" % (os.path.dirname(_HERE), kind, r_job, w_rep)
        )
        self.proc = subprocess.Popen(
            [sys.executable, "-c", code], pass_fds=(r_job, w_rep), env=env, stdin=subprocess.DEVNULL, close_fds=True
        )
        os.close(r_job)
        os.close(w_rep)
        self.fd_job = w_job
        self.fd_rep = r_rep
        self.pending = 0
        self.ready = False

    def _recv(self, timeout):
        if not select.select([self.fd_rep], [], [], timeout)[0]:
            raise RuntimeError(
                "The %s plotting process did not respond within %.0f s (still running: %s)."
                % (self.kind, timeout, self.proc.poll() is None)
            )
        try:
            return recv_frame(self.fd_rep)
        except EOFError:
            raise RuntimeError(
                "The %s plotting process stopped unexpectedly (exit code %s)." % (self.kind, self.proc.poll())
            )

    def submit(self, args):
        if self.proc.poll() is not None:
            raise RuntimeError(
                "The %s plotting process is not running (exit code %s)." % (self.kind, self.proc.returncode)
            )
        if not self.ready:
            status, payload = self._recv(900.0)
            if status != "ready":
                raise RuntimeError("The %s plotting process did not start (%s: %s)." % (self.kind, status, payload))
            self.ready = True
        send_frame(self.fd_job, tuple(args))
        self.pending += 1

    def result(self, timeout=900.0):
        if not self.pending:
            raise RuntimeError("No %s plot was requested before result() was called." % self.kind)
        status, payload = self._recv(timeout)
        self.pending -= 1
        if status != "ok":
            raise RuntimeError("The %s plot failed: %s" % (self.kind, payload))
        return payload

    def stop(self):
        try:
            if self.fd_job >= 0:
                send_frame(self.fd_job, None)
                os.close(self.fd_job)
                self.fd_job = -1
        except Exception:
            pass
        try:
            self.proc.wait(5)
        except Exception:
            self.proc.kill()
        try:
            os.close(self.fd_rep)
        except Exception:
            pass


def start():
    """Spawn both helpers once, without `CHROMBPNET_DET_SUBPROCESS` in their environment."""
    if STATE["workers"] is not None:
        return STATE["workers"]
    env = dict(os.environ)
    env.pop("CHROMBPNET_DET_SUBPROCESS", None)
    STATE["workers"] = {k: _Helper(k, env) for k in KINDS}
    STATE["note"] = "two plotting processes started (pids %s)" % ",".join(
        str(w.proc.pid) for w in STATE["workers"].values()
    )
    return STATE["workers"]


def require():
    """Return the helpers, raising if they were not started."""
    if STATE["workers"] is None:
        raise RuntimeError(
            "The plotting processes are not running. Call png_workers.start() before importing TensorFlow or torch."
        )
    return STATE["workers"]


def stop():
    w = STATE["workers"]
    if w is None:
        return
    for h in w.values():
        try:
            send_frame(h.fd_job, None)
            os.close(h.fd_job)
            h.fd_job = -1
        except Exception:
            pass
    for h in w.values():
        h.stop()
    STATE["workers"] = None


def stamp():
    w = STATE["workers"]
    return {
        "shape": "two separate plotting processes",
        "started": STATE["note"],
        "alive": ({k: (h.proc.poll() is None) for k, h in w.items()} if w else None),
    }
