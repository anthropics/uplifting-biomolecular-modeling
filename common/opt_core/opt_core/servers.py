# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Block connections to known public MSA and template servers unless the user allows them."""

import _signal as signal  # Importing `signal` would slow every process's startup.
import os
import sys
import time
from importlib.machinery import PathFinder

ENV = "MODEL_OPT_SERVERS"
SEARCHES = {"api.colabfold.com", "protenix-server.com"}
STRUCTURES = {"rcsb.org"}
STOP = getattr(signal, "SIGRTMAX", signal.SIGUSR2)
_words, _templates, _packages, _choices, _named, _stopped_at = [], set(), set(), [], set(), -1.0


def gate(tag, other_ways, templates=(), chosen=list, packages=()):
    """Start checking server connections.

    If every call passes `templates` or `packages`, processes importing none of those packages go unchecked.
    """
    first = not _words
    _words[:] = tag, other_ways
    _templates.update(templates), _choices.append(chosen)
    # `sys` is always imported, so a call that names no package checks every process.
    _packages.update([*templates, *packages] or ["sys"])
    if first and "http.client" in sys.modules:
        import http.client

        _patch(http.client)
    elif first:
        sys.meta_path.insert(0, ServerGate())
    try:
        signal.signal(STOP, _stop)
    except ValueError:
        pass


def allow(host):
    """Allow a host for this process and its child processes.

    Call this only when the user's own flag or setting asks for that host.
    """
    os.environ[ENV] = f"{os.environ.get(ENV, '')},{host}".lstrip(",")


def unused_edit(modules):
    """Return the path of an unused copy of one of `modules` that seems to choose another MSA server."""
    import contextlib
    import importlib.util
    import re
    from collections import Counter

    def lines(path):
        with open(path, errors="replace") as file:
            return Counter(filter(None, (line.partition("#")[0].strip() for line in file)))

    def hosts(*code):
        return {*map(_plain, re.findall(r"[\"']https?://([\w.{-]+)", " ".join(code)))}

    for name in modules:
        for folder in ("", *os.environ.get("PYTHONPATH", "").split(":")):
            if os.path.isfile(copy := os.path.join(folder, *name.split(".")) + ".py"):
                with contextlib.suppress(AttributeError, OSError, TypeError, ValueError):
                    used, unused = lines(importlib.util.find_spec(name).origin), lines(copy)
                    public, changed = {line for line in used if hosts(line) & SEARCHES}, set(used - unused)
                    added = hosts(*unused) - hosts(*used) - SEARCHES - STRUCTURES
                    # The copy has a new address or no public one, or changes only lines that name a public server.
                    if public and (added or not hosts(*unused) & SEARCHES or changed and changed <= public):
                        return os.path.abspath(copy)


class ServerGate:
    def find_spec(self, name, path=None, target=None):  # Runs under the import lock, so it must import nothing.
        if name == "http.client":
            spec = PathFinder.find_spec(name, path)
            spec.loader.exec_module = lambda client, load=spec.loader.exec_module: load(client) or _patch(client)
            return spec


def _patch(client):
    def checked(stock):
        return lambda self, host, *args, **kwargs: _check(_plain(host)) or stock(self, host, *args, **kwargs)

    def putrequest(self, method, url, *args, stock=client.HTTPConnection.putrequest, **kwargs):
        if str(url).lower().startswith("http://"):  # Proxied HTTP requests carry the real host in the URL.
            _check(_plain(url.split("/")[2].rpartition("@")[2]))
        return stock(self, method, url, *args, **kwargs)

    for name in "__init__", "set_tunnel":  # `set_tunnel` receives the real host when a proxy is used, so check it too.
        setattr(client.HTTPConnection, name, checked(getattr(client.HTTPConnection, name)))
    client.HTTPConnection.putrequest = putrequest


def _plain(host):
    host = str(host).lower().partition(":")[0]
    return "rcsb.org" if host.endswith(".rcsb.org") else host


def _check(host):
    allowed, frame = [*map(_plain, os.environ.get(ENV, "").replace(",", " ").split())], sys._getframe()
    allowed += [one for chosen in _choices for one in chosen()]
    while frame and (caller := str(frame.f_globals.get("__name__")).partition(".")[0]) not in _packages:
        frame = frame.f_back
    if not (frame or any(name in sys.modules for name in _packages)):
        return
    template = host in STRUCTURES and caller in _templates
    if host not in allowed and (host in SEARCHES or template and SEARCHES.isdisjoint(allowed)):
        what = "your sequences" if host in SEARCHES else "the names of your template hits"
        also = (
            " That also allows sending the names of your template hits to public servers."
            if _templates and host in SEARCHES
            else ""
        )
        print(
            "\n"
            f"[{_words[0]}] STOPPED before sending {what} to {host}. To allow that, set "
            f"{ENV}={host}.{also} {_words[1]}",
            file=sys.stderr,
            flush=True,
        )
        _stop()
    if host in SEARCHES - _named:
        if copy := unused_edit(name for name in list(sys.modules) if name.partition(".")[0] in _packages):
            print(
                f"\n[{_words[0]}] STOPPED before sending your sequences to {host}. {copy} seems to choose another "
                "server, but this run doesn't use that file. Choose your server with the model's option, YAML setting "
                f"or environment variable instead. To use {host}, run without that copy of the model in your working "
                "directory or PYTHONPATH.",
                file=sys.stderr,
                flush=True,
            )
            _stop()
        _named.add(host)
        print(f"\n[{_words[0]}] Sending sequences to the public server {host}", file=sys.stderr, flush=True)


def _dropped(error):
    """Retry `_stop` when Python drops a SystemExit raised in a finalizer or fork callback.

    Don't retry during interpreter shutdown, where it would interrupt exit cleanup.
    """
    import threading

    global _stopped_at
    if error.exc_type is SystemExit and not threading._SHUTTING_DOWN:
        threading.Timer(0.1, _stop).start()
        _stopped_at = -1.0
        return True


def _end_other_ranks():
    """At exit, kill Lightning's processes on other GPUs and skip its teardown, which would wait for them."""
    import atexit
    import threading
    import traceback

    if all(frame.f_code.co_name != "prepare_data" for frame, _ in traceback.walk_stack(sys._getframe())):
        return  # Outside Lightning's `prepare_data` step, they may have results to save.
    distributed = sys.modules.get("lightning_fabric.utilities.distributed")
    atexit.unregister(getattr(distributed, "_destroy_dist_connection", None))
    for thread in threading.enumerate():
        # Take each one off the list of Lightning's monitor thread, which would otherwise kill this process too.
        while ranks := getattr(thread, "_child_processes", None):
            atexit.register(ranks.pop().kill)  # Killing them now would replace SystemExit with a RuntimeError.


def _stop(signalled=None, _frame=None):
    import contextlib
    import multiprocessing
    import threading

    global _stopped_at
    if threading.current_thread() is not threading.main_thread():
        signal.pthread_kill(threading.main_thread().ident, STOP)
    elif signalled and (time.monotonic() - _stopped_at < 1 or sys.exc_info()[0] is SystemExit):
        # Ignore repeated stop signals so they don't interrupt the exit.
        return
    else:
        _stopped_at = time.monotonic()
        _end_other_ranks()
        if signalled:
            signal.signal(signal.SIGCHLD, signal.SIG_DFL)  # Torch's SIGCHLD handler would raise during exit.
            sys.unraisablehook = lambda error, usual=sys.unraisablehook: _dropped(error) or usual(error)
            # Kill non-daemon children after 3 seconds, since the exit would wait for them.
            late = threading.Timer(
                3,
                lambda *children: [child.daemon or child.kill() for child in children],
                multiprocessing.active_children(),
            )
            late.daemon = True
            # Starting a thread can raise RuntimeError once Python is shutting down.
            with contextlib.suppress(RuntimeError):
                late.start()
        with contextlib.suppress(OSError):
            # Signal the parent several times, since its waiting main thread can miss one.
            for _ in range(5 if (parent := multiprocessing.parent_process()) else 0):
                os.kill(parent.pid, STOP), time.sleep(0.1)
        if parent and (pool := sys.modules.get("multiprocessing.pool")):
            pool.Exception = Exception, SystemExit  # Catch SystemExit in pool workers, or Pool.join() hangs.
    raise SystemExit(3)  # Use SystemExit, since upstream would catch an Exception and continue.
