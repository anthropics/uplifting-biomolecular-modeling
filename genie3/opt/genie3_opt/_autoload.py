"""Startup hook, loaded from a .pth file, that applies GENIE3_OPT.

In any mode but `off`, `genie3 generate` is re-run as `genie3_opt design`, and some other genie3
imports exit with an error. GENIE3_OPT_AUTOLOAD=0 disables this, but not the server allowlist in
`gate_servers`.
"""

from __future__ import annotations

import importlib.abc
import os
import sys
from typing import List, Optional

ENV_MODE, ENV_DISARM = "GENIE3_OPT", "GENIE3_OPT_AUTOLOAD"
ENV_GATED = "GENIE3_SERVERS_GATED"
UPSTREAM = "genie3"
UPSTREAM_SCRIPT, UPSTREAM_GENERATE = "genie3", "generate"
PATH_FLAGS = ("-c", "--config", "--log-dir")
FINDER = None


def design_argv(mode: str, argv: List[str], python: Optional[str] = None) -> Optional[List[str]]:
    """Return the `genie3_opt design` argv for a `genie3 generate` argv, else None."""
    if len(argv) < 2 or os.path.basename(argv[0]) != UPSTREAM_SCRIPT or argv[1] != UPSTREAM_GENERATE:
        return None
    rest, path_next = [], False
    for a in argv[2:]:  # Make path arguments absolute.
        if path_next:
            a, path_next = os.path.join(os.getcwd(), a), False
        elif a in PATH_FLAGS:
            path_next = True
        elif any(a.startswith(f + "=") for f in PATH_FLAGS if f.startswith("--")):
            f, v = a.split("=", 1)
            a = f + "=" + os.path.join(os.getcwd(), v)
        rest.append(a)
    return [python or sys.executable, "-m", "genie3_opt", "design", "--mode", mode] + rest


def importer_words(argv: List[str]) -> str:
    if not argv or not argv[0]:
        return "an embedded interpreter importing genie3"
    head = argv[0]
    if head == "-c":
        return "python -c …"
    if head == "-m":
        return "python -m " + (argv[1] if len(argv) > 1 else "<module>")
    base = os.path.basename(head)
    if base.endswith(".py"):
        return "python " + base
    return " ".join([base] + list(argv[1:2]))


def refused_line(mode_word: str, argv: List[str]) -> str:
    from .codes import TAG

    return (
        f"[{TAG}] NOT ACTIVE: {ENV_MODE}={mode_word!r} works with 'genie3 generate' and 'genie3 run', but not with "
        f"other code that imports genie3 ({importer_words(argv)}). To run it with the original Genie 3, set "
        f"{ENV_MODE}=off or {ENV_DISARM}=0."
    )


class _Finder(importlib.abc.MetaPathFinder):
    """Finder that handles the first import of genie3, then removes itself."""

    def __init__(self, mode: str):
        self.mode = mode
        self.fired = False

    def find_spec(self, fullname, path=None, target=None):
        if self.fired or not (fullname == UPSTREAM or fullname.startswith(UPSTREAM + ".")):
            return None
        self.fired = True
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        m = self.mode.strip().lower()
        if m in ("", "off"):
            return None
        from .codes import EXIT_NOT_ACTIVE, TAG

        command = importer_words(list(sys.argv))
        if command == "genie3 run":
            import shutil

            if os.path.realpath(shutil.which("genie3") or "") != os.path.realpath(sys.argv[0]):
                sys.stderr.write(
                    f"[{TAG}] NOT ACTIVE: 'genie3 run' calls the first genie3 on PATH, which is not {sys.argv[0]}. "
                    "Activate the environment where genie3-opt is installed.\n"
                )
                raise SystemExit(EXIT_NOT_ACTIVE)
            sys.stderr.write(
                f"[{TAG}] NOTE {ENV_MODE} speeds up the generation step of 'genie3 run'. Evaluation runs unchanged.\n"
            )
            return None
        if command in ("genie3 evaluate", "genie3 status", "genie3 train", "genie3 --help", "genie3 -h"):
            sys.stderr.write(f"[{TAG}] NOTE '{command}' runs unchanged. {ENV_MODE} only speeds up generation.\n")
            os.environ[ENV_DISARM] = "0"  # Disable the hook in workers, which import genie3 too.
            return None
        cmd = design_argv(m, list(sys.argv))
        if cmd is not None:
            sys.stderr.write(
                f"[{TAG}] NOTE {ENV_MODE}={self.mode!r} is set, so 'genie3 generate' runs as: "
                f"python {' '.join(cmd[1:])}\n"
            )
            sys.stderr.flush()
            try:
                os.environ["GENIE3_OPT_CALLER_DIR"] = os.getcwd()  # Must match `stack.ENV_CALLER_DIR`.
                os.environ[ENV_GATED] = "1"  # Treat a link to the command like the command itself.
                # Like `-m genie3_opt`, but without the current directory on sys.path.
                start = (
                    "import sys; sys.path[:] = filter(None, sys.path); from genie3_opt.__main__ "
                    "import main; sys.exit(main())"
                )
                os.execv(cmd[0], [cmd[0], "-c", start, *cmd[3:]])
            except OSError as e:
                sys.stderr.write(
                    f"[{TAG}] NOT ACTIVE: Couldn't start genie3-opt ({e}). To run the original Genie "
                    f"3, set {ENV_MODE}=off.\n"
                )
                sys.stderr.flush()
                raise SystemExit(EXIT_NOT_ACTIVE)
        sys.stderr.write(refused_line(self.mode, list(sys.argv)) + "\n")
        sys.stderr.flush()
        raise SystemExit(EXIT_NOT_ACTIVE)


def install(environ=None) -> bool:
    global FINDER
    environ = os.environ if environ is None else environ
    mode = environ.get(ENV_MODE)
    if mode is None or environ.get(ENV_DISARM) == "0" or FINDER is not None:
        return False
    FINDER = _Finder(mode)
    sys.meta_path.insert(0, FINDER)
    return True


def uninstall() -> None:
    global FINDER
    if FINDER is not None:
        try:
            sys.meta_path.remove(FINDER)
        except ValueError:
            pass
        FINDER = None


def _check_search(event, args) -> None:
    """Check colabfold_batch launches that would use ColabFold's public server.

    Check before launch, because ColabFold installed in another environment never loads this module.
    """
    if (
        event in ("os.posix_spawn", "os.system", "subprocess.Popen")
        and "colabfold_batch" in (command := str(args[:2]))
        and "--host-url" not in command
    ):
        import http.client

        http.client.HTTPConnection("api.colabfold.com")  # Runs the allowlist check without connecting.


def gate_servers() -> None:
    """Apply MODEL_OPT_SERVERS to `genie3`, one_gpu.py, scripts/problem/* and their subprocesses."""
    try:
        paths = [os.path.abspath(word) for word in sys.orig_argv[1:]]
    except OSError:  # abspath raises OSError if the current directory has been deleted.
        paths = sys.orig_argv[1:]
    if (is_child := os.environ.get(ENV_GATED)) or any(
        path.endswith(("/bin/genie3", "/genie3_opt/one_gpu.py")) or "/scripts/problem/" in path for path in paths
    ):
        os.environ[ENV_GATED] = "1"
        try:
            from opt_core import servers
        except ImportError:
            if not is_child:
                sys.stderr.write(
                    "[genie3-opt] WARNING: opt_core is missing or too old, so nothing stops ColabFold from sending "
                    "your sequences to its public server. Run 'bash run.sh install'.\n"
                )
            return
        servers.gate(
            "genie3-opt",
            "Before you rerun prepare.py, delete the incomplete dataset folder that it just created, or it will do "
            "nothing. To keep your target private, write its Genie 3 problem definition (JSON) by hand.",
        )
        if any("/scripts/problem/" in path for path in paths):
            sys.addaudithook(_check_search)


install()
gate_servers()
