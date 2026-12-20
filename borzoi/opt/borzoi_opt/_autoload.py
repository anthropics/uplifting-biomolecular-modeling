"""Activate a `BORZOI_OPT` mode at interpreter start from a .pth file.

Running the pinned upstream borzoi_sad.py re-execs the kit's entry script instead. Other programs
get the optimizations patched into baskerville.dna and baskerville.seqnn when they import them.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import os
import sys

from . import ENV

EXIT_NOT_ACTIVE = 3
TRIGGER = "baskerville"
# Maps each patched module to the optimizations installed on it.
LIBRARY_TARGETS = {"baskerville.dna": "onehot_lut", "baskerville.seqnn": "graph_forward,copy_free_forward"}
LIBRARY_LEVERS = ("graph_forward", "copy_free_forward", "onehot_lut")
GENE_SCRIPTS = (
    "borzoi_sed.py",
    "borzoi_sed_shift.py",
    "borzoi_sed_replace.py",
    "borzoi_sed_paqtl_cov.py",
    "borzoi_sed_ipaqtl_cov.py",
)
_STATE = {"armed": False, "decision": None, "installed": {}, "announced": False}


def _main_script(argv=None) -> str:
    argv = sys.argv if argv is None else argv
    a0 = argv[0] if argv else ""
    if not a0 or a0 in ("-m", "-c", "-") or not os.path.isfile(a0):
        return ""
    return os.path.realpath(a0)


def _exec_argv(kit_entry: str, argv=None, orig=None) -> list:
    """Build the re-exec command, keeping interpreter flags where available."""
    argv = sys.argv if argv is None else argv
    orig = getattr(sys, "orig_argv", None) if orig is None else orig
    if orig and argv and argv[0] in orig:
        i = orig.index(argv[0])
        return [sys.executable] + list(orig[1:i]) + [kit_entry] + list(orig[i + 1 :])
    return [sys.executable, kit_entry] + list(argv[1:])


def decide(environ=None, argv=None) -> dict:
    """Decide what the hook should do for this process."""
    environ = os.environ if environ is None else environ
    mode = (environ.get(ENV) or "").strip().lower()
    if not mode or mode == "off":
        return {
            "action": "none",
            "mode": mode or None,
            "reason": "BORZOI_OPT is not set" if mode != "off" else "mode off: running the original code",
            "script": None,
        }
    from . import kit, modes

    if mode not in modes.MODES:
        return {
            "action": "refuse",
            "mode": mode,
            "reason": f"unknown mode {mode!r} in {modes.ENV} (expected {'|'.join(modes.MODES)})",
            "script": None,
        }
    script = _main_script(argv)
    base = os.path.basename(script) if script else ""
    argv_ = sys.argv if argv is None else argv
    program = script or (argv_[0] if argv_ else "")
    if base != kit.ENTRY:
        return {
            "action": "engage",
            "mode": mode,
            "reason": (
                f"{program or 'this program'} is not {kit.ENTRY}; {', '.join(LIBRARY_TARGETS)} will "
                "be optimized when imported"
            ),
            "script": script,
            "program": program,
        }
    if kit.is_kit_entry(script):
        rep = modes.resolve(mode, environ=environ, route="env", read_gpu=False)
        return {"action": "active", "mode": mode, "reason": rep.get("reason"), "report": rep, "script": script}
    stock = kit.check_stock(kit.ENTRY, None, environ)
    if not stock["ok"] or os.path.realpath(stock["entry"]) != script:
        sha = kit.sha256_file(script) if os.path.isfile(script) else None
        pin = (kit.stock_script_pin(kit.ENTRY) or {}).get("sha256")
        if sha and pin and sha == pin:
            pass
        else:  # Run a modified script as written, since replacing it would drop its edits.
            return {
                "action": "engage",
                "mode": mode,
                "reason": (
                    f"{script} differs from the pinned version of {kit.ENTRY} (sha256 "
                    f"{str(sha)[:12]}…, expected {str(pin)[:12]}…). It runs as written, with the baskerville "
                    f"optimizations but not those for {kit.ENTRY}"
                ),
                "script": script,
                "program": script,
            }
    rep = modes.resolve(mode, environ=environ, route="env", read_gpu=False)
    if not rep["ok"]:
        return {"action": "refuse", "mode": mode, "reason": rep["reason"], "report": rep, "script": script}
    return {"action": "swap", "mode": mode, "reason": None, "report": rep, "script": script, "kit_entry": rep["entry"]}


class _EngageOnImport(importlib.abc.MetaPathFinder):
    """Patch the baskerville modules with the kit's optimizations on import."""

    def __init__(self, mode: str, program: str):
        self.mode, self.program, self._busy = mode, program, set()

    def find_spec(self, name, path=None, target=None):
        if name not in LIBRARY_TARGETS or name in self._busy or name in _STATE["installed"]:
            return None
        self._busy.add(name)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self._busy.discard(name)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PatchingLoader(spec.loader, name, self)
        return spec

    def installed(self, name, module):
        from . import kit, modes, report

        if not _STATE["announced"]:
            rep = modes.resolve(self.mode, route="hook", read_gpu=False)
            _STATE["report"] = rep
            if not rep["ok"]:
                if self in sys.meta_path:
                    sys.meta_path.remove(self)
                    report.log(report.runs_as_off_line(rep))
                return
            report.log(report.hook_active_line(rep, self.program, LIBRARY_LEVERS))
            _STATE["announced"] = True
            import atexit

            atexit.register(_hook_exit, self.mode, self.program)
        kitlib = _kitlib(kit.frozen_dir())
        if name == "baskerville.dna":
            _STATE["installed"][name] = importlib.import_module("kitlib.onehot").install()
        elif name == "baskerville.seqnn":
            _STATE["installed"][name] = importlib.import_module("kitlib.forward").install_class(module.SeqNN)
            if os.path.basename(self.program or "") == kit.ENTRY:
                report.log(f"{report.PREFIX} WARNING: a speedup is off: {kit.ENTRY} has been edited")
            if os.path.basename(self.program or "") in GENE_SCRIPTS:
                importlib.import_module("kitlib.pitfalls").rescue_gene_scores()


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, real, name, finder):
        self.real, self.name, self.finder = real, name, finder

    def create_module(self, spec):
        return self.real.create_module(spec)

    def exec_module(self, module):
        self.real.exec_module(module)
        self.finder.installed(self.name, module)


def engage(mode: str, program: str, rep=None) -> list:
    """Enable the import hook and return the names of modules patched so far."""
    finder = next((f for f in sys.meta_path if isinstance(f, _EngageOnImport)), None)
    if finder is None:
        finder = _EngageOnImport(mode, program)
        sys.meta_path.insert(0, finder)
        _STATE["armed"] = True
    if rep is not None and not _STATE["announced"]:
        from . import report

        _STATE["report"] = rep
        rep["route"] = "hook"
        report.log(report.hook_active_line(rep, program, LIBRARY_LEVERS))
        _STATE["announced"] = True
        import atexit

        atexit.register(_hook_exit, mode, program)
    for name in LIBRARY_TARGETS:
        if name in sys.modules and name not in _STATE["installed"]:
            finder.installed(name, sys.modules[name])
    return sorted(_STATE["installed"])


def _kitlib(frozen_dir: str):
    """Import `kitlib` from the given directory without adding it to sys.path."""
    if "kitlib" in sys.modules:
        return sys.modules["kitlib"]
    init = os.path.join(frozen_dir, "kitlib", "__init__.py")
    spec = importlib.util.spec_from_file_location("kitlib", init, submodule_search_locations=[os.path.dirname(init)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kitlib"] = mod
    spec.loader.exec_module(mod)
    return mod


def _hook_exit(mode: str, program: str) -> None:
    from . import report

    inst = _STATE["installed"]
    report.log_verbose(report.hook_exit_line(mode, program, inst.get("baskerville.seqnn"), inst.get("baskerville.dna")))


def _exit(code: int) -> None:
    """Flush output and exit immediately, without raising SystemExit."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def install(environ=None, argv=None, do_exec=True) -> dict:
    if environ is None and os.environ.get(ENV, "").strip().lower() == "exact":
        from . import modes

        modes.drop_kit_variables()
    d = decide(environ, argv)
    _STATE["decision"] = d
    if d["action"] == "none":
        return d
    from . import modes, report

    # The mode is known but can't be enabled, so the original script runs.
    if d["action"] == "refuse" and "report" in d:
        report.log(report.runs_as_off_line(d["report"]))
        return d
    if d["action"] == "refuse":
        report.log(f"{report.PREFIX} NOT ACTIVE: {d['reason']} (mode={d['mode']})")
        if do_exec:
            _exit(EXIT_NOT_ACTIVE)
        return d
    if d["action"] == "engage":
        if not _STATE["armed"]:
            sys.meta_path.insert(0, _EngageOnImport(d["mode"], d.get("program") or ""))
            _STATE["armed"] = True
        return d
    if d["action"] == "active":  # The kit's script was run directly, so just set the mode's environment variables.
        rep = d["report"]
        report.log(report.activation_line(rep))
        if not rep["ok"]:
            if do_exec:
                _exit(EXIT_NOT_ACTIVE)
            return d
        target = os.environ if environ is None else environ
        target.update(rep["env"])
        d["env"] = {k: target[k] for k in sorted(rep["env"])}
        return d
    # Swap: re-exec the kit's entry script.
    rep = d["report"]
    env = dict(os.environ if environ is None else environ)
    env.pop(modes.ENV, None)  # Unset the mode variable so the hook stays inactive after the exec.
    env.update(rep["env"])
    cmd = _exec_argv(d["kit_entry"], argv)
    d["exec"] = cmd
    d["env"] = {k: env[k] for k in sorted(rep["env"])}
    report.log_verbose(report.swap_line(d["mode"], d["script"], d["kit_entry"]))
    report.log(report.activation_line(rep))
    if do_exec:
        sys.stdout.flush()
        sys.stderr.flush()
        os.execve(cmd[0], cmd, env)
    return d


# Runs once per process, when the .pth file imports this module.
STARTUP = install()
