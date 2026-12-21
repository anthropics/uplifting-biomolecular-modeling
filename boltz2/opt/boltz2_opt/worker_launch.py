"""Run a Boltz-2 worker script with opt_core kernels and optimization hooks installed.

Usage:
    python -m boltz2_opt.worker_launch [--route NAME[,NAME]] [--attach NAME[,NAME]] [--kernels-route R --kernels-expect SPEC ...] -- <script.py> <args...>
"""

import functools
import importlib.abc
import importlib.util
import json
import os
import runpy
import sys
from typing import Optional

EXIT_REFUSED = 3
CALLER_CWD_ENV = "BOLTZ_OPT_CALLER_CWD"  # Caller's working directory, where relative paths in input YAMLs resolve.
WORKDIR_ENV = "BOLTZ_OPT_WORKDIR"  # Directory for the worker's records, usually `<out_dir>/_kit`.
FIXES_ENV = "BOLTZ_OPT_UPSTREAM_FIXES"


def enter_invoking_dir(launch_dir: str) -> str:
    """Add `launch_dir` to sys.path and chdir to the caller's directory."""
    launch_dir = os.path.abspath(launch_dir)
    os.environ.setdefault(WORKDIR_ENV, launch_dir)
    if launch_dir not in sys.path:
        sys.path.insert(0, launch_dir)
    dest = os.environ.get(CALLER_CWD_ENV)
    if dest and os.path.realpath(dest) != os.path.realpath(launch_dir):
        if os.path.isdir(dest):
            os.chdir(dest)
            sys.stderr.write(
                f"[boltz2-opt] worker cwd={dest} (relative paths in the input YAMLs are resolved from here, as in "
                f"boltz predict), kit directory {launch_dir}\n"
            )
        else:
            sys.stderr.write(
                f"[boltz2-opt] {CALLER_CWD_ENV}={dest} is not a directory, running the worker in {launch_dir}\n"
            )
    return os.getcwd()


def script_path(script: str, launch_dir: str) -> str:
    return script if os.path.isabs(script) else os.path.join(launch_dir, script)


# Each optimization is applied right after its `trigger` module is imported.
# Those with the same trigger run in `--attach` order.
ATTACH = {
    "trimul": {
        "module": "boltz2_opt.trimul",
        "trigger": "boltz.model.layers.triangular_mult",
        "report_key": "trimul_report",
    },
    "transition": {
        "module": "boltz2_opt.transition",
        "trigger": "boltz.model.layers.transition",
        "report_key": "transition_report",
    },
    "pairblock": {
        "module": "boltz2_opt.pairblock",
        "trigger": "boltz.model.layers.triangular_attention.attention",
        "report_key": "pairblock_report",
    },
    # Attach right after `pairblock`.
    "triattn_exact": {
        "module": "boltz2_opt.triattn_exact",
        "trigger": "boltz.model.layers.triangular_attention.attention",
        "report_key": "triattn_exact_report",
    },
    "pairfuse": {
        "module": "boltz2_opt.pairfuse",
        "trigger": "boltz.model.modules.trunkv2",
        "report_key": "pairfuse_report",
    },
    "sampler": {
        "module": "boltz2_opt.sampler",
        "trigger": "boltz.model.modules.diffusionv2",
        "report_key": "sampler_report",
    },
    # Attach after `sampler`.
    "ditexact": {
        "module": "boltz2_opt.ditexact",
        "trigger": "boltz.model.modules.diffusionv2",
        "report_key": "ditexact_report",
    },
    "xl": {"module": "boltz2_opt.big", "trigger": "boltz.model.models.boltz2", "report_key": "xl_report"},
    "templ": {
        "module": "boltz2_opt.templates",
        "trigger": "boltz.model.models.boltz2",
        "report_key": "templ_report",
        "kind": "guard",
    },
    # Attach after `graph`, which restates upstream's TemplateV2Module.forward.
    "templskip": {
        "module": "boltz2_opt.templskip",
        "trigger": "boltz.model.models.boltz2",
        "report_key": "templskip_report",
    },
    "tp": {"module": "boltz2_opt.rowpair", "trigger": "boltz.model.models.boltz2", "report_key": "tp_report"},
    # A bitwise ATen layer_norm replica.
    "exactln": {"module": "boltz2_opt.exactln", "trigger": "boltz.model.models.boltz2", "report_key": "exactln_report"},
    # Attach before `msa` and `msa2`.
    "waste": {"module": "boltz2_opt.waste", "trigger": "boltz.model.models.boltz2", "report_key": "waste_report"},
    "writer": {"module": "boltz2_opt.writer", "trigger": "boltz.model.models.boltz2", "report_key": "writer_report"},
    # Attach after everything except `tp`.
    "prefetch": {
        "module": "boltz2_opt.prefetch",
        "trigger": "boltz.model.models.boltz2",
        "report_key": "prefetch_report",
    },
    "msa": {"module": "boltz2_opt.msa_kernels", "trigger": "boltz.model.models.boltz2", "report_key": "msa_report"},
    "msa2": {"module": "boltz2_opt.msa2", "trigger": "boltz.model.models.boltz2", "report_key": "msa2_report"},
    "conf": {"module": "boltz2_opt.conf", "trigger": "boltz.model.models.boltz2", "report_key": "conf_report"},
    # Attach after the layer optimizations so captured graphs include their kernels.
    "graph": {"module": "boltz2_opt.graph", "trigger": "boltz.model.models.boltz2", "report_key": "graph_report"},
    "atom": {"module": "boltz2_opt.atom", "trigger": "boltz.model.models.boltz2", "report_key": "atom_report"},
    "precision": {
        "module": "boltz2_opt.precision",
        "trigger": "boltz.model.models.boltz2",
        "report_key": "precision_report",
    },
}
HOME = os.path.dirname(os.path.abspath(__file__))
KERNELS_CENSUS = "{tag}_kernels_census.json"


def _kernels_json(script_args) -> Optional[str]:
    """Return the kernel statistics path from the worker's --batch JSON, or None."""
    if "--batch" not in script_args:
        return None
    try:
        b = json.load(open(script_args[script_args.index("--batch") + 1]))
        return os.path.join(b["kit_dir"], KERNELS_CENSUS.format(tag=b["tag"]))
    except (OSError, ValueError, KeyError, IndexError):
        return None


class _AfterImport(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Run `hook(module)` once, right after `trigger` finishes executing."""

    def __init__(self, trigger, hook):
        self.trigger, self.hook, self._busy = trigger, hook, False

    def find_spec(self, name, path=None, target=None):
        if name != self.trigger or self._busy:
            return None
        self._busy = True
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self._busy = False
        if spec is None:
            return None
        self._inner = spec.loader
        return _wrap(spec, self)

    def create_module(self, spec):
        return self._inner.create_module(spec) if hasattr(self._inner, "create_module") else None

    def exec_module(self, module):
        self._inner.exec_module(module)
        sys.meta_path.remove(self)
        self.hook(module)


def _wrap(spec, finder):
    spec.loader = finder
    return spec


def attach_origin(name):
    """Return (origin, sha256) of an optimization's module, raising if it is outside this package."""
    import hashlib

    module = ATTACH[name]["module"]
    pkg = importlib.import_module(module.split(".")[0])
    pkg_dir = os.path.realpath(os.path.dirname(os.path.abspath(pkg.__file__)))
    if pkg_dir != os.path.realpath(HOME):
        raise RuntimeError(f"{module.split('.')[0]} is imported from {pkg_dir}, expected the kit package {HOME}")
    spec = importlib.util.find_spec(module)
    if spec is None or not spec.origin or not os.path.isfile(spec.origin):
        raise ModuleNotFoundError(f"No module named {module!r} in the kit package {HOME}")
    origin = os.path.realpath(spec.origin)
    if not origin.startswith(os.path.realpath(HOME) + os.sep):
        raise RuntimeError(f"{module} resolves to {origin}, outside the kit package {HOME}")
    with open(origin, "rb") as fh:
        return origin, hashlib.sha256(fh.read()).hexdigest()


def _attach(name, script_args):
    a = ATTACH[name]
    batch = None
    if "--batch" in script_args:
        batch = script_args[script_args.index("--batch") + 1]
    try:
        origin, sha = attach_origin(name)
    except Exception as e:
        sys.stderr.write(f"[boltz2-opt attach] REFUSED {name}: {type(e).__name__}: {e}\n")
        return False
    sys.stderr.write(f"[boltz2-opt attach] {name}: {a['module']} found at {origin} (sha256 {sha[:16]})\n")

    def hook(module):
        try:
            xl = importlib.import_module(a["module"])
            if os.path.realpath(getattr(xl, "__file__", "")) != origin:
                raise RuntimeError(
                    f"{a['module']} was imported from {getattr(xl, '__file__', None)}, expected {origin}"
                )
            applied = xl.apply()
        except Exception as e:
            sys.stderr.write(f"[boltz2-opt attach] REFUSED {name}: {type(e).__name__}: {e}\n")
            os._exit(EXIT_REFUSED)
        if not (getattr(xl, "GUARDS", ()) if a.get("kind") == "guard" else getattr(xl, "LEVERS", ())):
            sys.stderr.write(
                f"[boltz2-opt attach] REFUSED {name}: {a['module']} has no "
                f"{'guards' if a.get('kind') == 'guard' else 'levers'} installed yet\n"
            )
            os._exit(EXIT_REFUSED)
        disposed = getattr(xl, "dispositions", dict)() if not applied else {}
        if not applied and not disposed:
            sys.stderr.write(
                f"[boltz2-opt attach] REFUSED {name}: {a['module']}.apply() enabled nothing (is its environment "
                "variable missing from the mode configuration?)\n"
            )
            os._exit(EXIT_REFUSED)
        if applied:
            sys.stderr.write(
                f"[boltz2-opt attach] {name}: {a['module']} applied {applied} after "
                f"{a['trigger']} in the worker process\n"
            )
        else:
            sys.stderr.write(
                f"[boltz2-opt attach] {name}: {a['module']} installed nothing after {a['trigger']}: "
                + ", ".join(f"{k}={v}" for k, v in disposed.items())
                + " (recorded in the adapter's report)\n"
            )
        if batch:
            import atexit

            def dump():
                try:
                    # Must match stack.worker_log_path.
                    b = json.load(open(batch))
                    p = os.path.join(b["kit_dir"], f"{b['tag']}_worker_log.json")
                    log = json.load(open(p)) if os.path.exists(p) else {}
                    log[a["report_key"]] = xl.report()
                    json.dump(log, open(p, "w"), indent=1)
                except Exception as e:
                    sys.stderr.write(
                        f"[boltz2-opt attach] failed to write {a['report_key']} to the worker log: "
                        f"{type(e).__name__}: {e}\n"
                    )

            atexit.register(dump)

    sys.meta_path.insert(0, _AfterImport(a["trigger"], hook))
    return True


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        sys.stderr.write(
            "usage: python -m boltz2_opt.worker_launch [--route NAME[,NAME]] [--attach NAME[,NAME]] [--kernels-route "
            "R --kernels-expect SPEC ...] -- <script.py> <args...>\n"
        )
        return 2
    launch_dir = os.getcwd()
    enter_invoking_dir(launch_dir)  # Change to the caller's directory before forking so parser processes inherit it.
    # Install the upstream fixes before forking so the featurizer and writer processes inherit them.
    if os.environ.get(FIXES_ENV):
        sys.meta_path.insert(
            0, _AfterImport("boltz.main", lambda _: importlib.import_module("boltz2_opt.upstream_fixes").install())
        )
    from . import prep

    # Start the fork server before initializing CUDA, installing optimizations or parsing inputs.
    prep.start(forked_at="launch")
    from . import kernels as kcensus  # Aliased to avoid clashing with opt_core.kernels below.

    try:
        kopts, head = kcensus.parse_cli_opts(argv[: argv.index("--")])
    except ValueError as e:
        sys.stderr.write(f"[boltz2-opt attach] REFUSED kernels: {e}\n")
        return EXIT_REFUSED
    argv = head + argv[argv.index("--") :]
    if "--route" not in argv and "--attach" not in argv and not kopts:
        sys.stderr.write(
            "usage: python -m boltz2_opt.worker_launch [--route NAME[,NAME]] [--attach NAME[,NAME]] [--kernels-route "
            "R --kernels-expect SPEC ...] -- <script.py> <args...>\n"
        )
        return 2
    names = [n for n in argv[argv.index("--route") + 1].split(",") if n] if "--route" in argv else []
    attaches = [n for n in argv[argv.index("--attach") + 1].split(",") if n] if "--attach" in argv else []
    i = argv.index("--")
    script, args = script_path(argv[i + 1], launch_dir), argv[i + 2 :]
    from . import phase

    sys.meta_path.insert(0, _AfterImport(phase.MODEL_MODULE, phase.install_after))
    if kopts:  # Install after the phase-timing hook so the kernel check isn't timed.
        kopts.setdefault("json_path", _kernels_json(args))
        rk = os.environ.get("ROWPAIR_RANK", "").strip()
        if rk.isdigit():
            kopts.setdefault("rank", int(rk))
        sys.meta_path.insert(0, _AfterImport(kcensus.MODEL_MODULE, functools.partial(kcensus.install_after, **kopts)))
    for name in attaches:
        if name not in ATTACH:
            sys.stderr.write(
                f"[boltz2-opt attach] REFUSED {name}: unknown attachment, expected one of {sorted(ATTACH)}\n"
            )
            return EXIT_REFUSED
        if not _attach(name, args):
            return EXIT_REFUSED
    if names:
        from opt_core import kernels
        from . import modes, stack
    for name in names:
        try:
            kernels.route(name)
            os.environ.update(
                kernels.exports(name, **{k: stack.kit_path(v) for k, v in modes.kernel_exports(name).items()})
            )
            g = kernels.route_check(name)
            reason = None if g.ok else g.reason
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"
        if reason:
            sys.stderr.write(f"[boltz2-opt route] ERROR: cannot use kernel {name}: {reason}\n")
            return EXIT_REFUSED
        sys.stderr.write(
            f"[boltz2-opt route] {name} loaded from {os.path.abspath(g.details['resolved'])} (bundled "
            "copy) in the worker process\n"
        )
    warm_imports()
    if "torch.nn.functional" in sys.modules:
        from opt_core.mem.torch_hostpair import LayerNormGuard

        LayerNormGuard().install()
    sys.argv = [script] + args
    runpy.run_path(script, run_name="__main__")
    return 0


def warm_imports() -> None:
    """Import heavy model libraries before the model script runs.

    Errors are only logged.
    """
    import time

    t0 = time.perf_counter()
    try:
        import opt_core
        from opt_core import warm as core_warm

        # Import torch first so cuEquivariance can resolve the CUDA libraries.
        libs = ("torch",) + tuple(n for n in core_warm.DEFAULT_LIBRARIES if n != "torch")
        rep = dict(opt_core.warm_imports(libraries=libs))
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"[boltz2-opt] WARM_IMPORTS error={type(e).__name__} total_s={time.perf_counter() - t0:.2f}\n")
        return
    words = " ".join(f"{k}={v}" for k, v in rep.items()) or "-"
    sys.stderr.write(f"[boltz2-opt] WARM_IMPORTS {words} total_s={time.perf_counter() - t0:.2f}\n")


if __name__ == "__main__":
    sys.exit(main())
