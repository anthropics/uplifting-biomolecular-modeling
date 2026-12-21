"""Activate a mode: check pins, probe the GPU and install the mode's optimizations.

Activate before creating an `mk_af_model`, since its compiled functions can't be replaced.
Activation fails if colabdesign doesn't match its pin. Optimizations that can't run on this machine
are skipped.

A dry run doesn't import jax or colabdesign.
"""

from __future__ import annotations

import gc
import importlib
import importlib.metadata
import json
import os
import re
import sys
from typing import Dict, List, Optional


from opt_core import gates as _core_gates

from . import modes, names

ENV_HOME = "COLABDESIGN_OPT_HOME"  # Kit root. Falls back to MODEL_OPT, then to two levels above this package.
ENV_MODEL_OPT = "MODEL_OPT"
PACKAGE_ENV = (ENV_HOME, modes.ENV)  # Package variables removed from the design subprocess's environment.
_REPORT: Dict[str, object] = {"active": False, "reason": "enable() has not run in this process"}
_APPLIED = False


class ActivationError(RuntimeError):
    pass


def tree_home(environ=None) -> str:
    environ = os.environ if environ is None else environ
    for k in (ENV_HOME, ENV_MODEL_OPT):
        v = environ.get(k)
        # Ignore another kit's root, which has run.sh but not this package.
        if v and (os.path.isdir(os.path.join(v, "opt", __package__)) or not os.path.isfile(os.path.join(v, "run.sh"))):
            return names.absolute(v)
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir))


def pyproject_path() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "pyproject.toml"))


def core_gate() -> dict:
    """Check the installed opt_core against its pin and return the result."""
    import io
    from ._core_gate import CoreGateRefused, gate

    try:
        f = gate(os.path.dirname(os.path.abspath(__file__)), tag=names.TAG, stream=io.StringIO())
    except CoreGateRefused as e:
        return {"ok": False, "reason": e.line.split("NOT ACTIVE: ", 1)[-1].strip(), "detail": {"reason": e.reason}}
    inst = f["installed"]
    return {
        "ok": True,
        "reason": None,
        "pinned": {k: f["pinned"][k] for k in ("path", "version")},
        "installed": {"version": inst["version"], "root": inst["root"]},
    }


def pins_path(environ=None) -> str:
    return os.path.join(tree_home(environ), "stock", "PINS.json")


def load_check_pins(environ=None):
    """Load `stock/check_pins.py` by path, not through sys.path."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "colabdesign_check_pins", os.path.join(tree_home(environ), "stock", "check_pins.py")
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pins(environ=None) -> dict:
    with open(pins_path(environ), "r", encoding="utf-8") as fh:
        return json.load(fh)


def stock_env_absent(p: dict, arm: str = "kit") -> List[str]:
    """Return the prefixes of environment variables not passed to the design subprocess."""
    se = p.get("stock_environment") or {}
    out = list(se.get("must_be_absent_prefixes") or [])
    if arm == "stock":
        out += [x for x in (se.get("stock_arm_absent_prefixes") or []) if x not in out]
    return out


dist_version = _core_gates.dist_version


def installed_colabdesign() -> dict:
    """Return the installed colabdesign version and git commit without importing it."""
    out = {"version": dist_version("colabdesign"), "commit": None, "direct_url": None}
    try:
        dist = importlib.metadata.distribution("colabdesign")
    except importlib.metadata.PackageNotFoundError:
        return out
    try:
        raw = dist.read_text("direct_url.json")
    except Exception:
        raw = None
    if raw:
        try:
            du = json.loads(raw)
            out["direct_url"] = du.get("url")
            out["commit"] = (du.get("vcs_info") or {}).get("commit_id")
        except ValueError:
            pass
    return out


def upstream_versions() -> dict:
    cd = installed_colabdesign()
    return {
        "colabdesign": cd,
        "jax": dist_version("jax"),
        "jaxlib": dist_version("jaxlib"),
        "jax-cuda12-plugin": dist_version("jax-cuda12-plugin"),
        "dm-haiku": dist_version("dm-haiku"),
        "numpy": dist_version("numpy"),
        "python": ".".join(str(x) for x in sys.version_info[:3]),
    }


def pin_refusal(p: dict) -> Optional[str]:
    """Return None if colabdesign matches its pin, else the reason it does not."""
    want = p["upstream"]["colabdesign"]
    cd = installed_colabdesign()
    if cd["version"] is None:
        return "colabdesign is not installed. Install the commit listed in stock/PINS.json."
    if cd["commit"]:
        if cd["commit"] != want["commit"]:
            return (
                f"colabdesign is installed from commit {cd['commit'][:12]}, but commit "
                f"{want['commit'][:12]} is required"
            )
        return None
    if cd["version"] != want["version"]:
        return (
            f"colabdesign {cd['version']} is installed, but {want['version']} (commit "
            f"{want['commit'][:12]}) is required"
        )
    return None


def stack_drift(p: dict) -> Dict[str, str]:
    """Return {dist: "<installed>!=<pinned>"} for pinned packages that differ.

    Differences are reported but not enforced.
    """

    def base(v):
        return None if v is None else str(v).split("+", 1)[0]

    drift: Dict[str, str] = {}
    for name in p.get("pins_asserted") or []:
        if name == "colabdesign":
            continue
        want, have = (p.get("pins") or {}).get(name), dist_version(name)
        if want is not None and base(have) != base(want):
            drift[name] = f"{have or 'absent'}!={want}"
    d = load_check_pins().python_pin(p)
    if d["status"] in ("not_pinned", "refused"):
        drift["python"] = f"{d['installed']}!={d['pinned']}"
    return drift


def nvidia_smi_probe() -> dict:
    """Return {name, memory_mib, cc} for GPU 0 from nvidia-smi, or {} without a GPU."""
    g = _core_gates.nvidia_smi_probe(keys=("name", "memory_mib", "cc"))
    return {k: v for k, v in g.items() if v is not None} if g.get("name") else {}


def _cc_tuple(v) -> Optional[tuple]:
    try:
        return tuple(int(x) for x in str(v).split(".")) if v not in (None, "") else None
    except ValueError:
        return None


def card_check(p: dict, gpu: dict, tolerance: float = 0.01) -> dict:
    """Compare the GPU with the pinned one. Return ok=False only when no GPU is visible."""
    want = p.get("gpu") or {}
    got = gpu or {}
    if not got.get("name"):
        return {"ok": False, "expected": want, "got": got, "reason": "no GPU visible"}
    cc, cc_min = _cc_tuple(got.get("cc")), _cc_tuple(want.get("cc_min"))
    differs = []
    if want.get("name") and got["name"] != want["name"]:
        differs.append(f"card {got['name']!r} != {want['name']!r}")
    if (
        want.get("memory_mib")
        and got.get("memory_mib")
        and abs(got["memory_mib"] - want["memory_mib"]) > tolerance * want["memory_mib"]
    ):
        differs.append(f"memory {got['memory_mib']} MiB outside {tolerance:.0%} of {want['memory_mib']} MiB")
    if cc is not None and cc_min is not None and cc < cc_min:
        differs.append(f"compute capability is {got['cc']}, but the Pallas kernels need {want['cc_min']} or higher")
    rec = {"ok": True, "expected": want, "got": got, "reason": None}
    if differs:
        rec["note"] = "; ".join(differs) + " — not the tested card"
    return rec


def model_instances() -> int:
    """Count live `mk_af_model` instances."""
    mod = sys.modules.get("colabdesign.af.model")
    cls = getattr(mod, "mk_af_model", None) if mod else None
    if cls is None:
        return 0
    return sum(1 for o in gc.get_objects() if isinstance(o, cls))


def kit_markers() -> dict:
    """Return {optimization: installed} for every registered optimization."""
    from . import levers, registry

    return {l: levers.module_of(l).installed() for l in registry.ORDER}


def late_activation_refusal() -> Optional[str]:
    n = model_instances()
    if n:
        return (
            f"{n} mk_af_model instance(s) already exist and cannot be optimized. Call enable() "
            "before mk_afdesign_model()."
        )
    mk = kit_markers()
    on = [k for k, v in mk.items() if v]
    if on and not _APPLIED:
        return f"other code in this process has already installed these optimizations: {','.join(on)}"
    return None


def _report(res: modes.Resolved, route: str, settings: Optional[str]) -> dict:
    up = upstream_versions()
    return {
        "active": False,
        "mode": res.mode,
        "route": route,
        "tier": res.tier,
        "levers": list(res.levers),
        "numerics_class": res.numerics_class,
        "arm": res.route,
        "line": res.line,
        "settings": settings,
        "upstream": up,
        "package_version": dist_version("colabdesign_opt") or _pkg_version(),
        "gpu": {},
        "core": None,
        "pid": os.getpid(),
        **({"base": res.base, "ablated": list(res.ablated)} if res.ablated else {}),
        **({"restored": list(res.restored)} if getattr(res, "restored", ()) else {}),
    }


def _pkg_version() -> str:
    from . import __version__

    return __version__


def activate(
    mode: Optional[str],
    *,
    route: str = "api",
    dry_run: bool = False,
    strict: bool = False,
    settings: Optional[str] = None,
    environ=None,
    gpu_probe=None,
    trigger: Optional[str] = None,
) -> dict:
    """Resolve, check and (unless dry_run) install a mode, and return the report.

    Only one mode can be installed per process. Installing it again returns the existing report.
    """
    global _APPLIED
    environ = os.environ if environ is None else environ
    gpu_probe = nvidia_smi_probe if gpu_probe is None else gpu_probe
    try:
        res = modes.resolve(mode)
    except ValueError as e:
        rep = {
            "active": False,
            "mode": mode,
            "route": route,
            "reason": str(e),
            "tier": None,
            "levers": None,
            "line": None,
            "upstream": upstream_versions(),
            "gpu": {},
        }
        if strict:
            raise ActivationError(str(e))
        return rep
    if not dry_run and _REPORT.get("active"):
        if _REPORT.get("mode") == res.mode:
            return dict(_REPORT)
        why = f"{modes.describe(res)} requested but this process already activated mode={_REPORT.get('mode')}"
        if strict:
            raise ActivationError(why)
        return {**_REPORT, "active": False, "reason": why}
    rep = _report(res, route, settings)
    if trigger:
        rep["trigger"] = trigger
    try:
        p = pins(environ)
        rep["gpu"] = gpu_probe() or {}
        rep["card"] = card_check(p, rep["gpu"])
        rep["target_gpu"] = environ.get("MODEL_OPT_TARGET_GPU")
        why = pin_refusal(p)
        if why:
            raise ActivationError(why)
        rep["stack_drift"] = stack_drift(p)
        if res.route == "kit":
            rep["core"] = core_gate()
            if not rep["core"]["ok"]:
                raise ActivationError(rep["core"]["reason"])
            from . import levers as _levers

            # Predict which optimizations will be skipped, given GPU availability.
            rep["skipped"] = _levers.foretell(res.levers, bool(rep["gpu"].get("name")))
            rep["levers"] = [l for l in res.levers if l not in rep["skipped"]]
            if not dry_run:
                why = late_activation_refusal()
                if why:
                    raise ActivationError(why)
                for finder in [f for f in sys.meta_path if type(f).__module__ == f"{__package__}._autoload"]:
                    if finder.mode not in (res.mode, mode):
                        strict = True
                        raise ActivationError(
                            f"mode {res.mode} disagrees with {modes.ENV}={finder.mode}: use only one of them"
                        )
                    # Remove the import hook, or importing ColabDesign would activate the mode again.
                    sys.meta_path.remove(finder)
                if re.match(r" *0*\d\d?(\D|$)", os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "")):
                    print(
                        "WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be "
                        "wrong with no error. On those GPUs, request a whole GPU.",
                        file=sys.stderr,
                    )
                rep.update(_apply(res, route, environ))
                _APPLIED = True
        rep["active"] = True
    except ActivationError as e:
        rep["active"] = False
        rep["reason"] = str(e)
        if strict:
            raise
    if not dry_run:
        _REPORT.clear()
        _REPORT.update(rep)
    return rep


def _apply(res: modes.Resolved, route: str, environ) -> dict:
    """Install the mode's optimizations and report which were installed or skipped."""
    from . import levers

    try:
        info = levers.install(res.mode)
    except levers.LeverError as e:
        raise ActivationError(f"mode {res.mode}: {e}") from e
    installed, skipped = list(info["levers_installed"]), dict(info.get("skipped") or {})
    missing = [l for l in res.levers if l not in installed and l not in skipped]
    if missing:
        raise ActivationError(
            f"mode {res.mode}: internal error: optimization(s) {','.join(missing)} were neither installed nor skipped "
            f"(installed={','.join(installed) or 'none'} skipped={','.join(skipped) or 'none'})"
        )
    return {"levers": installed, "levers_installed": installed, "skipped": skipped, "pallas": info.get("pallas")}


def status() -> dict:
    return dict(_REPORT)


def reset_for_tests() -> None:
    """Reset this process's activation state."""
    global _APPLIED
    _APPLIED = False
    _REPORT.clear()
    _REPORT.update({"active": False, "reason": "enable() has not run in this process"})
    from . import kernels, levers, nosub, pallas, compilecache_jax, hoist_prev, launchpad_parcompile, lowercache
    from .kernels import triatt_lever, trimul_fused, layers_opm, layers_ln, proj_attn, layers_transition

    levers.reset_for_tests()
    kernels.reset_for_tests()
    nosub._BUILDS.clear()
    nosub._LINES.clear()
    nosub.POLICY.update({'grad': nosub.STOCK, 'fn': nosub.STOCK})
    nosub.GATE.reset() if hasattr(nosub.GATE, "reset") else None
    pallas.LEDGER = None
    triatt_lever.uninstall()
    triatt_lever.LEDGER = None
    layers_opm.uninstall()
    layers_opm._CENSUS.clear()
    layers_opm._GATED.clear() if hasattr(layers_opm, '_GATED') else None
    layers_ln.uninstall()
    [c.clear() for c in layers_ln._CENSUS.values()]
    layers_transition.uninstall()
    layers_transition.reset_census()
    proj_attn.uninstall()
    proj_attn.LEDGER = None
    trimul_fused.uninstall()
    trimul_fused.LEDGER = None
    compilecache_jax.reset_for_tests()
    lowercache.reset_for_tests()
    launchpad_parcompile.uninstall()
    launchpad_parcompile.reset_for_tests()
    hoist_prev.uninstall()
    hoist_prev._CENSUS.update({k: 0 for k in hoist_prev._CENSUS})
    hoist_prev._LINES.clear()
