"""Activate a mode: find the kit, detect the GPU, choose a code path and build the report.

Optimizations are not applied in this process. The kit's entry script runs in a separate process.
"""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

from . import ActivationError, __version__
from . import det, modes, registry
from . import report as _report

ENV = modes.ENV
ENV_HOME = "CHROMBPNET_OPT_HOME"  # Directory containing opt/, when the package is imported from elsewhere.
KIT_RECORD_ENV = registry.KIT_RECORD_NAME  # File where the kit's entry script writes its run record.
# Flags rejected with `--items`, since each item sets its own.
ITEMS_REFUSED_STOCK_FLAGS = ("-r", "--regions", "-op", "--output-prefix", "-os", "--output-prefix-stats")
KIT_HO_RELPATH = os.path.join("opt", "kit_host")
ENV_TARGET_GPU = "MODEL_OPT_TARGET_GPU"  # Expected GPU from the config. A mismatch adds a note to the report.
KIT_RELPATH = os.path.join("opt", "kit")
KIT_VERSION_FILE = os.path.join("tf", "chrombpnet_fastkit", "__init__.py")
FASTDEFAULT_RELPATH = os.path.join("tf", "chrombpnet_fastkit", "fastdefault.py")
ROUTE_MEMBERS = (
    "tf/pred_bw_fast.py",
    "tf/chrombpnet_fastkit/*.py",
    "tf/det_subprocess/sitecustomize.py",
    "torch/chrombpnet_k1/*.py",
    "torch/chrombpnet_k1/*.json",
)
# Torch-side files that opt/kit_host reads from opt/kit.
TORCH_MEMBERS = tuple(p for p in ROUTE_MEMBERS if p.startswith("torch/"))
PACKAGE_ENV_PREFIX = "CHROMBPNET_OPT"
STOCK_FORBIDDEN_PREFIXES = (PACKAGE_ENV_PREFIX,)
STOCK_FORBIDDEN_NAMES = registry.KIT_SWITCH_NAMES
STOCK_DET_EXCEPTIONS = registry.KIT_SWITCH_DET_NAMES
KIT_SWITCH_NAMES = registry.KIT_SWITCH_NAMES
KIT_SWITCH_DET_NAMES = registry.KIT_SWITCH_DET_NAMES
_STATE = {"report": None}  # type: Dict[str, Optional[dict]]


def opt_home() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tree_home() -> str:
    return os.environ.get(ENV_HOME) or os.path.dirname(opt_home())


def carried_kit(kit: str) -> str:
    """Return the sibling kit directory if it has torch/chrombpnet_k1, else `kit`."""
    base = os.path.join(os.path.dirname(os.path.abspath(kit)), "kit")
    return base if os.path.abspath(kit) != base and os.path.isdir(os.path.join(base, "torch", "chrombpnet_k1")) else kit


def kit_tables_root(kit: str) -> str:
    """Return the directory containing torch/chrombpnet_k1, either `kit` or its sibling opt/kit."""
    if os.path.isdir(os.path.join(kit, "torch", "chrombpnet_k1")):
        return kit
    base = os.path.join(os.path.dirname(os.path.abspath(kit)), "kit")
    return base if os.path.isdir(os.path.join(base, "torch", "chrombpnet_k1")) else kit


def multi_items(path: str) -> int:
    """Count the items in an `--items` file, raising on a malformed line.

    Each line is `regions<TAB>output_prefix[<TAB>stats]`. Lines starting with # are comments.
    """
    n = 0
    with open(path, "r", encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            s = line.rstrip("\n")
            if not s.strip() or s.lstrip().startswith("#"):
                continue
            cols = s.split("\t")
            if len(cols) < 2 or not cols[0] or not cols[1]:
                raise ActivationError("{}, line {}: expected regions<TAB>output_prefix[<TAB>stats]".format(path, ln))
            n += 1
    if n == 0:
        raise ActivationError("{} lists no regions files".format(path))
    return n


def multi_prefixes(path: str) -> List[str]:
    """Return the output prefixes of an items file, in file order."""
    out: List[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.rstrip("\n")
            if not s.strip() or s.lstrip().startswith("#"):
                continue
            cols = s.split("\t")
            if len(cols) >= 2 and cols[1]:
                out.append(cols[1])
    return out


def read_record(path: Optional[str]) -> Optional[dict]:
    """Return the kit's run record from `path`, or None if missing or unreadable."""
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        return doc if isinstance(doc, dict) else None
    except (OSError, ValueError):
        return None


def has_cm_model(args) -> bool:
    """Return True if the arguments include -cm or --chrombpnet-model."""
    return any(
        a in ("-cm", "--chrombpnet-model") or str(a).startswith(("-cm=", "--chrombpnet-model=")) for a in (args or [])
    )


def records_by_prefix(doc: Optional[dict], prefixes) -> Dict[str, Optional[dict]]:
    """Map each expected prefix to its run-record entry, or None."""
    by = {str(it.get("prefix")): it for it in ((doc or {}).get("items") or []) if isinstance(it, dict)}
    return {p: by.get(str(p)) or by.get(os.path.expanduser(p)) for p in prefixes}


def applied(rep: dict, stamps: Dict[str, Optional[dict]]) -> dict:
    """Check the forward path and output files listed in the kit's run record."""
    route = rep.get("route")
    evidence: Dict[str, str] = {}
    partial: List[str] = []
    reasons: List[str] = []
    gated: List[str] = []
    n_ok = 0
    any_entry = any(st is not None for st in stamps.values())

    def fell(name: str, why: str) -> None:
        if name not in partial:
            partial.append(name)
        reasons.append("{}: {}".format(name, why))

    for prefix, st in stamps.items():
        tag = os.path.basename(prefix) or prefix
        if st is None:
            if any_entry:
                reasons.append("outputs: {}: did not finish".format(tag))
            else:
                fell("forward_route", "{}: the run left no record".format(tag))
            continue
        else:
            fd = st.get("fastdefault") if isinstance(st.get("fastdefault"), dict) else {}
            fwd = (st.get("import_witness") or {}).get("forward") or fd.get("forward")
            skipped = [str(s) for s in (fd.get("skipped") or [])]
            if fwd != route:
                fell(
                    "forward_route",
                    "{}: ran with {} instead of {}{}".format(
                        tag,
                        fwd,
                        route,
                        (": " + "; ".join(skipped))
                        if skipped
                        else (" ({})".format(fd.get("forward_reason")) if fd.get("forward_reason") else ""),
                    ),
                )
            else:
                evidence[tag] = "forward={}".format(fwd)
                for g in skipped:
                    if g not in gated:
                        gated.append(g)
        outputs = [str(o) for o in (st.get("outputs") or [])]
        missing = [o for o in outputs if not os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(prefix)), o))]
        if missing:
            reasons.append(
                "outputs: {}: {} of {} output files are missing ({})".format(
                    tag, len(missing), len(outputs), ", ".join(missing[:4])
                )
            )
        else:
            n_ok += 1
    n = len(stamps)
    incomplete = "{}/{}".format(n_ok, n) if n and n_ok < n and any_entry else None
    levers = []
    if "forward_route" not in partial and evidence:
        levers.append("forward_route")
    return {
        "levers_applied": levers,
        "partial": partial,
        "partial_reasons": reasons,
        "gated": gated,
        "evidence": evidence,
        "incomplete": incomplete,
        "partial_detection": "{} of {} items found in the run record".format(
            sum(1 for st in stamps.values() if st is not None), n
        ),
    }


def multi_line(kit: str, args, items_path: str, python: str = None) -> list:
    """Return the command that runs the kit's entry script over an items file."""
    return [python or "python", modes.kit_line_script(kit), "--items", items_path] + list(args or [])


def kit_home() -> str:
    """Return opt/kit_host, raising if its entry script or opt/kit/torch/chrombpnet_k1 is missing."""
    k = os.path.join(tree_home(), KIT_HO_RELPATH)
    carried_torch = os.path.join(tree_home(), KIT_RELPATH, "torch", "chrombpnet_k1")
    if not os.path.isdir(carried_torch):
        raise ActivationError(
            "incomplete installation: {} is missing. Set {} to the folder that contains run.sh".format(
                carried_torch, ENV_HOME
            )
        )
    if not os.path.isfile(modes.kit_line_script(k)):
        raise ActivationError(
            "incomplete installation: {} is missing. Set {} to the folder that contains run.sh".format(
                modes.kit_line_script(k), ENV_HOME
            )
        )
    return k


def kit_version(kit: Optional[str] = None) -> Optional[str]:
    """Read the kit's __version__ from its file without importing the kit."""
    import re

    p = os.path.join(kit or kit_home(), KIT_VERSION_FILE)
    try:
        with open(p, "r", encoding="utf-8") as fh:
            m = re.search(r"^__version__\s*=\s*[\"\']([^\"\']+)[\"\']", fh.read(), re.M)
        return m.group(1) if m else None
    except OSError:
        return None


def fastdefault(kit: Optional[str] = None):
    """Load the kit's fastdefault.py by path, without importing the kit package."""
    p = os.path.join(kit or kit_home(), FASTDEFAULT_RELPATH)
    spec = importlib.util.spec_from_file_location("_chrombpnet_opt_fastdefault", p)
    mod = importlib.util.module_from_spec(spec)
    saved = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # Don't write .pyc files into the kit directory.
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = saved
    return mod


def kit_switches_set(environ: Optional[dict] = None, det_on: bool = False) -> list:
    """Return the sorted kit environment variables set in `environ`."""
    environ = os.environ if environ is None else environ
    return sorted(k for k in environ if k in KIT_SWITCH_NAMES and not (det_on and k in KIT_SWITCH_DET_NAMES))


def kit_switch_note(names) -> str:
    return "ignored the reserved environment variable{} {}".format("s" if len(names) != 1 else "", ",".join(names))


def gpu_probe(fd=None) -> dict:
    """Detect the GPU class with the kit's own detect_gpu."""
    try:
        fd = fd or fastdefault()
        cls, name, cap = fd.detect_gpu()
        q = fd.nvsmi_query() if hasattr(fd, "nvsmi_query") else {}
        available = not (isinstance(q, dict) and "error" in q) and cap is not None
        return {
            "class": cls,
            "name": name,
            "compute_cap": cap,
            "available": bool(available),
            "driver": (q or {}).get("driver"),
        }
    except Exception as e:  # noqa: BLE001
        return {
            "class": "unknown",
            "name": "GPU detection failed ({}: {})".format(type(e).__name__, e),
            "compute_cap": None,
            "available": False,
            "driver": None,
        }


def target_gpu_note(gpu: dict) -> Optional[str]:
    target = os.environ.get(ENV_TARGET_GPU) or None
    name = (gpu or {}).get("name") or ""
    if target and (gpu or {}).get("available") and target.lower() not in name.lower():
        return "{}={}, but the GPU is {}".format(ENV_TARGET_GPU, target, name)
    return None


def kit_integrity(kit: Optional[str] = None, scope: str = "full") -> dict:
    """Check that the kit's required files are present.

    Wildcard patterns are never reported missing.
    """
    import glob

    if scope not in ("full", "route"):
        raise ValueError("scope: full | route")
    kit = kit or kit_home()
    tables = kit_tables_root(kit)
    missing = []

    def literal_missing(root, pats):
        base = os.path.basename(os.path.abspath(root))
        for pat in pats:
            if any(c in pat for c in "*?[") or glob.glob(os.path.join(root, pat)):
                continue
            missing.append("{}/{}".format(base, pat))

    literal_missing(kit, ROUTE_MEMBERS)
    if tables != kit:
        literal_missing(tables, TORCH_MEMBERS)

    if scope == "route":
        present = sum(len(glob.glob(os.path.join(kit, pat))) for pat in ROUTE_MEMBERS)
        if tables != kit:
            present += sum(len(glob.glob(os.path.join(tables, pat))) for pat in TORCH_MEMBERS)
        return {"scope": scope, "n_present": present, "missing": missing}

    n = 0
    for dp, dns, fns in os.walk(kit):
        dns[:] = [d for d in dns if d != "__pycache__"]
        n += sum(1 for fn in fns if not fn.endswith(".pyc"))
    return {"scope": scope, "n_present": n, "missing": missing}


def strip_env(environ: dict, names=(), prefixes=(), keep=()) -> Tuple[dict, list]:
    out, stripped = {}, []
    for k, v in environ.items():
        if k in keep:
            out[k] = v
        elif k in names or k.startswith(tuple(prefixes)):
            stripped.append(k)
        else:
            out[k] = v
    return out, sorted(stripped)


def _under(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([os.path.realpath(path), os.path.realpath(root)]) == os.path.realpath(root)
    except ValueError:
        return False


def stock_env(
    environ: dict, det_on: bool, kit: Optional[str] = None, tree: Optional[str] = None
) -> Tuple[dict, list, dict]:
    """Return the environment for upstream, minus CHROMBPNET_OPT* and kit-internal variables.

    If `det_on`, also set the determinism variables. Returns (env, removed names, check report).
    """
    env, stripped = strip_env(environ, names=STOCK_FORBIDDEN_NAMES, prefixes=STOCK_FORBIDDEN_PREFIXES)
    kit = kit or (kit_home() if det_on else None)
    tree = tree or tree_home()
    roots = [r for r in (kit, tree) if r]
    dropped = [p for p in (env.get("PYTHONPATH") or "").split(os.pathsep) if p and any(_under(p, r) for r in roots)]
    kept = [p for p in (env.get("PYTHONPATH") or "").split(os.pathsep) if p and p not in dropped]
    if kept:
        env["PYTHONPATH"] = os.pathsep.join(kept)
    else:
        env.pop("PYTHONPATH", None)
    if det_on:
        env = det.env(kit, env, route=None)
    proof = env_proof(env, det_on)
    proof["pythonpath_dropped"] = dropped
    return env, stripped, proof


def env_proof(env: dict, det_on: bool) -> dict:
    forbidden = sorted(
        k
        for k in env
        if (k in STOCK_FORBIDDEN_NAMES or k.startswith(STOCK_FORBIDDEN_PREFIXES))
        and not (det_on and k in STOCK_DET_EXCEPTIONS)
    )
    return {
        "forbidden_prefixes": list(STOCK_FORBIDDEN_PREFIXES),
        "forbidden_names": list(STOCK_FORBIDDEN_NAMES),
        "forbidden_present": forbidden,
        "det_present": sorted(k for k in det.NAMES if k in env) if det_on else [],
        "ok": not forbidden,
    }


def kit_env(environ: dict, det_on: bool, kit: str, route: Optional[str]) -> Tuple[dict, list]:
    """Build the kit's environment without CHROMBPNET_OPT* or kit-internal variables.

    If `det_on`, the determinism variables are then set. Returns (env, stripped).

    CHROMBPNET_OPT* variables are removed because the kit process imports chrombpnet, which would
    otherwise trigger the import hook.
    """
    env, stripped = strip_env(environ, names=KIT_SWITCH_NAMES, prefixes=(PACKAGE_ENV_PREFIX,))
    if det_on:
        env = det.env(kit, env, route=route)
    return env, stripped


class _Environ(object):
    """Temporarily set or unset variables in os.environ."""

    def __init__(self, overlay: dict):
        self.overlay, self.saved = overlay, {}

    def __enter__(self):
        for k, v in self.overlay.items():
            self.saved[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return self

    def __exit__(self, *a):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _overlay(kit: str, det_on: bool) -> dict:
    masked = {k: None for k in kit_switches_set(det_on=det_on)}
    return (
        dict(masked, **{k: v for k, v in det.env(kit, {}, route=None).items() if k != "PYTHONPATH"})
        if det_on
        else masked
    )


def table_route(kit: str, det_on: bool, fd=None, has_cm: bool = True) -> dict:
    """Return the code path that the kit's tables choose for this GPU, without probing torch."""
    fd = fd or fastdefault(kit)
    with _Environ(_overlay(kit, det_on)):
        gpu = gpu_probe(fd)
        mode = fd.route_mode()
        # GPUs that default to TensorFlow use Keras predict() unless TF_DETERMINISTIC_OPS=1.
        deterministic_ops = os.environ.get("TF_DETERMINISTIC_OPS") == "1"
        cls, cap = gpu.get("class"), gpu.get("compute_cap")
        ar = fd.arch_default_route(kit_tables_root(kit), fd.arch_key(cap, cls), mode)
        if ar is not None:
            k1_default, basis, source = (ar[0] == "k1"), ar[1], ar[2]
        else:
            k1_default, basis = fd.class_route(cls, cap, mode, has_cm)
            k1_default, source = bool(k1_default), "class_route"
    route = "k1" if k1_default else ("tf_function" if deterministic_ops else "keras_predict_fileorder")
    return {
        "route": route,
        "reason": "[{}/{}] {}".format(cls, mode, basis),
        "mode_word": mode,
        "gpu": gpu,
        "source": source,
    }


def resolve_route(kit: str, det_on: bool, fd=None) -> dict:
    """Like `table_route`, but also probe the installed torch if the tables pick `k1`."""
    fd = fd or fastdefault(kit)
    with _Environ(_overlay(kit, det_on)):
        gpu = gpu_probe(fd)
        res = fd.resolve(kit_root=kit_tables_root(kit))
    slim = {k: v for k, v in res.items() if k not in ("torch_stack",)}
    slim["torch_stack"] = {
        k: v
        for k, v in (res.get("torch_stack") or {}).items()
        if k in ("present", "source", "missing", "torch", "triton", "import_error", "probe", "skipped")
    }
    return {
        "route": res.get("forward"),
        "reason": res.get("forward_reason"),
        "mode_word": res.get("mode"),
        "kit_resolution": slim,
        "gpu": gpu,
        "source": "resolve (imports checked)",
    }


def status() -> dict:
    return _STATE["report"] or {"active": False, "reason": "enable() has not run in this process"}


def _refuse(rep: dict, reason: str, strict: bool, quiet: bool = False) -> dict:
    rep.update(active=False, reason=reason)
    if not quiet:
        _report.print_mode_line(rep)
    if strict:
        raise ActivationError(reason)
    return rep


def activate(
    mode: str,
    det: bool = False,
    *,
    dry_run: bool = False,
    strict: bool = False,
    trigger: Optional[str] = None,
    route_label: Optional[str] = None,
    quiet: bool = False,
    args=None,
    items: Optional[str] = None,
) -> dict:
    """Resolve `mode`, check the kit and return the activation report."""
    from . import det as _det

    m0 = (mode or "").strip().lower()
    # `exact` implies determinism. --det and CHROMBPNET_OPT_DET apply only to mode `off`.
    det_on = (m0 in modes.DET_MODES) if (m0 in modes.MODES and m0 != "off") else (bool(det) or _det.requested())
    rep = {
        "active": False,
        "mode": (mode or "").strip().lower(),
        "dry_run": bool(dry_run),
        "route_label": route_label or ("env" if trigger else "enable"),
        "trigger": trigger,
        "package_version": __version__,
        "det": det_on,
        "route": None,
        "kit_version": None,
        "gpu": None,
        "notes": [],
        "levers": [],
        "applied": None,
    }  # type: Dict[str, object]
    try:
        m = modes.check_mode(mode)
    except ValueError as e:
        return _refuse(rep, str(e), strict, quiet)
    rep["mode"] = m
    prev = _STATE["report"]
    if not dry_run and prev is not None and rep["route_label"] == "enable":
        if prev.get("mode") == m:
            return prev
        return _refuse(
            rep,
            "already activated in mode {!r} in this process. Start a new process to change the mode".format(
                prev.get("mode")
            ),
            strict,
            quiet,
        )
    if m == "off":
        if items:
            return _refuse(
                rep, "--items is not available with --mode off. Run one command per regions file", strict, quiet
            )
        rep.update(
            route="stock_cli",
            reason=None,
            applied="none: the original ChromBPNet runs in a subprocess (chrombpnet-opt pred_bw --mode off)",
            line=[modes.STOCK_CONSOLE_SCRIPT, modes.SUBCOMMAND] + list(args or []),
        )
        try:
            rep["gpu"] = gpu_probe(fastdefault())
        except Exception:  # noqa: BLE001
            rep["gpu"] = None
        if not dry_run and rep["route_label"] == "enable":
            _STATE["report"] = rep
        if not quiet:
            _report.print_mode_line(rep)
        return rep
    if m not in modes.DET_MODES and _det.requested():
        return _refuse(
            rep,
            "{}=1 cannot be used with --mode {}. Unset it, or use --mode exact for deterministic results".format(
                modes.ENV_DET, m
            ),
            strict,
            quiet,
        )
    try:
        kit = kit_home()
    except ActivationError as e:
        return _refuse(rep, str(e), strict, quiet)
    rep.update(kit=kit, kit_version=kit_version(kit), multi=None)
    if items:
        items_path = items
        if not os.path.isfile(items_path):
            return _refuse(rep, "--items {} is not a file".format(items_path), strict, quiet)
        bad = [
            a for a in (args or []) if a in ITEMS_REFUSED_STOCK_FLAGS or a.split("=", 1)[0] in ITEMS_REFUSED_STOCK_FLAGS
        ]
        if bad:
            return _refuse(
                rep,
                "{} cannot be used with --items. Put the regions and output paths in the items file".format(
                    " ".join(bad)
                ),
                strict,
                quiet,
            )
        try:
            rep["multi"] = multi_items(items_path)
        except ActivationError as e:
            return _refuse(rep, "--items: {}".format(e), strict, quiet)
        # Don't collapse '..', since that can change which file is opened.
        rep["multi_items_file"] = str(pathlib.Path(items_path).absolute())
    switches = kit_switches_set(os.environ, det_on)
    if switches:  # Kit-internal variables are removed for the run, not rejected.
        rep["ignored"] = switches
        rep.setdefault("notes", []).append(kit_switch_note(switches))
    rep["documented_form"] = " ".join(
        modes.documented_line(os.path.relpath(kit, tree_home()), ["<chrombpnet pred_bw arguments>"])
    )
    integ = kit_integrity(kit, scope="full" if dry_run else "route")
    rep["kit_integrity"] = integ
    if integ["missing"]:
        return _refuse(rep, "required files are missing: {}".format(", ".join(integ["missing"][:5])), strict, quiet)
    has_cm = args is None or has_cm_model(args)
    try:
        fd = fastdefault(kit)
        r = resolve_route(kit, det_on, fd) if dry_run else table_route(kit, det_on, fd, has_cm)
    except Exception as e:  # noqa: BLE001
        return _refuse(
            rep, "could not choose the settings for this GPU: {}: {}".format(type(e).__name__, e), strict, quiet
        )
    rep.update(
        route=r["route"],
        route_reason=r["reason"],
        route_source=r["source"],
        kit_resolution=r.get("kit_resolution"),
        gpu=r["gpu"],
        mode_word=r["mode_word"],
    )
    # exact = the fp32 Triton kernels in stock's summation order, bit for bit: a class whose arch has no bitwise Triton route under the
    # recipe (sm_80: its counts-head order varies with the rows per call; B200: the Triton forward cannot run) is left to stock.
    if (
        det_on
        and table_route(kit, det_on, fd, has_cm)["route"] != "k1"
        and (rep["gpu"].get("compute_cap") or args is None)
    ):
        if not rep["gpu"].get("compute_cap"):
            return _refuse(
                rep,
                "no GPU was found, so --mode exact cannot use its custom kernels. pred_bw would run the model in "
                "TensorFlow, which is slower",
                strict,
                quiet,
            )
        rep["route"] = "stock_cli"  # Choose this code path from the GPU alone, since the model file may be untrusted.
    # K1 runs only the -cm model. With -cmb or -bm alone, upstream's TensorFlow graph runs.
    if rep["route"] == "k1" and args is not None and not has_cm_model(args):
        rep.update(
            route="tf_function",
            route_reason="the custom kernels run only the -cm model; -cmb and -bm run in TensorFlow | "
            + str(r["reason"]),
        )
    note = target_gpu_note(rep["gpu"])
    if note:
        rep["notes"].append(note)
    rep["levers"] = list(registry.LEVERS)
    rep["line"] = (
        multi_line(kit, args or [], rep["multi_items_file"], python=sys.executable)
        if rep.get("multi")
        else modes.documented_line(kit, args or [], python=sys.executable)
    )
    rep["applied"] = (
        "none in this process: the speed-ups apply to a separate command "
        "(chrombpnet-opt pred_bw --mode fast, or CHROMBPNET_OPT=fast chrombpnet pred_bw)"
    )
    rep.update(active=True, reason=None)
    if not dry_run and rep["route_label"] == "enable":
        _STATE["report"] = rep
    if not quiet:
        _report.print_mode_line(rep)
    return rep
