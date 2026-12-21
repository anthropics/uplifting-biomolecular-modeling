"""Run BindCraft's design step, `binder_hallucination`, with arguments as in upstream's bindcraft.py.

BindCraft's modules are imported unmodified from the bundled copy, except that
`functions/__init__.py` is skipped and `pyrosetta_utils` is replaced by a stub that
raises `Refusal`.
"""

from __future__ import annotations

import csv
import importlib
import json
import os
import shutil
import sys
import time
import types
from typing import Callable, List, Optional

from . import names, outputs, settings as _settings, units

PACKAGE = "colabdesign_opt.bindcraft_functions"
MODULES = ("generic_utils", "biopython_utils", "colabdesign_utils")
NOT_IMPORTED = "pyrosetta_utils"
# As in BindCraft's colabdesign_utils.py binder_hallucination: its if/elif chain accepts only these.
DESIGN_ALGORITHMS = ("2stage", "3stage", "greedy", "mcmc", "4stage")
FAILURE_CSV = "failure_csv.csv"  # Matches upstream's bindcraft.py: os.path.join(design_path, 'failure_csv.csv').
GATE_PREFIX = "Trajectory_"


class Refusal(RuntimeError):
    """Error that stops the design step, with a short reason in `kind`."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


class _RefusalModule(types.ModuleType):
    """Stub for `pyrosetta_utils` whose functions raise an error when called."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def _refuse(*_a, **_k):
            raise Refusal(
                "pyrosetta",
                f"BindCraft's `{name}` needs PyRosetta. This command only runs the design step, not "
                "relaxation or interface scoring.",
            )

        _refuse.__name__ = name
        return _refuse


def tree_from_pins(pins_path: Optional[str]) -> Optional[str]:
    return os.path.dirname(os.path.dirname(os.path.abspath(pins_path))) if pins_path else None


def bindcraft_dir(tree: str) -> str:
    return os.path.join(tree, names.BINDCRAFT_DIR)


_F = {}


def functions(tree: str) -> types.SimpleNamespace:
    """Import and cache the BindCraft design modules bundled under `tree`."""
    if tree in _F:
        return _F[tree]
    fdir = os.path.join(bindcraft_dir(tree), "functions")
    if not os.path.isfile(os.path.join(fdir, "colabdesign_utils.py")):
        raise Refusal("vendored", f"BindCraft's colabdesign_utils.py was not found in {fdir}")
    if PACKAGE in sys.modules and list(getattr(sys.modules[PACKAGE], "__path__", [])) != [fdir]:
        raise Refusal(
            "vendored",
            f"cannot load BindCraft from {fdir} because it is already loaded from "
            f"{getattr(sys.modules[PACKAGE], '__path__', None)}",
        )
    pkg = types.ModuleType(
        PACKAGE,
        "BindCraft functions/ (vendored, stock/src/bindcraft/functions): imported file by file; its "
        "__init__ is never executed",
    )
    pkg.__path__ = [fdir]
    pkg.__package__ = PACKAGE
    pkg.__file__ = None
    sys.modules[PACKAGE] = pkg
    ref = _RefusalModule(
        f"{PACKAGE}.{NOT_IMPORTED}",
        "named refusal for BindCraft functions/pyrosetta_utils.py (PyRosetta stage; never imported)",
    )
    ref.__file__ = os.path.join(fdir, NOT_IMPORTED + ".py")
    ref.__package__ = PACKAGE
    sys.modules[f"{PACKAGE}.{NOT_IMPORTED}"] = ref
    setattr(pkg, NOT_IMPORTED, ref)
    parent = sys.modules.get("colabdesign_opt")
    if parent is not None:
        setattr(parent, "bindcraft_functions", pkg)
    mods = {}
    for m in MODULES:
        try:
            mod = importlib.import_module(f"{PACKAGE}.{m}")
        except ImportError as e:
            raise Refusal(
                "stack",
                f"could not import BindCraft's functions/{m}.py with {sys.executable} ({type(e).__name__}: {e}). "
                "Install the packages listed in environment/.",
            ) from None
        if os.path.dirname(os.path.abspath(mod.__file__)) != os.path.abspath(fdir):
            raise Refusal("vendored", f"{PACKAGE}.{m} was loaded from {mod.__file__} instead of {fdir}")
        mods[m] = mod
    ns = types.SimpleNamespace(dir=fdir, package=pkg, **mods)
    _F[tree] = ns
    return ns


def derive(F, S: dict, *, tree: str, out_dir: str, params_dir: str, binder_len: int, seed: int, tag: str) -> dict:
    """Follow upstream bindcraft.py's own derivation of binder_hallucination's arguments.

    The AF2 params directory comes from `params_dir`, not upstream's default.
    """
    G = F.generic_utils
    advanced = S["advanced"]
    try:
        design_models, prediction_models, multimer_validation = G.load_af2_models(advanced["use_multimer_design"])
        adv = G.perform_advanced_settings_check(dict(advanced), bindcraft_dir(tree))
        adv["af_params_dir"] = params_dir
        dssp = adv["dssp_path"]
        # Resolve paths with "/" against $PWD, the caller's directory, since the design runs in another directory.
        adv["dssp_path"] = os.path.join(os.environ.get("PWD", ""), dssp) if "/" in dssp else shutil.which(dssp) or dssp
        if adv["random_helicity"]:  # Seed here because helicity is sampled before the design step seeds the RNG.
            G.np.random.seed(seed)
        helicity_value = G.load_helicity(adv)
    except KeyError as e:
        raise Refusal("settings_key", f"required setting {e} is missing from {S['file']}") from None
    design_paths = G.generate_directories(out_dir)
    failure_csv = os.path.join(out_dir, FAILURE_CSV)
    G.generate_filter_pass_csv(failure_csv, S["filters"])
    return {
        "advanced": adv,
        "design_models": list(design_models),
        "prediction_models": list(prediction_models),
        "multimer_validation": multimer_validation,
        "helicity_value": helicity_value,
        "design_paths": design_paths,
        "failure_csv": failure_csv,
        "design_name": f"{tag}_l{int(binder_len)}_s{int(seed)}",
    }


def params_file(params_dir: str, model_index: int, use_multimer: bool) -> str:
    """Return the path of the AF2 params file for design model `model_index`."""
    name = f"model_{model_index + 1}_multimer_v3" if use_multimer else f"model_{model_index + 1}_ptm"
    # Same search order as ColabDesign.
    paths = [os.path.join(params_dir, folder, f"params_{name}.npz") for folder in ("params", "")]
    return next(filter(os.path.isfile, paths), paths[0])


def executable(path: str) -> bool:
    """Return whether `path` is executable, restoring a missing executable bit first."""
    if os.path.isfile(path) and not os.access(path, os.X_OK):
        try:
            os.chmod(path, os.stat(path).st_mode | 0o111)
        except OSError:
            pass
    return os.path.isfile(path) and os.access(path, os.X_OK)


def refusals(adv: dict, derived: dict, params_dir: str) -> List[Refusal]:
    """Return known problems that would stop the design step, checked before any model is built."""
    out = []
    algo = adv.get("design_algorithm")
    if algo not in DESIGN_ALGORITHMS:
        out.append(
            Refusal(
                "design_algorithm",
                f"invalid setting design_algorithm={algo!r} (expected {'|'.join(DESIGN_ALGORITHMS)})",
            )
        )
    if adv.get("optimise_beta"):
        dssp = adv.get("dssp_path") or ""
        if not executable(dssp):
            out.append(
                Refusal(
                    "dssp",
                    f"optimise_beta=true needs DSSP, but {dssp!r} is not an executable file (run `run.sh install` to "
                    f"download it, or chmod +x {dssp})",
                )
            )
    for n in derived["design_models"]:
        p = params_file(params_dir, n, bool(adv.get("use_multimer_design")))
        if not os.path.isfile(p):
            out.append(
                Refusal(
                    "params",
                    f"weights file not found for design model {n} "
                    f"(use_multimer_design={adv.get('use_multimer_design')}): {p}",
                )
            )
    if adv.get("save_design_trajectory_plots") or adv.get("save_design_animations"):
        import importlib.util as _u

        if _u.find_spec("matplotlib") is None:
            out.append(
                Refusal(
                    "matplotlib",
                    "save_design_trajectory_plots and save_design_animations need matplotlib, which is not installed",
                )
            )
    return out


def gate_counts(failure_csv: str) -> dict:
    """Return the trajectory failure counts in BindCraft's failure CSV, cumulative across runs."""
    if not os.path.isfile(failure_csv):
        return {}
    with open(failure_csv, newline="") as fh:
        return {c: _num(v) for row in csv.DictReader(fh) for c, v in row.items() if str(c).startswith(GATE_PREFIX)}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _json_default(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    if hasattr(x, "item"):
        return x.item()
    return str(x)


def _int_list(x):
    x = x.tolist() if hasattr(x, "tolist") else x
    return [int(v) for v in (x if isinstance(x, (list, tuple)) else [x])]


def prepare(
    tree: str,
    *,
    params_dir: str,
    out_dir: str,
    binder_len: int,
    seed: int,
    tag: str,
    advanced: Optional[str] = None,
    filters: Optional[str] = None,
) -> dict:
    """Load settings, import BindCraft, and derive and check the design arguments."""
    S = _settings.load(tree, advanced, filters)
    F = functions(tree)
    D = derive(F, S, tree=tree, out_dir=out_dir, params_dir=params_dir, binder_len=binder_len, seed=seed, tag=tag)
    rs = refusals(D["advanced"], D, params_dir)
    if rs:
        raise Refusal(rs[0].kind, "; ".join(str(r) for r in rs))
    units.install()
    return {"F": F, "settings": S, "derived": D}


def run_design(
    prep: dict,
    *,
    target: str,
    chain: str,
    binder_len: int,
    hotspot: Optional[str],
    seed: int,
    out_dir: str,
    t_start: float,
    report=None,
    extra: Optional[dict] = None,
    step_callback: Optional[Callable[[int, dict], None]] = None,
) -> dict:
    """Run one BindCraft design trajectory, write its outputs, and return the run record.

    `step_callback` defaults to the one set by `units.set_step_callback`.
    """
    F, S, D = prep["F"], prep["settings"], prep["derived"]
    adv = D["advanced"]
    os.makedirs(out_dir, exist_ok=True)
    units.reset()
    if step_callback is not None:
        units.set_step_callback(step_callback)
    before = gate_counts(D["failure_csv"])
    ready_s = time.perf_counter() - t_start
    t0 = time.perf_counter()
    try:
        af = F.colabdesign_utils.binder_hallucination(
            D["design_name"], target, chain, hotspot or "", int(binder_len), int(seed), D["helicity_value"],
            D["design_models"], adv, D["design_paths"], D["failure_csv"],
        )
    finally:
        if step_callback is not None:
            units.set_step_callback(None)
    total_s = time.perf_counter() - t0
    rows = units.rows()
    verdict = ""
    try:
        verdict = str((af.aux.get("log") or {}).get("terminate", ""))
    except Exception:  # noqa: BLE001
        verdict = ""
    terminate = {
        "verdict": verdict,
        "gate": ",".join(c for c, n in gate_counts(D["failure_csv"]).items() if n > before.get(c, 0)) or None,
    }
    end = units.end_row(terminate, rows)

    # Write outputs. BindCraft's own files stay where it wrote them.
    # On a file system without locks, another run may have written here meanwhile.
    if (kept := outputs.keep_earlier(out_dir)) and report:
        report.log(f"NOTE: another run wrote a design to --out. A copy is in {kept}")
    pdb_path = os.path.join(out_dir, names.DESIGN_PDB)
    af.save_pdb(pdb_path)  # Save the best design, as BindCraft does.
    seqs = af.get_seqs()
    with open(os.path.join(out_dir, names.DESIGN_FASTA), "w", encoding="utf-8") as fh:
        for i, sq in enumerate(seqs):
            fh.write(f">{D['design_name']}_{i}\n{sq}\n")
    log_rows = list(af._tmp["log"])
    for row in log_rows:
        if "models" in row:
            row["models"] = _int_list(row["models"])
    with open(os.path.join(out_dir, names.TRAJECTORY), "w", encoding="utf-8") as fh:
        for k, row in enumerate(log_rows):
            fh.write(json.dumps({"step": k, **row}, default=_json_default) + "\n")

    grads = [r for r in rows if r.get("kind") == "grad"]
    steady = [r["wall_s"] for r in grads if not r.get("first_call")]
    by_phase = {
        ph: _median([r["wall_s"] for r in grads if r["phase"] == ph and not r.get("first_call")])
        for ph in ("soft", "temp", "hard")
    }
    by_phase["greedy_forward"] = _median(
        [r["wall_s"] for r in rows if r.get("kind") == "forward" and not r.get("first_call")]
    )
    first_calls = [r["wall_s"] for r in rows if r.get("first_call")]
    segments, recycles = report.work_segments(grads)
    import jax

    try:
        mem = {
            k: int(v)
            for k, v in (jax.devices()[0].memory_stats() or {}).items()
            if k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit")
        }
    except Exception:  # noqa: BLE001
        mem = {}
    best = af._tmp.get("best") or {}
    if report and not verdict and best.get("aux", af.aux)["log"].get("hard", 1) < 1:
        report.log(
            "WARNING: BindCraft kept a step in which the sequence was still a mixture of amino acids. design.pdb and "
            "its scores belong to that mixture."
        )
    lengths = [int(x) for x in af._lengths]
    run = {
        "tag": D["design_name"],
        "settings": _settings.record(S),
        "seed": int(seed),
        "hotspot": hotspot or None,
        "tokens": int(sum(lengths)),
        "lengths": lengths,
        "design_models": D["design_models"],
        "helicity_value": D["helicity_value"],
        "terminate": terminate,
        "n_steps": end["n_steps"],
        "phases_run": end["phases_run"],
        "steps": len(grads),
        "rows": len(rows),
        "timing": {
            "ready_s": ready_s,
            "first_calls_s": first_calls,
            "steady_s": _median(steady),
            "phase_steady_s": by_phase,
            "total_s": total_s,
            "segments": segments,
            "recycles": recycles,
            "process_total_s": time.perf_counter() - t_start,
        },
        "final": {
            k: v
            for k, v in (log_rows[-1] if log_rows else {}).items()
            if k in ("loss", "plddt", "ptm", "i_ptm", "pae", "i_pae", "con", "i_con", "models", "recycles")
        },
        "design": {k: (best.get("aux") or af.aux)["log"].get(k) for k in ("loss", "plddt", "i_ptm")},
        "best_metric": float(best["metric"]) if "metric" in best else None,
        "best_metric_name": af._args.get("best_metric"),
        "seq_best": seqs,
        "opt_num_recycles": af.opt.get("num_recycles"),
        "weights": {k: float(v) for k, v in af.opt["weights"].items()},
        "con": dict(af.opt["con"]),
        "i_con": dict(af.opt["i_con"]),
        "memory": mem,
        "device": {"kind": str(jax.devices()[0].device_kind), "backend": jax.default_backend()},
        "files": {
            n: {
                "sha256": names.sha256_file(os.path.join(out_dir, n)),
                "bytes": os.path.getsize(os.path.join(out_dir, n)),
            }
            for n in names.OUTPUTS
        },
        "bindcraft": {
            "commit_dir": names.BINDCRAFT_DIR,
            "design_paths": {k: os.path.relpath(v, out_dir) for k, v in D["design_paths"].items()},
            "failure_csv": FAILURE_CSV,
        },
        "colabdesign_file": sys.modules["colabdesign"].__file__,
        **(extra or {}),
    }
    if report is not None:
        report.log(report.run_summary_line(D["design_name"], run))
    return run


def _median(xs):
    import statistics

    xs = [x for x in xs if x is not None]
    return float(statistics.median(xs)) if xs else None
