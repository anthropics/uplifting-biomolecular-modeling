"""Build the run record of a `pred` or `warm` call."""

from __future__ import annotations

import datetime as _dt
import glob
import json
import os
import platform
from typing import Optional

from . import __version__
from . import env as _env
from . import report as _report
from . import modes

SCHEMA = "openfold3_opt/2"
RECORDS_ENV = "OPENFOLD3_OPT_RECORDS"  # Directory for per-rank run records, set by `tp.launch`.


def sha256_file(path: str, *, strict: bool = False, home: Optional[str] = None) -> Optional[str]:
    """Return a file's SHA-256, or None if unreadable and not `strict`.

    Avoids opt_core's hasher because the `--mode off` subprocess must not import it.
    """
    try:
        return _env.check_pins(home).sha256_file(path)
    except OSError:
        if strict:
            raise
        return None


def checkpoint_info(path, hash_it: bool = True, home: Optional[str] = None) -> dict:
    """Return the checkpoint record, running the weights check if needed."""
    if isinstance(path, dict):
        return dict(path)
    if not path:
        return {"path": None, "exists": False, "hashed": False, "is_pinned": None}
    from . import stack

    return stack.weights_gate(path, home=home, hash_it=hash_it)


def count_structures(out_dir: Optional[str], files: Optional[list] = None) -> Optional[int]:
    """Count model files under `out_dir` with confidence scores and finite coordinates.

    If `files` is given, only those are counted.
    """
    if not out_dir or not os.path.isdir(out_dir):
        return None
    if files is None:
        found = glob.glob(os.path.join(glob.escape(out_dir), "**", "seed_*", "*_model.*"), recursive=True)
        files = sorted(f for f in found if f.endswith((".cif", ".cif.gz", ".pdb")))
    so = structure_only(out_dir)
    ok = 0
    for f in files:
        if os.path.abspath(f) in so:
            if f not in uncounted_structures:
                uncounted_structures[f] = "confidence_not_written"
                import sys

                print(
                    f"[{_report.TAG}] OUTPUT NOT COUNTED file={f} reason=confidence_not_written (no confidence scores "
                    "were written, so the pLDDT/B-factor column is 0.00)",
                    file=sys.stderr,
                    flush=True,
                )
            continue
        reason = coordinate_defect(f)
        if reason is None:
            ok += 1
            continue
        if f not in rejected_structures:
            rejected_structures[f] = reason
            import sys

            print(f"[{_report.TAG}] OUTPUT REJECTED file={f} reason={reason}", file=sys.stderr, flush=True)
    return ok


rejected_structures: dict = {}


uncounted_structures: dict = {}


def structure_first_block(out_dir: Optional[str]) -> dict:
    try:
        from opt_core.mem.rowpair.structure_first import scan
    except ImportError:
        return {"files": 0, "confidence_not_written": [], "structure_only_paths": [], "notes": []}
    return scan(out_dir)


def structure_only(out_dir: Optional[str]) -> set:
    return {os.path.abspath(p) for p in structure_first_block(out_dir).get("structure_only_paths", [])}


def coordinate_defect(path: str) -> Optional[str]:
    """Return why an mmCIF file's coordinates are bad, or None if all are finite.

    Assumes unquoted coordinates in whitespace-separated rows, as upstream's writer produces.
    """
    import gzip
    import math

    try:
        with (gzip.open if path.endswith(".gz") else open)(path, "rt", errors="replace") as fh:
            lines = fh.read().splitlines()
    except (OSError, EOFError) as e:
        return f"unreadable:{type(e).__name__}"
    i, n = 0, len(lines)
    while i < n:
        if lines[i].strip() == "loop_":
            j, names = i + 1, []
            while j < n and lines[j].startswith("_"):
                names.append(lines[j].strip())
                j += 1
            if "_atom_site.Cartn_x" in names:
                idx = [names.index(f"_atom_site.Cartn_{a}") for a in ("x", "y", "z")]
                k = j
                while k < n and lines[k].strip() and not lines[k].startswith(("_", "loop_", "#")):
                    toks = lines[k].split()
                    try:
                        vals = [float(toks[m]) for m in idx]
                    except (IndexError, ValueError):
                        return "nan_coordinates"
                    if not all(math.isfinite(v) for v in vals):
                        return "nan_coordinates"
                    k += 1
                i = k
                continue
            i = j
            continue
        i += 1
    return None  # Files with no atom_site loop also pass.


def _stack_block(rep: dict) -> dict:
    """Return a record of the software stack and GPU.

    opt_core.manifest is imported lazily because the `--mode off` subprocess must not load it.
    """
    from opt_core import manifest as _core_manifest

    return _core_manifest.stack_block(gpu=rep.get("gpu"), torch_version=rep.get("torch") or modes.torch_version())


def build(report: Optional[dict], *, command: str, argv=None, exit_code=None, out_dir=None, checkpoint=None, runner_yaml=None,
          det=None, stock_proof=None, extra=None, upstream_fix=None, structures=None) -> dict:
    rep = dict(report or {})
    if rep.get("active"):
        from . import stack

        rep.update(stack.levers_record(rep))
    arm = rep.get("arm_complete")
    if not rep.get("active") and stock_proof is not None:
        arm = bool(stock_proof.get("ok")) if isinstance(stock_proof, dict) else None
    ckpt = checkpoint_info(checkpoint)
    man = {
        "schema": SCHEMA,
        "written_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": rep.get("mode"),
        "line": rep.get("line"),
        "active": bool(rep.get("active")),
        "levers_requested": list(rep.get("levers_requested") or []),
        "levers_applied": list(rep.get("levers_applied") or []),
        "levers_unavailable": list(rep.get("levers_unavailable") or []),
        "levers_pending": list(rep.get("levers_pending") or []),
        "levers_off": list(rep.get("levers_off") or []),
        "compile": rep.get("compile") or "none",
        "partial": bool(rep.get("partial")),
        "arm_complete": arm,
        "precision": rep.get("precision"),
        "size_gate": rep.get("size_gate"),
        "gate_reason": rep.get("gate_reason"),
        "conf_gate": rep.get("conf_gate"),
        "conf_reason": rep.get("conf_reason"),
        "reach_gate": rep.get("reach_gate"),
        "reach_reason": rep.get("reach_reason"),
        "reach_off": list(rep.get("reach_off") or []),
        "n_tokens": rep.get("n_tokens"),
        "lever_evidence": rep.get("lever_evidence"),
        "weights_pinned": ckpt.get("is_pinned"),
        "kit_counters": _report.kit_counters(),
        "hooks": list(rep.get("hooks") or []),
        "reason": rep.get("reason"),
        "package_version": rep.get("package_version") or __version__,
        "openfold3_version": rep.get("openfold3_version") or modes.openfold3_version(),
        "torch": rep.get("torch") or modes.torch_version(),
        "triton": rep.get("triton") or modes.triton_version(),
        "python": platform.python_version(),
        "gpu": rep.get("gpu"),
        "checkpoint": ckpt,
        "runner_yaml": {"path": runner_yaml, "sha256": sha256_file(runner_yaml) if runner_yaml else None},
        "det": det,
        "upstream_fix": list(upstream_fix or []),
        "command": command,
        "argv": list(argv) if argv is not None else None,
        "exit_code": exit_code,
        "n_cif": count_structures(out_dir, structures),
        "openfold3_opt_env": os.environ.get("OPENFOLD3_OPT"),
        "env": rep.get("env"),
        "stock_env_proof": stock_proof,
        "activation_report": rep,
        "stack": _stack_block(rep),
    }
    sf = structure_first_block(out_dir)
    if structures and {*map(os.path.abspath, structures)}.isdisjoint(map(os.path.abspath, sf["structure_only_paths"])):
        # Structure-only files here belong to another call, so drop them from this record.
        sf.update(confidence_not_written=[], notes=[])
    if sf["files"]:
        man["structure_first"] = {"files": sf["files"], "confidence_not_written": sf["confidence_not_written"]}
        if sf["notes"]:
            man["notes"] = list(man.get("notes") or []) + sf["notes"]
    if extra:
        man.update(extra)
    return man


def dump(path: str, man: dict) -> str:
    """Write a run record to `path` atomically.

    Call this after the exit code is known so the record includes it.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1, default=str)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def read(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
