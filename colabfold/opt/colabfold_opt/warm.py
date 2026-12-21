"""Run one end-to-end prediction of the bundled barnase-barstar example (PDB 1BRS).

Without `--out`, results go to a new private temporary directory.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

from . import cli as _cli, manifest as _manifest, modes as _modes, report, settings as _settings, stack

WARM_INPUT = os.path.join("tests", "inputs", "1BRS_AD.a3m")
OUT_PREFIX = "colabfold_opt_warm-"


def input_path() -> str:
    return os.path.join(stack.tree_home(), WARM_INPUT)


def out_refusal(path: str) -> Optional[str]:
    """Return why an existing `--out` directory is rejected, or None."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    uid = os.geteuid()
    if st.st_mode & 0o022:
        return (
            f"{path} is writable by group or other (mode {st.st_mode & 0o7777:04o}). Run chmod go-w {path}, or "
            "choose another directory"
        )
    if uid != 0 and st.st_uid not in (uid, 0):
        return (
            f"{path} belongs to uid {st.st_uid}, not to this process (uid {uid}) or root. Choose "
            "a directory that you own"
        )
    return None


def results_dir(out: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Return (results_dir, None), or (None, reason) if `--out` is rejected."""
    if out:
        path = str(Path(out).absolute())
        why = out_refusal(path) or out_refusal(os.path.realpath(path))
        return (None, why) if why else (path, None)
    # mkdtemp can return a relative path if TMPDIR is relative.
    return os.path.abspath(tempfile.mkdtemp(prefix=OUT_PREFIX)), None


def main(a, mode: str, options: List[str]) -> Tuple[int, Optional[dict]]:
    results, why = results_dir(a.out)
    if why:
        report.emit(
            report.line("WARM REFUSED", mode=mode, rc=_cli.EXIT_USAGE, reason="out_dir", out=Path(a.out).absolute())
            + f": {why}"
        )
        return _cli.EXIT_USAGE, None
    if not a.out:
        report.emit(
            report.line("WARM", mode=mode, out=results) + " (temporary directory; use --out DIR to choose another)"
        )
    rc, rec = _cli.pred(a, mode, [input_path(), results] + list(options))
    pdbs = (
        sorted(f for f in os.listdir(results) if re.match(r".*_unrelaxed_rank_\d{3}_.*\.pdb$", f))
        if os.path.isdir(results)
        else []
    )
    expected = _settings.models_per_seed(options) * _settings.num_seeds(options)
    man = rec or {}
    v = man.get("verdict") or {}
    exit_state = _manifest.lever_state_exit(man, _modes.LEVER if mode == "fast" else _modes.HOST_LEVER) or {}
    calls = exit_state.get("calls") if isinstance(exit_state, dict) else None
    active = bool(man.get("active"))
    ok = rc == 0
    tag = "WARM PASS" if ok else ("WARM NOT ACTIVE" if rc == _cli.EXIT_NOT_ACTIVE else "WARM FAIL")
    report.emit(
        report.line(
            tag,
            mode=mode,
            rc=rc,
            reason=v.get("reason") or "none",
            pdbs=f"{len(pdbs)}/{expected}",
            active=int(active),
            calls=calls,
            partial=",".join(list(v.get("lever_fallbacks") or {}) + list(v.get("partial") or [])) or "none",
            out=results,
        )
    )
    if a.json:
        print(
            report.dump(
                {
                    "ok": ok,
                    "rc": rc,
                    "verdict": v,
                    "pdbs": pdbs,
                    "expected_pdbs": expected,
                    "active": active,
                    "calls": calls,
                    "out": results,
                }
            )
        )
    return rc, man or None
