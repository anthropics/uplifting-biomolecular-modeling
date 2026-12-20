"""Write and check the output files of one design.

design.pdb and design.cif hold the structure refolded by the first critic model listed in upstream's
cookbook file l.1277-1282.
"""

from __future__ import annotations

import fcntl
import itertools
import json
import os
import re
from typing import Any, Dict, Iterable, List

NAMES = (
    "design.pdb", "design.cif", "critics.json", "design.fasta", "trajectory.jsonl", "steps.jsonl", "run.json",
    "run.log", "opt_manifest.json",
)


def _num(v):
    try:
        import torch

        if isinstance(v, torch.Tensor):
            v = v.detach().cpu()
            return v.item() if v.numel() == 1 else v.tolist()
    except ImportError:
        pass
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_num(x) for x in v]
    if isinstance(v, dict):
        return {k: _num(x) for k, x in v.items()}
    return v


def write_trajectory(
    path: str, trajectory: Dict[int, dict], temperatures: Dict[int, float], replicates: Dict[int, str]
) -> int:
    n = 0
    with open(path, "w") as f:
        for step in sorted(trajectory):
            row: Dict[str, Any] = {"step": step}
            row.update({k: _num(v) for k, v in trajectory[step].items()})
            row["temperature"] = temperatures.get(step)
            row["replicate"] = replicates.get(step)
            f.write(json.dumps(row) + "\n")
            n += 1
    return n


def write_steps(path: str, calls: Iterable[dict]) -> int:
    n = 0
    with open(path, "w") as f:
        for c in calls:
            f.write(json.dumps(c) + "\n")
            n += 1
    return n


def write_fasta(path: str, target_name: str, target_seq: str, binder_seq: str) -> None:
    with open(path, "w") as f:
        f.write(f">{target_name}|target\n{target_seq}\n>{target_name}|binder\n{binder_seq}\n>binder\n{binder_seq}\n")


def write_complex(pdb_path: str, cif_path: str, complex_obj) -> Dict[str, Any]:
    """Write a ProteinComplex as PDB and mmCIF."""
    complex_obj.to_pdb(pdb_path)
    with open(cif_path, "w") as f:
        f.write(complex_obj.to_mmcif_string())
    return {
        "pdb": os.path.basename(pdb_path),
        "cif": os.path.basename(cif_path),
        "n_atoms": int(len(complex_obj.atom_array)) if hasattr(complex_obj, "atom_array") else None,
    }


def write_critics(path: str, results: List[dict], design_dir: str) -> List[dict]:
    rows = []
    for i, r in enumerate(results):
        name = str(r.get("critic_name", f"critic{i}"))
        safe = name.replace("/", "_").replace("biohub_", "")
        row = {
            "index": i,
            "critic_name": name,
            "iptm": _num(r.get("iptm")),
            "final_loss": _num(r.get("final_loss")),
            "designed_sequence": r.get("designed_sequence"),
            "iptm_proxy": _num(r.get("iptm_proxy")),
            "distogram_iptm_proxy": _num(r.get("distogram_iptm_proxy")),
            "batch_idx": _num(r.get("batch_idx")),
            "seed": _num(r.get("seed")),
            "scores": _num(r.get("scores")),
        }
        # Add the original's other proxy scores, which are NaN or exactly 1 where they don't apply.
        row.update({key: _num(v) for key, v in r.items() if key.endswith("_proxy") and key not in row and v < 1})
        c = r.get("complex")
        if c is not None:  # Trajectories with batch_idx > 0 get a `_b<k>` suffix so files are not overwritten.
            k = r.get("batch_idx")
            stem = f"critic_{safe}" if not k else f"critic_{safe}_b{int(k)}"
            row["files"] = write_complex(
                os.path.join(design_dir, f"{stem}.pdb"), os.path.join(design_dir, f"{stem}.cif"), c
            )
        rows.append(row)
    with open(path, "w") as f:
        json.dump(rows, f, indent=1)
    return rows


def listing(design_dir: str) -> Dict[str, Dict[str, Any]]:
    import hashlib

    out = {}
    for n in sorted(os.listdir(design_dir)):
        p = os.path.join(design_dir, n)
        if os.path.isfile(p) and n != ".lock":
            out[n] = {"sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "bytes": os.path.getsize(p)}
    return out


def claim(out_dir: str) -> str:
    """Lock `out_dir`, returning a message if another run holds it.

    The descriptor stays open on purpose so the lock is held until the process exits.
    """
    try:
        fcntl.lockf(
            os.open(os.path.join(out_dir, ".lock"), os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o666),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError:
        return (
            f"another run is using --out {out_dir}. Wait for it, or use another directory. If none is running, "
            "delete the file .lock there"
        )
    except OSError:  # Run unlocked if locking fails.
        pass
    return ""


def set_aside(design_dir: str) -> str:
    """Move a design's output files into a new numbered subfolder and return its path."""
    aside = next(
        path for n in itertools.count(1) if not os.path.lexists(path := os.path.join(design_dir, f"earlier-{n}"))
    )
    os.mkdir(aside)
    for name in os.listdir(design_dir):
        if name in (*NAMES, "launch.log", "activation.json", "stock_env_proof.json") or re.fullmatch(
            r"critic_.+\.(pdb|cif)", name
        ):
            os.rename(os.path.join(design_dir, name), os.path.join(aside, name))
    return aside


def complete(design_dir: str) -> List[str]:
    """Return the expected output files missing from `design_dir`."""
    return [n for n in NAMES if not os.path.isfile(os.path.join(design_dir, n))]
