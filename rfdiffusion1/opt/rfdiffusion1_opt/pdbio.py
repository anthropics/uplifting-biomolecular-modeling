"""Faster PDB writers that aim for byte-identical output.

These are the PDB writers of `rfdiffusion.util` (`writepdb`, `writepdb_multi`) re-expressed over
numpy arrays. The format follows `util.py:272-414` `writepdb` and `util.py:661-722`
`writepdb_multi`.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
from typing import Callable, Dict, Optional

TAG = "Optimization IO1 (faster PDB writer)"
ENV, VALUE = "RFD_PDBIO", "1"
# ATOM record format, as in util.py:298 = :316 = :335 = :399 = :700, verbatim.
FMT = "%-6s%5s %4s %3s %s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f\n"

_state = dict(armed=False, n_calls=0, n_verified=0, n_mismatch=0, verified_keys=[], mismatches=[], seconds=0.0)
_orig: Dict[str, Callable] = {}


def stats() -> dict:
    return dict(_state, verified_keys=list(_state["verified_keys"]), mismatches=list(_state["mismatches"]))


# Follows util.py:363-391, upstream's protonated-histidine atom names.
HIS_D = (
    " N  ", " CA ", " C  ", " O  ", " CB ", " CG ", " NE2", " CD2", " CE1", " ND1", None, None, None, None, " H  ",
    " HA ", "1HB ", "2HB ", " HD2", " HE1", " HD1", None, None, None, None, None, None,
)


def text_single(al, ndim, natoms, s_list, idx, Bf, binderlen, chain_idx, his_d, aa2long, num2aa) -> str:
    """Return the ATOM records that `writepdb` writes, from Python lists."""
    lines = []
    ctr = 1
    for i, s in enumerate(s_list):
        if chain_idx is None:
            if binderlen is not None:
                chain = "A" if i < binderlen else "B"
            elif binderlen is None:
                chain = "A"
        else:
            chain = chain_idx[i]
        rn, ri, B = num2aa[s], idx[i], Bf[i]
        if ndim == 2:
            x = al[i]
            lines.append(FMT % ("ATOM", ctr, " CA ", rn, chain, ri, x[0], x[1], x[2], 1.0, B))
            ctr += 1
        elif natoms == 3:
            row = al[i]
            for j, atm_j in enumerate((" N  ", " CA ", " C  ")):
                x = row[j]
                lines.append(FMT % ("ATOM", ctr, atm_j, rn, chain, ri, x[0], x[1], x[2], 1.0, B))
                ctr += 1
        elif natoms == 4:
            row = al[i]
            for j, atm_j in enumerate((" N  ", " CA ", " C  ", " O  ")):
                x = row[j]
                lines.append(FMT % ("ATOM", ctr, atm_j, rn, chain, ri, x[0], x[1], x[2], 1.0, B))
                ctr += 1
        else:
            if natoms != 14 and natoms != 27:
                print("bad size!", (len(al), natoms, 3))
                assert False
            atms = HIS_D if (s == 8 and his_d[i]) else aa2long[s]
            row = al[i]
            for j, atm_j in enumerate(atms):
                if j < natoms and atm_j is not None:
                    x = row[j]
                    lines.append(FMT % ("ATOM", ctr, atm_j, rn, chain, ri, x[0], x[1], x[2], 1.0, B))
                    ctr += 1
    return "".join(lines)


def text_multi(models, seq_rows, Bf, chain_ids, stop, aa2long, num2aa) -> str:
    """Return the records that `writepdb_multi` writes, one `ENDMDL` per model."""
    chunks = []
    for (al, nanall), srow in zip(models, seq_rows):
        lines = []
        ctr = 1
        for i, s in enumerate(srow):
            atms = aa2long[s]
            rn, B = num2aa[s], Bf[i]
            chain_id = chain_ids[i] if chain_ids is not None else "A"
            row, nrow = al[i], nanall[i]
            for j, atm_j in enumerate(atms):
                if stop is not None and j >= stop:
                    break
                if atm_j is None:
                    continue
                if nrow[j]:
                    continue
                x = row[j]
                lines.append(FMT % ("ATOM", ctr, atm_j, rn, chain_id, i + 1, x[0], x[1], x[2], 1.0, B))
                ctr += 1
        lines.append("ENDMDL\n")
        chunks.append("".join(lines))
    return "".join(chunks)


def writepdb(filename, atoms, seq, binderlen=None, idx_pdb=None, bfacts=None, chain_idx=None):
    """Write the same bytes as `rfdiffusion.util.writepdb` (util.py:272-414)."""
    import torch
    from rfdiffusion.chemical import aa2long, num2aa

    scpu = seq.cpu().squeeze()
    atomscpu = atoms.cpu().squeeze()
    if bfacts is None:
        bfacts = torch.zeros(atomscpu.shape[0])
    if idx_pdb is None:
        idx_pdb = 1 + torch.arange(atomscpu.shape[0])
    Bf = torch.clamp(bfacts.cpu(), 0, 1).tolist()
    a = atomscpu.detach().numpy()
    s_list = scpu.tolist()
    if not isinstance(s_list, list):  # Like upstream, raise on a single-residue sequence.
        raise TypeError("iteration over a 0-d tensor")
    idx = [int(v) for v in (idx_pdb.tolist() if hasattr(idx_pdb, "tolist") else idx_pdb)]
    natoms = a.shape[1] if a.ndim > 1 else 0
    his_d = None
    if a.ndim == 3 and natoms in (14, 27):  # Run upstream's histidine protonation check in torch so the results match.
        his_d = [
            bool(s == 8 and torch.linalg.norm(atomscpu[i, 9, :] - atomscpu[i, 5, :]) < 1.7)
            for i, s in enumerate(s_list)
        ]
    text = text_single(a.tolist(), a.ndim, natoms, s_list, idx, Bf, binderlen, chain_idx, his_d, aa2long, num2aa)
    with open(filename, "w") as f:
        f.write(text)


def writepdb_multi(filename, atoms_stack, bfacts, seq_stack, backbone_only=False, chain_ids=None, use_hydrogens=True):
    """Write the same bytes as `rfdiffusion.util.writepdb_multi` (util.py:661-722)."""
    import numpy as np
    import torch
    from rfdiffusion.chemical import aa2long, num2aa
    from rfdiffusion.util import N_BACKBONE_ATOMS, N_HEAVY

    if seq_stack.ndim != 2:
        T = atoms_stack.shape[0]
        seq_stack = torch.tile(seq_stack, (T, 1))
    seq_stack = seq_stack.cpu()
    Bf = torch.clamp(bfacts.cpu(), 0, 1).tolist()
    stop = N_BACKBONE_ATOMS if backbone_only else (N_HEAVY if not use_hydrogens else None)
    models = []
    for atoms, _srow in zip(atoms_stack, seq_stack):  # Like upstream, zip stops at the shorter stack.
        ac = atoms.detach().cpu() if isinstance(atoms, torch.Tensor) else atoms
        a = ac.numpy() if isinstance(ac, torch.Tensor) else np.asarray(ac)
        models.append((a.tolist(), np.isnan(a).all(axis=-1).tolist()))
    text = text_multi(models, seq_stack.tolist(), Bf, chain_ids, stop, aa2long, num2aa)
    with open(filename, "w") as f:
        f.write(text)


def _key(name: str, args: tuple, kwargs: dict) -> str:
    def d(v):
        if hasattr(v, "shape") and hasattr(v, "dtype"):
            return f"{tuple(v.shape)}:{v.dtype}"
        if isinstance(v, (list, tuple)):
            return f"seq{len(v)}"
        return repr(v) if isinstance(v, (bool, int, float, str, type(None))) else type(v).__name__

    return (
        name
        + "("
        + ",".join(d(a) for a in args[1:])
        + ";"
        + ",".join(f"{k}={d(v)}" for k, v in sorted(kwargs.items()))
        + ")"
    )


def move(draft: str, path: str) -> None:
    """Move `draft` to `path`, falling back to copying if renaming fails.

    Removal errors are ignored because filesystems that cannot rename may also fail to delete.
    """
    try:
        os.replace(draft, path)
    except OSError:
        shutil.copyfile(draft, path)
        with contextlib.suppress(OSError):
            os.remove(draft)


def _verified(name: str, fast: Callable) -> Callable:
    import time

    def wrapper(filename, *args, **kwargs):
        t0 = time.time()
        fast(filename, *args, **kwargs)
        _state["n_calls"] += 1
        key = _key(name, (filename,) + args, kwargs)
        # On the first call per signature, also run upstream's writer and compare bytes.
        if key not in _state["verified_keys"]:
            ref = f"{filename}.{os.urandom(4).hex()}.upstream~"
            _orig[name](ref, *args, **kwargs)
            with open(filename, "rb") as fa, open(ref, "rb") as fb:
                same = fa.read() == fb.read()
            if same:
                with contextlib.suppress(OSError):  # Some mounts cannot delete files.
                    os.remove(ref)
                _state["n_verified"] += 1
                _state["verified_keys"].append(key)
                print(f"{TAG}: the output matches rfdiffusion.util.{name}.", flush=True)
            else:
                os.replace(ref, filename)  # Keep upstream's output on a mismatch.
                _state["n_mismatch"] += 1
                _state["mismatches"].append(key)
                print(
                    f"{TAG}: MISMATCH for {key}. Keeping the original writer's version of "
                    f"{os.path.basename(filename)}.",
                    flush=True,
                )
        _state["seconds"] += time.time() - t0

    wrapper.__name__ = name
    wrapper.__wrapped_upstream__ = True
    return wrapper


def arm(value: Optional[str]) -> Optional[dict]:
    """Patch `rfdiffusion.util` with these writers if `value` is "1".

    Call before other modules import them from `rfdiffusion.util`.
    """
    if value != VALUE:
        return None
    import rfdiffusion.util as U

    if _state["armed"]:
        return stats()
    for name, fast in (("writepdb", writepdb), ("writepdb_multi", writepdb_multi)):
        _orig[name] = getattr(U, name)
        setattr(U, name, _verified(name, fast))
    _state["armed"] = True
    print(f"{TAG} enabled: True", flush=True)
    return stats()


def final_line() -> str:
    return "PDBIO_FINAL " + json.dumps(stats(), default=str)
