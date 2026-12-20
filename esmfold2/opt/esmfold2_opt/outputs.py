"""Write each prediction's mmCIF file, PAE/pLDDT arrays and JSONL row.

In mode `off`, a subprocess stages raw results and its parent writes the final files.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import itertools
import json
import os
import shutil
import stat
import sys
import time
import weakref
from typing import Any, Dict, List, Optional

import numpy as np

from . import modes

CIF_DIR = "cif_all"
ROWS_SUFFIX = "_rows.jsonl"
STAGE_DIRNAME = "staged"
PROGRESS_NAME = "_progress.json"
# Result attributes that `ef2_server.write_outputs` reads, besides `pae`, `plddt` and `complex`.
RESULT_ATTRS = ("iptm", "ptm", "pair_chains_iptm")
META_KEYS = ("pred_file", "gpu", "wall_s", "utc", "tag", "mode")  # Bookkeeping keys, ignored when comparing rows.


def kit_server(kit_home: Optional[str] = None):
    """Import the kit's `ef2_server` module, which provides `write_outputs`."""
    import sys
    from . import stack

    for p in stack.kit_sys_path(kit_home):
        if p not in sys.path:
            sys.path.insert(0, p)
    import ef2_server  # noqa: F401

    return ef2_server


ROWS_TAG = "pred"


def seed_word(seed) -> str:
    return "none" if seed is None else str(int(seed))


def rows_path(out_dir: str, tag: str = ROWS_TAG) -> str:
    return os.path.join(out_dir, f"{tag}{ROWS_SUFFIX}")


def server_variant(variant: str) -> str:
    return modes.SERVER_VARIANT[variant]


def kit_item(item: dict) -> dict:
    return {"complex_id": item["id"]}


def token_meta(feats) -> tuple:
    """Return per-token `asym_id`, `mol_type` and token count from `prepare_input` features."""
    asym = np.asarray(feats["asym_id"][0].cpu().numpy())
    mol = np.asarray(feats["mol_type"][0].cpu().numpy())
    ntok = int(feats["token_attention_mask"][0].sum().item())
    return asym[:ntok], mol[:ntok], ntok


def spi_meta(depths: List[int], feats) -> tuple:
    asym, mol, ntok = token_meta(feats)
    return (list(depths), asym, mol, ntok)


def _require_finite(res) -> None:
    for r in res if isinstance(res, list) else [res]:
        if not all(
            np.isfinite(v).all()
            for v in (r.pae.numpy(), r.plddt.numpy(), getattr(r.complex, "atom_positions", ()), r.ptm or 0, r.iptm or 0)
        ):
            raise RuntimeError(
                "this fold's scores or coordinates contain a NaN or infinity, so it was not written and the run "
                "stopped. Predict later seeds and inputs in a new run"
            )


class _HeldDir:
    """An open directory. Where /proc is available, a link swapped in later can't redirect its `path`."""

    def __init__(self, name: str, flags: int = 0):
        fd = os.open(name, getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | flags)
        weakref.finalize(self, os.close, fd)
        self.name = name
        self.path = held if os.path.islink(held := f"/proc/self/fd/{fd}") else name

    def in_place(self) -> bool:
        """Return whether `name` is still this directory and not a symlink. Without /proc, any directory passes."""
        try:
            return os.path.samestat(os.stat(self.path), os.lstat(self.name))
        except OSError:
            return False


@functools.cache
def _replaced_dir(out_dir: str) -> _HeldDir:
    os.mkdir(kept := os.path.join(out_dir, f"replaced_{time.strftime('%Y%m%dT%H%M%S')}_{os.urandom(2).hex()}"))
    print(
        f"[esmfold2-opt] NOTE earlier files would have been overwritten, so they were moved to {kept}",
        file=sys.stderr,
        flush=True,
    )
    return _HeldDir(kept, os.O_NOFOLLOW)


@contextlib.contextmanager
def _no_setuid():
    """Stop shutil from copying the setuid and setgid bits, which would let others run a file as this user."""
    original, stat.S_IMODE = stat.S_IMODE, lambda mode: mode & 0o1777
    try:
        yield
    finally:
        stat.S_IMODE = original


@_no_setuid()
def _move_aside(out_dir: str, stem: str, samples: int) -> None:
    """Move earlier samples with this stem into a new directory."""
    names: List[str] = []
    for k in itertools.takewhile(lambda k: k < samples or os.path.lexists(f"{stem}{k}.cif"), itertools.count()):
        names += map(os.path.basename, filter(os.path.lexists, (f"{stem}{k}.cif", f"{stem}{k}_pae.npz")))
    if not names:
        return
    cifs = _HeldDir(os.path.dirname(stem))
    # Keep backups inside a symlinked cif_all, since out_dir may be readable by others.
    parent = out_dir if cifs.in_place() else os.path.realpath(cifs.path)
    if not _replaced_dir(parent).in_place():  # The backup directory was moved or deleted during the run.
        _replaced_dir.cache_clear()
    kept = _replaced_dir(parent)
    # A repeated seed brings the same names again, so number those copies.
    suffixes = (f".{n}" if n else "" for n in itertools.count())
    suffix = next(s for s in suffixes if not any(os.path.lexists(f"{kept.path}/{name}{s}") for name in names))
    for name in names:
        try:
            shutil.move(f"{cifs.path}/{name}", f"{kept.path}/{name}{suffix}")
        except FileNotFoundError:  # Another run may have moved it.
            pass
        except OSError as e:  # Name the user's paths instead of those in /proc.
            raise OSError(e.errno, e.strerror or e, f"{cifs.name}/{name}", None, kept.name) from e


def write_rows(
    server,
    out_dir: str,
    tag: str,
    item: dict,
    variant: str,
    seed: int,
    res,
    meta: tuple,
    wall: float,
    gpu_name: str,
    mode: Optional[str] = None,
) -> List[dict]:
    """Write one `fold()` result with `write_outputs` and append its rows."""
    _require_finite(res)
    cif_dir = os.path.join(out_dir, CIF_DIR)
    os.makedirs(cif_dir, exist_ok=True)
    _move_aside(
        out_dir,
        os.path.join(cif_dir, f"{item['id']}__{server_variant(variant)}__s{seed_word(seed)}_x"),
        len(res) if isinstance(res, list) else 1,
    )
    rows = server.write_outputs(
        res, kit_item(item), server_variant(variant), None if seed is None else int(seed), meta, cif_dir,
        True, gpu_name, float(wall),
    )
    with open(rows_path(out_dir, tag), "a", encoding="utf-8") as fh:
        for row in rows:
            row.update(mode=mode, tag=tag)
            fh.write(json.dumps(row, default=str) + "\n")
    return rows


def written_files(out_dir: str, rows: List[dict]) -> List[str]:
    out = []
    for r in rows:
        if r.get("pred_file"):
            stem = os.path.join(out_dir, CIF_DIR, r["pred_file"])
            out += [stem, stem[:-4] + "_pae.npz"]
    return out


class _Arr:
    def __init__(self, a):
        self._a = np.asarray(a)

    def numpy(self):
        return self._a

    def detach(self):
        return self

    def cpu(self):
        return self


class _StagedComplex:
    def __init__(self, cif_text: str):
        self._cif = cif_text

    def to_mmcif(self) -> str:
        return self._cif


class StagedResult:
    def __init__(self, arrays: dict, attrs: dict, cif_text: str):
        self.pae = _Arr(arrays["pae"])
        self.plddt = _Arr(arrays["plddt"])
        self.complex = _StagedComplex(cif_text)
        for k in RESULT_ATTRS:
            v = attrs.get(k)
            setattr(self, k, (np.asarray(v) if isinstance(v, list) else v))


def _attr_value(res, name: str):
    v = getattr(res, name, None)
    if v is None:
        return None
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    elif hasattr(v, "numpy"):
        v = v.numpy()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    return v


def stage_result(
    stage_dir: str, item: dict, variant: str, seed: int, res, depths: List[int], feats, wall: float, gpu_name: str
) -> List[str]:
    """Save one `fold()` result to the stage directory for `finalise_staged`."""
    _require_finite(res)
    os.makedirs(stage_dir, exist_ok=True)
    asym, mol, ntok = token_meta(feats)
    stems = []
    for k, r in enumerate(res if isinstance(res, list) else [res]):
        stem = f"{item['id']}__{server_variant(variant)}__s{seed_word(seed)}_x{k}"
        pae = r.pae.numpy().astype(np.float32)
        plddt = r.plddt.numpy().astype(np.float32)
        np.savez(os.path.join(stage_dir, stem + ".npz"), pae=pae, plddt=plddt, asym_id=asym, mol_type=mol)
        with open(os.path.join(stage_dir, stem + ".cif"), "w", encoding="utf-8") as fh:
            fh.write(r.complex.to_mmcif())
        meta = {
            "item": {"id": item["id"]},
            "variant": variant,
            "seed": None if seed is None else int(seed),
            "sample_index": k,
            "n_samples": len(res) if isinstance(res, list) else 1,
            "depths": list(depths),
            "ntok": ntok,
            "wall_s": float(wall),
            "gpu": gpu_name,
            "attrs": {a: _attr_value(r, a) for a in RESULT_ATTRS},
        }
        with open(os.path.join(stage_dir, stem + ".json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh)
        stems.append(stem)
    return stems


def finalise_staged(server, stage_dir: str, out_dir: str, tag: str, mode: Optional[str] = "off") -> List[dict]:
    """Write all complete staged results and remove the stage directory."""
    metas = {}
    for fn in sorted(os.listdir(stage_dir)):
        if fn.endswith(".json") and fn != PROGRESS_NAME:
            with open(os.path.join(stage_dir, fn), encoding="utf-8") as fh:
                metas[fn[:-5]] = json.load(fh)
    groups: Dict[tuple, List[str]] = {}
    for stem, m in metas.items():
        groups.setdefault((m["item"]["id"], m["seed"]), []).append(stem)
    rows: List[dict] = []
    for (item_id, seed), stems in groups.items():
        stems.sort(key=lambda s: metas[s]["sample_index"])
        m0 = metas[stems[0]]
        if len(stems) != int(m0["n_samples"]):
            continue
        results = []
        for stem in stems:
            with np.load(os.path.join(stage_dir, stem + ".npz")) as z:
                arrays = {k: z[k] for k in z.files}
            with open(os.path.join(stage_dir, stem + ".cif"), encoding="utf-8") as fh:
                cif_text = fh.read()
            results.append(StagedResult(arrays, metas[stem]["attrs"], cif_text))
        with np.load(os.path.join(stage_dir, stems[0] + ".npz")) as z:
            asym, mol = z["asym_id"], z["mol_type"]
        meta = (list(m0["depths"]), asym, mol, int(m0["ntok"]))
        item = {"id": item_id}
        res: Any = results if m0["n_samples"] > 1 else results[0]
        rows += write_rows(
            server, out_dir, tag, item, m0["variant"], seed, res, meta, m0["wall_s"], m0["gpu"], mode=mode
        )
    shutil.rmtree(stage_dir, ignore_errors=True)
    return rows


def listing(out_dir: str, tag: str = "pred") -> Dict[str, str]:
    """Return sha256 hashes of output files and of each row, excluding META_KEYS."""
    out: Dict[str, str] = {}
    cif_dir = os.path.join(out_dir, CIF_DIR)
    if os.path.isdir(cif_dir):
        for fn in sorted(os.listdir(cif_dir)):
            with open(os.path.join(cif_dir, fn), "rb") as fh:
                out[os.path.join(CIF_DIR, fn)] = hashlib.sha256(fh.read()).hexdigest()
    rp = rows_path(out_dir, tag)
    if os.path.isfile(rp):
        with open(rp, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                key = f"row:{row.get('complex_id')}:{row.get('seed')}:{row.get('sample_index')}"
                out[key] = hashlib.sha256(
                    json.dumps({k: v for k, v in row.items() if k not in META_KEYS}, sort_keys=True).encode()
                ).hexdigest()
    return out
