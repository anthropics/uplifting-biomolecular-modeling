"""Write each sample's structure file before the confidence heads run.

The early file has its pLDDT (B-factor) values set to 0.00 and a `*_structure_first.json` sidecar.
When the output writer rewrites the file, `mark_final` updates the sidecar.
"""

from __future__ import annotations
import hashlib, json, os, time
from pathlib import Path
from typing import Callable, Dict, List, Optional

SIDE_SUFFIX = "_structure_first.json"
PLDDT_PLACEHOLDER = 0.0
WRITE_WARN_S = 60.0  # Warn about slow early writes, since other ranks wait in a collective.

STATE: Dict[str, object] = {"writer": None, "batch": None, "written": {}, "words": {}, "write_s": []}


def utc() -> str:
    """Return the current UTC time with milliseconds."""
    t = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + (".%03dZ" % int((t % 1) * 1000))


def _record(**facts) -> None:
    try:
        from .evidence import record_schedule

        record_schedule(**facts)
    except ImportError:
        pass


def _set_words(**facts) -> None:
    STATE["words"].update(facts)
    _record(**facts)


def capture(pl_module, batch, is_writer: Callable[[object], bool]) -> None:
    """Record the trainer's output-writer callback and the current batch."""
    try:
        tr = getattr(pl_module, "trainer", None) or getattr(pl_module, "_trainer", None)
        for cb in getattr(tr, "callbacks", None) or []:
            if is_writer(cb):
                STATE["writer"] = cb
                break
    except Exception:  # noqa: BLE001
        pass
    STATE["batch"] = batch


def _sha256(path: Path) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()
    except OSError:
        return None


def _field(batch, key, fallback):
    v = batch.get(key) if isinstance(batch, dict) else None
    if v is None and isinstance(fallback, dict):
        v = fallback.get(key)
    return v


def naming(batch) -> Optional[dict]:
    """Return the fields used to name a batch's output files, or None if unavailable."""
    w = STATE.get("writer")
    fb = STATE.get("batch")
    qids = _field(batch, "query_id", fb)
    seeds = _field(batch, "seed", fb)
    arrays = _field(batch, "atom_array", fb)
    if w is None or qids is None or seeds is None or arrays is None:
        return None
    try:
        n = len(qids)
        seed = seeds[0]
        if hasattr(seed, "item"):
            seed = seed.item()
        query_id = str(qids[0])
    except Exception:  # noqa: BLE001
        return None
    out_dir = getattr(w, "output_dir", None)
    if out_dir is None:
        return None
    return {
        "query_id": query_id,
        "seed": seed,
        "atom_array": arrays[0],
        "fmt": getattr(w, "structure_format", "cif") or "cif",
        "batch_size": int(n),
        "subdir": Path(str(out_dir)) / query_id / f"seed_{seed}",
        "output_dir": str(out_dir),
    }


def _key(query_id, seed) -> str:
    return f"{query_id}|{seed}"


def write_early(
    batch,
    x,
    sample0: int,
    write_structure: Callable,
    log=None,
    enabled: bool = True,
    switch: str = "the kit's structure-first switch",
) -> List[str]:
    """Write an early structure file and sidecar for each sample in `x`.

    Returns the structure file paths, or [] when disabled or skipped.
    """
    log = log or (lambda m: None)
    if not enabled:
        _set_words(structure_first="off")
        log(
            f"[structure_first] off ({switch}=0): structures are written after the confidence "
            "heads, as in the original code"
        )
        return []
    pf = naming(batch)
    if pf is None:
        _set_words(structure_first="skipped:no_writer_or_batch_fields")
        log(
            "[structure_first] skipped: the original output writer or the batch's query_id/seed/atom_array is not "
            "available on this rank. The confidence heads run as usual."
        )
        return []
    if pf["batch_size"] != 1:
        _set_words(structure_first=f"skipped:batch_size_{pf['batch_size']}")
        log(
            f"[structure_first] skipped: batch size {pf['batch_size']} != 1 (early structure writing "
            "supports one query per batch)"
        )
        return []
    import numpy as np

    t0 = time.time()
    pf["subdir"].mkdir(parents=True, exist_ok=True)
    coords = x[0].detach().float().cpu().numpy()  # [k, N_atom, 3] for k samples starting at `sample0`.
    n_atom = int(coords.shape[-2])
    written = []
    for j in range(int(coords.shape[0])):
        s = int(sample0) + j
        prefix = pf["subdir"] / f"{pf['query_id']}_seed_{pf['seed']}_sample_{s + 1}"
        out = Path(f"{prefix}_model.{pf['fmt']}")
        write_structure(
            atom_array=pf["atom_array"],
            predicted_coords=coords[j],
            plddt=np.full((n_atom,), PLDDT_PLACEHOLDER, dtype=np.float32),
            output_file=out,
        )
        side = {
            "schema": 1,
            "what": "structure_first",
            "query_id": pf["query_id"],
            "seed": pf["seed"],
            "sample": s + 1,
            "structure_file": out.name,
            "confidence_written": False,
            "note": (
                "confidence not written yet: the model file contains the structure with the pLDDT "
                "(B-factor) column set to 0.00"
            ),
            "structure_first_sha256": _sha256(out),
            "structure_first_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "n_atoms": n_atom,
        }
        Path(f"{prefix}{SIDE_SUFFIX}").write_text(json.dumps(side, indent=1) + "\n", encoding="utf-8")
        STATE["written"].setdefault(_key(pf["query_id"], pf["seed"]), {})[str(out)] = side
        written.append(str(out))
    dt = round(time.time() - t0, 2)
    STATE["write_s"].append(dt)
    n_files = sum(len(v) for v in STATE["written"].values())
    _set_words(
        structure_first="on",
        structure_first_files=n_files,
        structure_first_write_s=",".join(f"{v:g}" for v in STATE["write_s"]),
    )
    slow = f" SLOW: took longer than {WRITE_WARN_S:g}s" if dt > WRITE_WARN_S else ""
    log(
        f"[structure_first] {utc()} wrote {len(written)} structure(s) before the confidence heads in {dt:g}s{slow} "
        "(pLDDT column is 0.00 until the heads finish): "
        + ", ".join(os.path.basename(p) for p in written)
        + f" | structure_first=on structure_first_files={n_files} "
        f"structure_first_write_s={STATE['words']['structure_first_write_s']}"
    )
    return written


def mark_final(batch, outputs=None, log=None) -> int:
    """Mark this batch's early files as final if the output writer rewrote them.

    Returns the number of sidecars marked.
    """
    log = log or (lambda m: None)
    pf = naming(batch)
    # Without the batch's query and seed, check all early files.
    keys = [_key(pf["query_id"], pf["seed"])] if pf is not None else list(STATE["written"].keys())
    n = kept = 0
    for key in keys:
        files = STATE["written"].get(key) or {}
        for path, side in list(files.items()):
            if side.get("confidence_written"):
                continue
            p = Path(path)
            sidep = Path(str(p).rsplit("_model.", 1)[0] + SIDE_SUFFIX)
            now_sha = _sha256(p)
            rewritten = outputs is not None and now_sha is not None and now_sha != side.get("structure_first_sha256")
            if rewritten:
                side = dict(
                    side,
                    confidence_written=True,
                    note="confidence written: model file rewritten by the original writer with the pLDDT column",
                    final_sha256=now_sha,
                    final_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                )
            else:
                kept += 1
                side = dict(
                    side,
                    confidence_written=False,
                    note=(
                        "confidence not written: the prediction ended before the model file was rewritten. The file "
                        "still contains the structure, with the pLDDT (B-factor) column set to 0.00"
                    ),
                )
            try:
                sidep.write_text(json.dumps(side, indent=1) + "\n", encoding="utf-8")
                n += int(rewritten)
            except OSError:
                pass
            files[path] = side
    not_written = sum(1 for v in STATE["written"].values() for s in v.values() if not s.get("confidence_written"))
    _set_words(structure_first_not_written=not_written)
    if n:
        log(
            f"[structure_first] {utc()} confidence written: {n} structure file(s) rewritten with the pLDDT column, "
            f"sidecar files updated | structure_first_not_written={not_written}"
        )
    if kept:
        log(
            f"[structure_first] {utc()} confidence not written for {kept} structure file(s). They are kept on disk "
            "with the pLDDT column set to 0.00 and are not counted as completed structures | "
            f"structure_first_not_written={not_written}"
        )
    return n


def scan(out_dir: Optional[str]) -> Dict[str, object]:
    """Summarize sidecars under `out_dir`, listing model files whose confidences were not written."""
    block = {"files": 0, "confidence_not_written": [], "structure_only_paths": [], "notes": []}
    if not out_dir or not os.path.isdir(out_dir):
        return block
    for root, _dirs, files in os.walk(out_dir):
        for f in sorted(files):
            if f.endswith(SIDE_SUFFIX):
                block["files"] += 1
                try:
                    with open(os.path.join(root, f), encoding="utf-8") as fh:
                        side = json.load(fh)
                except (OSError, ValueError):
                    continue
                if not side.get("confidence_written"):
                    name = os.path.basename(side.get("structure_file") or f[: -len(SIDE_SUFFIX)] + "_model.cif")
                    if side.get("structure_first_sha256") not in (None, _sha256(Path(root, name))):
                        continue  # Skip model files that changed since the early write.
                    block["confidence_not_written"].append(name)
                    block["structure_only_paths"].append(os.path.join(root, name))
    if block["confidence_not_written"]:
        names = block["confidence_not_written"]
        block["notes"].append(
            f"confidence not written for {len(names)} model file(s) (pLDDT column set to 0.00, not "
            "counted as completed structures): " + ", ".join(sorted(names)[:8]) + (" ..." if len(names) > 8 else "")
        )
    return block


def words() -> Dict[str, object]:
    return dict(STATE["words"])


def reset() -> None:
    STATE.update({"writer": None, "batch": None, "written": {}, "words": {}, "write_s": []})
