"""Find template hits, point OpenDDE at their mmCIF files, and check its template counts.

In `.a3m` files, hits are records marked `mol:protein`, as in template_parser.py:606, with names as
in lines 641-651. In `.hhr` files, hits are the `>` alignment headers, as in HHRParser. The pdb id
is the name's first four characters, lowercased, as in lines 213-219.
"""

from __future__ import annotations

import json
import logging
import os
import re

from opt_core.weights_folder import _absolute

OVERLAY_NAME = "opendde_root"
# Template mmCIF directory under OPENDDE_ROOT_DIR, as in opendde/config/data.py:23,40.
MMCIF_REL = os.path.join("search_database", "mmcif")
# Map of obsolete pdb ids, as in config/data.py:44-46.
OBSOLETE_REL = os.path.join("common", "obsolete_to_successor.json")
# Matches the log line at template_featurizer.py:314, verbatim.
FOUND_RE = re.compile(r"Found (\d+) templates for sequence (\S+)")
SLOTS = 4  # Template slots per chain, as in template_featurizer.py:41.
BORN_WORD = "template_pair=born_rows"
# Logger that emits the `Found` line (template_featurizer.py's get_logger(__name__), :26).
LOGGER_NAME = "opendde.data.template.template_featurizer"


class TemplateInputError(ValueError):
    """Raised when the query's template inputs cannot be used as given."""


def _protein_chains(tasks: list) -> list[tuple]:
    out = []
    for t in tasks or []:
        for i, seq in enumerate(t.get("sequences") or []):
            ch = seq.get("proteinChain") if isinstance(seq, dict) else None
            if isinstance(ch, dict):
                out.append((t.get("name"), i, ch))
    return out


def pdb_ids_of(hits_path: str) -> list[str]:
    """Return the pdb ids named in an `.a3m` or `.hhr` hits file, in order.

    Other formats are rejected, as upstream does in template_featurizer.py:303-304.
    """
    with open(hits_path, errors="replace") as fh:
        heads = [l[1:].strip() for l in fh if l.startswith(">")]
    if hits_path.endswith(".a3m"):
        heads = [h for h in heads if "mol:protein" in h]
    elif not hits_path.endswith(".hhr"):
        raise TemplateInputError(f"unsupported template hits format: {hits_path}, expected .a3m or .hhr")
    return [h.split()[0][:4].lower() for h in heads if h.split()]


def hits_of(tasks: list) -> list[dict]:
    rows = []
    for name, i, ch in _protein_chains(tasks):
        p = ch.get("templatesPath")
        ids = pdb_ids_of(p) if (p and os.path.isfile(p)) else []
        rows.append({"task": name, "chain": i, "sequence": ch.get("sequence"), "path": p, "pdb_ids": ids})
    return rows


def mmcif_dir_of(rows: list[dict], explicit: str | None) -> str | None:
    """Return the single directory to read template mmCIF files from."""
    if explicit:
        return _absolute(explicit)
    dirs = sorted({os.path.dirname(_absolute(r["path"])) for r in rows if r["pdb_ids"]})
    if len(dirs) > 1:
        raise TemplateInputError(
            "template hits files are in different directories ("
            + ", ".join(dirs)
            + "). Set the mmCIF directory with --template_mmcif_dir"
        )
    if not dirs:
        return None
    sub = os.path.join(dirs[0], "mmcif")
    return sub if os.path.isdir(sub) else dirs[0]


def model_root(weights_root: str, mmcif_dir: str | None, out_dir: str) -> str:
    """Return OPENDDE_ROOT_DIR for the model, overlaying `mmcif_dir` if needed.

    Each call makes its own overlay, since other runs may share `out_dir`.
    """
    if not mmcif_dir or os.path.realpath(os.path.join(weights_root, MMCIF_REL)) == os.path.realpath(mmcif_dir):
        return weights_root
    ov = os.path.join(out_dir, f"{OVERLAY_NAME}.{os.urandom(4).hex()}")
    os.makedirs(os.path.join(ov, "search_database"))
    for entry in sorted(os.listdir(weights_root)):
        if entry != "search_database":
            os.symlink(os.path.join(_absolute(weights_root), entry), os.path.join(ov, entry))
    sd = os.path.join(weights_root, "search_database")
    if os.path.isdir(sd):
        for entry in sorted(os.listdir(sd)):
            if entry != "mmcif":
                os.symlink(os.path.join(_absolute(sd), entry), os.path.join(ov, "search_database", entry))
    os.symlink(_absolute(mmcif_dir), os.path.join(ov, MMCIF_REL))
    return ov


def obsolete_map(root: str | None) -> dict:
    """Load upstream's map from obsolete pdb ids to their successors.

    Return {} when the file is absent, as in template_utils.py:831.
    """
    p = os.path.join(root, OBSOLETE_REL) if root else None
    if p and os.path.isfile(p):
        try:
            with open(p) as fh:
                m = json.load(fh)
            return m if isinstance(m, dict) else {}
        except (OSError, ValueError):
            return {}
    return {}


def missing_cifs(rows: list[dict], mmcif_dir: str | None, obsolete: dict) -> list[tuple]:
    """Return the template hits whose mmCIF file is missing from `mmcif_dir`."""
    out = []
    for r in rows:
        for pid in r["pdb_ids"]:
            eff = str(obsolete.get(pid, obsolete.get(pid.upper(), pid))).lower()
            p = os.path.join(mmcif_dir, f"{eff}.cif") if mmcif_dir else f"<no mmCIF directory>/{eff}.cif"
            if not (mmcif_dir and os.path.isfile(p)):
                out.append((r["task"], r["chain"], pid, p))
    return out


def named(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        if r["pdb_ids"]:
            out.setdefault(r["sequence"], set()).add(len(r["pdb_ids"]))
    return out


def census(lines, rows: list[dict], form: str = "dense") -> dict:
    """Compare OpenDDE's `Found <n> templates` counts with the hit counts for each sequence."""
    want = named(rows)
    found = _found(lines)
    notes = []
    rec = {}
    for seq, counts in sorted(want.items()):
        tag = seq if len(seq) <= 24 else seq[:24] + "…"
        got = found.get(seq, [])
        rec[seq] = {"named": sorted(counts), "found": got}
        if not got:
            notes.append(
                f"sequence {tag}: the input lists {sorted(counts)} templates, but OpenDDE reported none (no `Found "
                "<n> templates` line in the log)"
            )
        elif sorted(set(got)) != sorted(counts):
            notes.append(f"sequence {tag}: the input lists {sorted(counts)} templates, but OpenDDE found {got}")
    real = min(SLOTS, max([n for seq in want for n in found.get(seq, [])] or [0]))
    return {"ok": not notes, "sequences": rec, "real": real, "slots": SLOTS, "form": form, "notes": notes}


def _found(lines) -> dict:
    found: dict = {}
    for line in lines:
        m = FOUND_RE.search(line)
        if m:
            found.setdefault(m.group(2), []).append(int(m.group(1)))
    return found


def census_ranks(logs: dict, rows: list[dict]) -> dict:
    """Run `census` on rank 0's log and check that no other rank ran the featurizer."""
    texts = {int(r): (t or "") for r, t in logs.items()}
    unborn = [r for r, t in sorted(texts.items()) if BORN_WORD not in t]
    out = census(texts.get(0, "").splitlines(), rows, form="row_born" if texts and not unborn else "unverified")
    for r, t in sorted(texts.items()):
        got = _found(t.splitlines())
        if r != 0 and got:
            out["notes"].append(
                f"rank {r} ran the template featurizer, which should only run on rank 0 (template counts: {got})"
            )
            out["ok"] = False
    if 0 not in texts:
        out["notes"].append("no log from rank 0, so its `Found <n> templates` lines could not be read")
        out["ok"] = False
    if unborn:
        out["notes"].append(
            f"could not confirm that template pair features were sharded on ranks {unborn} ({BORN_WORD} "
            "not found in their logs)"
        )
    return out


class FoundCollector(logging.Handler):
    """Collect `Found <n> templates` records from the template featurizer's logger."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record):
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return
        if FOUND_RE.search(msg):
            self.lines.append(msg)

    def attach(self):
        logging.getLogger(LOGGER_NAME).addHandler(self)
        return self

    def detach(self):
        logging.getLogger(LOGGER_NAME).removeHandler(self)
