#!/usr/bin/env python
"""Download the kit's inputs and check their SHA-256 hashes.

Fetches PDB entry 1BRS (barnase:barstar complex, Buckle, Schreiber & Fersht 1994) from RCSB. The
sequence used is barstar (SEQRES of chain D, 89 aa), the C40A/C82A double mutant crystallised in
1BRS. It is stored inline and checked against the download. With --weights, Boltz downloads the
Boltz-2 weights and CCD molecules (MIT licence, not redistributed in this kit) into
$MOSAIC_CACHE_DIR/boltz.

Usage:
    python tools/fetch_public_inputs.py [--weights] [--out DIR]
"""

import argparse, hashlib, json, os, sys, time, urllib.request, urllib.error
from pathlib import Path

PDB_ID = "1BRS"
PDB_URL = "https://files.rcsb.org/download/1BRS.pdb"
# Hash of files.rcsb.org/download/1BRS.pdb (REVDAT 7, 07-FEB-24).
PDB_SHA256 = "0076aae54252706a8c8c02f7b1e71ce2394b0e928b413590b4ac12aade9e8f6c"
# Barstar C40A/C82A, SEQRES chain D.
BARSTAR_1BRS_D = "KKAVINGEQIRSISDLHQTLKKELALPEYYGENLDALWDALTGWVEYPLVLEWRQFEQSKQLTENGAESVLQVFREAKAEGADITIILS"
BARNASE_1BRS_A = (
    "AQVINTFDGVADYLQTYHKLPDNYITKSEAQALGWVASKGNLADVAPGKSIGGDIFSNREGKLPGKSGRTWREADINYTSGFRNSDRILYSSDWLIYKTTDHYQTFTKIR"
)
BARSTAR_SHA256 = hashlib.sha256(BARSTAR_1BRS_D.encode()).hexdigest()
BOLTZ2_CONF_CKPT_SHA256 = "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1"
MOLS_TAR_SHA256 = "39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7"

THREE = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H',
    'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
    'TYR': 'Y', 'VAL': 'V',
}


def sha256_file(p, block=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def seqres(pdb_text):
    chains = {}
    for line in pdb_text.splitlines():
        if line.startswith("SEQRES"):
            chains.setdefault(line[11], []).extend(line[19:].split())
    return {c: "".join(THREE.get(r, "X") for r in rs) for c, rs in chains.items()}


def fetch_pdb(out_dir: Path, timeout=60):
    """Download 1BRS, check its hash and chain D, and return a provenance record."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{PDB_ID}.pdb"
    rec = {
        "pdb_id": PDB_ID,
        "url": PDB_URL,
        "expected_sha256": PDB_SHA256,
        "target_chain": "D (barstar C40A/C82A, 89 aa)",
        "target_seq_sha256": BARSTAR_SHA256,
    }
    try:
        if not (p.exists() and sha256_file(p) == PDB_SHA256):
            req = urllib.request.Request(PDB_URL, headers={"Accept": "text/plain"})
            data = urllib.request.urlopen(req, timeout=timeout).read()
            p.write_bytes(data)
        got = sha256_file(p)
        rec.update({"path": str(p), "sha256": got, "sha256_ok": got == PDB_SHA256})
        sq = seqres(p.read_text())
        rec["seqres_D_equals_inline"] = sq.get("D") == BARSTAR_1BRS_D
        rec["seqres_A_equals_inline"] = sq.get("A") == BARNASE_1BRS_A
        if got != PDB_SHA256:
            # RCSB occasionally re-releases files, so only a changed target sequence is an error.
            rec["status"] = "downloaded (its checksum has changed, so only its sequence is checked)"
        else:
            rec["status"] = "downloaded, sha256 ok"
        if not rec["seqres_D_equals_inline"]:
            rec["status"] = "ERROR: chain D of the downloaded file is not barstar's sequence"
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        rec.update(
            {
                "status": f"inline (download failed: {type(e).__name__}: {str(e)[:120]})",
                "path": None,
                "sha256": None,
                "sha256_ok": None,
            }
        )
    return rec


def provenance_line(rec):
    s = rec.get("sha256") or "n/a"
    return (
        f"provenance: PDB {PDB_ID} {PDB_URL} sha256={s} (expected {PDB_SHA256[:16]}..., ok={rec.get('sha256_ok')}); "
        f"target = barstar SEQRES chain D, 89 aa, seq_sha256={BARSTAR_SHA256[:16]}...; {rec.get('status')}"
    )


def ensure_weights(cache_root: Path):
    """Download Boltz-2 weights and CCD molecules if absent, and check the checkpoint hash."""
    bdir = cache_root / "boltz"
    bdir.mkdir(parents=True, exist_ok=True)
    ck = bdir / "boltz2_conf.ckpt"
    t0 = time.time()
    fetched = False
    if not (ck.exists() and (bdir / "mols").exists()):
        from boltz.main import download_boltz2
        from opt_core.weights_folder import checked_urlretrieve, for_install

        for_install("[fetch]", bdir, [ck.name, "mols", "mols.tar"])
        print(
            f"[fetch] Downloading the Boltz-2 weights and CCD molecules (about 5 GB) to {bdir} from "
            "model-gateway.boltz.bio or huggingface.co/boltz-community ...",
            flush=True,
        )
        with checked_urlretrieve({"mols.tar": MOLS_TAR_SHA256, "boltz2_conf.ckpt": BOLTZ2_CONF_CKPT_SHA256}):
            download_boltz2(bdir)
        fetched = True
    got = sha256_file(ck)
    return {
        "cache_dir": str(bdir),
        "boltz2_conf_ckpt_sha256": got,
        "sha256_ok": got == BOLTZ2_CONF_CKPT_SHA256,
        "fetched_now": fetched,
        "t_s": round(time.time() - t0, 1),
        "n_mols": sum(1 for _ in (bdir / "mols").iterdir()) if (bdir / "mols").exists() else 0,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="inputs_public")
    ap.add_argument(
        "--weights",
        action="store_true",
        help="also fetch Boltz-2 weights into $MOSAIC_CACHE_DIR (default ~/.cache/mosaic)",
    )
    a = ap.parse_args()
    rec = fetch_pdb(Path(a.out))
    print(json.dumps(rec, indent=1))
    print(provenance_line(rec))
    if a.weights:
        root = Path(os.environ.get("MOSAIC_CACHE_DIR", "~/.cache/mosaic")).expanduser()
        print(json.dumps(ensure_weights(root), indent=1))
    sys.exit(0 if not str(rec.get("status", "")).startswith("ERROR") else 1)
