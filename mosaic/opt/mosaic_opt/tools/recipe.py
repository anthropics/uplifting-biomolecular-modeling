"""Define the Boltz-2 binder design recipe from mosaic's example notebook.

Target MSAs are read from a file, never fetched from a server.

Binder: poly-X, as in notebook :101,107.
Loss: as in notebook :119-122, with Boltz2Loss settings as in models/boltz2.py:143-151.
Initial sequence: as in notebook :139-142, except that its Gumbel noise is seeded.
Stage 1 follows notebook :136-146.
Stage 2 follows notebook :154-160.
Refold follows notebook :167-168.

The notebook's literals (escalante-bio/mosaic examples/boltz_notebook.py @ 70fec525) live here once.
"""

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from fetch_public_inputs import BARSTAR_1BRS_D, BARSTAR_SHA256, PDB_ID  # noqa: E402

# Loss term weights as written in notebook :119-122. None means unweighted.
LOSS_TERMS = (("BinderTargetContact", 2), ("WithinBinderContact", None), ("InverseFoldingSequenceRecovery", 5.0))
MPNN_TEMP = 0.01
MPNN_WEIGHTS = "v_48_020"
BOLTZ2_LOSS = {"recycling_steps": 1, "sampling_steps": 25, "deterministic": True}
X0_GUMBEL_SCALE = 0.5
# Stage 1 follows notebook :136-146.
# Stage 2 follows notebook :154-160 and starts from stage 1's best x.
STAGES = (
    {"phase": "stage1", "n_steps": 75, "stepsize": 0.1, "scale": 1.0, "momentum": 0.0, "key_index": 1, "x": "x0"},
    {"phase": "stage2", "n_steps": 50, "stepsize": 0.5, "scale": 1.5, "momentum": 0.0, "key_index": 2, "x": "best1"},
)
REFOLD_KEY = 0  # Refold key follows notebook :167-168.
STAGE_CALL = "simplex_APGM"
PUBLIC_TARGET = {
    "name": "barstar",
    "pdb": PDB_ID,
    "chain": "D",
    "sequence": BARSTAR_1BRS_D,
    "seq_sha256": BARSTAR_SHA256,
}
TOKENS_PER_RESIDUE = 1
WEIGHTS = ("torch", "fastinit")
MSA_INDENT = "        "
MSA_SUFFIXES = (".csv", ".a3m")  # Boltz's processed MSA CSV or a raw A3M.


class RecipeError(RuntimeError):
    """Raised when a recipe input is invalid or a check fails."""


KIT_HELPERS = ("fastload", "numstate")


KIT_FAST_PACKAGE = "mosaic.fast"
KIT_FAST_SRC = os.path.normpath(os.path.join(HERE, "..", "mosaic_fast"))
_KIT_MODULES = {}


def kit_module(stem, package=KIT_FAST_PACKAGE):
    """Load a kit helper module, returning (module, record).

    Results are cached so all callers share one module and its patch state.
    """
    import importlib
    import importlib.util

    key = (package, stem)
    if key in _KIT_MODULES:
        return _KIT_MODULES[key]
    home = os.path.join(KIT_FAST_SRC, stem + ".py")
    if not os.path.isfile(home):
        raise RecipeError(f"kit_module_unknown: {stem}.py not found in {KIT_FAST_SRC}")
    try:
        if package == KIT_FAST_PACKAGE:
            # Load helpers from the kit source, not stale copies in an installed package.
            importlib.import_module(package).__path__ = [KIT_FAST_SRC]
        spec = importlib.util.find_spec(f"{package}.{stem}")
    except (ModuleNotFoundError, ValueError):
        spec = None
    if spec is not None and spec.origin:
        source, file = package, os.path.abspath(spec.origin)
    else:
        source, file = "kit_src", os.path.abspath(home)
    if source == package:
        mod = importlib.import_module(f"{package}.{stem}")
    else:
        sp = importlib.util.spec_from_file_location(stem, file)
        mod = importlib.util.module_from_spec(sp)
        sys.modules[stem] = mod
        sp.loader.exec_module(mod)
    rec = {"stem": stem, "source": source, "file": file}
    _KIT_MODULES[key] = (mod, rec)
    return mod, rec


def kit_modules(package=KIT_FAST_PACKAGE):
    """Return (fastload, numstate, record), requiring both to load from the same place."""
    got = {n: kit_module(n, package) for n in KIT_HELPERS}
    sources = {rec["source"] for _, rec in got.values()}
    if len(sources) != 1:
        raise RecipeError(
            "kit_modules_split: helper modules were loaded from different places: "
            f"{ {n: rec['source'] for n, (_, rec) in got.items()} }. Run `bash run.sh install`."
        )
    files = {n: rec["file"] for n, (_, rec) in got.items()}
    return got["fastload"][0], got["numstate"][0], {"source": sources.pop(), "files": files}


def read_fasta(path, first_record=False):
    """Return (id, sequence) of the first FASTA record.

    Multi-record files are rejected unless `first_record` is set.
    """
    name, seq = None, []
    n_records = fasta_records(path)
    if n_records > 1 and not first_record:
        raise RecipeError(
            f"fasta_multi_record: {path} has {n_records} sequences, but the target must be a single protein "
            "chain. Use a file with one sequence, or pass --first-record to use the first. For identical "
            "chains, use --target-copies."
        )
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if is_fasta_header(line):
                if name is not None:
                    break
                name = (line[1:].split() or [""])[0]
                continue
            if name is None:
                raise RecipeError(f"fasta_no_header: {path} has sequence text before any '>' header line")
            seq.append(line)
    s = re.sub(r"\s+", "", "".join(seq)).upper()
    if name is None or not s:
        raise RecipeError(f"fasta_no_record: no sequence found in {path}")
    if not re.fullmatch(r"[A-Z]+", s):
        raise RecipeError(
            f"fasta_not_protein: the first record of {path} ({name}) must contain only amino acid letters: {s[:24]!r}"
        )
    return name or "target", s


def is_fasta_header(line):
    return line.lstrip().startswith(">")


def fasta_records(path):
    with open(path, "r", encoding="utf-8") as fh:
        return sum(1 for line in fh if is_fasta_header(line))


EPITOPE_CONVENTION = (
    "1-based residue positions along the target sequence as given (record 1 of --target-fasta, or the public example "
    "target), applied on every target copy"
)
EPITOPE_ITEM = re.compile(r"(\d+)(?:-(\d+))?")


def parse_epitope(spec):
    """Parse `--epitope` such as `12,15,40-48` into sorted unique 1-based positions."""
    text = re.sub(r"\s*([,-])\s*", r"\1", str(spec or "").strip())
    if not text:
        raise RecipeError(
            "epitope_format: --epitope is empty. List target residues, numbered from 1, such as 12,15,40-48."
        )
    out = set()
    for item in text.split(","):
        m = EPITOPE_ITEM.fullmatch(item)
        if not m:
            raise RecipeError(
                f"epitope_format: --epitope item {item!r} in {text!r} is not a position (such as 12) or a range (such "
                "as 40-48). Separate items with commas."
            )
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) else lo
        if lo < 1 or hi < lo:
            raise RecipeError(
                f"epitope_format: --epitope item {item!r} in {text!r} is invalid. Positions start at 1, and ranges "
                "must go from low to high."
            )
        out.update(range(lo, hi + 1))
    return sorted(out)


def epitope_spec(residues):
    """Format residue positions as a sorted range string, such as `12,15,40-42`."""
    res = sorted(set(int(r) for r in residues))
    parts, i = [], 0
    while i < len(res):
        j = i
        while j + 1 < len(res) and res[j + 1] == res[j] + 1:
            j += 1
        parts.append(str(res[i]) if j == i else f"{res[i]}-{res[j]}")
        i = j + 1
    return ",".join(parts)


def epitope(spec, target_rec):
    """Build the epitope record, mapping positions to 0-based target token indices on every copy."""
    residues = parse_epitope(spec)
    n, copies = int(target_rec["length"]), int(target_rec["copies"])
    bad = [p for p in residues if p > n]
    if bad:
        raise RecipeError(
            f"epitope_out_of_range: --epitope position(s) {epitope_spec(bad)} are outside 1..{n}. The "
            f"target {target_rec.get('id') or target_rec.get('name')} has {n} residues, numbered from 1 "
            "at the start of its sequence."
        )
    idx = [(p - 1) + c * n for c in range(copies) for p in residues]
    return {
        "spec": epitope_spec(residues),
        "residues": residues,
        "target_length": n,
        "copies": copies,
        "idx": idx,
        "n_idx": len(idx),
        "convention": EPITOPE_CONVENTION,
    }


INPUT_LINE_HEAD = "INPUT "


def input_lines(target_rec, epitope_rec=None):
    out = []
    if target_rec.get("first_record"):
        out.append(
            f"{INPUT_LINE_HEAD}target_fasta records={target_rec.get('fasta_records')} "
            f"used={target_rec.get('fasta_record_used')} (--first-record)"
        )
    if epitope_rec:
        out.append(
            f"{INPUT_LINE_HEAD}epitope residues={epitope_rec['spec']} "
            f"positions={len(epitope_rec['residues'])} target_length={epitope_rec['target_length']} "
            f"copies={epitope_rec['copies']} epitope_idx={epitope_rec['n_idx']} (--epitope: 1-based target "
            "residue positions, applied on every target copy)"
        )
    return out


def target_id(name, sequence):
    tid = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-") or "target"
    return f"{tid}-{hashlib.sha256(sequence.encode()).hexdigest()[:8]}"


def target(fasta=None, sequence=None, name=None, copies=1, msa=None, first_record=False):
    """Build the target record from a FASTA, a sequence, or the default barstar target."""
    if fasta and sequence:
        raise RecipeError("target: give a FASTA or a sequence, not both")
    if first_record and not fasta:
        raise RecipeError("first_record_without_fasta: --first-record requires --target-fasta")
    if fasta:
        rid, seq = read_fasta(fasta, first_record=bool(first_record))
        rec = {
            "name": name or rid,
            "sequence": seq,
            "source": "fasta",
            "fasta": str(Path(fasta).absolute()),
            "fasta_sha256": sha256_file(fasta),
            "fasta_records": fasta_records(fasta),
            "fasta_record_used": 1,
            "first_record": bool(first_record),
            "pdb": None,
            "chain": None,
        }
    elif sequence:
        seq = re.sub(r"\s+", "", sequence).upper()
        if not re.fullmatch(r"[A-Z]+", seq):
            raise RecipeError(f"target: the sequence must contain only amino acid letters: {seq[:24]!r}")
        rec = {
            "name": name or "target",
            "sequence": seq,
            "source": "sequence",
            "fasta": None,
            "fasta_sha256": None,
            "fasta_records": None,
            "fasta_record_used": None,
            "first_record": False,
            "pdb": None,
            "chain": None,
        }
    else:
        rec = {
            "name": PUBLIC_TARGET["name"],
            "sequence": PUBLIC_TARGET["sequence"],
            "source": "public",
            "fasta": None,
            "fasta_sha256": None,
            "fasta_records": None,
            "fasta_record_used": None,
            "first_record": False,
            "pdb": PUBLIC_TARGET["pdb"],
            "chain": PUBLIC_TARGET["chain"],
        }
    if int(copies) < 1:
        raise RecipeError(f"target: copies must be >= 1 (got {copies})")
    msa = None if msa == "empty" else msa
    if msa is not None and rec["source"] == "public":
        raise RecipeError(
            "msa_public_target: --msa requires --target-fasta. The example target runs without an alignment."
        )
    msa_rows = None
    if msa is not None:
        if not os.path.isfile(msa):
            raise RecipeError(f"msa_not_found: --msa {msa} does not exist")
        if not str(msa).endswith(MSA_SUFFIXES):
            raise RecipeError(f"msa_format: {msa} is not supported. Use an .a3m file or a Boltz .csv file.")
        query, msa_rows = msa_query(msa)
        if query != rec["sequence"]:
            raise RecipeError(
                f"msa_query_mismatch: the alignment's first sequence ({len(query)} aa, {query[:16]}…) does not match "
                f"the target ({len(rec['sequence'])} aa, {rec['sequence'][:16]}…). {msa} must begin with the target's "
                "sequence, on one line and without gaps"
            )
    rec.update(
        {
            "id": target_id(rec["name"], rec["sequence"]) if rec["source"] != "public" else rec["name"],
            "length": len(rec["sequence"]),
            "seq_sha256": hashlib.sha256(rec["sequence"].encode()).hexdigest(),
            "copies": int(copies),
            "tokens_target": len(rec["sequence"]) * int(copies) * TOKENS_PER_RESIDUE,
            "use_msa": msa is not None,
            "msa": str(Path(msa).absolute()) if msa else None,
            "msa_sha256": sha256_file(msa) if msa else None,
            "msa_rows": msa_rows,
        }
    )
    return rec


def keep_finished(out):
    """Copy a finished design in `out` to `out/earlier_<n>/` before a rerun overwrites it."""
    try:
        seed = int(json.loads((out / "results.json").read_text())["manifest"]["args"]["seed"])
    except (OSError, ValueError, LookupError, TypeError):
        return
    if (out / f"pssm_seed{seed}.npz").exists():
        n = 1
        while (kept := out / f"earlier_{n}").exists():
            n += 1
        kept.mkdir(exist_ok=True)
        for path in out / "results.json", *out.glob(f"*_seed{seed}.npz"):
            if path.is_symlink():  # Move symlinks so the rerun cannot overwrite their targets.
                path.replace(kept / path.name)
            else:
                shutil.copyfile(path, kept / path.name, follow_symlinks=False)
        print(f"[run] NOTE: the design that was in this folder is kept in {kept}", flush=True)


def require_finite(losses, *refolded):
    import numpy as np

    # Upstream reports a NaN loss as 1e6.
    if np.median(losses) >= 1e6 or not all(np.isfinite(a).all() for a in refolded):
        raise FloatingPointError(
            "The model gave NaN or infinity in the refold or in most steps, so don't use this design."
        )


def msa_query(path):
    """Return (query row, row count) of a `.csv` or `.a3m` MSA file."""
    if str(path).endswith(".csv"):
        import csv

        with open(path, newline="") as fh:
            rd = csv.DictReader(fh)
            if "sequence" not in (rd.fieldnames or []):
                raise RecipeError(f"msa_format: {path} has no `sequence` column (expected columns: key,sequence)")
            rows = [r["sequence"] for r in rd]
    else:
        with open(path) as fh:
            rows = [line for line in fh if not line.lstrip().startswith(("#", ">"))]
    rows = [row.strip() for row in rows if row and row.strip()]
    if not rows:
        raise RecipeError(f"msa_format: no sequences found in {path}")
    return re.sub("[a-z]+", "", rows[0]), len(rows)


def tokens(target_rec, binder_length):
    return int(target_rec["tokens_target"]) + int(binder_length) * TOKENS_PER_RESIDUE


def chains(target_rec):
    """Return the chains of a target without an MSA.

    Targets with an MSA file must go through `featurize`, or Boltz would fetch its own.
    """
    if target_rec.get("use_msa"):
        raise RecipeError(
            "msa_chains_outside_yaml: chains() does not support a target with an alignment. Use "
            "featurize() or chains_yaml()."
        )
    return _chains(target_rec)


def _chains(target_rec):
    from mosaic.structure_prediction import TargetChain

    # Use "file", not True, which would allow an MSA server search.
    return [
        TargetChain(sequence=target_rec["sequence"], use_msa="file" if target_rec["use_msa"] else False)
        for _ in range(int(target_rec["copies"]))
    ]


def import_stack():
    import importlib

    names = (
        "jax", "equinox", "mosaic.optimizers", "mosaic.common", "mosaic.losses.structure_prediction",
        "mosaic.models.boltz2", "mosaic.structure_prediction", "mosaic.proteinmpnn.mpnn", "mosaic.losses.protein_mpnn",
        "mosaic.losses.boltz2",
    )
    return {n: importlib.import_module(n) for n in names}


LEVERS_OFF_WORD = "off"


def install_levers(spec):
    """Install the optimizations for a `--levers` mode, or do nothing if the spec is empty.

    Call after `import_stack()` and before snapshotting numeric state, loading the model or
    tracing anything.
    """
    text = (spec or "").strip()
    if not text:
        return None
    word, _, plus = text.partition("+")
    word = word.strip().lower()
    if word == LEVERS_OFF_WORD:
        raise RecipeError(
            f"lever_word_off: --levers {text!r} is not valid. To run without optimizations, leave out --levers."
        )
    from mosaic_opt import levers

    try:
        return levers.install(word, **({"plus": plus} if plus.strip() else {}))
    except levers.LeverError as e:
        raise RecipeError(str(e) if str(e).startswith(("lever_", "unknown mode")) else f"lever_refused: {e}") from None


def levers_finalize(tag=""):
    """Run the optimizations' final checks."""
    import sys

    lv = sys.modules.get("mosaic_opt.levers")
    if lv is None:
        return {}
    try:
        return lv.finalize(tag)
    except lv.LeverError as e:
        raise RecipeError(str(e)) from None


def levers_record():
    import sys

    lv = sys.modules.get("mosaic_opt.levers")
    return lv.manifest_record() if lv is not None else {}


def load_model(weights="torch"):
    """Load Boltz-2 with upstream's loader or the fast-init loader.

    Returns (model, description).
    """
    if weights not in WEIGHTS:
        raise RecipeError(f"--weights {weights!r}: one of {WEIGHTS}")
    import_stack()
    if weights == "fastinit":
        fastload, _numstate, rec = kit_modules()
        return (
            fastload.load_stock_fast_init(),
            f"P2 load_stock_fast_init (torch ckpt -> joltz, random init skipped; fastload from {rec['source']})",
        )
    from mosaic.models.boltz2 import Boltz2

    return Boltz2(), "stock Boltz2() (torch ckpt -> joltz.from_torch)"


def load_mpnn():
    """Load ProteinMPNN with its default v_48_020 weights (notebook :113)."""
    from mosaic.proteinmpnn.mpnn import ProteinMPNN

    return ProteinMPNN.from_pretrained()


def chains_yaml(binder_length, target_rec):
    """Compose the Boltz input YAML as in models/boltz2.py:57-75,125-126.

    Target chains also get their MSA path, if any. Returns (yaml text, chain objects including
    the binder).
    """
    from mosaic.models.boltz2 import _prefix, chain_yaml
    from mosaic.structure_prediction import TargetChain

    binder = TargetChain(sequence="X" * int(binder_length), use_msa=False)
    objs = [binder] + _chains(target_rec)
    parts = []
    for cid, ch in zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", objs):
        y = chain_yaml(cid, ch)
        if ch.use_msa:
            if not target_rec.get("msa"):
                raise RecipeError(
                    f"msa_required_no_path: chain {cid} has use_msa=True, but no alignment file. This script does not "
                    "contact an MSA server, so pass a precomputed .a3m file with --msa."
                )
            # Append the MSA path as a quoted scalar, in chain_yaml's format (models/boltz2.py:50-52).
            y = y + "\n" + MSA_INDENT + f"msa: '{target_rec['msa']}'"
        parts.append(y)
    # The YAML text follows upstream's composition verbatim (models/boltz2.py:58-64 target_only_features).
    text = "\n".join([_prefix()] + parts)
    check_chains_yaml(text, len(objs), expect_msa=target_rec["msa"] if target_rec.get("use_msa") else "empty")
    return text, objs


def check_chains_yaml(text, n_chains, expect_msa=None):
    """Check that every protein entry has an `msa` key, so Boltz never fetches an MSA."""
    import yaml

    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise RecipeError(
            f"yaml_msa_lines: could not parse the generated Boltz input YAML ({type(e).__name__}: {str(e)[:120]})"
        )
    ents = [s.get("protein") for s in (doc or {}).get("sequences") or []]
    msas = [e.get("msa") for e in ents if isinstance(e, dict)]
    if (
        len(ents) != n_chains
        or any(e is None for e in ents)
        or len(msas) != n_chains
        or any(m in (None, "") for m in msas)
        or msas[0] != "empty"
    ):
        raise RecipeError(
            f"yaml_msa_lines: the generated Boltz input has {len(ents)} protein entries with msa "
            f"values {msas}. Expected {n_chains}, with `msa: empty` for the binder and either `empty` "
            "or a file for each target chain."
        )
    if expect_msa is not None and [str(m) for m in msas[1:]] != [str(expect_msa)] * (n_chains - 1):
        raise RecipeError(
            f"yaml_msa_lines: the generated Boltz input has msa values {msas[1:]} for the target chains, but "
            f"expected {expect_msa} for each"
        )
    return doc


def featurize(model, binder_length, target_rec):
    """Featurize the binder-target complex, returning (features, writer).

    Boltz randomizes `ref_pos` on each call, so save the features if runs need identical inputs.
    """
    if not target_rec.get("use_msa"):
        return model.binder_features(binder_length=int(binder_length), chains=chains(target_rec))
    from mosaic.losses.boltz2 import load_features_and_structure_writer
    from mosaic.models.boltz2 import build_template_yaml

    text, objs = chains_yaml(binder_length, target_rec)
    tf, template_yaml = build_template_yaml("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(objs)], objs)
    if template_yaml:
        text = text + template_yaml
    return load_features_and_structure_writer(text)


def as_jax(features):
    import numpy as np
    import jax.numpy as jnp

    return {k: jnp.array(np.asarray(v)) for k, v in features.items()}


def save_features(path, features):
    import numpy as np

    np.savez(path, **{k: np.asarray(v) for k, v in features.items()})
    written = path if str(path).endswith(".npz") else str(path) + ".npz"
    return written, sha256_file(written)


def target_words(target_rec):
    if target_rec["source"] == "public":
        return "the public target" + (f" x {target_rec['copies']}" if target_rec["copies"] != 1 else "")
    return f"target {target_rec['id']} ({target_rec['length']} aa x {target_rec['copies']})"


def msa_words(target_rec):
    return (
        f"msa: staged {os.path.splitext(target_rec['msa'])[1].lstrip('.')} {target_rec['msa_sha256'][:12]}"
        if target_rec.get("use_msa")
        else "msa: empty -> single-sequence"
    )


def load_frozen_features(path, sha=None):
    """Load saved features, checking their sha256 against `sha` if given.

    Returns (features, sha256).
    """
    import numpy as np
    import jax.numpy as jnp

    got = sha256_file(path)
    if sha is not None and got != sha:
        raise RecipeError(f"features_sha_mismatch: {path} has sha256 {got}, expected {sha}")
    d = np.load(path)
    return {k: jnp.asarray(d[k]) for k in d.files}, got


def feature_facts(features):
    def dim(k, i):
        v = features.get(k)
        return int(v.shape[i]) if v is not None and len(getattr(v, "shape", ())) > i else None

    return {"n_tokens": dim("res_type", 1), "msa_rows": dim("msa", 1), "atoms": dim("ref_pos", 1)}


def loss_expression(mpnn, epitope_idx=None):
    import jax.numpy as jnp
    import mosaic.losses.structure_prediction as sp
    from mosaic.losses.protein_mpnn import InverseFoldingSequenceRecovery

    contact = (
        (lambda: sp.BinderTargetContact())
        if epitope_idx is None
        else (lambda: sp.BinderTargetContact(epitope_idx=[int(i) for i in epitope_idx]))
    )
    ctor = {
        "BinderTargetContact": contact,
        "WithinBinderContact": lambda: sp.WithinBinderContact(),
        "InverseFoldingSequenceRecovery": lambda: InverseFoldingSequenceRecovery(mpnn, temp=jnp.array(MPNN_TEMP)),
    }
    expr = None
    for name, w in LOSS_TERMS:
        term = ctor[name]() if w is None else w * ctor[name]()
        expr = term if expr is None else expr + term
    return expr


def build_loss(model, mpnn, features, epitope_idx=None):
    """Build the Boltz2Loss and check that its settings match the recipe."""
    loss = model.build_loss(loss=loss_expression(mpnn, epitope_idx=epitope_idx), features=features)
    got = {k: getattr(loss, k) for k in BOLTZ2_LOSS}
    if got != BOLTZ2_LOSS:
        raise RecipeError(f"boltz2_loss_settings: build_loss returned {got}, but expected {BOLTZ2_LOSS}")
    return loss


def x0(seed, binder_length):
    """Return the initial soft sequence softmax(0.5 * gumbel(key(seed), (L, 20)))."""
    import jax

    return jax.nn.softmax(
        X0_GUMBEL_SCALE * jax.random.gumbel(key=jax.random.key(int(seed)), shape=(int(binder_length), 20))
    )


def stages(steps1=None, steps2=None):
    out = [dict(s) for s in STAGES]
    for s, n in zip(out, (steps1, steps2)):
        if n is not None:
            s["n_steps"] = int(n)
    return out


def stage_key(seed, stage):
    import jax

    return jax.random.fold_in(jax.random.key(int(seed)), int(stage["key_index"]))


def run_stage(loss, x, stage, key, trajectory_fn=None, n_steps=None):
    """Run one simplex_APGM stage with the stage's settings."""
    from mosaic.optimizers import simplex_APGM

    return simplex_APGM(
        loss_function=loss,
        n_steps=int(stage["n_steps"] if n_steps is None else n_steps),
        x=x,
        stepsize=stage["stepsize"],
        scale=stage["scale"],
        momentum=stage["momentum"],
        key=key,
        trajectory_fn=trajectory_fn,
    )


def design(loss, x_start, seed, stage_list=STAGES, trajectory_fn=None):
    """Run the stages in order, each starting from the previous stage's best x.

    The chaining follows notebook :136-146. Returns one record per stage.
    """
    import time as _time

    out = []
    x_in = x_start
    for i, stage in enumerate(stage_list):
        t0 = _time.time()
        x, best, traj = run_stage(loss, x_in, stage, stage_key(seed, stage), trajectory_fn=trajectory_fn)
        rec = {"stage": stage, "x": x, "best": best, "trajectory": traj, "wall_s": _time.time() - t0}
        out.append(rec)
        x_in = best  # The next stage starts from this best x, as in notebook :136,157.
    return out


def trajectory_record(aux, x):
    return {"loss": float(aux["loss"]), "time": float(aux["time"]), "nnz": float(aux["nnz"])}


def refold(model, x, features, key=None):
    """Refold a designed PSSM with `model_output`, using REFOLD_KEY by default."""
    import jax
    import jax.numpy as jnp

    return model.model_output(
        PSSM=jnp.asarray(x), features=dict(features), key=jax.random.key(REFOLD_KEY if key is None else int(key))
    )


def peak_memory():
    try:
        import jax

        ms = jax.devices()[0].memory_stats() or {}
    except Exception as e:  # noqa: BLE001
        return {
            "peak_bytes_in_use": None,
            "bytes_in_use": None,
            "bytes_limit": None,
            "source": f"unavailable: {e!r}"[:200],
        }
    if "peak_bytes_in_use" not in ms:
        return {
            "peak_bytes_in_use": None,
            "bytes_in_use": None,
            "bytes_limit": None,
            "source": f"unavailable: memory_stats() has no peak_bytes_in_use (keys {sorted(ms)[:8]})",
        }
    return {
        "peak_bytes_in_use": int(ms["peak_bytes_in_use"]),
        "bytes_in_use": int(ms.get("bytes_in_use", 0)),
        "bytes_limit": int(ms.get("bytes_limit", 0)),
        "source": "jax.devices()[0].memory_stats()",
    }


def peak_line(item, peak):
    gib = lambda b: "none" if b is None else f"{b / (1 << 30):.3f}"
    return (
        f"PEAK item={item} peak_bytes_in_use_gib={gib(peak.get('peak_bytes_in_use'))} "
        f"bytes_limit_gib={gib(peak.get('bytes_limit'))} source={peak.get('source')}"
    )


def sha256_file(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(block), b""):
            h.update(b)
    return h.hexdigest()
