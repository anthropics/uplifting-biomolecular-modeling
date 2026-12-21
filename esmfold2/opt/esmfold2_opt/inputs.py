"""Parse prediction inputs in upstream's JSON schema.

As an extension, a chain's `msa` may be a path to an A3M file. In `fast` and `big` modes, an inline
MSA keeps its headers and deletions.
"""

import io
import itertools
import json
import os
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_ID = "pred"
# Keys removed before the input reaches upstream's deserializer.
PACKAGE_KEYS = ("id", "seeds", "num_diffusion_samples", "name")


class InputError(ValueError):
    pass


def is_spi(obj: Any) -> bool:
    return isinstance(obj, dict) and isinstance(obj.get("sequences"), list)


def _slip(ch: dict) -> Optional[str]:
    if ch["type"] == "ligand":
        ccd = ch.get("ccd")
        if isinstance(ccd, (str, list)) and not ccd:
            return (
                '"ccd" is empty: the ligand would be left out, along with any "smiles". List its '
                'component codes, or remove "ccd"'
            )
        if isinstance(ccd, str):
            return (
                f'"ccd" must be a list of component codes: expected ["{ccd[:40]}"], got "{ccd[:40]}". A plain string '
                'is read one letter at a time, each letter as a separate component'
            )
        return None
    sequence = ch["sequence"]
    if not isinstance(sequence, str):
        return f'"sequence" must be a string of one-letter codes; found: {type(sequence).__name__}'
    lower = sum(c.islower() for c in sequence)
    if lower:
        return (
            f"its sequence contains lower-case letters ({lower} of {len(sequence)} characters), which would be read "
            "as unknown residues (UNK). Use upper-case letters"
        )
    return None


READ = {
    "protein": ("sequence", "modifications", "msa"),
    "dna": ("sequence", "modifications"),
    "rna": ("sequence", "modifications"),
    "ligand": ("ccd", "smiles"),
}
OTHER_TOOLS_KEYS = re.compile(
    r"(?i)count|(n|num)?copies|stoichiometry|templates?(.*paths?)?|(pocket)?(con|re)straints?(path)?|contacts?|(covalent)?bonds?|bondedatompairs|cyclic(chains)?|glycans|modifications?|noncanonicalresidues"
    r"|userccd(path)?|(main|paired|unpaired)?msa(file)?(paths?)?"
)


def check_keys(table: dict, read: tuple, where: str) -> None:
    copies = len(table["id"]) if isinstance(table.get("id"), list) else 1
    for key, value in table.items():
        if (
            key not in read
            and value
            and (value != copies or key == "cyclic")
            and OTHER_TOOLS_KEYS.fullmatch(key.replace("_", ""))
        ):
            raise InputError(
                f"{where}: ESMFold2 does not read {key!r} here, so it would be ignored. Remove the key, or rename it "
                "if it is only a note. For copies, make \"id\" a list. For bonds, use \"covalent_bonds\". For an "
                "MSA, use a protein's \"msa\". Templates and constraints are not supported"
            )


def absolute(path: str) -> str:
    plain, (folder, name) = os.path.abspath(path), os.path.split(path)
    if ".." in str(path) and os.path.lexists(path) and os.path.realpath(path) != os.path.realpath(plain):
        return os.path.normpath(os.path.join(os.path.realpath(folder), name))
    return plain


def normalise(obj: Any, base_dir: str = "") -> List[dict]:
    """Return input dicts with unique ids and MSA paths resolved against `base_dir`."""
    if is_spi(obj):
        items = [obj]
    elif isinstance(obj, list) and obj and all(is_spi(x) for x in obj):
        items = list(obj)
    else:
        raise InputError("input must be a prediction input in the ESM format ({'sequences': [...]}) or a list of them")
    out: List[dict] = []
    seen = set()
    for i, it in enumerate(items):
        it = dict(it)
        it["id"] = str(it.get("id") or it.get("name") or (DEFAULT_ID if len(items) == 1 else f"item{i:03d}"))
        if "/" in it["id"]:
            raise InputError(f"input id {it['id']!r} contains '/', but it is used as a file name")
        if it["id"] in seen:
            raise InputError(f"duplicate input id {it['id']!r}")
        seen.add(it["id"])
        check_keys(it, ("covalent_bonds",), f"input {it['id']!r}")
        seqs = []
        for ch in it["sequences"]:
            ch = dict(ch)
            if not ch.get("type"):
                raise InputError(f"input {it['id']!r}: every chain needs a 'type' (protein|rna|dna|ligand)")
            if ch["type"] != "ligand" and not ch.get("sequence"):
                raise InputError(f"input {it['id']!r}: chain {ch.get('id')!r} has no sequence")
            check_keys(ch, ("msa", *READ.get(ch["type"], ())), f"input {it['id']!r}: chain {ch.get('id')!r}")
            slip = _slip(ch)
            if slip:
                raise InputError(f"input {it['id']!r}: chain {ch.get('id')!r}: {slip}")
            msa = ch.get("msa")
            if isinstance(msa, str) and base_dir and not os.path.isabs(msa):
                ch["msa"] = absolute(os.path.join(base_dir, msa))
            seqs.append(ch)
        it["sequences"] = seqs
        out.append(it)
    return out


def load(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    return normalise(obj, base_dir=os.path.dirname(absolute(path)))


def item_seeds(item: dict, default: List[int]) -> List[int]:
    s = item.get("seeds")
    return [int(x) for x in s] if s else list(default)


SAMPLES_KEY = "num_diffusion_samples"


def item_samples(item: dict, default: int) -> int:
    v = item.get(SAMPLES_KEY)
    n = int(default) if v is None else int(v)
    if n < 1:
        raise InputError(f"input {item.get('id')!r}: num_diffusion_samples must be a positive integer, got {v!r}")
    return n


def run_samples(
    items: List[dict], flag: Optional[int] = None, default: Optional[int] = None
) -> Tuple[Optional[int], str]:
    """Return the run's single sample count and its source.

    Raise InputError unless all inputs and the flag agree.
    """
    named = [(it.get("id"), item_samples(it, default)) for it in items if it.get(SAMPLES_KEY) is not None]
    if flag is not None:
        run = int(flag)
        if run < 1:
            raise InputError(f"--num_diffusion_samples must be a positive integer, got {flag}")
        other = [(i, n) for i, n in named if n != run]
        if other:
            raise InputError(
                f"input {other[0][0]!r} sets num_diffusion_samples={other[0][1]}, but the command line sets "
                f"--num_diffusion_samples {run}. A run uses one sample count. Remove the key or the flag "
                f"({len(other)} of {len(items)} inputs differ from the flag)"
            )
        return run, "flag"
    if not named:
        return (None if default is None else int(default)), "default"
    counts = sorted({n for _, n in named})
    if len(counts) > 1:
        a = next(i for i, n in named if n == counts[0])
        b = next(i for i, n in named if n == counts[-1])
        raise InputError(
            f"inputs {a!r} and {b!r} set num_diffusion_samples={counts[0]} and {counts[-1]}. A run uses "
            "one sample count. Give every input the same count, or remove the key from the inputs and "
            "pass --num_diffusion_samples"
        )
    unnamed = [it.get("id") for it in items if it.get(SAMPLES_KEY) is None]
    if unnamed:
        raise InputError(
            f"input {named[0][0]!r} sets num_diffusion_samples={counts[0]} but input {unnamed[0]!r} does not. A run "
            "uses one sample count. Set it on every input, or pass the same value with --num_diffusion_samples"
        )
    return counts[0], "inputs"


_MSA_CACHE: Dict[Tuple[str, Optional[int], bool], Any] = {}
_MSA_LETTERS = {}
MAX_MSA_LETTERS = 800_000_000  # Cap on cached MSA characters, a few GB of memory.


MENDS = False  # Set in `fast` and `big` modes. When False, MSAs are read as upstream reads them.


def _as_a3m(entries) -> io.StringIO:
    import numpy as np

    columns = re.compile("[a-z]*[^a-z]").findall
    gaps = [column[-1] == "-" for column in columns(entries[0].sequence)]
    at = np.flatnonzero(gaps)
    as_insertion = np.frombuffer(bytes.maketrans(b"-*?", b"\0\0\0").lower(), np.uint8)

    def convert(row):
        if len(row) == len(gaps) and row.isascii() and row == row.upper():
            letters = np.frombuffer(bytearray(row, "ascii"), np.uint8)
            letters[at] = as_insertion[letters[at]]
            return letters.tobytes().translate(None, b"\0").decode()
        if len(found := columns(row)) != len(gaps):
            raise InputError(f"a row of an MSA has {len(found)} columns, but its first row has {len(gaps)}")
        return "".join(column.rstrip("-*?").lower() if gap else column for column, gap in zip(found, gaps))

    return io.StringIO("".join(f">{header}\n{convert(row)}\n" for header, row in entries))


def _seems_gapped(path: str) -> bool:
    """Guess whether a file's first row has gaps."""
    if not os.path.isfile(path):
        return False
    with open(path, "rb") as f:
        return bool(re.match(rb">[^\n]*\n[^>]*-", f.read(1 << 16)))


def read_a3m(path: str, query: str, max_sequences: Optional[int], remove_insertions: bool = False):
    """Read and cache an A3M file, checking its first sequence against `query`."""
    from esm.utils.msa import MSA

    key = (path, max_sequences, bool(remove_insertions))
    if _MSA_CACHE.get(key) is None:
        while sum(_MSA_LETTERS.values()) > MAX_MSA_LETTERS:  # Bound the cache size to limit host memory.
            oldest = next(iter(_MSA_LETTERS))
            _MSA_CACHE[oldest] = None
            del _MSA_LETTERS[oldest]
        # Read only the first row of a gapped file, which is parsed in full after conversion.
        peek = MENDS and _seems_gapped(path)
        msa = MSA.from_a3m(
            path=path, remove_insertions=bool(remove_insertions), max_sequences=1 if peek else max_sequences
        )
        first = msa.sequences[0]
        if "." in first and "." not in query:
            raise InputError(
                f"MSA file {path!r} appears to be in A2M format, which is not supported. Remove the dots from its "
                "sequences to convert it to A3M"
            )
        gaps = "-" in first.rstrip("-")
        if gaps and MENDS and "." not in first and not first.islower():
            from esm.utils.parsing import read_sequences

            entries = (
                list(itertools.islice(read_sequences(path), max_sequences))
                if peek or remove_insertions
                else msa.entries
            )
            msa = MSA.from_a3m(path=_as_a3m(entries), remove_insertions=True)
        elif peek:
            msa = MSA.from_a3m(path=path, remove_insertions=bool(remove_insertions), max_sequences=max_sequences)
        if gaps and not MENDS:
            print(
                f"[esmfold2-opt] WARNING: the first row of {path!r} has gaps, so in this mode the MSA is mapped onto "
                "the wrong residues (as in the original ESMFold2). Convert it to A3M, or use --mode fast",
                file=sys.stderr,
                flush=True,
            )
        _MSA_CACHE[key] = msa
        _MSA_LETTERS[key] = sum(map(len, msa.sequences))
    _MSA_LETTERS[key] = _MSA_LETTERS.pop(key)  # Move to the end so the most recently used file is evicted last.
    # Several chains, such as mutants, may share one cached MSA.
    if len(first := _MSA_CACHE[key].sequences[0].upper().replace("-", "")) != len(query):
        raise InputError(f"the first row of MSA file {path!r} and its chain differ in length")
    if differ := sum(map(str.__ne__, first, query)):
        print(
            f"[esmfold2-opt] WARNING: the first row of {path!r} differs from its chain's sequence at {differ} of "
            f"{len(query)} positions. The MSA is used as given",
            file=sys.stderr,
            flush=True,
        )
    return _MSA_CACHE[key]


def spi_from_input(item: dict, use_msa: bool, read_msa: Callable[[str, str], Any]):
    """Build upstream's StructurePredictionInput, reading A3M paths with `read_msa`."""
    from esm.utils.structure.input_builder import deserialize_structure_prediction_input

    data = {k: v for k, v in item.items() if k not in PACKAGE_KEYS}
    paths: List[Optional[str]] = []
    seqs = []
    for ch in data["sequences"]:
        ch = dict(ch)
        if re.search(r"[\s*]", ch.get("sequence") or ""):
            print(
                f"[esmfold2-opt] WARNING: input {item.get('id')!r}: whitespace or '*' characters in chain "
                f"{ch.get('id')!r} are treated as unknown residues",
                file=sys.stderr,
                flush=True,
            )
        msa = ch.get("msa")
        if not use_msa:
            msa = None
        if isinstance(msa, str):
            paths.append(msa)
            ch["msa"] = None
        else:
            paths.append(None)
            ch["msa"] = msa
        seqs.append(ch)
    data["sequences"] = seqs
    residues = {
        c: len(ch.get("sequence") or ch.get("ccd") or "1")
        for ch in seqs
        for c in (ch["id"] if isinstance(ch.get("id"), list) else [ch.get("id")])
    }
    ends = [
        (bond.get(f"chain_id{k}"), bond.get(f"res_idx{k}")) for bond in item.get("covalent_bonds") or () for k in "12"
    ]
    for why in [f'ESMFold2 ignores "{key}"' for key in ("pocket", "distogram_conditioning") if item.get(key)] + [
        f"a covalent bond is skipped: chain {chain!r} has no residue {k!r} (0-based)"
        for chain, k in ends
        if k not in range(residues.get(chain, 0))
    ]:
        print(f"[esmfold2-opt] WARNING: input {item.get('id')!r}: {why}", file=sys.stderr, flush=True)
    spi = deserialize_structure_prediction_input(data)
    for seq_input, p, ch in zip(spi.sequences, paths, seqs):
        if p is not None:
            seq_input.msa = read_msa(p, seq_input.sequence)
        elif MENDS and getattr(seq_input, "msa", None) is not None and ch["msa"].keys() & {"headers", "deletions"}:
            # Without this check, MSA rows past the last header would be lost.
            if len(ch["msa"].get("headers") or ()) not in (0, seq_input.msa.depth):
                raise InputError(
                    f'an "msa" has {seq_input.msa.depth} "sequences" but {len(ch["msa"]["headers"])} "headers". Give '
                    'each sequence a header, or leave "headers" out'
                )
            seq_input.msa = seq_input.msa.from_state_dict(ch["msa"])
    return spi


def build_spi(item: dict, use_msa: bool, msa_read_depth: Optional[int] = None, remove_insertions: bool = False):
    return spi_from_input(item, use_msa, lambda path, query: read_a3m(path, query, msa_read_depth, remove_insertions))


def msa_depths(spi) -> List[int]:
    return [int(getattr(getattr(s, "msa", None), "depth", 0) or 0) for s in spi.sequences]
