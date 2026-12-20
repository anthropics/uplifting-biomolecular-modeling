"""Check the files that a `pred` run needs."""

from __future__ import annotations

import json
import os
import sys

# Relative to OPENDDE_ROOT_DIR.
REQUIRED_FILES = ("checkpoint/opendde.pt", "common/components.cif", "common/components.cif.rdkit_mol.pkl")
# Also required when --use_template is true.
TEMPLATE_FILES = ("common/release_date_cache.json", "common/obsolete_to_successor.json")
SITES = {
    "checkpoint/opendde.pt": "OpenDDE would download it",
    "common/components.cif": "OpenDDE would download it",
    "common/components.cif.rdkit_mol.pkl": "OpenDDE would download it",
    "common/release_date_cache.json": "OpenDDE would download it under --use_template true",
    "common/obsolete_to_successor.json": "OpenDDE would download it under --use_template true",
}


def managed_sizes(tree: str | None) -> dict:
    """Return {relative path: byte size} for files that upstream size-checks."""
    if not tree:
        return {}
    with open(os.path.join(tree, "stock", "PINS.json")) as fh:
        common = json.load(fh).get("common", {})
    return {f"common/{name}": int(v["bytes"]) for name, v in (common.get("managed_assets") or {}).items()}


# A flag is true if it is one of click.BOOL's true spellings, ignoring case.
TRUE_WORDS = ("1", "true", "t", "yes", "y", "on")


def _truthy(v) -> bool:
    return v is not None and str(v).strip().lower() in TRUE_WORDS


def _flag(name: str, flags: dict, extra: list[str]) -> str:
    v = str(flags.get(name, "false")).lower()
    for i, tok in enumerate(extra):
        if tok == f"--{name}" and i + 1 < len(extra):
            v = str(extra[i + 1]).lower()
        elif tok.startswith(f"--{name}="):
            v = tok.split("=", 1)[1].lower()
    return v


def _chain_has_msa(chain: dict) -> bool:
    if chain.get("pairedMsaPath") or chain.get("unpairedMsaPath"):
        return True
    msa = chain.get("msa")
    return isinstance(msa, dict) and bool(msa.get("precomputed_msa_dir"))


MSA_KEYS = {"pairedMsaPath": "pairing.a3m", "unpairedMsaPath": "non_pairing.a3m"}


def _msa_named(chain: dict) -> dict:
    """Return the MSA paths upstream reads for a protein chain.

    Follows runner/msa_search.py:92-108 and 28-32.
    """
    named = {k: chain[k] for k in MSA_KEYS if chain.get(k) is not None}
    msa = chain.get("msa")
    d = msa.get("precomputed_msa_dir") if isinstance(msa, dict) else None
    if d:
        named.update({k: f"{d}/{name}" for k, name in MSA_KEYS.items() if os.path.exists(f"{d}/{name}")})
    return named


def _msa_problems(chain: dict) -> list[str]:
    named = _msa_named(chain)
    msa = chain.get("msa")
    if not named and isinstance(msa, dict) and msa.get("precomputed_msa_dir"):
        return [
            f"msa.precomputed_msa_dir {msa['precomputed_msa_dir']} contains neither pairing.a3m nor non_pairing.a3m"
        ]
    return [f"{k} {p!r} not found" for k, p in named.items() if not isinstance(p, str) or not os.path.exists(p)]


def _unless_missing(theirs):
    def step(*args, **kwargs):
        task = next((given for given in (*args, *kwargs.values()) if isinstance(given, dict)), {})
        for chain in filter(None, (seq.get("proteinChain") for seq in task.get("sequences") or ())):
            for why in _msa_problems(chain):
                raise FileNotFoundError(f"task {task.get('name')!r}: {why}. Correct that path")
        return theirs(*args, **kwargs)

    return step


def check_msa_paths() -> None:
    from opt_core.autoload import patch_attr_at_import

    for step in "convert_one_json_dict", "update_seq_msa":
        patch_attr_at_import("runner.msa_search", step, _unless_missing, tag="opendde-opt", name="checking MSA paths")


def keep_existing_files() -> None:
    from opt_core.autoload import patch_attr_at_import

    def unless_there(theirs):
        def download_from_url(tos_url, checkpoint_path, *args, **kwargs):
            if os.path.exists(checkpoint_path):
                print(
                    f"[opendde-opt] DOWNLOAD ERROR: OpenDDE would replace {checkpoint_path} with a download, because "
                    "its size differs from the released file's. Nothing was sent or written. Move that file away to "
                    "download the original. For your own checkpoint, pass --load_checkpoint_path",
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(3)
            return theirs(tos_url, checkpoint_path, *args, **kwargs)

        return download_from_url

    patch_attr_at_import(
        "opendde.utils.download", "download_from_url", unless_there, tag="opendde-opt", name="keeping existing files"
    )


RNA_DATABASES = {
    "ntrna_database_path": "nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta",
    "rfam_database_path": "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta",
    "rna_central_database_path": "rnacentral_active_seq_id_90_cov_80_linclust.fasta",
}


def _rna_problems(tasks: list, root: str | None, extra: list[str]) -> list[str]:
    """List the RNA chains for which upstream would download a search database."""
    absent = [
        p
        for p in (
            _value(option, extra) or os.path.join(root or "", "search_database", name)
            for option, name in RNA_DATABASES.items()
        )
        if not os.path.exists(p)
    ]
    return [
        f"task {t.get('name')!r} sequences[{i}]: rnaSequence unpairedMsaPath {chain.get('unpairedMsaPath')!r} does "
        f"not exist under use_rna_msa=true and {absent[0]} was not found (OpenDDE would run an MSA search for this "
        "chain and download any missing RNA databases). Give the chain its own .a3m file, install the databases, or "
        "pass --use_rna_msa false"
        for t in (tasks if absent else ())
        for i, seq in enumerate(t.get("sequences") or [])
        for chain in [seq.get("rnaSequence") if isinstance(seq, dict) else None]
        if isinstance(chain, dict)
        and chain.get("sequence")
        and not (isinstance(chain.get("unpairedMsaPath"), str) and os.path.exists(chain["unpairedMsaPath"]))
    ]


def problems(
    root: str | None, input_path: str, flags: dict, extra: list[str], tree: str | None = None, search: bool = False
) -> list[str]:
    """Return reasons that a `pred` run can't start.

    With `tree`, also check file sizes against stock/PINS.json.
    """
    out: list[str] = []
    use_template = _truthy(_flag("use_template", flags, extra))
    # Upstream skips the default checkpoint when --load_checkpoint_path is given.
    stated = _value("load_checkpoint_path", extra)
    required = tuple(r for r in REQUIRED_FILES if not (stated and r == REQUIRED_FILES[0])) + (
        TEMPLATE_FILES if use_template else ()
    )
    if not root:
        out.append(
            "weights root not found: OPENDDE_ROOT_DIR is not set (OpenDDE would use its default root and download "
            "the checkpoint). See README.md"
        )
    else:
        for rel in required:
            if not os.path.isfile(os.path.join(root, rel)):
                out.append(f"{rel} not found in {root} ({SITES[rel]})")
        for rel, want in managed_sizes(tree).items():
            p = os.path.join(root, rel)
            if rel in required and os.path.isfile(p) and os.path.getsize(p) != want:
                out.append(
                    f"{rel} in {root} is {os.path.getsize(p)} bytes, expected {want}. OpenDDE would "
                    "replace it with a download"
                )
    if use_template:
        out += template_problems(root, input_path, extra)
    use_rna_msa = _truthy(_flag("use_rna_msa", flags, extra))
    if use_rna_msa and not _truthy(_flag("use_msa", flags, extra)):
        out.append("--use_rna_msa true requires --use_msa true")
    if _truthy(_flag("use_msa", flags, extra)):
        try:
            tasks = json.load(open(input_path))
        except (OSError, ValueError) as e:
            return out + [f"failed to read the input for the MSA check: {e!r}"]
        tasks = tasks if isinstance(tasks, list) else [tasks]
        out += _rna_problems(tasks, root, extra) if use_rna_msa else []
        for t in tasks:
            for i, seq in enumerate(t.get("sequences") or []):
                ch = seq.get("proteinChain") if isinstance(seq, dict) else None
                # With `search`, the user has allowed the MMseqs2 server search.
                if ch is not None and not _chain_has_msa(ch) and not search:
                    out.append(
                        f"task {t.get('name')!r} sequences[{i}]: proteinChain has no pairedMsaPath, "
                        "unpairedMsaPath or msa.precomputed_msa_dir under use_msa=true (OpenDDE would search for "
                        "an MSA through the MMseqs2 server)"
                    )
                elif ch is not None:
                    out += [f"task {t.get('name')!r} sequences[{i}]: {why}" for why in _msa_problems(ch)]
    return out


def _value(name: str, extra: list[str]) -> str | None:
    v = None
    for i, tok in enumerate(extra):
        if tok == f"--{name}" and i + 1 < len(extra):
            v = extra[i + 1]
        elif tok.startswith(f"--{name}="):
            v = tok.split("=", 1)[1]
    return v


def template_problems(root: str | None, input_path: str, extra: list[str]) -> list[str]:
    """List template problems, such as a missing kalign binary or missing template files.

    `root` must be the OPENDDE_ROOT_DIR that upstream runs with, since upstream reads template
    mmCIFs there.
    """
    import shutil
    from . import inputs as _inputs, templates as _templates

    out: list[str] = []
    kb = _value("kalign_binary_path", extra)
    if not (shutil.which(kb) if kb else None) and not shutil.which("kalign"):
        out.append(
            f"kalign not found: neither --kalign_binary_path ({kb!r}) nor `kalign` on PATH is executable "
            "(OpenDDE requires it at startup)"
        )
    try:
        rows = _templates.hits_of(_inputs.load_query(input_path))
    except (OSError, ValueError) as e:
        return out + [f"failed to read the template inputs: {e}"]
    for r in rows:
        if not r["path"]:
            out.append(
                f"task {r['task']!r} sequences[{r['chain']}]: proteinChain has no templatesPath under "
                "use_template=true (OpenDDE would search for templates with hmmsearch and download pdb_seqres). For "
                "a chain with no template, give a hits file that contains only its query"
            )
        elif not os.path.isfile(r["path"]):
            out.append(
                f"task {r['task']!r} sequences[{r['chain']}]: templatesPath {r['path']} not found (OpenDDE would "
                "search for templates for this chain)"
            )
    mmcif = os.path.join(root, _templates.MMCIF_REL) if root else None
    for task, chain, pid, path in _templates.missing_cifs(rows, mmcif, _templates.obsolete_map(root)):
        out.append(
            f"task {task!r} sequences[{chain}]: template {pid}: {path} not found (OpenDDE would download it from PDBe)"
        )
    return out
