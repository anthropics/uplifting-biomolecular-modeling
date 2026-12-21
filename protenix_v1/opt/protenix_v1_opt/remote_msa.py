# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Block Protenix's remote MSA search unless PROTENIX_REMOTE_MSA=1.

The `--mode off` subprocess imports this module, so import only server_gate from the kit.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Optional

from . import server_gate
from .server_gate import HOST_ENV, _host

PREFIX = "[protenix-v1-opt]"
REMOTE_MSA = "PROTENIX_REMOTE_MSA"
MSA_KEYS = {"pairedMsaPath": "pairing.a3m", "unpairedMsaPath": "non_pairing.a3m"}
NONE_NAMED = "no pairedMsaPath, unpairedMsaPath or msa.precomputed_msa_dir"
MSA_STEP = ("runner.msa_search", "update_seq_msa")
MSA_ADVICE = (
    "Provide an existing, non-empty .a3m file for each protein chain, pass --use_msa false to predict "
    f"without MSAs, or set {REMOTE_MSA}=1 to allow the remote search. By default, that sends your protein "
    "sequences to Protenix's public server (see SECURITY.md at the top of the repository)"
)
NO_MSA_MODELS = ("protenix_mini_esm_v0.5.0", "protenix_mini_ism_v0.5.0")
TRUE_WORDS = ("1", "true", "yes", "y", "t", "on")
AT_IMPORT = []


def search_asked(environ) -> bool:
    return (environ.get(REMOTE_MSA) or "").strip() == "1"


def _option(argv, names, default):
    val = default
    for i, a in enumerate(argv):
        for n in names:
            if a == n and i + 1 < len(argv):
                val = argv[i + 1]
            elif a.startswith(n + "="):
                val = a[len(n) + 1 :]
            elif len(n) == 2 and len(a) > 2 and a.startswith(n):
                val = a[2:]
    return val


def _true(argv, name: str, default: str) -> bool:
    return str(_option(argv, (name,), default)).strip().lower() in TRUE_WORDS


def _chain_problem(chain: dict) -> Optional[str]:
    named = {k: chain[k] for k in MSA_KEYS if chain.get(k) is not None}
    msa = chain.get("msa")
    d = msa.get("precomputed_msa_dir") if isinstance(msa, dict) else None
    if d:
        named.update({k: f"{d}/{name}" for k, name in MSA_KEYS.items() if os.path.exists(f"{d}/{name}")})
    if not named:
        return f"msa.precomputed_msa_dir {d!r} contains neither pairing.a3m nor non_pairing.a3m" if d else NONE_NAMED
    bad = [f"{k} {p!r} does not exist" for k, p in named.items() if not (isinstance(p, str) and os.path.exists(p))]
    return ", ".join(bad) or None


def problems(argv) -> list[str]:
    if not argv or argv[0] not in ("pred", "mt", "prep") or not _true(argv, "--use_msa", "true"):
        return []
    if _true(argv, "--use_default_params", "false") and _option(argv, ("-n", "--model_name"), None) in NO_MSA_MODELS:
        return []
    src = _option(argv, ("-i", "--input"), None)
    if src and os.path.isdir(src):
        files = sorted(str(f) for f in Path(src).rglob("*") if f.is_file())
    else:
        files = [src] if src and os.path.isfile(src) else []
    out = []
    for path in (f for f in files if f.endswith(".json")):
        try:
            with open(path) as fh:
                tasks = json.load(fh)
        except (OSError, ValueError):
            continue
        for t, task in enumerate(tasks if isinstance(tasks, list) else []):
            parts = isinstance(task, dict) and task.get("sequences")
            for i, seq in enumerate(parts if isinstance(parts, list) else []):
                chain = seq.get("proteinChain") if isinstance(seq, dict) else None
                why = _chain_problem(chain) if isinstance(chain, dict) else None
                if why:
                    name = task.get("name", f"task_{t}")
                    out.append(f'{path!r}: task {name!r}, entry {i + 1} of "sequences": {why}')
    return out


def check(environ, argv) -> Optional[str]:
    """Return the reason to reject this command, or None."""
    unnamed = (
        search_asked(environ) and HOST_ENV not in environ and _option(argv, ("--msa_server_mode",), "") == "colabfold"
    )
    if unnamed and problems(argv):
        return (
            "--msa_server_mode colabfold needs a server's address, so nothing was run. Drop the flag to use "
            f"{_host(environ)}, or set {HOST_ENV} for this call only, for example to https://api.colabfold.com"
        )
    bad = [why for why in problems(argv) if not (search_asked(environ) and why.endswith(NONE_NAMED))]
    if not bad:
        return None
    listed = " || ".join(bad[:5]) + (f" || and {len(bad) - 5} more" if len(bad) > 5 else "")
    return (
        f"no usable MSA file found, nothing was run: {listed}. "
        f"{'Correct each path, or remove it to search. If an earlier call left that JSON file, delete it' if search_asked(environ) else MSA_ADVICE}"
    )


def _unless_gone(theirs):
    def search(infer_seq, *words, **named):
        for part in infer_seq.get("sequences", ()):
            for file in filter(None, map(part.get("proteinChain", {}).get, MSA_KEYS)):
                os.stat(file)  # Raise if the file was deleted since the run began.
        return theirs(infer_seq, *words, **named)

    return search


def install(environ, at_import: bool = False) -> Optional[str]:
    """Make Protenix's MSA search exit with code 3 unless PROTENIX_REMOTE_MSA=1.

    Return an error message if patching fails, in which case Protenix must not run.
    """
    if search_asked(environ):
        if theirs := getattr(module := sys.modules.get(MSA_STEP[0]), MSA_STEP[1], None):
            setattr(module, MSA_STEP[1], _unless_gone(theirs))
        return None
    try:
        later = at_import and MSA_STEP[0] not in sys.modules and importlib.util.find_spec(MSA_STEP[0])
        if not later:
            getattr(module := importlib.import_module(MSA_STEP[0]), MSA_STEP[1])
    except (ImportError, AttributeError) as e:
        return (
            f"reason=msa_search_not_closed (failed to disable {'.'.join(MSA_STEP)}: {e!r}. Install the protenix "
            f"version required by the kit, or set {REMOTE_MSA}=1 to allow sending sequences to an MSA server)"
        )

    def refused(infer_seq, *_args, **_kwargs):
        client = sys.modules.get("protenix.web_service.colab_request_parser")
        sys.stderr.write(
            f"{PREFIX} ERROR: remote MSA search blocked (exit 3) task={infer_seq.get('name')!r}. Nothing was sent to "
            f"{_host(vars(client) if client else environ)}. {MSA_ADVICE}\n"
        )
        sys.stderr.flush()
        raise SystemExit(3)

    if later:
        from opt_core.autoload import patch_attr_at_import

        AT_IMPORT.append(
            patch_attr_at_import(*MSA_STEP, lambda _: refused, tag=PREFIX[1:-1], name="blocking remote MSA searches")
        )
    else:
        setattr(module, MSA_STEP[1], refused)
    return None


def watched(theirs, mend: bool, failed):
    def search(infer_seq, msa_res_dir, mode):
        chains = [x["proteinChain"] for x in infer_seq["sequences"] if "proteinChain" in x]
        asked, folder = sorted(chain["sequence"] for chain in chains), Path(msa_res_dir).absolute()
        if any(query.read_text().split()[1::2] != asked for query in folder.glob("tmp_*.fasta")):
            if mend:
                folder /= hashlib.sha256(str(asked).encode()).hexdigest()[:12]
            else:
                print(
                    f"{PREFIX} WARNING: {folder} contains MSA search results for other sequences, and Protenix may "
                    "use those MSAs for this task. Use a new --out_dir, and give each task its own name.",
                    file=sys.stderr,
                )
        # Use the client module's server address, which user code may have changed.
        if client := sys.modules.get("protenix.web_service.colab_request_parser"):
            server_gate.announce(_host(vars(client)))
        try:
            _unless_gone(theirs)(infer_seq, str(folder), mode)
        except Exception:
            failed(infer_seq.get("name"), "its input file is skipped because the MSA search failed")
            raise
        # Protenix leaves `unpairedMsaPath` unset when the search runs again.
        for chain in chains if mend and mode == "colabfold" else ():
            k = asked.index(chain["sequence"])
            chain["unpairedMsaPath"] = f"{folder}/{k}/{k}/non_pairing.a3m"
        answer = ["uniref_tax.m8", *(f"{k}.a3m" for k in range(len(asked)))] if chains and mode == "protenix" else []
        if not all(
            map(
                os.path.isfile,
                [*(folder / name for name in answer), *(chain.get("unpairedMsaPath") or "" for chain in chains)],
            )
        ):
            failed(
                infer_seq.get("name"),
                "it is predicted without some MSAs because the MSA search failed. Delete its "
                "msa directory and try again",
            )
        return infer_seq

    return search
