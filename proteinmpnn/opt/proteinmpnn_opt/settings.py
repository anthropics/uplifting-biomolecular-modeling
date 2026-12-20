"""Map upstream ProteinMPNN command-line options onto the kit worker's arguments.

Option names and defaults are read from the bundled upstream script
(stock/src/protein_mpnn_run.py:421-466).
"""

from __future__ import annotations

import os
import re
from typing import Dict, FrozenSet, List, Optional, Tuple

from . import registry, stack
from .modes import WORKER

# Options the command parses itself, so parse() rejects them as repeats.
MANAGED_FLAGS = ("--jsonl_path", "--pdb_path", "--out_folder", "--chain_id_jsonl", "--fixed_positions_jsonl")
# Upstream's weight options, as in protein_mpnn_run.py:35-49.
WEIGHTS_FLAGS = ("--path_to_model_weights", "--use_soluble_model")
# Options the worker supports only at upstream's default values.
REFUSED_BY_WORKER = (
    "--ca_only",
    "--score_only",
    "--conditional_probs_only",
    "--unconditional_probs_only",
    "--tied_positions_jsonl",
)
# Upstream options the worker needs no flag for, dropped from its argv.
WORKER_IMPLIED = {"--backbone_noise": "0.0", "--use_soluble_model": None}
# Options that do not affect the design pass, dropped from the worker's argv.
WORKER_INERT = ("--suppress_print", "--path_to_fasta", "--conditional_probs_only_backbone")
KIT_HANDLED = ("--pdb_path_chains",)
# Options passed to the worker with upstream's default when not given.
WORKER_KNOBS = ("--num_seq_per_target", "--batch_size", "--sampling_temp", "--seed", "--omit_AAs", "--model_name")
# In upstream's order of precedence.
OTHER_PASSES = ("--score_only", "--conditional_probs_only", "--unconditional_probs_only")


class SettingsError(ValueError):
    """Raised for an invalid or disallowed command-line option or value."""


_ADD_ARGUMENT = re.compile(r"""add_argument\((?:\s|#.*\n)*["'](--\w+)["']""")
_DEFAULT = re.compile(r"""default\s*=\s*(?P<v>"[^"]*"|'[^']*'|[\w.+-]+)""")


def _argparse_table(path: str) -> Dict[str, Tuple[Optional[str], int]]:
    """Map each `--option` in an argparse source file to (default, line number)."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    table: Dict[str, Tuple[Optional[str], int]] = {}
    ms = list(_ADD_ARGUMENT.finditer(text))
    for k, m in enumerate(ms):
        body = text[m.end() : ms[k + 1].start() if k + 1 < len(ms) else len(text)][:600]
        d = _DEFAULT.search(body)
        v = d.group("v").strip("\"'") if d else ("False" if "store_true" in body else None)
        table.setdefault(m.group(1), (v, text.count("\n", 0, m.start(1)) + 1))
    return table


def stock_source(variant: str) -> str:
    return os.path.join(stack.stock_dir(), "src", "protein_mpnn_run.py")


def stock_table(variant: str) -> Dict[str, Tuple[Optional[str], int]]:
    return _argparse_table(stock_source(variant))


def stock_options(variant: str) -> FrozenSet[str]:
    return frozenset(stock_table(variant))


def stock_default(variant: str, flag: str) -> Optional[str]:
    return stock_table(variant)[flag][0]


def edited_counts(script: str) -> List[Tuple[str, str]]:
    """Return (option, default) for --num_seq_per_target and --batch_size if both are integers."""
    found = re.findall(
        r"""(?m)^[^#\n]*["'](--num_seq_per_target|--batch_size)["'][^()#]*?default\s*=\s*(\d+)\s*[,)]""", script
    )
    return found if len(dict(found)) == 2 else []


def worker_options() -> FrozenSet[str]:
    return frozenset(_argparse_table(os.path.join(stack.worker_dir(), WORKER)))


def in_full(token: str) -> str:
    """Expand an abbreviated upstream option, as argparse would."""
    name, eq, value = token.partition("=")
    flags = [flag for flag in stock_options("") if flag.startswith(name)] if re.match(r"--\w", name) else []
    if (
        len(flags) != 1
        or name in ("--mode", "--out", "--json", flags[0])
        or re.search(f"['\"]{name}['\"]", stack.edited_run_script())
    ):
        return token
    return flags[0] + eq + value


def parse(tokens: Optional[List[str]], variant: str) -> List[Tuple[str, Optional[str]]]:
    """Split pass-through tokens into (option, value) pairs, rejecting invalid options."""
    toks = [str(t) for t in (tokens or [])]
    table = stock_table(variant)
    pairs: List[Tuple[str, Optional[str]]] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.partition("=")[0] not in table and stack.edited_run_script():  # Edited scripts may define extra options.
            pairs.append((t, None))
            i += 1
            continue
        if not t.startswith("--"):
            raise SettingsError(
                f"{t!r} is not an option. If it is part of a value with spaces, put quotes around the whole value"
            )
        name, eq, inline = t.partition("=")
        if name in registry.LEVERS:
            raise SettingsError(f"{name} is set automatically by --mode exact. Leave it out")
        if name in MANAGED_FLAGS:
            raise SettingsError(f"{name} can only be given once")
        if name not in table:
            raise SettingsError(
                f"{name} is not an option of protein_mpnn_run.py. Check the spelling, and use the option's full name"
            )
        if eq:
            value: Optional[str] = inline
        elif i + 1 < len(toks) and not toks[i + 1].startswith("--"):
            value = toks[i + 1]
            i += 1
        else:
            value = None
        is_switch = table[name][0] == "False"
        if is_switch != (value is None):
            raise SettingsError(
                f"{name} takes no value (got {value!r}). Pass it by itself to turn it on, or leave it out"
                if is_switch
                else f"{name} needs a value"
            )
        pairs.append((name, value))
        i += 1
    return pairs


def given(pairs: List[Tuple[str, Optional[str]]]) -> Dict[str, Optional[str]]:
    return {f: v for f, v in pairs}


def effective(pairs: List[Tuple[str, Optional[str]]], variant: str, flags) -> Dict[str, Optional[str]]:
    g = given(pairs)
    return {f: (g[f] if f in g else stock_default(variant, f)) for f in flags}


def whole_number(pairs: List[Tuple[str, Optional[str]]], variant: str, flag: str) -> int:
    value = effective(pairs, variant, (flag,))[flag]
    try:
        return int(value)
    except (TypeError, ValueError):
        raise SettingsError(f"{flag} must be a whole number (got {value!r})") from None


def worker_refuses(pairs: List[Tuple[str, Optional[str]]], variant: str) -> List[Tuple[str, str]]:
    """Return (option, reason) pairs for options the worker cannot run."""
    worker = worker_options()
    reasons: List[Tuple[str, str]] = []

    def refuse(token: str, why: str) -> None:
        if token not in [t for t, _ in reasons]:
            reasons.append((token, why))

    for f, v in pairs:
        token = f if v is None else f"{f}={str(v).replace(' ', ',')}"
        if f in REFUSED_BY_WORKER:
            if v is None or not _is_default(variant, f, v):
                refuse(token, f)
        elif (
            f not in worker
            and f not in WORKER_IMPLIED
            and f not in WORKER_INERT
            and f not in KIT_HANDLED
            and f not in WEIGHTS_FLAGS
        ):
            refuse(token, f)
    e = effective(
        pairs, variant, ("--seed", "--num_seq_per_target", "--batch_size", "--sampling_temp", "--backbone_noise")
    )
    for f, conv in (("--seed", int), ("--num_seq_per_target", int), ("--batch_size", int), ("--backbone_noise", float)):
        try:
            conv(e[f])
        except (TypeError, ValueError):
            raise SettingsError(f"{f} must be a {'whole number' if conv is int else 'number'} (got {e[f]!r})") from None
    try:
        temperatures = [float(item) for item in str(e["--sampling_temp"]).split()]
    except ValueError:
        raise SettingsError(
            f"--sampling_temp must be a number (got {e['--sampling_temp']!r}). Separate several "
            "temperatures with spaces"
        ) from None
    if not temperatures:
        raise SettingsError("--sampling_temp can't be empty. Use a small positive number, e.g. 0.1")
    if 0 in temperatures and not stack.users_code():
        raise SettingsError("--sampling_temp can't be 0. Use a small positive number, e.g. 0.1")
    if float(e["--backbone_noise"]) > 0.0:
        refuse(f"--backbone_noise={e['--backbone_noise']}", "--backbone_noise above 0")
    if int(e["--batch_size"]) < 1 or int(e["--num_seq_per_target"]) // int(e["--batch_size"]) < 1:
        refuse(
            f"--num_seq_per_target={e['--num_seq_per_target']}<--batch_size={e['--batch_size']}",
            f"nothing would be designed with --num_seq_per_target {e['--num_seq_per_target']} and --batch_size "
            f"{e['--batch_size']}. Use a --batch_size between 1 and --num_seq_per_target",
        )
    return reasons


def _is_default(variant: str, flag: str, value: str) -> bool:
    default = stock_default(variant, flag)
    try:
        return int(str(value)) == int(str(default))
    except (TypeError, ValueError):
        return str(value) == str(default if default is not None else "")


def designs_per_target(pairs: List[Tuple[str, Optional[str]]], variant: str) -> Dict[str, int]:
    """Count designs per target and temperature, rounded down to whole batches.

    This follows protein_mpnn_run.py's rule.
    """
    e = effective(pairs, variant, ("--num_seq_per_target", "--batch_size"))
    n, b = int(e["--num_seq_per_target"]), int(e["--batch_size"])
    return {"requested": n, "batch_size": b, "produced": (n // b) * b if b > 0 else 0}


def refusal_reason(mode: str, reasons: List[Tuple[str, str]]) -> str:
    options = " or ".join(dict.fromkeys(why for _, why in reasons if why.startswith("--")))
    unsupported = [f"{mode} mode can't speed up {options}"] if options else []
    return "; ".join(unsupported + [why for _, why in reasons if not why.startswith("--")])


def pdb_path_chains(pairs: List[Tuple[str, Optional[str]]]) -> Optional[List[str]]:
    """Return the chains named by `--pdb_path_chains`, as in protein_mpnn_run.py.

    Returns None, meaning every chain, when the option is absent or empty.
    """
    v = given(pairs).get("--pdb_path_chains")
    return [str(item) for item in str(v).split()] if v else None


def chains_for_each_file(
    pairs: List[Tuple[str, Optional[str]]], input_path: str, chain_id_jsonl: Optional[str]
) -> bool:
    return bool(pdb_path_chains(pairs)) and os.path.isdir(input_path) and not os.path.isfile(chain_id_jsonl or "")


def weights_given(pairs: List[Tuple[str, Optional[str]]]) -> bool:
    g = given(pairs)
    return any(f in g for f in WEIGHTS_FLAGS)


def weights_dir(pairs: List[Tuple[str, Optional[str]]], variant: str, mpnn_dir: str) -> str:
    """Choose the weights directory as in protein_mpnn_run.py:35-49, defaulting to the variant's."""
    g = given(pairs)
    if g.get("--path_to_model_weights"):
        return str(g["--path_to_model_weights"])
    if "--ca_only" in g:
        if variant == "soluble" or "--use_soluble_model" in g:
            raise SettingsError(
                "ProteinMPNN has no soluble weights for --ca_only. Use --variant vanilla, without --use_soluble_model"
            )
        return os.path.join(mpnn_dir, "ca_model_weights")
    if "--use_soluble_model" in g:
        return os.path.join(mpnn_dir, "soluble_model_weights")
    if "--path_to_model_weights" in g:  # An empty value means upstream's default vanilla weights, not the variant's.
        return os.path.join(mpnn_dir, "vanilla_model_weights")
    return os.path.join(mpnn_dir, f"{variant}_model_weights")


def weights_path(pairs: List[Tuple[str, Optional[str]]], variant: str, mpnn_dir: Optional[str]) -> Optional[str]:
    """Return the path of the weights file, as in protein_mpnn_run.py:57.

    Returns None if `mpnn_dir` is empty and no `--path_to_model_weights` is given.
    """
    g = given(pairs)
    if not mpnn_dir and not g.get("--path_to_model_weights"):
        return None
    # Build the path as upstream does, so that the file checked is the one that loads.
    return os.path.join(weights_dir(pairs, variant, mpnn_dir or ""), "") + f"{model_name(pairs, variant)}.pt"


def _render(pairs: List[Tuple[str, Optional[str]]]) -> List[str]:
    out: List[str] = []
    for f, v in pairs:
        # Join with = so argparse doesn't read -inf as an option.
        out += [f] if v is None else [f"{f}={v}"] if v.startswith("-") else [f, v]
    return out


def stock_argv(pairs: List[Tuple[str, Optional[str]]]) -> List[str]:
    return _render(pairs)


def kit_argv(pairs: List[Tuple[str, Optional[str]]], variant: str) -> List[str]:
    """Build the worker's argv, with upstream's defaults for any `WORKER_KNOBS` not given.

    Call only after `worker_refuses` returns nothing, since unsupported options are silently dropped here.
    """
    g = given(pairs)
    worker = worker_options()
    # kit_run adds the weights directory itself.
    out = _render([(f, v) for f, v in pairs if f in worker and f != "--path_to_model_weights"])
    for f in WORKER_KNOBS:
        if f not in g:
            out += [f, str(stock_default(variant, f))]
    return out


def model_name(pairs: List[Tuple[str, Optional[str]]], variant: str) -> Optional[str]:
    return effective(pairs, variant, ("--model_name",))["--model_name"]
