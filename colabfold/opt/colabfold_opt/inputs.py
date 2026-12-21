"""Parse `colabfold_batch` arguments and derive job names and token counts.

Queries are read with colabfold.input.get_queries (input.py:267-405). Job names follow
colabfold.batch.run (batch.py:1393-1399) and are used to find finished jobs, as in
colabfold/batch.py:1405-1412.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from . import report, settings

PUBLIC_SERVER = "api.colabfold.com"


class UsageError(ValueError):
    """Raised for invalid `colabfold_batch` arguments."""


def refuse_databases(*folders) -> None:
    """Raise UsageError if a template folder has pdb70* files that ColabFold did not write.

    The cs219 data in ColabFold's own index is blank.
    """
    for file in (file for folder in filter(None, folders) for file in Path(folder).glob("pdb70*")):
        with contextlib.suppress(OSError):
            if (
                not re.fullmatch(r"pdb70_(a3m|cs219)\.ff(data|index)", file.name)
                or file.name == "pdb70_cs219.ffdata"
                and file.read_bytes().strip(b"\n\0")
            ):
                raise UsageError(
                    f"ColabFold would delete {file} and any other pdb70* file next to it. Move those files, or use a "
                    "separate folder for your templates"
                )


def _written(a3m: Path) -> Optional[bytes]:
    with contextlib.suppress(OSError, KeyError, zipfile.BadZipFile):
        return (
            a3m if a3m.exists() else zipfile.Path(a3m.with_suffix("").with_suffix(".result.zip"), a3m.name)
        ).read_bytes()


@contextlib.contextmanager
def keeping_edits(results: str, names):
    """Back up edited a3m files in the results folder during the run."""
    later = [
        a3m
        for name in sorted(names)
        if os.path.isfile(a3m := Path(results, f"{name}.a3m"))
        and os.path.isfile(saved := a3m.with_suffix(".pickle"))
        and a3m.stat().st_mtime > saved.stat().st_mtime + 1
    ]
    folder = later and tempfile.mkdtemp(prefix="edited-", dir=results)
    copies = [shutil.copyfile(a3m, Path(folder, a3m.name)) for a3m in later]
    try:
        yield
    finally:
        for a3m, copy in zip(later, copies):
            if _written(a3m) == copy.read_bytes():
                copy.unlink()
            else:
                report.emit(
                    f"{report.PREFIX} WARNING: ColabFold's saved alignment was used instead of {a3m}. Your edited "
                    f"file was copied to {copy}. To use it, run it with a new results folder"
                )
        if folder and not os.listdir(folder):
            os.rmdir(folder)


def split_argv(tokens: Sequence[str]) -> Tuple[str, str, List[str], bool]:
    """Split `colabfold_batch` arguments into `(input, results, options, dashdash)`.

    `dashdash` is True if `--` should precede the positionals.
    """
    toks = list(tokens)
    table = settings.options_table()
    pos: List[Tuple[int, str]] = []
    opaque = False
    i, dash = 0, None
    while i < len(toks):
        t = toks[i]
        if t == "--":
            dash = i
            pos += [(j, x) for j, x in enumerate(toks[i + 1 :], i + 1)]
            break
        if t.startswith("-") and t != "-":
            name = t.split("=", 1)[0]
            meant = [option for option in table["bare"] | table["valued"] if option.startswith(name)]
            if len(meant) == 1:  # argparse takes any unambiguous prefix of an option name.
                toks[i], name = meant[0] + t[len(name) :], meant[0]
            if name in table["bare"] or "=" in t or opaque:
                i += 1
            elif name in table["optional_value"]:
                i += 2 if (i + 1 < len(toks) and not toks[i + 1].startswith("-")) else 1
            elif name in table["valued"]:
                i += 2
            elif len(pos) >= 2:
                opaque = True
                i += 1
            else:
                raise UsageError(
                    f"unknown option {t}. To pass it to colabfold_batch anyway, put it after <input> <results>"
                )
            continue
        if not opaque:
            pos.append((i, t))
        i += 1
    if len(pos) != 2:
        raise UsageError(
            "expected two arguments, <input> and <results>"
            + (f" (found {len(pos)}: {' '.join(x for _, x in pos)})" if pos else "")
        )
    idx = {j for j, _ in pos} | ({dash} if dash is not None else set())
    options = [x for j, x in enumerate(toks) if j not in idx]
    # Without `--`, a trailing option with an optional value would consume the input path.
    open_ended = not table["optional_value"].isdisjoint(options[-1:])
    return pos[0][1], pos[1][1], options, dash is not None or open_ended


def header_tokens(a3m_lines) -> Optional[int]:
    """Return the total residue count from an a3m header, or None."""
    if not a3m_lines:
        return None
    text = a3m_lines[0] if isinstance(a3m_lines, (list, tuple)) else a3m_lines
    if not isinstance(text, str):
        return None
    first = text.split("\n", 1)[0].strip()
    if not first.startswith("#") or "\t" not in first:
        return None
    lens, cards = first[1:].split("\t", 1)
    try:
        ls = [int(x) for x in lens.split(",")]
        cs = [int(x) for x in cards.split(",")]
    except ValueError:
        return None
    if len(ls) != len(cs):
        return None
    return sum(l * c for l, c in zip(ls, cs))


def tokens(query) -> int:
    """Return a query's token count, counting every copy of each chain."""
    n = header_tokens(query[2]) if len(query) > 2 else None
    return n if n is not None else len("".join(query[1]))


def jobs(
    path: str,
    stock_flags: Optional[Sequence[str]] = None,
    unaligned: Optional[set] = None,
    chains: Optional[list] = None,
    clashing: Optional[set] = None,
) -> List[str]:
    """Return the job names `colabfold_batch` would run for this input, in order."""
    from colabfold.input import get_queries  # noqa: PLC0415

    queries, _is_complex = get_queries(path, sort_queries_by=settings.flag_value(stock_flags, "--sort-queries-by"))
    if not queries:
        raise ValueError("no sequences found")
    names = job_names(queries, settings.flag_value(stock_flags, "--jobname-prefix"))
    if unaligned is not None:
        unaligned |= set(names) - {name for name, query in zip(names, queries) if query[2]}
    if chains is not None:
        chains += [(query[1],) if isinstance(query[1], str) else tuple(query[1]) for query in queries]
    # Find job names shared by queries with different token counts.
    if clashing is not None and len(set(names)) < len(names):
        sizes = {}
        clashing |= {name for name, size in zip(names, map(tokens, queries)) if sizes.setdefault(name, size) != size}
    return names


def chosen_servers(argv: List[str]) -> List[str]:
    options = split_argv(argv)[2]
    if settings.flag_present(options, "--host-url"):
        return [urlparse(settings.flag_value(options, "--host-url")).hostname]
    return [PUBLIC_SERVER] * (
        settings.flag_present(options, "--msa-mode") and settings.flag_value(options, "--msa-mode") != "single_sequence"
    )


def unused_copy_sets_server() -> bool:
    """Return whether the current folder has an unused copy of ColabFold that was edited to search another server."""
    import colabfold  # noqa: PLC0415

    files = [Path("colabfold", name) for name in ("batch.py", "colabfold.py", "utils.py")]
    with contextlib.suppress(OSError):
        skipped = os.environ.get("PYTHONSAFEPATH") and all(map(Path.is_file, files))
        if skipped and not os.path.samefile("colabfold", colabfold.__path__[0]):
            code = re.sub("#.*", "", "\n".join(file.read_text(errors="replace") for file in files))
            servers = re.findall(r"\b(?:DEFAULT_API_SERVER|host_url)(?:: str)? *= *([^\s,)=]+)", code)
            usual = {f'"https://{PUBLIC_SERVER}"', "DEFAULT_API_SERVER", "host_url", "args.host_url"}
            return not usual.issuperset(servers) or "default=DEFAULT_API_SERVER" not in code
    return False


def would_search(names, unaligned: set, results: str, options: Sequence[str]) -> bool:
    """Return whether these jobs are known to need the MSA server."""
    value = lambda flag: settings.flag_value(options, flag)
    templates = "--templates" in options and not any(
        map(value, ("--custom-template-path", "--custom-template-cache-path", "--pdb-hit-file"))
    )
    names = (
        unaligned
        if settings.AF3_JSON in options
        else [name for name in names if not os.path.isfile(Path(results, f"{name}.pickle"))]
    )
    return any(templates or name in unaligned and value("--msa-mode") != "single_sequence" for name in names)


def job_names(queries: Sequence, jobname_prefix=None, safe_filename=None) -> List[str]:
    """Return colabfold's job names for the queries, as in batch.py:1393-1399."""
    if safe_filename is None:
        from colabfold.input import safe_filename  # noqa: PLC0415
    qs = list(queries)
    if jobname_prefix is not None:
        fill = len(str(len(qs)))
        return [safe_filename(str(jobname_prefix)) + "_" + str(n).zfill(fill) for n in range(len(qs))]
    return [safe_filename(q[0]) for q in qs]
