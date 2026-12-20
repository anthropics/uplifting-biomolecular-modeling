"""Load multi-item jobs for `sample` and `score`, and write one output block per item.

A block is an item's result text, formatted as in sample.py L196-202 or likelihood.py L298-299. With
`--sanity true`, score blocks begin with likelihood.py's sanity-check output (as in L213-273).
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import json
import os
import pathlib
import re
import sys
import time
from typing import List, Optional

from .report import PREFIX, warn

# Upstream defaults, as in sample.py main() L114-121.
SAMPLE_DEFAULTS = {"context": "1", "max_length": 256, "num_samples": 1, "t": 0.2, "p": 0.95, "rng_seed": 42}
SAMPLE_ARG_OF = {
    "context": "--context",
    "max_length": "--max-length",
    "num_samples": "--num-samples",
    "t": "--t",
    "p": "--p",
    "rng_seed": "--rng-seed",
}
MISNAMED_KEYS = {"seed": "rng_seed (sample.py's --rng-seed)"}
ITEMS_DIRNAME, BLOCK_NAME = "items", "block.txt"
KNOWN_RE = re.compile(r"[12A-IK-Z\s]+|<\|(?:pad|bos|eos)\|>")  # Tokens in tokenizer.json, and whitespace.
LL_RE = re.compile(r"^ll_(sum|mean)=(.+)$")
TOOK_RE = re.compile(r"^(.+) took \d+\.\d+s$")


def stock_likelihood_default_context(stock_dir: str) -> Optional[str]:
    """Read likelihood.py's default --context from the upstream file."""
    try:
        src = open(os.path.join(stock_dir, "likelihood.py"), "r", encoding="utf-8").read()
    except OSError:
        return None
    m = re.search(r"--context',\s*type=str,\s*default='([^']*)'", src) or re.search(
        r'--context",\s*type=str,\s*default="([^"]*)"', src
    )
    return m.group(1) if m else None


def load_items(path: str, route: str, stock_dir: Optional[str] = None) -> List[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    if text.lstrip().startswith("["):
        items = json.loads(text)
    else:
        items = [json.loads(l) for l in text.splitlines() if l.strip()]
    items = load_items_from(items, route, stock_dir)
    warn_of_dropped_characters({it["item_id"]: it["context"] for it in items})
    if route == "score":
        warn_of_odd_scores({it["item_id"]: it["context"] for it in items})
    first = {}
    if route == "sample" and (
        repeats := [
            it["item_id"]
            for it in items
            if first.setdefault((it["context"], it["t"], it["p"], it["rng_seed"]), it) is not it
        ]
    ):
        warn(
            f"{some_items(repeats)} may repeat an earlier item's samples, because the context, t, p and seed are the "
            "same. Give each item its own rng_seed (the default is 42)"
        )
    return items


def some_items(names) -> str:
    return f"item{'s' * (len(names) > 1)} {', '.join(map(str, list(names)[:5]))}" + f" and {len(names) - 5} more" * (
        len(names) > 5
    )


def warn_of_dropped_characters(contexts: dict, tokenizer=None) -> None:
    """Warn about characters that the tokenizer drops from contexts.

    Args:
        contexts: Maps item IDs, or None for a single call, to contexts.
        tokenizer: If given, allow for tokens added to it.
    """
    lost = {name: set(odd) for name, text in contexts.items() if (odd := KNOWN_RE.sub("", str(text)))}
    if tokenizer is not None:
        lost = {
            name: left
            for name, odd in lost.items()
            if (left := odd.difference(*tokenizer.encode(contexts[name]).tokens))
        }
    if lost:
        what = ", ".join(sorted({"lowercase letters" if c.islower() else repr(c) for c in set().union(*lost.values())}))
        warn(
            f"ProGen2's tokenizer drops {what} from {'the context' if None in lost else some_items(lost)}, so the "
            "result is for a shorter sequence. Use uppercase letters (X for an unknown residue), and remove "
            "sequences with an internal stop"
        )


def warn_of_odd_scores(contexts: dict) -> None:
    if empty := [name for name, text in contexts.items() if not re.search("[A-IK-Z]", str(text))]:
        warn(
            f"there are no residues in {'the context' if None in empty else some_items(empty)}, which can give "
            "ll_sum=0, the best possible score. Remove empty sequences"
        )


def default_item_id(i: int) -> str:
    return f"item{i:04d}"


def load_items_from(items: list, route: str, stock_dir: Optional[str] = None) -> List[dict]:
    """Validate items and fill in missing keys with upstream defaults."""
    out = []
    seen = set()
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            raise ValueError(f"item {i}: expected a JSON object")
        iid = default_item_id(i) if it.get("item_id") in (None, "") else str(it["item_id"])
        if iid in seen or "/" in iid or iid.startswith("."):
            raise ValueError(f"item {i}: item_id {iid!r} must be unique, contain no '/', and not start with '.'")
        seen.add(iid)
        for k, now in MISNAMED_KEYS.items():
            if k in it:
                raise ValueError(f"item {iid}: the key {k!r} is not supported; use {now}")
        if it.get("context", "") is None:
            raise ValueError(f"item {iid}: context is null")
        if route == "sample":
            row = {"item_id": iid}
            for k, d in SAMPLE_DEFAULTS.items():
                v = it.get(k, d)
                row[k] = type(d)(v) if not isinstance(v, type(d)) else v
            out.append(row)
        elif route == "score":
            ctx = it.get("context")
            if ctx is None:
                if it.keys() - {"item_id"}:
                    raise ValueError(
                        f"item {iid}: put the sequence under the key 'context'; this item has only {', '.join(it)}"
                    )
                ctx = stock_likelihood_default_context(stock_dir) if stock_dir else None
                if ctx is None:
                    raise ValueError(
                        f"item {iid}: no context given, and the default could not be read from likelihood.py"
                    )
            out.append({"item_id": iid, "context": str(ctx)})
        else:
            raise ValueError(route)
    ignored = sorted({key for it in items for key in it if key not in out[0]})
    if ignored:
        print(
            f"{PREFIX} --input: these keys are ignored: {', '.join(ignored)}. {route} reads only {', '.join(out[0])}",
            file=sys.stderr,
            flush=True,
        )
    return out


def sample_argv(item: dict) -> List[str]:
    argv = []
    for k, flag in SAMPLE_ARG_OF.items():
        argv += [flag, str(item[k])]
    return argv


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def block_of_stdout(route: str, stdout: str) -> str:
    """Extract the output block from an upstream script's stdout, or return "" if absent.

    The block has the same format as the in-process output.
    """
    lines = stdout.splitlines()
    if route == "sample":
        try:
            start = max(i for i, l in enumerate(lines) if l.strip() == "sampling") + 1
        except ValueError:
            return ""
        end = next((i for i in range(start, len(lines)) if lines[i].startswith("sampling took")), len(lines))
        body = lines[start:end]
        if any(l.strip() == "done." for l in lines[end:]):
            body = body + ["done."]
        return "\n".join(body) + "\n"
    if route == "score":
        took = [TOOK_RE.match(l) for l in lines]
        descs = {m.group(1) for m in took if m}
        body = [l for l, m in zip(lines, took) if not m and l not in descs]
        if body and body[-1].strip() == "done.":
            body = body[:-1]
        return "\n".join(body) + "\n" if any(LL_RE.match(l) for l in body) else ""
    raise ValueError(route)


def earlier_result(out_dir):
    return next(pathlib.Path(out_dir, ITEMS_DIRNAME).glob(f"*/{BLOCK_NAME}"), None)


class Writer:
    """Write each item's block to <out_dir>/items/<item_id>/block.txt."""

    def __init__(self, out_dir: str, route: str, items=()):
        self.out_dir, self.route = str(pathlib.Path(out_dir).absolute()), route
        os.makedirs(os.path.join(self.out_dir, ITEMS_DIRNAME), exist_ok=True)
        self.n_written, self.may_replace = 0, True
        if items and (earlier := earlier_result(self.out_dir)):
            warn(
                f"{self.out_dir} already has results from another run, such as item {earlier.parent.name}. Those that "
                "this run does not replace stay mixed with the new ones, so use a new --out_dir for each run"
            )
        # Auto-generated item IDs. Left empty if `out_dir` already has results, so that `write_item` can replace them.
        self.unnamed = {
            it["item_id"] for i, it in enumerate(items) if not earlier and it["item_id"] == default_item_id(i)
        }
        self.written = {}
        if items:
            atexit.register(self.warn_if_replaced)

    def warn_if_replaced(self) -> None:
        for kept in pathlib.Path(self.out_dir, "replaced").glob("*"):
            p = pathlib.Path(self.out_dir, ITEMS_DIRNAME, kept.name, BLOCK_NAME)
            if kept.name in self.written and not (p.exists() and hash(p.read_bytes()) == self.written[kept.name]):
                return warn(f"another run has moved results of this one, such as item {kept.name}, to {kept.parent}")

    def item_dir(self, item_id: str) -> str:
        d = os.path.join(self.out_dir, ITEMS_DIRNAME, item_id)
        os.makedirs(d, exist_ok=True)
        return d

    def write_item(self, item: dict, block: str) -> Optional[str]:
        """Write an item's block and return its path, or None for a failed (empty) item."""
        if not block:
            return self.set_aside(item["item_id"])
        p = os.path.join(self.item_dir(item["item_id"]), BLOCK_NAME)
        self.written[item["item_id"]] = hash(block.encode())
        try:
            with open(p, "xb") as fh:  # Create exclusively, since concurrent jobs may share an item_id.
                fh.write(block.encode())
        except FileExistsError:
            with contextlib.suppress(FileNotFoundError):
                # A concurrent job may have created this file but not yet written it.
                if item["item_id"] in self.unnamed and not os.path.getsize(p):
                    time.sleep(1)
                if (there := pathlib.Path(p).read_bytes()) == block.encode():
                    # utime can fail on bucket mounts that do not store file times.
                    with contextlib.suppress(OSError):
                        os.utime(p)
                    return p
                if item["item_id"] in self.unnamed and not block.encode().startswith(there):
                    sys.exit(
                        f"{PREFIX} ERROR: another run wrote a different result to {p} while this one was running. Use "
                        "a new --out_dir for each run"
                    )
            self.set_aside(item["item_id"])
            return self.write_item(item, block)
        except BaseException:  # Remove our partial file on any error, including KeyboardInterrupt.
            with contextlib.suppress(OSError):
                if block.encode()[:-1].startswith(pathlib.Path(p).read_bytes()):
                    os.remove(p)
            raise
        self.n_written += 1
        return p

    def set_aside(self, item_id: str) -> None:
        if not os.path.lexists(os.path.join(self.out_dir, ITEMS_DIRNAME, item_id, BLOCK_NAME)):
            return
        if not self.may_replace:
            sys.exit(f"{PREFIX} ERROR: not continuing on the CPU, because another run has written item {item_id}")
        with contextlib.ExitStack() as held:

            def hold(path, dir_fd=None, flags=0):  # An open folder cannot be swapped for a link.
                fd = os.open(path, os.O_DIRECTORY | getattr(os, "O_PATH", 0) | flags, dir_fd=dir_fd)
                held.callback(os.close, fd)
                return fd

            kept, names = hold(self.out_dir), ["replaced", item_id]
            try:
                folder = hold(item_id, hold(ITEMS_DIRNAME, kept, os.O_NOFOLLOW), os.O_NOFOLLOW)
            except OSError:  # Keep set-aside results inside a symlinked item directory.
                kept = folder = hold(os.path.join(ITEMS_DIRNAME, names.pop()), kept)
            for name in names:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(name, dir_fd=kept)
                kept = hold(name, kept)
            try:
                os.rename(BLOCK_NAME, f"{os.urandom(6).hex()}.txt", src_dir_fd=folder, dst_dir_fd=kept)
            except FileNotFoundError:  # Another concurrent job may already have moved the file away.
                return
            warn(
                f"another run wrote different results under the same item_id in {self.out_dir}. They were moved to "
                "a replaced/ folder. Use a new --out_dir for each run"
            )
