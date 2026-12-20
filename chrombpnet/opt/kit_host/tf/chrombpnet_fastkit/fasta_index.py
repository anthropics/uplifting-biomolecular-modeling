# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Keep a FASTA .fai index current, checking an existing index first because rebuilding is slow."""

import contextlib
import functools
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .hostres import cap

PIECE_BYTES = 1 << 22


def _piece_fits(file, offset, size, line_bases, line_end, start):
    count, width = min(PIECE_BYTES, size - start), line_bases + len(line_end)
    piece = np.frombuffer(os.pread(file.fileno(), count, offset + start), np.int8)
    ends = [piece[(line_bases + i - start) % width :: width] == byte for i, byte in enumerate(line_end)]
    return all(end.all() for end in ends) and np.count_nonzero(piece >= ord("A")) + sum(map(len, ends)) == count


def fits(fasta, index):
    """Return whether the index matches the FASTA file."""
    try:
        with open(fasta, "rb") as file, ThreadPoolExecutor(cap(8)) as pool:
            lines = (line for line in file if line.strip(b"\r\n"))
            for name, *numbers in (entry.split(b"\t") for entry in index):
                length, offset, line_bases, line_bytes = map(int, numbers)
                header = next(lines, b"")
                if (
                    header[:1] != b">"
                    or header[1:].split()[0] != name
                    or file.tell() != offset
                    or not 0 < line_bases <= length
                ):
                    return False
                line_end = {0: b"", 1: b"\n", 2: b"\r\n"}[line_bytes - line_bases]
                size = length + (length - 1) // line_bases * len(line_end)
                file.seek(offset + size - 1)
                if not file.read(1) or file.readline().strip(b"\r\n"):
                    return False
                each = pool.map if size > PIECE_BYTES else map
                if not all(
                    each(
                        functools.partial(_piece_fits, file, offset, size, line_bases, line_end),
                        range(0, size, PIECE_BYTES),
                    )
                ):
                    return False
            return bool(index) and not any(lines)
    except (LookupError, OSError, ValueError):  # A malformed index raises these errors and counts as not matching.
        return False


def _is_current(fasta):
    path, old = fasta + ".fai", []
    with contextlib.suppress(OSError):
        if os.path.getmtime(path) >= os.path.getmtime(fasta):
            return True
        with open(path, "rb") as file:
            old = file.readlines()
    if not fits(fasta, old):
        return False
    with contextlib.suppress(OSError):
        os.utime(path)  # Let later runs skip the check.
    return True


def start_check(fasta):
    return ThreadPoolExecutor(1).submit(_is_current, fasta)


def update(fasta, check):
    if not check.result():
        import pyfaidx

        pyfaidx.Faidx(fasta)
