# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Interface between ShellFold and the folding models' kits."""

import contextlib
import functools
import hashlib
import importlib
import json
import pathlib
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import torch

from .. import faults, notes
from ..third_party.transformers.shared import chain_ids, crop_profile, draw_rows

NAMES = ("openfold3", "esmfold2")
DEVICE = "cuda"
# Crop sizes to pad to, which limits recompilation.
SIZES = (384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584)
GRAPHED = 1536  # Larger crops gain little from a CUDA graph, which holds a copy of their conditioning.


class Chain(NamedTuple):
    """One entity's heavy atoms in residue order, without OXT, the same for every model."""

    sequence: str
    residue: np.ndarray
    name: np.ndarray
    element: np.ndarray


class View:
    """A model's features and recycled state for one crop.

    Residue indices in each entry of `pieces` must be ascending so that token and atom orders match.
    Views share the tensors in `state`, so these must not be changed in place.
    """

    template = None

    def __init__(self, engine, pieces, seed):
        self.engine, self.whole, self.pieces, self.rng, self.state, self.cache = (
            engine,
            engine.whole,
            pieces,
            np.random.default_rng(seed),
            None,
            None,
        )
        feats = {k: np.concatenate([engine.whole[e][k][kept] for e, kept in pieces]) for k in self.OF_TOKENS}
        feats |= {
            k: np.concatenate([engine.whole[e][k][np.isin(engine.chains[e].residue, kept)] for e, kept in pieces])
            for k in self.OF_ATOMS
        }
        counts = np.concatenate([np.bincount(engine.chains[e].residue)[kept] for e, kept in pieces])
        self.tokens, self.atoms, self.N = len(counts), int(counts.sum()), next(n for n in SIZES if n >= len(counts))
        self.A, token = self.N * max(9, -(-self.atoms // self.N)), np.arange(self.tokens, dtype=np.int32)
        feats |= chain_ids(pieces, self.FIRST_ID) | {"token_index": token}
        feats |= self.features(feats, np.repeat(token, counts), np.int32(np.cumsum(counts) - counts))
        self.feats = tensors(
            {
                k: x if k == "token_bonds" else padded(x, self.N if len(x) == self.tokens else self.A)
                for k, x in feats.items()
            }
        )

    def narrow(self, rows: int):
        """Keep each entity's query and the `rows` MSA rows closest to it."""
        self.whole = dict(enumerate(self.whole))
        for e in dict(self.pieces):
            some = np.argsort((self.whole[e]["msa"] != self.whole[e]["msa"][0]).sum(1), kind="stable")[: rows + 1]
            self.whole[e] = {k: self.whole[e][k][some] for k in ("msa", "has_deletion", "deletion_value")}
        profile = crop_profile(self.whole, self.pieces, self.feats["profile"].shape[1])
        self.feats["profile"] = torch.as_tensor(padded(profile, self.N)).to(self.feats["profile"])

    def rows(self, gap: int) -> tuple[dict, np.ndarray]:
        """Sample MSA rows and their mask for one pass, with each query row first."""
        rows, real = draw_rows(self.whole, self.pieces, gap, self.rng)
        return {k: padded(x, self.N, 1) for k, x in rows.items()}, np.outer(real, np.arange(self.N) < self.tokens)

    @torch.no_grad()
    def denoise(self, x: np.ndarray, sigma: float) -> np.ndarray:
        """Run the diffusion module once on centered positions [samples, atoms, 3]."""
        if self.cache is None:
            self.cache = self.engine.conditioning(self.feats, self.out)
        step = graphed(self.engine.denoise) if self.N <= GRAPHED else self.engine.denoise
        given = tensors({"x": padded(np.float32(x), self.A, 1), "sigma": np.float32(sigma)})
        return step(**given, **self.cache).cpu().numpy()

    @torch.no_grad()
    def confidence(self, x: np.ndarray) -> dict:
        found = self.engine.confidence(self.feats, self.out, **tensors({"x": padded(np.float32(x), self.A)}))
        found = {k: v[(slice(self.tokens),) * v.ndim].cpu().numpy() for k, v in found.items()}
        faults.check(*found.values())
        return found


@functools.cache
def start(name: str, weights: pathlib.Path):
    if DEVICE == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.95)  # GPU libraries need memory outside PyTorch's pool.
    torch.set_float32_matmul_precision("high")
    with warnings.catch_warnings():  # Undo the models' changes to the warning filters.
        return importlib.import_module(f".{name}", __name__).Engine(weights)


def pinned(kit) -> dict:
    return json.loads((pathlib.Path(kit.__file__).parents[2] / "stock/PINS.json").read_text())["weights"]


def checked(folder: pathlib.Path, files: dict) -> pathlib.Path:
    """Return `folder`, with a warning unless its files have their pinned SHA-256."""

    def matches(name):
        expected = files[name]["sha256"], files[name].get("registry_sha256")
        with contextlib.suppress(FileNotFoundError), open(folder / name, "rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest() in expected

    with ThreadPoolExecutor() as pool:
        if not all(pool.map(matches, files)):
            notes.say(f"The weights in {folder} do not match the expected SHA-256. Loading them anyway.")
    return folder


class Later:
    """Lazily started model that can fall back to the first model on failure."""

    def __init__(self, name: str, weights: pathlib.Path):
        self.given, self.entities, self.first = (name, weights), None, self

    def load(self, entities):
        self.entities = entities

    def begin(self):
        if self.entities:
            try:
                self.entities = start(*self.given).load(self.entities)
            except Exception as error:
                if self.first is self or faults.spoils(error):
                    raise
                notes.show(traceback.format_exc())
                faults.count += 1
                notes.say(
                    f"{self.given[0]} could not start or read the input, so {self.first.given[0]} is used instead and "
                    "the result may be worse than usual. To use both, fix the printed error and run again."
                )
                self.given, self.entities = self.first.given, None

    def __getattr__(self, name):
        self.begin()
        return getattr(start(*self.given), name)


def padded(x: np.ndarray, size: int, axis: int = 0) -> np.ndarray:
    out = np.zeros([size if i == axis else n for i, n in enumerate(x.shape)], x.dtype)
    out[tuple(map(slice, x.shape))] = x
    return out


def tensors(arrays: dict) -> dict:
    return {k: torch.as_tensor(x, device=DEVICE) for k, x in arrays.items()}


@functools.cache
def graphed(function):
    """Run a function of named tensors as a CUDA graph, captured once for each set of shapes.

    The next call overwrites the result.
    """
    graphs, kept, pool = {}, [], torch.cuda.graph_pool_handle()

    def call(**given):
        if (shapes := tuple(x.shape for x in given.values())) not in graphs:
            inputs = {k: x.clone() for k, x in given.items()}
            function(**inputs)  # Kernels cannot be compiled during capture.
            kept.append(graph := torch.cuda.CUDAGraph())  # This keeps the pool usable if the first capture fails.
            with torch.cuda.graph(graph, pool):
                result = function(**inputs)
            graphs[shapes] = graph, inputs, result
        graph, inputs, result = graphs[shapes]
        for k, x in given.items():
            inputs[k].copy_(x)
        graph.replay()
        return result

    return call
