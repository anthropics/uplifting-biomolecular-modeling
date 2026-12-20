"""Speed up ESMC loading and tokenization in the `esm` SDK.

The fast tokenizer targets the call in esm compatibility.py `_tokenize` and falls back to upstream
on inputs it can't handle.
"""

from __future__ import annotations

import collections.abc
import functools
import hashlib
import importlib
import importlib.util
import json
import os
import sys
import threading
import time

KIT = "pipe"
VERSION = "v0.16"
LEVERS = ("boot", "tok")
ROUTES = ("sdk",)
KIT_ENV = "ESMC_KIT"
BOOT_KIT = "esmc_opt.kits.boot"

_HERE = os.path.dirname(os.path.abspath(__file__))
_PINS_FILE = os.path.join(_HERE, "pins.json")
PINS_TEMPLATE = {
    "torch": {"version": None},
    "esm": {"version": None, "models/esmc/tokenizer.py": None, "models/esmc/compatibility.py": None},
}
PINS = json.load(open(_PINS_FILE)) if os.path.exists(_PINS_FILE) else PINS_TEMPLATE

COUNTERS = {"tok_fast": 0, "tok_fallback": 0, "tok_patched": 0}
_state = {"applied": None, "levers": (), "boot": None, "boot_record": None, "tok": None}


class KitRefused(RuntimeError):
    pass


def _dist_file(dist: str, rel: str) -> str:
    mod = sys.modules.get(dist)
    if mod is not None and getattr(mod, "__file__", None):
        base = os.path.dirname(mod.__file__)
    else:
        spec = importlib.util.find_spec(dist)
        if spec is None or not spec.submodule_search_locations:
            raise KitRefused(f"{KIT}: the package {dist!r} cannot be imported")
        base = list(spec.submodule_search_locations)[0]
    return os.path.join(base, rel)


def _sha_file(p: str) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _version(dist: str) -> str:
    from importlib.metadata import version

    return version(dist)


def read_pins() -> dict:
    """Return the installed versions and file hashes for every pinned dependency."""
    out = {}
    for dist, spec in PINS.items():
        rec = {"version": _version(dist)}
        for rel in spec:
            if rel == "version":
                continue
            rec[rel] = _sha_file(_dist_file(dist, rel))
        out[dist] = rec
    return out


def assert_pins(levers) -> dict:
    live = read_pins()
    bad = []
    for dist, spec in PINS.items():
        for rel, want in spec.items():
            if want is None:
                bad.append(f"{dist}:{rel} cannot be checked because pipe/pins.json is missing. Reinstall esmc_opt")
            elif live[dist][rel] != want:
                bad.append(f"{dist}:{rel} is {live[dist][rel][:12]}, expected {str(want)[:12]}")
    if bad:
        raise KitRefused(f"{KIT}: the installed esm differs from the supported version: {bad}")
    return live


def build(out_dir: str | None = None) -> dict:
    """Write pins.json from the installed versions and file hashes."""
    live = read_pins()
    rec = {k: {kk: live[k][kk] for kk in spec} for k, spec in PINS_TEMPLATE.items()}
    path = os.path.join(out_dir or _HERE, "pins.json")
    if os.path.exists(path):
        raise FileExistsError(path)
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1, sort_keys=True)
    return {"pins": rec, "path": path}


BOOT_FLOOR_BYTES = 8 << 30
ROUTE_DEFAULTS = {
    "sdk": {"boot": "on at every size", "tok": "on"},
}


def checkpoint_bytes(weights_dir) -> int:
    """Return the checkpoint's size on disk without importing torch."""
    if not weights_dir or not os.path.isdir(weights_dir):
        return 0
    n = 0
    for root, _, files in os.walk(weights_dir):
        for f in files:
            if f.endswith((".safetensors", ".bin", ".pt", ".pth")):
                try:
                    n += os.stat(os.path.join(root, f)).st_size
                except OSError:
                    pass
    return n


def resolve_levers(route: str, weights_dir=None) -> tuple:
    """Return the default optimizations for `route`, with reasons."""
    if route not in ROUTES:
        raise KitRefused(f"{KIT}: route {route!r} is not one of {ROUTES}")
    nbytes = checkpoint_bytes(weights_dir)
    out = list(LEVERS)
    why = {x: ROUTE_DEFAULTS[route][x] for x in out}
    return tuple(out), {"checkpoint_bytes": nbytes, "reasons": why}


def apply(route: str, levers="auto", weights_dir=None) -> dict:
    t0 = time.perf_counter()
    if route not in ROUTES:
        raise KitRefused(f"{KIT}: route {route!r} is not one of {ROUTES}")
    auto = None
    if levers == "auto" or (isinstance(levers, (tuple, list)) and tuple(levers) == ("auto",)):
        levers, auto = resolve_levers(route, weights_dir)
    levers = tuple(levers)
    bad = [x for x in levers if x not in LEVERS]
    if bad:
        raise KitRefused(f"{KIT}: unknown optimizations {bad}")
    if _state["applied"]:
        raise KitRefused(f"{KIT}: already applied ({_state['applied']})")
    pins = assert_pins(levers)
    rec = {"kit": KIT, "version": VERSION, "route": route, "levers": list(levers), "pins": pins, "auto": auto}
    if "boot" in levers:
        rec["boot"] = "applied when a model is loaded"
    os.environ[KIT_ENV] = KIT
    _state["applied"], _state["levers"] = route, levers
    rec["apply_s"] = round(time.perf_counter() - t0, 4)
    return rec


def serves_load(levers) -> bool:
    return bool({"boot", "tok"} & set(levers))


def counters() -> dict:
    out = {"pipe": dict(COUNTERS)}
    if _state["boot"] is not None:
        out["boot"] = _state["boot"].counters_snapshot()
        out["boot_stats"] = _state["boot"].last_stats()
        out["boot_record"] = _state["boot_record"]
    if _state["tok"] is not None:
        out["tok"] = _state["tok"]
    return out


def _boot(route: str):
    if _state["boot"] is None:
        t0 = time.perf_counter()
        boot = importlib.import_module(BOOT_KIT)
        _state["boot_record"] = boot.apply("esm")
        _state["boot_record"]["apply_s_at_load"] = round(time.perf_counter() - t0, 4)
        _state["boot"] = boot
    return _state["boot"]


def _can_boot() -> bool:
    from ...stack import _STATE
    from ..stock_faults import warn

    if getattr(threading, "_SHUTTING_DOWN", False):
        warn("using the slower original loader. Cause: the main thread has ended, so new threads may not start.")
        return False
    try:
        _boot("sdk")
    except importlib.import_module(BOOT_KIT).KitRefused as e:
        if _STATE.get("strict"):
            raise
        warn(f"using the slower original loader. Cause: {e}")
        return False
    return True


def from_pretrained_sdk(name_or_path: str, *, device, load=None, **kw):
    """Load ESMC with `from_pretrained` using the enabled optimizations."""
    _check("sdk")
    from esm.models.esmc import ESMC

    # Pass the unwrapped `from_pretrained` as `load` so a caller's wrapper doesn't run twice.
    load = load or ESMC.from_pretrained
    levers = _state["levers"]
    if "boot" in levers and _can_boot():
        client = _state["boot"].from_pretrained(name_or_path, cls=ESMC, load=load, device=device, **kw)
    else:
        client = load(name_or_path, device=device, **kw)
    if "tok" in levers and not _state.get("tok"):
        _install_tok("sdk")
    return client


def _check(route: str) -> None:
    if _state["applied"] != route:
        raise KitRefused(f"{KIT}: call apply({route!r}) before loading a model (applied: {_state['applied']!r})")


# Fast tokenizer for the single-sequence call in esm compatibility.py:230 _tokenize. It returns the
# same ids as upstream.
_TOK_SITES = {"sdk": ("esm.models.esmc.tokenizer", "EsmcTokenizer")}


class _Encodings(collections.abc.Sequence):
    """Upstream per-sequence encodings, computed on first access."""

    def __init__(self, stock_call):
        self.stock_call = stock_call

    @functools.cached_property
    def made(self) -> list:
        return self.stock_call().encodings

    def __len__(self):
        return len(self.made)

    def __getitem__(self, i):
        return self.made[i]

    def __reduce__(self):
        return list, (self.made,)


def _install_tok(route: str) -> dict:
    import numpy as np
    import torch
    from transformers import BatchEncoding

    modname, clsname = _TOK_SITES[route]
    mod = importlib.import_module(modname)
    cls = getattr(mod, clsname)
    vocab = list(mod.SEQUENCE_VOCAB)
    table = np.full(256, -1, dtype=np.int64)
    for i, t in enumerate(vocab):
        if len(t) == 1:
            table[ord(t)] = i
    stock_call = cls.__call__
    rec = {
        "module": modname,
        "class": clsname,
        "n_vocab": len(vocab),
        "single_char_entries": int((table >= 0).sum()),
        "vocab_sha256": hashlib.sha256("\n".join(vocab).encode()).hexdigest(),
        "stock_call": f"{stock_call.__module__}.{stock_call.__qualname__}",
    }

    def steps(tokenizer) -> tuple:
        backend = tokenizer.backend_tokenizer
        return (
            type(tokenizer),
            len(tokenizer),
            tuple(tokenizer.model_input_names),
            backend.normalizer,
            backend.pre_tokenizer,
            repr(backend.model),
            repr(backend.post_processor),
        )

    stock_steps = steps(cls())

    def fast_call(self, text=None, *args, **kw):
        if (
            args
            or set(kw) != {"return_tensors", "padding"}
            or kw["return_tensors"] != "pt"
            or kw["padding"] is not True
            or not isinstance(text, list)
            or len(text) != 1
            or not isinstance(text[0], str)
            or not text[0].isascii()
            or steps(self) != stock_steps
        ):
            COUNTERS["tok_fallback"] += 1
            return stock_call(self, text, *args, **kw)
        s = text[0]
        ids = table[np.frombuffer(s.encode("ascii"), dtype=np.uint8)] if s else np.empty(0, dtype=np.int64)
        if ids.size and (ids < 0).any():
            COUNTERS["tok_fallback"] += 1
            return stock_call(self, text, *args, **kw)
        out = np.empty(ids.size + 2, dtype=np.int64)
        out[0] = self.cls_token_id
        out[1:-1] = ids
        out[-1] = self.eos_token_id
        t = torch.as_tensor(out).unsqueeze(0)
        COUNTERS["tok_fast"] += 1
        return BatchEncoding(
            {"input_ids": t, "attention_mask": torch.ones_like(t)},
            encoding=_Encodings(functools.partial(stock_call, self, list(text), **kw)),
            n_sequences=1,
        )

    cls.__call__ = fast_call
    COUNTERS["tok_patched"] += 1
    _state["tok"] = rec
    return rec
