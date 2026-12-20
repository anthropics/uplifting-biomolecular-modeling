"""Featurize the next item in a helper process during the current item's forward pass.

The helper is forked before the model is built and featurizes from the parent's RNG state. Item 0 is
featurized in both processes and compared, and any difference turns prefetching off.
"""

from __future__ import annotations

import hashlib
import pickle
import contextlib
import ctypes
import os
import random
import sys
import time
import traceback
import weakref
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import sidecar as _sc
from .scripts import COMMAND, holds_a_scripts_code, warn_once

NAME = "prefetch"
ENGINE_MODULE = "rf3.inference_engines.rf3"
ENGINE_CLASS = "RF3InferenceEngine"
CONSTRUCT = "_construct_pipeline"  # Sets `self.pipeline`. The helper is forked right after it.
TEMPL_MODULE, TEMPL_FUNCTION = "rf3.utils.inference", "apply_template_selection"
PREFIX = "[rosettafold3-opt]"
FIRST_TIMEOUT_S = 1800.0  # Timeout for the helper's reply on one item.

STATE: Dict[str, Any] = {
    "armed": False,
    "installed": False,
    "on": False,
    "reason": None,
    "off_reason": None,
    "conflict": None,
    "n_gpu": 1,
    "helper_pid": None,
    "forked_before_cuda": None,
    "threads_at_fork": None,
    "nice": _sc.NICE,
    "first_input": None,
    "first_input_path": None,
    "split": None,
    "trace_top": None,
    "trace_rng": None,
}
CENSUS: Counter = Counter()
ITEMS: List[dict] = []
_ORIG: Dict[str, Any] = {}
_PROXIES: List["Proxy"] = []


class PrefetchRefused(RuntimeError):
    """Raised when upstream has changed and prefetching cannot be installed."""


def _torch():
    t = sys.modules.get("torch")
    if t is not None:
        return t
    try:
        import torch

        return torch
    except Exception:  # noqa: BLE001
        return None


def rng_get() -> tuple:
    """Return the states of the CPU generators that featurization can draw from."""
    import numpy as np

    t = _torch()
    return (random.getstate(), np.random.get_state(), t.random.get_rng_state() if t is not None else None)


def rng_set(s: tuple) -> None:
    import numpy as np

    random.setstate(s[0])
    np.random.set_state(s[1])
    t = _torch()
    if t is not None and s[2] is not None:
        t.random.set_rng_state(s[2])


def rng_eq(a: tuple, b: tuple) -> bool:
    return all(rng_eq_parts(a, b))


def rng_digest(s: tuple) -> str:
    import numpy as np

    h = hashlib.sha256()
    h.update(pickle.dumps(s[0], protocol=4))
    h.update(str(s[1][0]).encode())
    h.update(np.asarray(s[1][1]).tobytes())
    h.update(repr(tuple(s[1][2:])).encode())
    if s[2] is not None:
        h.update(bytes(s[2].numpy().tobytes()))
    return h.hexdigest()[:10]


GENS = ("py", "np", "torch")


def rng_eq_parts(a: tuple, b: tuple) -> Tuple[bool, bool, bool]:
    """Compare two `rng_get()` states generator by generator."""
    import numpy as np

    try:
        py = a[0] == b[0]
    except Exception:  # noqa: BLE001
        py = False
    try:
        na, nb = a[1], b[1]
        npq = bool(
            na[0] == nb[0] and np.array_equal(np.asarray(na[1]), np.asarray(nb[1])) and tuple(na[2:]) == tuple(nb[2:])
        )
    except Exception:  # noqa: BLE001
        npq = False
    if (a[2] is None) or (b[2] is None):
        tq = (a[2] is None) and (b[2] is None)
    else:
        try:
            tq = bool(_torch().equal(a[2], b[2]))
        except Exception:  # noqa: BLE001
            tq = False
    return (py, npq, tq)


def rng_used(pre: tuple, post: tuple) -> Tuple[bool, bool, bool]:
    """Return which generators advanced between two `rng_get()` states."""
    return tuple(not e for e in rng_eq_parts(pre, post))


def rng_merge(base: tuple, other: tuple, mask: Tuple[bool, bool, bool]) -> tuple:
    """Take `other`'s state for the generators in `mask` and `base`'s for the rest."""
    return tuple(other[i] if mask[i] else base[i] for i in range(3))


def used_word(mask) -> str:
    return "+".join(g for g, m in zip(GENS, mask) if m) or "-"


def rng_digest3(s: tuple) -> str:
    """Return short per-generator hashes of an RNG state for logging."""
    import numpy as np

    hp = hashlib.sha256(pickle.dumps(s[0], protocol=4)).hexdigest()[:6]
    hn = hashlib.sha256(
        str(s[1][0]).encode() + np.asarray(s[1][1]).tobytes() + repr(tuple(s[1][2:])).encode()
    ).hexdigest()[:6]
    ht = hashlib.sha256(bytes(s[2].numpy().tobytes())).hexdigest()[:6] if s[2] is not None else "-"
    return f"py:{hp}/np:{hn}/t:{ht}"


WORDS_LIMIT = 400_000


def torch_words_between(a, b, limit: int = WORDS_LIMIT) -> Optional[int]:
    """Return how many 32-bit random numbers advance torch CPU state `a` to `b`, or None."""
    t = _torch()
    if t is None or a is None or b is None:
        return None
    try:
        g = t.Generator()
        g.set_state(a)
        one = t.empty(1, dtype=t.int64)
        for w in range(int(limit) + 1):
            if t.equal(g.get_state(), b):
                return w
            # On the CPU generator, a range this small draws one 32-bit number per element.
            one.random_(0, 65536, generator=g)
    except Exception:  # noqa: BLE001
        return None
    return None


def torch_advance(words: int) -> None:
    """Advance torch's default CPU generator by `words` 32-bit random numbers."""
    t = _torch()
    if t is None or not words or words <= 0:
        return
    t.empty(int(words), dtype=t.int64).random_(0, 65536)


def compare(a, b, path: str = "") -> Optional[str]:
    """Return the path of the first difference between `a` and `b`, or None if identical."""
    import numpy as np

    torch = sys.modules.get("torch")
    if type(a) is not type(b):
        return f"{path}:type({type(a).__name__}!={type(b).__name__})"
    if torch is not None and isinstance(a, torch.Tensor):
        if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
            return f"{path}:tensor({a.dtype},{tuple(a.shape)}!={b.dtype},{tuple(b.shape)})"
        if a.stride() != b.stride():
            return f"{path}:stride({a.stride()}!={b.stride()})"
        if a.device.type != "cpu" or b.device.type != "cpu":
            return None if torch.equal(a.cpu(), b.cpu()) else f"{path}:values"
        ab = a.detach().contiguous().view(-1).view(torch.uint8) if a.numel() else a.detach().reshape(0)
        bb = b.detach().contiguous().view(-1).view(torch.uint8) if b.numel() else b.detach().reshape(0)
        return None if torch.equal(ab, bb) else f"{path}:bytes"
    if isinstance(a, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            return f"{path}:array({a.dtype},{a.shape}!={b.dtype},{b.shape})"
        if a.dtype == object:
            for i, (x, y) in enumerate(zip(a.ravel().tolist(), b.ravel().tolist())):
                d = compare(x, y, f"{path}[{i}]")
                if d:
                    return d
            return None
        return None if np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes() else f"{path}:bytes"
    if isinstance(a, dict):
        if list(a.keys()) != list(b.keys()):
            return f"{path}:keys({list(a.keys())}!={list(b.keys())})"
        for k in a:
            d = compare(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return f"{path}:len({len(a)}!={len(b)})"
        for i, (x, y) in enumerate(zip(a, b)):
            d = compare(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, (str, bytes, int, float, bool, type(None), complex)):
        if isinstance(a, float) and a != a and b != b:
            return None
        return None if a == b else f"{path}:value({a!r}!={b!r})"
    if isinstance(a, (set, frozenset)):
        return None if a == b else f"{path}:set"
    mod = type(a).__module__ or ""
    if mod.startswith("biotite") and hasattr(a, "get_annotation_categories"):
        ca, cb = sorted(a.get_annotation_categories()), sorted(b.get_annotation_categories())
        if ca != cb:
            return f"{path}:annotations({ca}!={cb})"
        for c in ca:
            d = compare(a.get_annotation(c), b.get_annotation(c), f"{path}.{c}")
            if d:
                return d
        d = compare(getattr(a, "coord", None), getattr(b, "coord", None), f"{path}.coord")
        if d:
            return d
        d = compare(getattr(a, "box", None), getattr(b, "box", None), f"{path}.box")
        if d:
            return d
        ba, bb2 = getattr(a, "bonds", None), getattr(b, "bonds", None)
        if (ba is None) != (bb2 is None):
            return f"{path}.bonds:presence"
        if ba is not None:
            d = compare(ba.as_array(), bb2.as_array(), f"{path}.bonds")
            if d:
                return d
        return None
    da, db = getattr(a, "__dict__", None), getattr(b, "__dict__", None)
    if isinstance(da, dict) and isinstance(db, dict) and da:
        return compare(da, db, f"{path}({type(a).__name__})")
    try:
        if a == b:
            return None
    except Exception:  # noqa: BLE001
        pass
    try:
        return (
            None if pickle.dumps(a, protocol=4) == pickle.dumps(b, protocol=4) else f"{path}:pickle({type(a).__name__})"
        )
    except Exception:  # noqa: BLE001
        return f"{path}:uncomparable({type(a).__name__})"


def payload_mib(obj) -> float:
    """Return the approximate tensor and array size of a pipeline output in MiB."""
    import numpy as np

    torch = sys.modules.get("torch")
    n = 0
    stack = [obj]
    seen = set()
    while stack:
        x = stack.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        if torch is not None and isinstance(x, torch.Tensor):
            n += x.numel() * x.element_size()
        elif isinstance(x, np.ndarray):
            n += x.nbytes
        elif isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, (list, tuple)):
            stack.extend(x)
        elif hasattr(x, "get_annotation_categories"):
            try:
                stack.extend(x.get_annotation(c) for c in x.get_annotation_categories())
                stack.append(getattr(x, "coord", None))
            except Exception:  # noqa: BLE001
                pass
    return n / 2**20


def _unwrap_templ_census() -> None:
    """Restore upstream `apply_template_selection` so template log lines are not printed twice."""
    m = sys.modules.get(TEMPL_MODULE)
    fn = getattr(m, TEMPL_FUNCTION, None) if m is not None else None
    if fn is not None and getattr(fn, "_rosettafold3_opt_gate", False) and getattr(fn, "__wrapped__", None) is not None:
        setattr(m, TEMPL_FUNCTION, fn.__wrapped__)


def transforms_of(pipeline) -> Optional[list]:
    """Return the transforms of an atomworks `Compose`, else None."""
    ts = getattr(pipeline, "transforms", None)
    try:
        return list(ts) if ts is not None and len(ts) > 0 else None
    except Exception:  # noqa: BLE001
        return None


def run_tail(pipeline, data, start: int):
    """Apply the transforms from `start` onward one at a time, as in Compose.forward."""
    for t in transforms_of(pipeline)[start:]:
        data = t(data)
    return data


def split_index(trace: list, gens_mask) -> Optional[int]:
    """Return the index of the first transform that advanced a generator in `gens_mask`, or None."""
    for idx, name, secs, used in trace:
        if any(u and g for u, g in zip(used, gens_mask)):
            return idx
    return None


SHADOW_MAX_T, SHADOW_MAX_D = 512, 16


def shadow_step(D: int, generator=None) -> None:
    """Draw the CPU random numbers of one diffusion step, as in
    foundry.utils.rotation_augmentation.get_random_augmentation.
    """
    t = _torch()
    if generator is None:
        t.rand((D,))
        t.rand((D,))
        t.rand((D,))
        t.normal(mean=0.0, std=1.0, size=(D, 1, 3))
    else:
        t.rand((D,), generator=generator)
        t.rand((D,), generator=generator)
        t.rand((D,), generator=generator)
        t.normal(mean=0.0, std=1.0, size=(D, 1, 3), generator=generator)


def shadow_learn(a, b, d_hint: Optional[int] = None) -> Optional[Tuple[int, int]]:
    """Find (T, D) such that T calls of `shadow_step(D)` advance torch state `a` to `b`."""
    t = _torch()
    if t is None or a is None or b is None:
        return None
    order = ([int(d_hint)] if d_hint else []) + [d for d in range(1, SHADOW_MAX_D + 1) if d != d_hint]
    try:
        g = t.Generator()
        for D in order:
            g.set_state(a)
            for T in range(1, SHADOW_MAX_T + 1):
                shadow_step(D, g)
                if t.equal(g.get_state(), b):
                    return (T, D)
    except Exception:  # noqa: BLE001
        return None
    return None


def shadow_apply(TD) -> None:
    """Advance torch's CPU generator as far as one item's forward pass does."""
    if TD:
        for _ in range(int(TD[0])):
            shadow_step(int(TD[1]))


FWD_GENS_DEFAULT = (False, False, True)  # RF3's forward draws from the torch CPU generator.


def _serve(rx, tx, pipeline, d_hint: Optional[int] = None) -> None:
    """Run the helper's message loop, featurizing one item ahead of the parent."""
    _unwrap_templ_census()
    ts = transforms_of(pipeline)
    S: Dict[str, Any] = {
        "order": [], "next": None, "spec": {}, "trace": None, "split": None, "nosplit": ts is None, "check": None,
        "fwd": FWD_GENS_DEFAULT, "p0": None,
        "shadow": None, "shadow_tries": 0, "shadow_word": "unlearnt", "after": None, "mid": None,
    }

    def featurize(pin, head: Optional[int] = None, traced: bool = False):
        """Run the pipeline, optionally stopping before transform `head` or tracing each transform."""
        pre = rng_get()
        t0 = time.perf_counter()
        try:
            if traced and ts is not None:
                trace = []
                data = pin
                for idx, t in enumerate(ts):
                    r0, q0 = rng_get(), time.perf_counter()
                    data = t(data)
                    trace.append((idx, type(t).__name__, round(time.perf_counter() - q0, 3), rng_used(r0, rng_get())))
                return ("ok", pre, rng_get(), data, time.perf_counter() - t0, None, trace)
            if head is not None:
                out = pipeline(pin, _stop_before=head)
                return ("head", pre, rng_get(), out, time.perf_counter() - t0, head, None)
            out = pipeline(pin)
            return ("ok", pre, rng_get(), out, time.perf_counter() - t0, None, None)
        except Exception:  # noqa: BLE001
            return ("error", pre, rng_get(), traceback.format_exc(), time.perf_counter() - t0, head, None)

    def head_now() -> Optional[int]:
        """Return the transform index the next prefetch stops before, or None for the full pipeline."""
        if S["shadow"] is not None:
            return None
        return None if (S["nosplit"] or S["split"] is None) else S["split"]

    def continue_as_parent(reply_kind, post) -> None:
        """Sync the RNG with the parent, then replay the forward pass's draws if known."""
        rng_set(post)
        if reply_kind == "head" and S["mid"] is not None:
            try:
                # Run the remaining transforms only to advance the RNG, and discard the output.
                run_tail(pipeline, S["mid"][0], S["mid"][1])
            except Exception:  # noqa: BLE001
                pass
        S["mid"] = None
        S["after"] = rng_get()
        if S["shadow"] is not None:
            shadow_apply(S["shadow"])

    def idle() -> bool:
        k = S["next"]
        if k is None or k >= len(S["order"]) or k in S["spec"]:
            return False
        try:
            pin = S["order"][k].to_pipeline_input()
        except Exception:  # noqa: BLE001
            S["spec"][k] = ("error", rng_get(), rng_get(), traceback.format_exc(), 0.0, None, None)
            S["next"] = None
            return True
        S["spec"][k] = featurize(pin, head=head_now())
        S["next"] = None  # Prefetch only one item ahead.
        return True

    def learn_shadow(pstate) -> None:
        """Infer how far the forward pass advances the torch CPU generator."""
        if S["shadow"] is not None or S["shadow_tries"] >= 2 or S["after"] is None or not S["fwd"][2]:
            return
        S["shadow_tries"] += 1
        t0 = time.perf_counter()
        td = shadow_learn(S["after"][2], pstate[2], d_hint)
        S["shadow_word"] = (
            f"{td[0]}x{td[1]}" if td else "not_found"
        ) + f"@try{S['shadow_tries']}:{time.perf_counter() - t0:.2f}s"
        if td:
            S["shadow"] = td

    def first(seq, pin, pstate):
        """Featurize item 0 for comparison, then start prefetching item 1."""
        S["p0"] = pstate
        rng_set(pstate)
        r = featurize(pin, traced=True)
        S["trace"] = r[6]
        if r[0] == "ok" and S["trace"] and not S["nosplit"]:
            S["split"] = split_index(S["trace"], S["fwd"])
        extra = {"trace": S["trace"], "split": S["split"], "n_transforms": len(ts) if ts else None}
        reply = (r[0], seq, r[3], r[2], r[4], False, False, used_word(rng_used(r[1], r[2])), extra)
        _sc.send(tx, reply)
        post_full = r[2]
        if r[0] == "ok" and head_now() is not None:
            try:
                rng_set(pstate)
                h = featurize(S["order"][seq].to_pipeline_input() if seq < len(S["order"]) else pin, head=S["split"])
                if h[0] == "head":
                    S["check"] = (h[3], h[2], rng_used(h[1], h[2]), S["split"])
            except Exception:  # noqa: BLE001
                S["check"] = None
        rng_set(post_full)  # Resume from the full run's RNG state, as the parent does.
        S["after"] = rng_get()
        S["next"] = seq + 1
        return None

    def handle(msg):
        kind = msg[0]
        if kind == "order":
            if msg[2] not in (None, os.path.realpath("/proc/self/cwd")):
                os.chdir(msg[2])
            S["order"] = list(msg[1])
            S["spec"].clear()
            S["next"] = None
            return None
        if kind == "nosplit":
            S["nosplit"] = True
            S["spec"].clear()
            return None
        if kind == "featurize":
            _, seq, pin, pstate, fwd = msg
            if S["trace"] is None and seq == 0 or S["p0"] is None:
                return first(seq, pin, pstate)
            acc = tuple(bool(a or b) for a, b in zip(S["fwd"], fwd)) if fwd is not None else S["fwd"]
            if acc != tuple(S["fwd"]):
                S["fwd"] = acc
                if S["trace"]:
                    new_split = split_index(S["trace"], S["fwd"])
                    if new_split != S["split"]:
                        S["split"] = new_split
                        S["spec"].clear()
            learn_shadow(pstate)
            r = S["spec"].pop(seq, None)
            for stale in [k for k in S["spec"] if k < seq]:
                del S["spec"][stale]
            valid = False
            if r is not None and (r[0] == "ok" or (r[0] == "head" and not S["nosplit"])):
                # The prefetched result is valid only if every generator it used started from the parent's state.
                used = rng_used(r[1], r[2])
                same = rng_eq_parts(r[1], pstate)
                valid = all(s or not u for s, u in zip(same, used))
            if r is not None and not valid and S["shadow"] is not None and r[0] == "ok":
                S["shadow"], S["shadow_word"] = None, S["shadow_word"] + f",miss@{seq}"
            extra = {"split": (r[5] if (r is not None and valid) else None), "check": None, "shadow": S["shadow_word"]}
            if S["check"] is not None:
                extra["check"] = S["check"]
                S["check"] = None
            if valid:
                # Use the helper's RNG state for generators it advanced and the parent's for the rest.
                post = rng_merge(pstate, r[2], used)
                reply = (r[0], seq, r[3], post, r[4], True, False, used_word(used), extra)
                S["mid"] = (r[3], r[5]) if r[0] == "head" else None
            else:
                respec = r is not None
                rng_set(pstate)
                rr = featurize(pin)
                post = rr[2]
                reply = (rr[0], seq, rr[3], post, rr[4], False, respec, used_word(rng_used(rr[1], rr[2])), extra)
                S["mid"] = None
            _sc.send(tx, reply)
            continue_as_parent(reply[0], post)
            S["next"] = seq + 1
            return None
        if kind == "speculate":
            S["next"] = int(msg[1])
            return None
        return ("error", -1, f"unknown message {kind!r}", None, 0.0, False, False, "-", {})

    _sc.serve_loop(rx, tx, handle, idle)


def _say(line: str) -> None:
    print(f"{PREFIX} PREFETCH {line}", file=sys.stderr, flush=True)


def _status(line: str, problem: bool = False) -> None:
    if problem or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _say(line)


def _record(rec: dict) -> None:
    ITEMS.append(rec)
    del ITEMS[:-64]


STEPS_ASIDE = {
    "cwd": "the working directory changed during the run",
    "changed": "your code changes or takes part in the data pipeline",
}


def _contents(pipeline) -> list:
    found, seen = [pipeline], set()
    for x in (x for x in found if id(x) not in seen):
        seen.add(id(x))
        if isinstance(x, (list, tuple, set, dict)):
            found += [*x, *x.values()] if isinstance(x, dict) else x
        elif type(x).__module__.startswith(("atomworks.", "rf3.")):
            found += getattr(x, "__dict__", {}).values()
        elif type(x).__module__.startswith("omegaconf.") and hasattr(type(x), "_value"):
            found.append(x._value())
    return found


def _checksum(array) -> Optional[int]:
    with contextlib.suppress(AttributeError, NotImplementedError, TypeError, ValueError, pickle.PicklingError):
        return hash(pickle.dumps(array))


def _checksums(objects: list, known: dict) -> dict:
    """Return a checksum for each array among `objects`, by id, computing those that `known` lacks."""
    return {
        id(x): known.get(id(x)) or _checksum(x)
        for x in (() if COMMAND else objects)
        if hasattr(type(x), "__array__") and hasattr(type(x), "__setitem__")
    }


def _fork(*args) -> _sc.Sidecar:
    # Pause OpenMP threads so the forked helper does not hang.
    with contextlib.suppress(AttributeError, OSError):
        if _torch().get_num_threads() > 1:
            ctypes.CDLL(_torch()._C.__file__).omp_pause_resource_all(1)
    car = _sc.Sidecar(NAME, _serve, args, nice=int(STATE.get("nice") or _sc.NICE)).start()
    STATE.update(
        on=True, helper_pid=car.pid, forked_before_cuda=car.forked_before_cuda, threads_at_fork=car.threads_at_fork
    )
    return car


class Proxy:
    """Proxy for `engine.pipeline` that returns the helper's prefetched features when possible."""

    def __init__(self, real, car: Optional[_sc.Sidecar], engine=None):
        self.real = real
        self.engine = engine and weakref.ref(engine)
        self._use(car)
        _PROXIES.append(self)
        if engine is not None and not COMMAND:
            _sc.when_done(engine, self._release)

    def _use(self, car: Optional[_sc.Sidecar]) -> None:
        self.car = car
        # The helper's working directory. Use /proc because os.getcwd() fails in a deleted directory.
        self.cwd = os.path.realpath("/proc/self/cwd")
        # Snapshot the pipeline to detect changes, since the helper keeps it as it is now.
        self.contents = _contents(self.real)
        self.checksums = _checksums(self.contents, {})
        self.changed = None in self.checksums.values()  # An array that can't be pickled counts as changed.
        self.busy = False  # Stays set after an interrupted request, which can leave the helper's pipes out of sync.
        self.order: Optional[list] = None
        self.seq = 0
        self.p0 = None
        self.out0 = None
        self.last_post = None
        self.fwd = (False, False, False)
        self.split_state = "unknown"

    def __getattr__(self, name):
        return getattr(self.real, name)

    def __setattr__(self, name, value):
        if name not in vars(self) and "real" in vars(self) and hasattr(self.real, name):
            setattr(self.real, name, value)
        else:
            vars(self)[name] = value

    def _has_user_code(self) -> bool:
        # Fall back if the pipeline is wrapped, since a wrapper may change the input.
        wrapped = self.engine and getattr(self.engine(), "pipeline", self) is not self
        return wrapped or holds_a_scripts_code(self.real)

    def _look(self) -> None:
        if not (COMMAND or self.changed):
            self.changed = self._has_user_code() or [*map(id, _contents(self.real))] != [*map(id, self.contents)]

    def _stop_helper(self) -> _sc.Sidecar:
        old, self.car = self.car, None
        old.proc.kill()
        old.wconn.close()
        old.stop()
        old.proc = None
        return old

    def _release(self, pid: int) -> None:
        """Stop the helper once the `RF3InferenceEngine` is closed or deleted, except in forked children."""
        if pid == os.getpid() and self in _PROXIES:
            _PROXIES.remove(self)
            if self.car:
                self._stop_helper()

    def _replace_helper(self) -> None:
        """Restart a desynchronized or stale helper."""
        old = self._stop_helper()
        with contextlib.suppress(OSError):
            self._use(_fork(*old.args))
            STATE["first_input"] = None

    def set_order(self, items: list) -> None:
        if len(items) > 1:
            self._look()
            self.changed |= _checksums(self.contents, {}) != self.checksums
            if self.car and (self.busy or self.changed) and not STATE["off_reason"] and not self._has_user_code():
                self._replace_helper()
        self.order = list(items)
        self.seq = 0
        if (
            self.car is not None
            and self.car.alive()
            and not STATE["off_reason"]
            and len(self.order) > 1
            and not self.busy
        ):
            try:
                self.busy = True
                cwd = None
                with contextlib.suppress(OSError):  # The directory may have been deleted.
                    self.cwd = cwd = os.getcwd()
                self.car.send(("order", self.order, cwd))
                self.busy = False
            except _sc.SidecarError as e:
                STATE["off_reason"] = f"helper_gone:{e}"

    def _parent(self, pipeline_input, reason: str, seq: int, ex):
        CENSUS[f"served:parent:{reason}"] += 1
        if reason in STEPS_ASIDE:
            warn_once(f"{STEPS_ASIDE[reason]}, so inputs are not prepared in the background. This is slower.")
        t0 = time.perf_counter()
        out = self.real(pipeline_input)
        dt = time.perf_counter() - t0
        _record(
            {"seq": seq, "item": ex, "source": f"parent:{reason}", "featurize_s": round(dt, 3), "wait_s": round(dt, 3)}
        )
        _status(
            f"item={ex} seq={seq}/{len(self.order or [])} source=parent:{reason} featurize_s={dt:.3f}",
            reason in ("no_helper", "helper_gone"),
        )
        return out

    def __call__(self, pipeline_input, *args, **kwargs):
        _held = self.engine and self.engine()  # Keep a strong reference so the helper stays alive.
        self._look()
        try:
            return self._featurize(pipeline_input, *args, **kwargs)
        finally:
            # Pipeline transforms cache values as they run, so take a new snapshot.
            self.contents = _contents(self.real)
            self.checksums = _checksums(self.contents, self.checksums)

    def _featurize(self, pipeline_input, *args, **kwargs):
        if args or kwargs:
            return self.real(pipeline_input, *args, **kwargs)
        seq = self.seq
        self.seq += 1
        ex = pipeline_input.get("example_id") if isinstance(pipeline_input, dict) else None
        CENSUS["items"] += 1
        n = len(self.order or [])
        if self.car is None or not self.car.alive() or STATE["off_reason"]:
            return self._parent(pipeline_input, (STATE["off_reason"] or "no_helper").split(":")[0], seq, ex)
        if self.order is None or seq >= n or getattr(self.order[seq], "example_id", None) != ex:
            return self._parent(pipeline_input, "order", seq, ex)
        if n <= 1:
            return self._parent(pipeline_input, "n_items=1", seq, ex)
        if os.path.realpath("/proc/self/cwd") != self.cwd:
            return self._parent(pipeline_input, "cwd", seq, ex)
        if self.changed:
            return self._parent(pipeline_input, "changed", seq, ex)
        if self.busy:
            return self._parent(pipeline_input, "interrupted", seq, ex)
        pstate, self.busy = rng_get(), True
        if STATE["first_input"] is None:  # Item 0 is featurized both here and by the helper, then compared.
            return self._first(pipeline_input, pstate, seq, ex, n)
        if self.last_post is not None:
            seen = rng_used(self.last_post, pstate)
            self.fwd = tuple(bool(a or b) for a, b in zip(self.fwd, seen))
        t0 = time.perf_counter()
        try:
            self.car.send(("featurize", seq, pipeline_input, pstate, self.fwd))
            reply, nbytes = self.car.recv(timeout=FIRST_TIMEOUT_S)
        except _sc.SidecarError as e:
            STATE["off_reason"] = f"helper_gone:{e}"
            _say(f"helper process unavailable, featurizing in the main process instead: {e}")
            return self._parent(pipeline_input, "helper_gone", seq, ex)
        wait, self.busy = time.perf_counter() - t0, False
        kind, rseq, payload, post, secs, speculated, respec, usedw, extra = reply
        if kind not in ("ok", "head") or rseq != seq:
            CENSUS["helper_errors"] += 1
            _say(
                f"item={ex} seq={seq}/{n} helper process failed, featurizing in the main process instead:\n"
                f"{payload if kind == 'error' else 'seq mismatch %r' % rseq}"
            )
            rng_set(pstate)
            return self._parent(pipeline_input, "helper_error", seq, ex)
        check_word = ""
        if extra.get("check") is not None and self.out0 is not None:
            check_word = " " + self._split_check(extra["check"])
        rng_set(post)  # Leave the RNG state where in-process featurization would have left it.
        tail_s = 0.0
        if kind == "head":
            q0 = time.perf_counter()
            try:
                out = run_tail(self.real, payload, int(extra["split"]))
            except Exception:  # noqa: BLE001
                CENSUS["helper_errors"] += 1
                _say(
                    f"item={ex} seq={seq}/{n} failed to complete the prefetched features, featurizing again in the "
                    "main process:\n"
                    f"{traceback.format_exc()}"
                )
                rng_set(pstate)
                return self._parent(pipeline_input, "tail_error", seq, ex)
            tail_s = time.perf_counter() - q0
            CENSUS["served:helper:head"] += 1
        else:
            out = payload
        self.last_post = rng_get()
        CENSUS["served:helper"] += 1
        CENSUS["speculated"] += int(bool(speculated))
        CENSUS["respec"] += int(bool(respec))
        CENSUS["rng_used:" + usedw] += 1
        CENSUS["shadow:" + str(extra.get("shadow")).split("@")[0]] += 1
        STATE["shadow"] = extra.get("shadow")
        rec = {
            "seq": seq,
            "item": ex,
            "source": "helper" + (":head" if kind == "head" else ""),
            "speculated": int(bool(speculated)),
            "respec": int(bool(respec)),
            "wait_s": round(wait, 3),
            "featurize_s": round(float(secs), 3),
            "tail_s": round(tail_s, 3),
            "recv_mib": round(nbytes / 2**20, 2),
            "rng_used": usedw,
            "fwd_gens": used_word(self.fwd),
            "rng": f"{rng_digest3(pstate)}->{rng_digest3(self.last_post)}",
        }
        _record(rec)
        _status(
            f"item={ex} seq={seq}/{n} source={rec['source']} speculated={rec['speculated']} respec={rec['respec']} "
            f"wait_s={wait:.3f} featurize_s={float(secs):.3f} tail_s={tail_s:.3f} recv_mib={rec['recv_mib']} "
            f"feats_mib={payload_mib(out):.1f} rng_used={usedw} fwd_gens={rec['fwd_gens']} split={self.split_state} "
            f"shadow={extra.get('shadow')}{check_word} rng={rec['rng']}",
            "DIFFERENT" in check_word,
        )
        return out

    def _split_check(self, check) -> str:
        """Check that splitting the pipeline between helper and parent reproduces item 0's features."""
        data_mid, post_head, used_head, split = check
        cur = rng_get()
        try:
            rng_set(rng_merge(self.p0, post_head, used_head))
            q0 = time.perf_counter()
            out = run_tail(self.real, data_mid, int(split))
            dt = time.perf_counter() - q0
            where = compare(self.out0, out, "output")
        except Exception as e:  # noqa: BLE001
            where, dt = f"tail_raised:{type(e).__name__}", 0.0
        finally:
            rng_set(cur)
        self.out0 = None
        ts = transforms_of(self.real) or []
        name = type(ts[int(split)]).__name__ if split is not None and int(split) < len(ts) else "?"
        if where is None:
            self.split_state = f"on:{split}/{len(ts)}:{name}"
            STATE["split"] = self.split_state
            CENSUS["split_check:same"] += 1
            return f"split_check=same check_tail_s={dt:.3f}"
        self.split_state = f"off:check_different"
        STATE["split"] = f"off:DIFFERENT:{where}"
        CENSUS["split_check:different"] += 1
        try:
            self.car.send(("nosplit",))
        except _sc.SidecarError:
            pass
        return f"split_check=DIFFERENT:{where} (the helper process will run the full pipeline from now on)"

    def _first(self, pipeline_input, pstate, seq, ex, n):
        t0 = time.perf_counter()
        sent = True
        try:
            self.car.send(("featurize", seq, pipeline_input, pstate, None))
        except _sc.SidecarError as e:
            sent = False
            STATE["off_reason"] = f"helper_gone:{e}"
        out = self.real(pipeline_input)
        mine = time.perf_counter() - t0
        post_parent = rng_get()
        if not sent:
            STATE["first_input"] = "not_compared"
            return self._parent_done(out, seq, ex, n, mine, "helper_gone")
        try:
            reply, nbytes = self.car.recv(timeout=FIRST_TIMEOUT_S)
        except _sc.SidecarError as e:
            STATE["off_reason"] = f"helper_gone:{e}"
            STATE["first_input"] = "not_compared"
            _say(
                "helper process became unavailable during the first input, featurizing in the "
                f"main process instead: {e}"
            )
            return self._parent_done(out, seq, ex, n, mine, "helper_gone")
        total, self.busy = time.perf_counter() - t0, False
        kind, rseq, hout, post, secs, speculated, respec, usedw, extra = reply
        if kind != "ok":
            STATE["off_reason"] = "first_input:helper_error"
            STATE["first_input"] = "helper_error"
            CENSUS["helper_errors"] += 1
            _say(f"first_input=HELPER_ERROR (prefetch disabled, featurizing all inputs in the main process):\n{hout}")
            return self._parent_done(out, seq, ex, n, mine, "first_input")
        where = compare(out, hout, "output")
        if where is None and not rng_eq(post, post_parent):
            where = f"rng_post({rng_digest3(post_parent)}!={rng_digest3(post)})"
        STATE["first_input"] = "same" if where is None else "DIFFERENT"
        STATE["first_input_path"] = where
        CENSUS["first_input:same" if where is None else "first_input:different"] += 1
        trace = extra.get("trace") or []
        split = extra.get("split")
        top = sorted(trace, key=lambda r: -r[2])[:6]
        STATE["trace_top"] = [(i, nm, s, used_word(u)) for i, nm, s, u in top]
        STATE["trace_rng"] = [(i, nm, used_word(u)) for i, nm, s, u in trace if any(u)]
        _status(
            f"first_input={'same' if where is None else 'DIFFERENT:' + where} item={ex} parent_s={mine:.3f} "
            f"helper_s={float(secs):.3f} total_s={total:.3f} recv_mib={nbytes / 2**20:.2f} "
            f"feats_mib={payload_mib(out):.1f} rng_used={usedw} rng={rng_digest3(pstate)}->{rng_digest3(post_parent)}",
            where is not None,
        )
        if trace:
            _status(
                f"pipeline transforms={extra.get('n_transforms')} split_before={split}"
                f"{(':' + trace[split][1]) if split is not None and split < len(trace) else ''} "
                f"top="
                + ",".join(f"{i}:{nm}:{s:.2f}s:{used_word(u)}" for i, nm, s, u in top)
                + " rng_transforms="
                + (",".join(f"{i}:{nm}:{used_word(u)}" for i, nm, s, u in trace if any(u)) or "-")
            )
        if where is not None:
            STATE["off_reason"] = f"first_input:{where}"
            return self._parent_done(out, seq, ex, n, mine, "first_input")
        self.p0, self.out0 = pstate, (out if split is not None else None)
        self.split_state = (
            "pending_check" if split is not None else "off:no_rng_transform" if trace else "off:not_a_compose"
        )
        self.last_post = post_parent
        CENSUS["served:parent:first"] += 1
        _record(
            {
                "seq": seq,
                "item": ex,
                "source": "parent:first",
                "featurize_s": round(mine, 3),
                "wait_s": round(total, 3),
                "helper_s": round(float(secs), 3),
                "first_input": STATE["first_input"],
                "split_before": split,
            }
        )
        return out

    def _parent_done(self, out, seq, ex, n, mine, reason):
        CENSUS[f"served:parent:{reason}"] += 1
        _record(
            {
                "seq": seq,
                "item": ex,
                "source": f"parent:{reason}",
                "featurize_s": round(mine, 3),
                "wait_s": round(mine, 3),
            }
        )
        _status(
            f"item={ex} seq={seq}/{n} source=parent:{reason} featurize_s={mine:.3f}",
            reason in ("no_helper", "helper_gone"),
        )
        return out


def tap_loader(base):
    """Return a `DataLoader` subclass that passes the item order to the proxies."""
    if getattr(base, "_rosettafold3_opt_prefetch", False):
        return base

    class PrefetchOrderLoader(base):  # type: ignore[misc, valid-type]
        _rosettafold3_opt_prefetch = True

        def __iter__(self):
            it = super().__iter__()
            items = list(it)
            specs = [x[0] if isinstance(x, (list, tuple)) and len(x) == 1 else x for x in items]
            for p in list(_PROXIES):
                # Hold a strong reference so the helper isn't stopped during `set_order`.
                engine = p.engine and p.engine()
                if engine is not None or p.engine is None:
                    p.set_order(specs)
            return iter(items)

    PrefetchOrderLoader.__name__ = "DataLoader"
    PrefetchOrderLoader.__qualname__ = "DataLoader"
    return PrefetchOrderLoader


def _wrap_construct(orig):
    def _construct_pipeline(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        try:
            start_helper(self)
        except Exception as e:  # noqa: BLE001
            STATE.update(
                {"on": False, "off_reason": f"start_failed:{type(e).__name__}", "reason": f"{type(e).__name__}: {e}"}
            )
            _say(
                f"failed to start the helper process ({type(e).__name__}: {e}), featurizing in the main process instead"
            )
        return out

    _construct_pipeline.__wrapped__ = orig
    _construct_pipeline.__name__ = "_construct_pipeline_prefetch"
    return _construct_pipeline


def start_helper(engine) -> Optional[_sc.Sidecar]:
    """Fork the featurizer and replace `engine.pipeline` with a proxy."""
    real = getattr(engine, "pipeline", None)
    if real is None or isinstance(real, Proxy):
        return None
    if int(STATE.get("n_gpu") or 1) > 1:
        STATE["off_reason"] = "n_gpu>1"
        engine.pipeline = Proxy(real, None)
        _status("not forked: n_gpu>1 (with several GPUs, the original code featurizes the inputs)")
        return None
    d_hint = (
        (getattr(engine, "transform_overrides", None) or {}).get("diffusion_batch_size")
        if isinstance(getattr(engine, "transform_overrides", None), dict)
        else None
    )
    try:
        car = _fork(real, d_hint)
    except Exception as e:  # noqa: BLE001
        STATE["off_reason"] = f"start_refused:{type(e).__name__}"
        engine.pipeline = Proxy(real, None)
        _say(f"not forked: start_refused ({type(e).__name__}: {e}). Featurizing in the main process instead.")
        return None
    engine.pipeline = Proxy(real, car, engine)
    _status(
        f"helper pid={car.pid} forked_before_cuda={car.forked_before_cuda} "
        f"threads_at_fork={car.threads_at_fork} nice={car.nice}"
    )
    return car


def enable(engine_module=None) -> dict:
    """Patch `RF3InferenceEngine._construct_pipeline` and `DataLoader`. Idempotent."""
    m = engine_module if engine_module is not None else __import__(ENGINE_MODULE, fromlist=["_"])
    cls = getattr(m, ENGINE_CLASS, None)
    base_loader = getattr(m, "DataLoader", None)
    missing = [
        w
        for w, ok in (
            (f"{ENGINE_CLASS}.{CONSTRUCT}", hasattr(cls, CONSTRUCT)),
            (f"{ENGINE_CLASS}.run", hasattr(cls, "run")),
            ("DataLoader", base_loader is not None),
        )
        if not ok
    ]
    if missing:
        STATE.update(
            {"installed": False, "on": False, "reason": "the installed RF3 code is missing: " + ",".join(missing)}
        )
        raise PrefetchRefused(STATE["reason"])
    cur = getattr(cls, CONSTRUCT)
    if getattr(cur, "__name__", "") != "_construct_pipeline_prefetch":
        _ORIG[CONSTRUCT] = cur
        setattr(cls, CONSTRUCT, _wrap_construct(cur))
        _sc.watch_closing(cls)
    if not getattr(base_loader, "_rosettafold3_opt_prefetch", False):
        _ORIG["DataLoader"] = base_loader
        m.DataLoader = tap_loader(base_loader)
    STATE.update({"installed": True, "reason": None})
    return describe()


def disable(engine_module=None) -> None:
    m = engine_module if engine_module is not None else sys.modules.get(ENGINE_MODULE)
    if m is None:
        return
    cls = getattr(m, ENGINE_CLASS, None)
    if CONSTRUCT in _ORIG and cls is not None:
        setattr(cls, CONSTRUCT, _ORIG.pop(CONSTRUCT))
    if "DataLoader" in _ORIG:
        m.DataLoader = _ORIG.pop("DataLoader")
    for p in list(_PROXIES):
        if p.car is not None:
            p.car.stop()
    _PROXIES.clear()
    STATE.update({"installed": False, "on": False})


CONFLICT_N_GPU = "not supported with n_gpu > 1, where inputs are featurized by the original code"


def decline(kind: str, why: str) -> dict:
    STATE.update(on=False, installed=False, conflict=kind, reason=why, off_reason=kind)
    return describe()


def arm(rep: dict, install_watch: Callable) -> dict:
    """Install prefetching once `rf3.inference_engines.rf3` is imported, if the mode enables it."""
    if NAME not in (rep.get("levers") or []) or STATE.get("armed"):
        return rep
    STATE["armed"] = True
    STATE["n_gpu"] = int(rep.get("n_gpu") or 1)
    if STATE["n_gpu"] > 1:  # Not supported in row-sharded multi-GPU runs.
        rep[NAME] = decline("n_gpu", CONFLICT_N_GPU)
        return rep

    def on_engine(module):
        try:
            rep[NAME] = enable(module)
        except PrefetchRefused as e:
            rep[NAME] = {"on": False, "installed": False, "reason": str(e), "census": None}
            return
        rep["levers_applied"] = list(dict.fromkeys(list(rep.get("levers_applied") or []) + [NAME]))

    if ENGINE_MODULE in sys.modules:
        on_engine(sys.modules[ENGINE_MODULE])
    else:
        install_watch(ENGINE_MODULE, on_engine, rep)
    return rep


def census() -> dict:
    c = dict(CENSUS)
    parent = {k[len("served:parent:") :]: v for k, v in c.items() if k.startswith("served:parent:")}
    return {
        "items": c.get("items", 0),
        "helper": c.get("served:helper", 0),
        "parent": parent,
        "speculated": c.get("speculated", 0),
        "respec": c.get("respec", 0),
        "helper_errors": c.get("helper_errors", 0),
        "first_input": STATE.get("first_input"),
        "first_input_path": STATE.get("first_input_path"),
        "by_key": c,
    }


def describe() -> dict:
    return {
        "on": bool(STATE["on"]),
        "installed": bool(STATE["installed"]),
        "reason": STATE["reason"],
        "off_reason": STATE["off_reason"],
        "conflict": STATE["conflict"],
        "helper_pid": STATE["helper_pid"],
        "forked_before_cuda": STATE["forked_before_cuda"],
        "threads_at_fork": STATE["threads_at_fork"],
        "nice": STATE["nice"],
        "rule": "next input featurized in a helper process while the current prediction runs",
        "census": census(),
        "items": list(ITEMS),
    }


def lever_tokens(desc: Optional[dict] = None) -> List[Tuple[str, Any]]:
    d = desc or describe()
    c = d.get("census") or census()
    out: List[Tuple[str, Any]] = [
        ("helper", c["helper"]),
        ("parent", sum(c["parent"].values())),
        ("speculated", c["speculated"]),
        ("respec", c["respec"]),
    ]
    if c["parent"]:
        out.append(("parent_by", "|".join(f"{k}:{v}" for k, v in sorted(c["parent"].items()))))
    if c.get("first_input"):
        out.append(("first_input", c["first_input"]))
    if d.get("forked_before_cuda") is not None:
        out.append(("forked_before_cuda", d["forked_before_cuda"]))
    return out
