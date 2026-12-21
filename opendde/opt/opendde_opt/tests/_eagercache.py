"""CPU substitute for `GraphCache` in unit tests.

As with CUDA graphs, replays run only on static copies of the inputs.
"""

from typing import Any, Dict


class EagerTestCache:
    def __init__(self, name, **kw):
        self.name, self.kw = name, kw
        self.stats_ = {"captures": 0, "replays": 0, "capture_s": 0.0, "verify_pass": 0, "failures": 0, "pool_bytes": 0}
        self._entries: Dict[Any, Any] = {}
        self.disabled_ = None

    def run(self, fn, *args):
        if self.disabled_ is not None:
            return fn(*args)
        key = tuple((tuple(a.shape), str(a.dtype)) for a in args)
        ent = self._entries.get(key)
        if ent is None:
            ref = fn(*args)
            static = [a.clone() for a in args]
            for _ in range(int(self.kw.get("warmup", 1))):
                fn(*static)
            out = fn(*static)
            if not (out.shape == ref.shape and bool((out == ref).all())):
                self.disabled_ = "hold"
                self.stats_["failures"] += 1
                return ref
            self._entries[key] = (static, fn, out)
            self.stats_["captures"] += 1
            self.stats_["verify_pass"] += 1
            return ref
        static, f0, _out = ent
        for s, a in zip(static, args):
            s.copy_(a)
        self.stats_["replays"] += 1
        out = f0(*static)
        self._entries[key] = (static, f0, out)
        return out.clone()

    def poison(self, key=None):
        """Fill the first static input with NaN and return whether NaN reaches the output."""
        import torch

        if not self._entries:
            return None
        static, f0, _ = next(iter(self._entries.values()))
        saved = [s.clone() for s in static]
        static[0].fill_(float("nan"))
        out = f0(*static)
        moved = bool(torch.isnan(out).any())
        for s, v in zip(static, saved):
            s.copy_(v)
        return moved

    def disable(self, reason):
        self.disabled_ = str(reason)

    @property
    def disabled(self):
        return self.disabled_

    def reset(self, reason="reset"):
        self._entries.clear()

    def stats(self):
        d = dict(self.stats_)
        d.update(disabled=self.disabled_, per_key=[], keys=len(self._entries))
        return d
