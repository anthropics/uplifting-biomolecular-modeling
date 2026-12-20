"""CUDA graph capture policies and a pool of capture sites sharing one memory budget."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from . import graphs as _graphs

Decision = Tuple[str, str, bool]  # ("capture" | "eager", reason, final)


class CapturePolicy:
    name = "policy"

    def k(self, key) -> Optional[int]:
        return 1

    def decide(self, key, sightings: int) -> Decision:
        k = self.k(key)
        if k is None:
            return "eager", f"{self.name}: no capture rule for key {self._short(key)}, running eagerly", True
        if sightings >= k:
            return "capture", f"{self.name}: call {sightings} >= K={k}", False
        return "eager", f"{self.name}: call {sightings} of K={k}", False

    def observe(self, key, *, capture_s: float, eager_s: Optional[float], replay_s: Optional[float]) -> None:  # noqa: D401
        """Receive the measured capture, eager and replay times for `key`, in seconds."""

    def describe(self) -> str:
        return self.name

    @staticmethod
    def _short(key) -> str:
        s = repr(key)
        return s if len(s) <= 80 else s[:77] + "..."


class FixedK(CapturePolicy):
    """Capture a key once it has been seen K times."""

    name = "fixed_k"

    def __init__(self, k: int = 2):
        self._k = max(1, int(k))

    def k(self, key) -> Optional[int]:
        return self._k

    def describe(self) -> str:
        return f"fixed_k(K={self._k})"


def break_even_k(
    capture_s: float, saving_s_per_call: float, minimum: int = 1, maximum: Optional[int] = None
) -> Optional[int]:
    """Return how many calls it takes for a capture to pay off."""
    if saving_s_per_call is None or saving_s_per_call <= 0:
        return maximum
    k = max(int(minimum), int(math.ceil(float(capture_s) / float(saving_s_per_call))))
    return min(k, maximum) if maximum is not None else k


class BreakEven(CapturePolicy):
    """Capture a key once it has been seen `ceil(capture_s / saving_s)` times."""

    name = "break_even"

    def __init__(
        self,
        capture_s: Optional[float] = None,
        saving_s: Optional[float] = None,
        *,
        per_key: Optional[Mapping] = None,
        auto: bool = False,
        probe_k: int = 2,
        minimum: int = 1,
        maximum: Optional[int] = None,
    ):
        self.capture_s = capture_s
        self.saving_s = saving_s
        self.per_key = dict(per_key or {})
        self.auto = bool(auto)
        self.probe_k = max(1, int(probe_k))
        self.minimum = max(1, int(minimum))
        self.maximum = maximum
        self.observed: Dict[Any, dict] = {}

    def k(self, key) -> Optional[int]:
        if key in self.per_key:
            c, s = self.per_key[key]
            return break_even_k(c, s, self.minimum, self.maximum)
        if self.capture_s is not None and self.saving_s is not None:
            return break_even_k(self.capture_s, self.saving_s, self.minimum, self.maximum)
        if self.auto:
            return self.probe_k
        return None

    def observe(self, key, *, capture_s, eager_s, replay_s):
        saving = (eager_s - replay_s) if (eager_s is not None and replay_s is not None) else None
        self.observed[key] = {
            "capture_s": capture_s,
            "eager_s": eager_s,
            "replay_s": replay_s,
            "saving_s": saving,
            "k": break_even_k(capture_s, saving, self.minimum, self.maximum) if saving is not None else None,
        }
        if self.auto:
            self.per_key[key] = (capture_s, saving if saving is not None else 0.0)
            if self.capture_s is None and saving is not None:
                self.capture_s, self.saving_s = capture_s, saving

    def describe(self) -> str:
        if self.capture_s is not None and self.saving_s is not None:
            return (
                f"break_even(K={break_even_k(self.capture_s, self.saving_s, self.minimum, self.maximum)} from "
                f"capture_s={self.capture_s:.4f} saving_s={self.saving_s:.6f})"
            )
        return f"break_even({'auto, unmeasured' if self.auto else 'per-key table of %d' % len(self.per_key)})"


class Table(CapturePolicy):
    """Look up K per key, running unlisted keys eagerly unless `default_k` is set."""

    name = "table"

    def __init__(self, k_by_key: Mapping, default_k: Optional[int] = None):
        self.k_by_key = dict(k_by_key)
        self.default_k = default_k

    def k(self, key) -> Optional[int]:
        v = self.k_by_key.get(key, self.default_k)
        return None if v is None else max(1, int(v))

    def describe(self) -> str:
        return f"table(rows={len(self.k_by_key)} default_k={self.default_k})"


class Planned(CapturePolicy):
    """Capture on a key's first call if its planned call count is at least K."""

    name = "planned"

    def __init__(self, counts_by_key: Mapping, pricing: Optional[CapturePolicy] = None, unplanned: str = "eager"):
        if unplanned not in ("eager", "pricing"):
            raise ValueError("unplanned must be 'eager' or 'pricing'")
        self.counts = dict(counts_by_key)
        self.pricing = pricing if pricing is not None else FixedK(2)
        self.unplanned = unplanned

    def k(self, key) -> Optional[int]:
        return self.pricing.k(key)

    def decide(self, key, sightings: int) -> Decision:
        if key not in self.counts:
            if self.unplanned == "eager":
                return "eager", f"planned: key {self._short(key)} is not in the job's plan", True
            return self.pricing.decide(key, sightings)
        k = self.pricing.k(key)
        n = int(self.counts[key])
        if k is None or n < k:
            return "eager", f"planned: n={n} < break-even K={k} for key {self._short(key)}", True
        return "capture", f"planned: n={n} >= K={k} at call {sightings}", False

    def observe(self, key, **kw):
        self.pricing.observe(key, **kw)

    def describe(self) -> str:
        return (
            f"planned(keys={len(self.counts)} distinct, items={sum(int(v) for v in self.counts.values())}, "
            f"pricing={self.pricing.describe()})"
        )


class Site:
    def __init__(self, cache: _graphs.GraphCache, bucket_fn: Optional[Callable] = None):
        self.cache = cache
        self.bucket_fn = bucket_fn
        self.bucketed_calls = 0

    @property
    def name(self) -> str:
        return self.cache.name

    def run(self, fn: Callable, *args, **kwargs):
        """Run `fn` through the cache, padding arguments first if the bucketing hook applies."""
        if self.bucket_fn is not None:
            b = self.bucket_fn(args, kwargs)
            if b is not None:
                padded_args, padded_kwargs, unpad = b
                self.bucketed_calls += 1
                return unpad(self.cache.run(fn, *padded_args, **padded_kwargs))
        return self.cache.run(fn, *args, **kwargs)

    __call__ = run

    def wrap(self, fn: Callable) -> Callable:
        def _wrapped(*args, **kwargs):
            return self.run(fn, *args, **kwargs)

        _wrapped.__wrapped__ = fn  # type: ignore[attr-defined]
        _wrapped.graph_site = self  # type: ignore[attr-defined]
        return _wrapped


class GraphPool:
    """Group capture sites that share one memory budget."""

    def __init__(self, tag: str, *, mem_budget_bytes=None, **defaults):
        self.tag = str(tag)
        self.ledger = _graphs.GraphByteBudget(mem_budget_bytes)
        self.defaults = dict(defaults)
        self.sites: Dict[str, Site] = {}
        self._site_overrides: Dict[str, dict] = {}
        self._generations: Dict[str, "OrderedDict[Any, Site]"] = {}
        self._gen_serial: Dict[str, list] = {}
        self._tombs: Dict[str, dict] = {}  # family -> summed counters of evicted generations
        self.generation_evictions = 0
        self.jobs = 0

    def site(self, name: str, *, bucket_fn: Optional[Callable] = None, **overrides) -> Site:
        """Return the site called `name`, creating it on first request."""
        if name in self.sites:
            prev = self._site_overrides.get(name)
            if overrides and prev is not None and prev != overrides:
                raise ValueError(
                    f"site {name!r} already exists with different settings: {prev} (requested {overrides})"
                )
            return self.sites[name]
        kw = dict(self.defaults)
        kw.update(overrides)
        kw.pop("mem_budget_bytes", None)
        cache = _graphs.GraphCache(name, ledger=self.ledger, **kw)
        s = Site(cache, bucket_fn=bucket_fn)
        self.sites[name] = s
        self._site_overrides[name] = dict(overrides)
        return s

    def generation(self, name: str, gen_key, *, max_generations: int = 2, **overrides) -> Site:
        """Return the site for `gen_key`, keeping at most `max_generations` sites per `name`."""
        fam = self._generations.setdefault(name, OrderedDict())
        if gen_key in fam:
            fam.move_to_end(gen_key)
            return fam[gen_key]
        while len(fam) >= max(1, int(max_generations)):
            old_key, old_site = fam.popitem(last=False)
            self._entomb(name, old_site)
            old_site.cache.reset("generation_evicted")
            self.sites.pop(old_site.name, None)
            self.generation_evictions += 1
        kw = dict(self.defaults)
        kw.update(overrides)
        kw.pop("mem_budget_bytes", None)
        kw.setdefault("pool", "generation")
        kw.setdefault("on_full", "reset")
        site_name = f"{name}[{len(self._gen_serial.setdefault(name, []))}]"
        self._gen_serial[name].append(gen_key)
        cache = _graphs.GraphCache(site_name, ledger=self.ledger, **kw)
        s = Site(cache)
        fam[gen_key] = s
        self.sites[site_name] = s
        return s

    _SUMMED = (
        ("calls", "captures", "replays", "failures", "evictions", "items", "verify_pass", "verified_replays")
        + tuple("eager_" + k for k in _graphs.EAGER_KINDS)
        + tuple("refused_" + k for k in _graphs.REFUSED_KINDS)
    )

    def _entomb(self, family: str, site: "Site") -> None:
        tomb = self._tombs.setdefault(family, {"generations": 0, "partials": [], "capture_s": 0.0})
        st = site.cache.stats_
        for k in self._SUMMED:
            tomb[k] = tomb.get(k, 0) + int(st.get(k, 0))
        tomb["capture_s"] += float(st.get("capture_s", 0.0))
        tomb["generations"] += 1
        p = site.cache.partial()
        if p:
            tomb["partials"].append(f"{site.name}: {p}")

    def family_fields(self, family: str) -> List[tuple]:
        """Return report fields summed over resident and evicted generations."""
        fam = self._generations.get(family, OrderedDict())
        tomb = self._tombs.get(family, {})
        tot: Dict[str, Any] = {k: int(tomb.get(k, 0)) for k in self._SUMMED}
        capture_s = float(tomb.get("capture_s", 0.0))
        states, disabled = [], []
        for site in fam.values():
            st = site.cache.stats_
            for k in self._SUMMED:
                tot[k] += int(st.get(k, 0))
            capture_s += float(st.get("capture_s", 0.0))
            states.append(site.cache.state())
            if site.cache._disabled is not None:
                disabled.append(f"{site.name}: {site.cache._disabled}")
        partials = list(tomb.get("partials", [])) + [
            f"{s_.name}: {s_.cache.partial()}" for s_ in fam.values() if s_.cache.partial()
        ]
        graphs_state = (
            "active"
            if "active" in states
            else (
                "captured"
                if "captured" in states
                else ("eager" if "eager" in states else ("disabled" if disabled else "idle"))
            )
        )
        head = [("name", family), ("state", "skipped" if (disabled and len(disabled) == len(fam)) else "on")]
        if partials:
            head.append(("reason", partials[0]))
        return head + [
            ("impl", "cuda_graphs"),
            ("origin", "core"),
            ("graphs", graphs_state),
            ("generations_resident", len(fam)),
            ("generations_evicted", int(tomb.get("generations", 0))),
            ("captures", tot["captures"]),
            ("replays", tot["replays"]),
            ("eager", {k[6:]: tot[k] for k in tot if k.startswith("eager_") and tot[k]}),
            ("refused", {k[8:]: tot[k] for k in tot if k.startswith("refused_") and tot[k]}),
            ("failures", tot["failures"]),
            ("items", tot["items"]),
            ("partials", len(partials)),
            ("capture_s", round(capture_s, 3)),
        ]

    def family_line(self, family: str, tag: Optional[str] = None, name: Optional[str] = None) -> str:
        fields = self.family_fields(family)
        if name:
            fields[0] = ("name", name)
        return f"{_graphs.report.prefix(tag or self.tag)} LEVER {_graphs.report.kv(*fields)}"

    def new_item(self) -> None:
        for s in self.sites.values():
            s.cache.new_item()

    def new_job(self) -> None:
        """Reset every site so that graphs do not outlive the job."""
        self.jobs += 1
        for s in self.sites.values():
            if s.cache.stats_["captures"] or s.cache._entries or s.cache._eager_keys or s.cache._sightings:
                s.cache.reset("job")

    def reset(self, reason: str) -> None:
        for s in self.sites.values():
            s.cache.reset(reason)

    def disable(self, reason: str) -> None:
        for s in self.sites.values():
            s.cache.disable(reason)

    def stats(self) -> dict:
        return {
            "tag": self.tag,
            "jobs": self.jobs,
            "generation_evictions": self.generation_evictions,
            "families": {f: dict(self.family_fields(f)) for f in sorted(set(self._generations) | set(self._tombs))},
            "ledger_bytes": self.ledger.bytes_total,
            "budget_bytes": self.ledger.budget() if self.ledger.measuring else None,
            "sites": {
                n: dict(
                    s.cache.stats(),
                    bucketed_calls=s.bucketed_calls,
                    policy=(s.cache.policy.describe() if getattr(s.cache, "policy", None) is not None else None),
                )
                for n, s in self.sites.items()
            },
        }

    def evidence_lines(self, tag: Optional[str] = None, names: Optional[Mapping[str, str]] = None) -> List[str]:
        """Format the counters of all sites as log lines."""
        gen_site_names = {s_.name for fam in self._generations.values() for s_ in fam.values()}
        lines = [
            s.cache.evidence_line(tag or self.tag, (names or {}).get(n))
            + (f" bucketed={s.bucketed_calls}" if s.bucket_fn is not None else "")
            for n, s in self.sites.items()
            if n not in gen_site_names
        ]
        lines += [
            self.family_line(f, tag, (names or {}).get(f)) for f in sorted(set(self._generations) | set(self._tombs))
        ]
        return lines

    def partial(self) -> Optional[str]:
        """Return the first problem reported by any site, including evicted ones."""
        for n, s in self.sites.items():
            p = s.cache.partial()
            if p:
                return f"{n}: {p}"
        for fam, tomb in self._tombs.items():
            if tomb.get("partials"):
                return f"{fam} (evicted generation) {tomb['partials'][0]}"
        return None
