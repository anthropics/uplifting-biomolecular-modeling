"""GraphedDenoiseLoop subclass that falls back to eager steps if the poison self-test fails.

A signature whose step output is non-finite before poisoning, as can happen with fp16, runs the
eager step body. So does every signature after a failed self-test. A poisoned replay with a NaN
distance is treated as d = inf, the per-class probe's own rule.
"""

from __future__ import annotations

import importlib
import math
import sys
from typing import Any, Dict, Optional

PREFIX = "[protenix-opt]"
UNIT_PREFIX = "[infopt_graphs]"  # The step-aside line keeps the vendored unit's prefix, verbatim.
GRAPHED_MODULE = "infopt_graphs.protenix.graphed"
PACKAGE_MODULE = "infopt_graphs.protenix"
ASIDE_NONFINITE = "nonfinite_probe"
ASIDE_MISMATCH = "poison_mismatch"
MARK = "_protenix_opt_poison_aside"
CLASS_NAME = "PoisonAsideDenoiseLoop"
_CLASSES: Dict[int, type] = {}
_STATE: Dict[str, Any] = {"installed": None, "error": None, "graphed_file": None}


class _Verdict(Exception):
    """Raised to exit the base `_capture` on a `nonfinite` or `failed` self-test result."""

    def __init__(self, ent, rec):
        Exception.__init__(self, rec.get("verdict"))
        self.ent, self.rec = ent, rec


def loop_class(graphed) -> type:
    """Return the fallback subclass of `graphed.GraphedDenoiseLoop`."""
    base = graphed.GraphedDenoiseLoop
    if getattr(base, MARK, False):
        return base
    cls = _CLASSES.get(id(base))
    if cls is not None and cls.__mro__[1] is base:
        return cls
    torch = graphed.torch
    _sp = graphed._sp

    class PoisonAsideDenoiseLoop(base):
        ASIDE_NONFINITE = ASIDE_NONFINITE
        ASIDE_MISMATCH = ASIDE_MISMATCH

        def __init__(self, *args, **kwargs):
            base.__init__(self, *args, **kwargs)
            self._arm_aside()

        def _arm_aside(self) -> None:
            st = self.__dict__.get("stats")
            if isinstance(st, dict):
                st.setdefault("aside", {})
            self.__dict__.setdefault("_poison_failed", False)
            self.__dict__.setdefault("_probe", None)

        @property
        def disable_capture(self) -> bool:
            """Return True if capture is switched off or this signature must fall back."""
            if self.__dict__.get("_capture_switch_off", False):
                return True
            p = self.__dict__.get("_probe")
            if not p or not self.__dict__.get("poison_check", True):
                return False
            if p["pre"] is None:
                st = p["st"]
                if st is not None and not self._finite(st["x_l"]):
                    p["pre"] = (ASIDE_NONFINITE, "warmup", "x_l non-finite after the eager warm-up step")
                elif self.__dict__.get("_poison_failed", False):
                    p["pre"] = (
                        ASIDE_MISMATCH,
                        "earlier_verdict",
                        "the CUDA graph for an earlier input shape failed its self-test in this process",
                    )
                else:
                    p["pre"] = False
            return bool(p["pre"])

        @disable_capture.setter
        def disable_capture(self, value) -> None:
            self.__dict__["_capture_switch_off"] = bool(value)

        def _step_body(self, denoise_net, st, *args, **kwargs):
            """Record the warm-up's static-buffer dict, then run the vendored step body."""
            p = self.__dict__.get("_probe")
            if p is not None and p["st"] is None:
                p["st"] = st
            return base._step_body(denoise_net, st, *args, **kwargs)

        @staticmethod
        def _finite(t) -> bool:
            return bool(torch.isfinite(t).all().item())

        def _poison_decided(self) -> bool:
            return any(r.get("reads_static_buffers") is not None for r in self.stats["poison"])

        def _aside_token(self) -> str:
            self._arm_aside()
            return ",".join(f"{k}:{int(v)}" for k, v in self.stats["aside"].items() if v)

        def _verdict_reached(self, ent, rec):
            p = self.__dict__.get("_probe")
            if p is not None:
                p["verdict"] = rec
                if rec.get("verdict") in ("nonfinite", "failed"):
                    raise _Verdict(ent, rec)
            return rec

        def _reference_finite(self, ent) -> bool:
            st = ent["st"]
            g = ent["graph"]
            x_snap = st["x_l"].clone()
            torch.cuda.synchronize()
            g.replay()
            torch.cuda.synchronize()
            finite = self._finite(st["x_l"])
            st["x_l"].copy_(x_snap)
            torch.cuda.synchronize()
            return finite

        def _poison_test(self, ent, N_atom):
            self._arm_aside()
            if not self._reference_finite(ent):
                rec = {
                    "N_atom": N_atom,
                    "verdict": "nonfinite",
                    "reads_static_buffers": None,
                    "why": "the reference replay produced non-finite output, so the CUDA graph self-test cannot run",
                }
                self.stats["poison"].append(rec)
                ent["poison"] = rec
                return self._verdict_reached(ent, rec)
            try:
                rec = base._poison_test(self, ent, N_atom)
            except RuntimeError as ex:
                if not str(ex).startswith("biascache poison test FAILED"):
                    raise
                rec = ent["poison"]  # The vendored probe stores its record before raising.
                d_ab, d_ac = rec.get("poisoned_vs_normal_max"), rec.get("normal_vs_normal_max")
                if isinstance(d_ab, float) and math.isnan(d_ab):
                    d_ab = float("inf")
                    if self.prep.poison_once:  # Apply the vendored criteria, restated on d = inf.
                        reads = bool(d_ab >= _sp.POISON_MIN_RATIO * max(d_ac, 1e-6) and d_ab >= _sp.POISON_MIN_ABS)
                    else:
                        reads = bool(d_ab > 100.0 * max(d_ac, 1e-6) and d_ab > 0.05)
                    rec["poisoned_vs_normal_max"] = d_ab
                    rec["reads_static_buffers"] = reads
            if rec.get("poisoned_vs_normal_max") == float("inf"):
                rec["poisoned_vs_normal_max"] = "nonfinite"
            rec["verdict"] = "ok" if rec.get("reads_static_buffers") else "failed"
            if not rec.get("reads_static_buffers"):
                _sp.POISON_STATUS.update(ran=True, failed=True)
            return self._verdict_reached(ent, rec)

        def _poison_classes_count(self, ent) -> int:
            kinds = set()

            def add(name, t):
                if isinstance(t, torch.Tensor) and t.is_floating_point() and t.numel():
                    kinds.add(_sp.poison_class_key(name))

            for k, v in (ent.get("st") or {}).items():
                if k != "x_l":
                    add("st." + k, v)
            for k, v in (ent.get("cond") or {}).items():
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        add("cond." + k + "." + kk, vv)
                else:
                    add("cond." + k, v)
            bc = self.__dict__.get("biascache")
            if bc is not None and getattr(bc, "cur", None):
                for name, slot in (bc.cur.get("slots") or {}).items():
                    add("hoist." + str(name), getattr(slot, "buf", None))
            return len(kinds)

        def _poison_test_classes(self, ent, N_atom):
            self._arm_aside()
            if not self._reference_finite(ent):
                rec = {
                    "N_atom": N_atom,
                    "mode": "per-class NaN, then magnitude",
                    "classes": self._poison_classes_count(ent),
                    "verdict": "nonfinite",
                    "reads_static_buffers": None,
                    "why": (
                        "the reference replay produced non-finite output, so the CUDA graph self-test for each "
                        "kind of buffer cannot run"
                    ),
                }
                self.stats["poison"].append(rec)
                ent["poison_classes"] = rec
                return self._verdict_reached(ent, rec)
            try:
                rec = base._poison_test_classes(self, ent, N_atom)
            except RuntimeError as ex:
                if not str(ex).startswith("poison test FAILED"):
                    raise
                rec = ent["poison_classes"]
            rec["verdict"] = "ok" if rec.get("reads_static_buffers") else "failed"
            return self._verdict_reached(ent, rec)

        def _step_aside(self, ent, key, reason: str, N_atom, *, stage: str, detail: str = ""):
            """Drop any captured graph and run this signature with the eager step body."""
            self._arm_aside()
            had_graph = ent.get("graph") is not None
            ent["graph"] = None
            if had_graph and self.pool_mode != "private":
                graphed.POOLS.release(self.family)
            self._prep_chain = None
            self.stats["aside"][reason] = int(self.stats["aside"].get(reason, 0)) + 1
            ent["aside"] = reason
            ent["unsupported"] = (
                f"aside={reason} ({stage}): sampling for this input shape runs without a CUDA graph"
                + (f" — {detail}" if detail else "")
            )
            self.entries[key] = ent
            if key not in self.order:
                self.order.append(key)
            n_tok = key[4] if isinstance(key, tuple) and len(key) > 4 else None
            self.stats["events"].append(
                {
                    "event": "sampler_aside",
                    "reason": reason,
                    "stage": stage,
                    "N_atom": N_atom,
                    "N_token": n_tok,
                    "detail": str(detail)[:300],
                }
            )
            if reason == ASIDE_NONFINITE:
                why = (
                    "the sampler output is non-finite for this input, as it is in the original Protenix, so a CUDA "
                    "graph cannot be verified and sampling for this input shape runs without one"
                )
            else:
                why = (
                    "poison test FAILED: the captured CUDA graph does not read the current static buffers and was "
                    "discarded. The run is marked poison=failed and sampling runs without a CUDA graph for this "
                    "input shape and all later ones in this process"
                )
            print(
                f"{UNIT_PREFIX} SAMPLER route=eager reason={reason} stage={stage} N_token={n_tok} N_atom={N_atom} "
                f"aside={self._aside_token()} ({why})" + (f" [{str(detail)[:400]}]" if detail else ""),
                file=sys.stderr,
                flush=True,
            )
            return ent

        def _capture(self, key, denoise_net, cond, x0, dtype, batch_shape, chunk_n_sample, N_atom, *rest, **kwargs):
            self._arm_aside()
            probe: Dict[str, Any] = {"st": None, "pre": None, "verdict": None}
            parked: Optional[list] = None
            # Temporarily hide inconclusive results so the base class runs its self-test again.
            if self.stats["poison"] and not self._poison_decided():
                parked, self.stats["poison"] = self.stats["poison"], []
            self._probe = probe
            try:
                try:
                    ent = base._capture(
                        self, key, denoise_net, cond, x0, dtype, batch_shape, chunk_n_sample, N_atom, *rest, **kwargs
                    )
                except _Verdict as sig:
                    torch.cuda.synchronize()
                    rec = sig.rec
                    if rec.get("verdict") == "failed":
                        self._poison_failed = True
                        return self._step_aside(
                            sig.ent,
                            key,
                            ASIDE_MISMATCH,
                            N_atom,
                            stage="selftest",
                            detail=str({k: v for k, v in rec.items() if k != "why"})[:400],
                        )
                    return self._step_aside(
                        sig.ent, key, ASIDE_NONFINITE, N_atom, stage="selftest", detail=str(rec.get("why") or "")
                    )
            finally:
                self._probe = None
                if parked is not None:
                    self.stats["poison"] = parked + self.stats["poison"]
            pre = probe["pre"]
            if pre:
                reason, stage, detail = pre
                events = self.stats["events"]
                if events and events[-1].get("event") == "sampler_capture_disabled":
                    events.pop()  # Replace the capture-disabled event with the fallback's own event.
                return self._step_aside(ent, key, reason, N_atom, stage=stage, detail=detail)
            return ent

        def summary(self):
            out = base.summary(self)
            self._arm_aside()
            out["aside"] = {k: int(v) for k, v in self.stats["aside"].items() if v}
            return out

    PoisonAsideDenoiseLoop.__name__ = CLASS_NAME
    PoisonAsideDenoiseLoop.__qualname__ = CLASS_NAME
    setattr(PoisonAsideDenoiseLoop, MARK, True)
    _CLASSES[id(base)] = PoisonAsideDenoiseLoop
    return PoisonAsideDenoiseLoop


def bind(graphed) -> type:
    cls = loop_class(graphed)
    graphed.GraphedDenoiseLoop = cls
    pkg = sys.modules.get(PACKAGE_MODULE)
    if pkg is not None and hasattr(pkg, "GraphedDenoiseLoop"):
        pkg.GraphedDenoiseLoop = cls
    return cls


def install(graphed=None) -> str:
    """Replace `GraphedDenoiseLoop` with the fallback subclass, logging errors instead of raising."""
    try:
        mod = graphed if graphed is not None else importlib.import_module(GRAPHED_MODULE)
        cls = bind(mod)
        _STATE.update(installed=True, error=None, graphed_file=getattr(mod, "__file__", None))
        return f"armed({cls.__name__} over {getattr(mod, '__file__', '?')})"
    except Exception as e:  # noqa: BLE001
        _STATE.update(installed=False, error=repr(e)[:300])
        print(f"{PREFIX} SAMPLER_ASIDE:unavailable({e!r})"[:400], file=sys.stderr, flush=True)
        return f"unavailable({e!r})"[:300]


def state() -> Dict[str, Any]:
    return dict(_STATE)
