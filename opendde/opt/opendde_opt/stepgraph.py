"""Capture the diffusion denoiser step in a CUDA graph and replay it within each sampler call.

PyTorch 2.7's deterministic `scatter_add_` on CUDA is not capturable, so the graphed step sums atoms
into tokens with `segment_sum`, in fp32 and in ascending atom position, and casts once at the end.
That is the stable-sort order torch's kernel uses and the arithmetic it performs.
"""

from __future__ import annotations

import json
import re
import os
import sys
import time
from typing import Any, Callable, Dict, Optional

TAG = "opendde-opt"
LEVER = "stepgraph"
TARGET = "opendde.model.opendde"  # Module where the model looks up `sample_diffusion` at call time.
ATTR = "sample_diffusion"
DM_MODULE, DM_CLASS = "opendde.model.modules.diffusion", "DiffusionModule"
# Upstream's `scatter_mean` looks up this function as a module global to sum atoms into tokens.
SCATTER_MODULE, SCATTER_ATTR = "opendde.utils.scatter_utils", "scatter_sum"
GATE_MAX_ENV, GATE_MIN_ENV = "ODDE_STEPGRAPH_MAX_TOKENS", "ODDE_STEPGRAPH_MIN_TOKENS"
GATE_MAX, GATE_MIN = 99999, 0
HARD_MAX_STRUCT_TOKENS = 6000  # Sampler calls with more structural tokens than this run eagerly.
# The first replay's relative error vs eager must be at most max(RTOL, SPREAD_K * eager run-to-run
# spread), or 0 with deterministic algorithms.
RTOL, SPREAD_K = 1e-4, 16.0
ABOVE_GATE, BELOW_GATE, OFFLOAD_LINE, CARD_GATE, WORD_GATE = (
    "above_gate",
    "below_gate",
    "offload_line",
    "card_gate",
    "word_gate",
)
CARD_ROWS = {"80": (1024, "sm80_replay_not_bit_exact")}  # Maps compute capability to (max residue tokens, reason).
SAMPLER_WORD_SWITCH = "ODDE_DIT_ATTN"
# Per `ODDE_DIT_ATTN` value: (max residue tokens, reason).
WORD_ROWS: Dict[str, tuple] = {"big": (400, "big_graph_not_ahead")}
MISMATCH_ASIDE = "verify_mismatch"  # Fallback reason for a mismatch between replayed and eager output.
CAPTURE_CHECK_STAGES = ("verify1", "verify2")
CAPTURE_CHECK_KIND = CAPTURE_CHECK_STAGES[0][:-1]
__version__ = "0.1.0"

STATS: Dict[str, Any] = {
    "installed": False,
    "armed": False,
    "routed": False,
    "disabled": None,
    "ln_canary": None,
    "why_last": None,
    "sampler_calls": 0,
    "engaged_calls": 0,
    "planned_calls": 0,
    "denoiser_calls": 0,
    "eager_head": 0,
    "eager_other": 0,
    "captures": 0,
    "recaptures": 0,
    "replays": 0,
    "held": 0,
    "tol_checks": 0,
    "tol_max_rel": 0.0,
    "eager_spread_max": 0.0,
    "poison_probe": None,
    "time": {
        "eager_calls": 0,
        "eager_host_s": 0.0,
        "replay_calls": 0,
        "replay_host_s": 0.0,
        "replay_gpu_s": 0.0,
        "sampler_s": 0.0,
        "sampler_calls_timed": 0,
        "steps_timed": 0,
    },
    "refused": {},
    "failures": 0,
    "verify_aside": None,
    "capture_s": 0.0,
    "pool_mib_max": 0,
    "nonfinite_reruns": 0,
    "det": None,
    "segsum_calls": 0,
    "segsum_passthrough": 0,
    "keys": [],
    "core": {},
    "patch": None,
}
_STATS0 = json.loads(json.dumps({k: v for k, v in STATS.items() if k != "patch"}))
_CUR = [None]


def planning() -> bool:
    """Return whether a sampler call is being graphed.

    Kernel selection can read this so that eager reference runs use the same kernels as the graph.
    """
    c = _CUR[0]
    return c is not None and bool(getattr(c, "admitted", False)) and c.refused is None and STATS.get("disabled") is None


_ORIG: Dict[str, Any] = {}
_PLAN = {"plan": None}


class ActivationError(RuntimeError):
    """Raised when `opendde.model.opendde` has no `sample_diffusion` to wrap."""


def _is_oom(e) -> bool:
    """Return whether `e` is an out-of-memory error.

    opt_core is imported lazily so that this module can load without it.
    """
    from opt_core.oom import is_oom as _core_is_oom

    return _core_is_oom(e)


def _env(k: str, default: str) -> str:
    return os.environ.get("ODDE_STEPGRAPH_" + k, default)


def _log(msg: str) -> None:
    sys.stderr.write(f"[{TAG}] {LEVER}: {msg}\n")
    sys.stderr.flush()


def _end_if_unhealthy(e) -> None:
    """Exit if a failed capture may have broken CUDA.

    Raising is not enough, because upstream's loop catches each input's exceptions.
    """
    import multiprocessing

    from opt_core.capture.graphs import CaptureFailed

    if not isinstance(e, CaptureFailed) or e.healthy:
        return
    try:
        print(
            f"[{TAG}] FATAL: CUDA graph capture failed and CUDA may be unusable, exiting. Rerun "
            f"the whole query. Cause: {e}",
            file=sys.stderr,
            flush=True,
        )
        for child in multiprocessing.active_children():
            if child.daemon:  # os._exit would leave data loader workers running.
                child.terminate()
        sys.stdout.flush()
    finally:
        os._exit(1)


def _vlog(msg: str) -> None:
    if _env("VERBOSE", "0") not in ("", "0"):
        _log(msg)


def _refuse(reason: str) -> str:
    n = STATS["refused"].get(reason, 0)
    STATS["refused"][reason] = n + 1
    STATS["why_last"] = reason
    if n == 0:
        _log(f"reason={reason} (CUDA graph not used for this call, falling back to the eager sampler)")
    return reason


def _device_refusal(x) -> Optional[str]:
    return None if x.is_cuda else "not_cuda"


def segment_table(atom_to_token_idx, n_token: int):
    """Build the gather table for `segment_sum` from a 1-D atom-to-token index.

    Runs on the host, so call it outside CUDA graph capture.

    Returns:
        (table, mask, m), where table and mask are [n_token, m] and m is the max atoms per token, or None if the index is empty or out of range.
    """
    import torch

    idx = atom_to_token_idx.detach().reshape(-1).to("cpu", torch.long)
    if idx.numel() == 0 or int(idx.min()) < 0 or int(idx.max()) >= n_token:
        return None
    order = torch.argsort(idx, stable=True)
    counts = torch.bincount(idx, minlength=n_token)
    m = int(counts.max())
    starts = torch.cumsum(counts, 0) - counts
    j = torch.arange(m)
    mask = j[None, :] < counts[:, None]
    tab = order[torch.where(mask, starts[:, None] + j[None, :], torch.zeros(1, dtype=torch.long))]
    tab = torch.where(mask, tab, torch.zeros(1, dtype=torch.long))
    dev = atom_to_token_idx.device
    return tab.to(dev), mask.to(dev), m


def segment_sum(src, tab, mask, m: int, acc_dtype=None):
    """Sum `src` [..., N_atom, d] over atoms into [..., n_token, d].

    Atoms are added in order, in fp32 for 16-bit inputs, and cast once at the end. This reproduces
    torch's deterministic scatter_add_ arithmetic, in capturable ops.
    """
    import torch

    lead, d = src.shape[:-2], src.shape[-1]
    n_token = tab.shape[0]
    acc_dtype = acc_dtype or (
        torch.float32 if src.dtype in (torch.float16, torch.bfloat16, torch.float32) else src.dtype
    )
    g = src.index_select(-2, tab.reshape(-1)).reshape(*lead, n_token, m, d)
    acc = torch.zeros(*lead, n_token, d, dtype=acc_dtype, device=src.device)
    for jj in range(m):
        acc = torch.where(mask[:, jj, None], acc + g[..., :, jj, :].to(acc_dtype), acc)
    return acc.to(src.dtype)


def _scatter_sum_routed(src, index, dim=-1, out=None, dim_size=None):
    """Use `segment_sum` for the graphed step's atom-to-token sums, else upstream's function."""
    import torch

    orig = _ORIG["scatter_sum"]
    ctx = _CUR[0]
    seg = getattr(ctx, "seg", None) if ctx is not None else None
    if seg is None or out is not None or not ctx.graphed_region:
        return orig(src, index, dim, out, dim_size)
    tab, mask, m, n_atom, n_token = seg
    d_ = dim % src.dim()
    ok = (
        torch.is_tensor(index)
        and index.dim() == 1
        and int(index.shape[0]) == n_atom
        and (dim_size is None or int(dim_size) == n_token)
        and index.device == tab.device
        and ((src.dim() >= 2 and d_ == src.dim() - 2) or (src.dim() == 1 and d_ == 0))
        and int(src.shape[d_]) == n_atom
        and (index is ctx.seg_index or index.data_ptr() == ctx.seg_index.data_ptr())
    )
    if not ok:
        STATS["segsum_passthrough"] += 1
        return orig(src, index, dim, out, dim_size)
    STATS["segsum_calls"] += 1
    if src.dim() == 1:
        return segment_sum(src[:, None], tab, mask, m)[:, 0]
    return segment_sum(src, tab, mask, m)


def _route_scatter() -> None:
    if "scatter_sum" in _ORIG:
        return
    mod = sys.modules.get(SCATTER_MODULE) or __import__(SCATTER_MODULE, fromlist=["_"])
    _ORIG["scatter_sum"] = getattr(mod, SCATTER_ATTR)
    _ORIG["scatter_mod"] = mod
    setattr(mod, SCATTER_ATTR, _scatter_sum_routed)


def gate() -> tuple:
    def rd(env, dflt):
        v = (os.environ.get(env) or "").strip()
        try:
            return int(v) if v else dflt
        except ValueError:
            return dflt

    return rd(GATE_MIN_ENV, GATE_MIN), rd(GATE_MAX_ENV, GATE_MAX)


_CARD = {"sm": None, "read": False}


def _card_sm():
    if not _CARD["read"]:
        _CARD["read"] = True
        try:
            from . import stack

            sm = (stack.gpu_info() or {}).get("sm")
            _CARD["sm"] = str(sm).replace(".", "") if sm else None
        except Exception:  # noqa: BLE001
            _CARD["sm"] = None
    return _CARD["sm"]


def card_row():
    sm = _card_sm()
    row = CARD_ROWS.get(sm) if sm else None
    return (int(row[0]), str(row[1]), sm) if row else None


def word_row(line=None):
    sw = (getattr(line, "exports", None) or {}).get(SAMPLER_WORD_SWITCH) if line is not None else None
    row = WORD_ROWS.get(sw) if sw else None
    return (int(row[0]), str(row[1]), sw) if row else None


def policy(tokens, wr=None) -> dict:
    """Decide whether every input's token count is within the limits for graph capture."""
    lo, hi = gate()
    cr = card_row()
    card = {"sm": cr[2], "cap": cr[0], "word": cr[1]} if cr else None
    wrow = {"sampler_word": wr[2], "cap": wr[0], "word": wr[1]} if wr else None
    if tokens is None:
        return {
            "gate": (lo, hi),
            "card": card,
            "word_row": wrow,
            "max_tokens": None,
            "min_tokens": None,
            "n_items": 0,
            "within": True,
            "case": "unknown",
            "reason": "no query read before activation: stepgraph enabled, each sampler call checks its own inputs",
        }
    counts = [int(t["residue_tokens"]) for t in tokens.values()]
    mx, mn, n = max(counts, default=0), min(counts, default=0), len(counts)
    if n and mn >= lo and mx <= hi:
        if cr and mx > cr[0]:
            return {
                "gate": (lo, hi),
                "card": card,
                "word_row": wrow,
                "max_tokens": mx,
                "min_tokens": mn,
                "n_items": n,
                "within": False,
                "case": "card_above",
                "reason": (
                    f"an input is above the size limit for this GPU ({mx} residue tokens > {cr[0]} on sm_{cr[2]}: "
                    f"{cr[1]}): stepgraph disabled"
                ),
            }
        if wr and mx > wr[0]:
            return {
                "gate": (lo, hi),
                "card": card,
                "word_row": wrow,
                "max_tokens": mx,
                "min_tokens": mn,
                "n_items": n,
                "within": False,
                "case": "word_above",
                "reason": (
                    f"an input is above the size limit for the {wr[2]} sampler mode ({mx} residue tokens > {wr[0]}: "
                    f"{wr[1]}): stepgraph disabled"
                ),
            }
        return {
            "gate": (lo, hi),
            "card": card,
            "word_row": wrow,
            "max_tokens": mx,
            "min_tokens": mn,
            "n_items": n,
            "within": True,
            "case": "within",
            "reason": f"every input is within the size limits ({mn}..{mx} residue tokens in [{lo}, {hi}]"
            + (f", sm_{cr[2]} limit <= {cr[0]}" if cr else "")
            + (f", {wr[2]} mode limit <= {wr[0]}" if wr else "")
            + "): stepgraph enabled",
        }
    case = "above" if mx > hi else "below"
    return {
        "gate": (lo, hi),
        "card": card,
        "word_row": wrow,
        "max_tokens": mx,
        "min_tokens": mn,
        "n_items": n,
        "within": False,
        "case": case,
        "reason": (
            f"an input is outside the size limits ({mn}..{mx} residue tokens vs [{lo}, {hi}]): stepgraph disabled"
        ),
    }


def plan(res, query_path) -> dict:
    line = getattr(res, "line", None)
    if line is None:
        _PLAN["plan"] = None
        return {}
    tokens = None
    if query_path:
        from . import inputs as _inputs
        from .big import count_tokens

        tokens = count_tokens(_inputs.load_query(query_path))
    pol = policy(tokens, word_row(line))
    pol["tokens"] = tokens
    _PLAN["plan"] = pol
    return pol


def planned():
    return dict(_PLAN["plan"]) if _PLAN["plan"] is not None else None


def word(line=None):
    if line is not None and (line.exports or {}).get("ODDE_OFFLOAD"):
        return OFFLOAD_LINE
    pol = _PLAN["plan"]
    lo, hi = gate()
    if pol is None or pol.get("within"):
        return None
    if pol.get("case") == "below":
        return f"{BELOW_GATE}:{pol.get('min_tokens')}/{lo}"
    if pol.get("case") == "card_above":
        c = pol.get("card") or {}
        return f"{CARD_GATE}:{c.get('word')}_above:{c.get('cap')}"
    if pol.get("case") == "word_above":
        c = pol.get("word_row") or {}
        return f"{WORD_GATE}:{c.get('word')}_above:{c.get('cap')}"
    return f"{ABOVE_GATE}:{pol.get('max_tokens')}/{hi}"


def compose(line):
    if line is None or LEVER not in line.levers or word(line) is None:
        return line
    from . import modes

    return modes.line_without(line, (LEVER,))


def gated_off(line) -> dict:
    """Return {"stepgraph": reason} if a token limit removed this optimization from the mode."""
    from . import modes

    if line is None or LEVER in line.levers:
        return {}
    static = modes.LINES.get(line.name)
    if static is None:
        return {}
    w = word(line)
    if LEVER not in static.levers:
        if (
            w in (None, OFFLOAD_LINE)
            or line.name not in getattr(modes, "BIG_MEM_LEVERS", {})
            or LEVER not in modes.big_line(line.name, ()).levers
        ):
            return {}
    return {LEVER: w} if w is not None else {}


def _make_cache(det: bool):
    kw = dict(
        max_entries=2,
        warmup=1,
        min_sightings=1,
        rng="forbid",
        strict=False,
        on_fail="disable",
        clone_outputs=True,
        log=_log,
        verbose=_env("VERBOSE", "0") not in ("", "0"),
        capture_error_mode="thread_local",
    )
    from opt_core.capture import graphs as G

    return G.GraphCache(f"opendde.{LEVER}", **kw)


def ln_capture_canary(device) -> Dict[str, Any]:
    """Check that the model's LayerNorm is recorded by CUDA stream capture."""
    import torch
    from opt_core.gates import guard_captures

    if STATS["ln_canary"] is not None:
        return STATS["ln_canary"]
    guard_captures()  # Must come before the kit's first capture, below.
    out: Dict[str, Any] = {"ok": False, "impl": None, "why": None}
    try:
        from opendde.model.modules.primitives import LayerNorm

        ln = LayerNorm(128).to(device=device, dtype=torch.float32).eval()
        out["impl"] = type(ln).__module__ + "." + type(ln).__name__
        g = torch.Generator(device="cpu").manual_seed(1234)
        x1 = torch.randn(64, 128, generator=g).to(device)
        x2 = torch.randn(64, 128, generator=g).to(device) * 3.0 + 1.0
        with torch.no_grad():
            ref2 = ln(x2).clone()
            xs = x1.clone()
            torch.cuda.synchronize(device)
            side = torch.cuda.Stream(device=device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                ln(xs)  # Warm up on a side stream before capturing.
            torch.cuda.current_stream(device).wait_stream(side)
            torch.cuda.synchronize(device)
            graph, pool = torch.cuda.CUDAGraph(), torch.cuda.graph_pool_handle()
            # Restore the current stream if a failed capture leaves torch on the capture stream.
            with torch.cuda.stream(torch.cuda.current_stream(device)):
                try:
                    with torch.cuda.graph(graph, pool, capture_error_mode="thread_local"):
                        ys = ln(xs)
                except Exception as e:
                    from opt_core.capture.graphs import CaptureFailed, recover_after_failed_capture

                    _end_if_unhealthy(
                        CaptureFailed(repr(e), recover_after_failed_capture(graph, pool, raise_if_unhealthy=False))
                    )
                    raise
            xs.copy_(x2)
            graph.replay()
            torch.cuda.synchronize(device)
            out["ok"] = bool(torch.equal(ys, ref2))
            out["max_abs_diff"] = float((ys - ref2).abs().max())
            del graph, ys
        if not out["ok"]:
            out["why"] = (
                "the LayerNorm launches on the legacy default stream and cannot be captured: the lnstream "
                "optimization must be enabled"
            )
    except Exception as e:  # noqa: BLE001
        if _is_oom(e):
            raise
        out["why"] = f"LayerNorm capture check raised {e!r}"
    try:
        from . import lnstream as _ls

        out["lnstream"] = _ls.STATS.get("state")
    except Exception:  # noqa: BLE001
        out["lnstream"] = None
    STATS["ln_canary"] = out
    _vlog(f"LayerNorm capture check: {json.dumps(out)}")
    return out


class _Ctx:
    """Hold the state of one `sample_diffusion` call and its capture cache.

    The graph must not outlive the call, since it reads that call's buffers by address.
    """

    def __init__(self, dm, det: bool):
        self.dm, self.det = dm, det
        self.n = 0
        self.head = max(1, int(_env("HEAD", "1")))
        self.cache = None
        self.fn: Optional[Callable] = None
        self.rest_ids: Optional[Dict[str, int]] = None
        self.refused: Optional[str] = None
        self.admitted = False
        self.busy = False
        self.check_left = 1
        self.replays_seen = 0
        self.probe_due = STATS["poison_probe"] is None
        self.seg = None
        self.seg_index = None
        self.graphed_region = False
        self.events = []
        self.t_enter = time.perf_counter()

    def _admit(self, kwargs) -> Optional[str]:
        import torch

        x, s_inputs = kwargs.get("x_noisy"), kwargs.get("s_inputs")
        if not (torch.is_tensor(x) and torch.is_tensor(s_inputs)):
            return "no_tensor_inputs"
        why = _device_refusal(x)
        if why is not None:
            return why
        if torch.is_grad_enabled():
            return "autograd_on"
        if self.dm.training:
            return "training_mode"
        if not kwargs.get("inplace_safe", False) and kwargs.get("p_lm") is not None:
            return "inplace_safe_false_mutates_cached_p_lm"
        for k in ("pair_z_spec", "atom_window_spec", "foldcp_attention_bias", "foldcp_group"):
            if kwargs.get(k) is not None:
                return "foldcp_argument_" + k
        if os.environ.get("ODDE_OFFLOAD", "").strip():
            return "offload_unit_active"
        # The crosscheck calls torch.equal, a host sync, inside the step.
        if os.environ.get("DIT_HOIST_CROSSCHECK", "").strip():
            return "dit_hoist_crosscheck_set"
        n_tok = int(s_inputs.shape[-2])
        if n_tok > HARD_MAX_STRUCT_TOKENS:
            return f"structural_tokens_{n_tok}_over_{HARD_MAX_STRUCT_TOKENS}"
        if True:
            feats = kwargs.get("input_feature_dict") or {}
            a2t = feats.get("atom_to_token_idx") if isinstance(feats, dict) else None
            if not torch.is_tensor(a2t) or a2t.dim() != 1 or int(a2t.shape[0]) != int(x.shape[-2]):
                return "atom_to_token_idx_unusable"
            try:
                _route_scatter()
            except Exception as e:  # noqa: BLE001
                return f"scatter_route_failed:{type(e).__name__}"
            seg = segment_table(a2t, n_tok)
            if seg is None:
                return "atom_to_token_idx_out_of_range"
            self.seg = (seg[0], seg[1], seg[2], int(a2t.shape[0]), n_tok)
            self.seg_index = a2t
        if x.is_cuda:
            can = ln_capture_canary(x.device)
            if not can["ok"]:
                return "layernorm_not_capture_safe"
            n_samp = int(x.shape[-3]) if x.dim() >= 3 else 1
            n_atom = int(x.shape[-2])
            # Estimate the step's memory: fp32 attention tensors, atom activations and a 1 GiB margin.
            est = 3 * n_samp * 16 * n_tok * n_tok * 4 + 64 * n_samp * n_atom * 128 * 4 + (1 << 30)
            free_now = torch.cuda.mem_get_info(x.device)[0] + (
                torch.cuda.memory_reserved(x.device) - torch.cuda.memory_allocated(x.device)
            )
            frac = float(_env("MEMFRAC", "0.5"))
            if est > frac * free_now:
                return f"memory_est_{est >> 20}MiB_over_{frac}_of_free_{free_now >> 20}MiB"
        return None

    def step(self, args, kwargs):
        i = self.n
        self.n += 1
        STATS["denoiser_calls"] += 1
        call = _ORIG["dm_call"]
        if self.refused is not None:
            STATS["eager_other"] += 1
            return call(self.dm, *args, **kwargs)
        if args:
            self.refused = _refuse("positional_denoiser_call")
            STATS["eager_other"] += 1
            return call(self.dm, *args, **kwargs)
        rest = {k: v for k, v in kwargs.items() if k not in ("x_noisy", "t_hat_noise_level")}
        if i == 0:
            why = self._admit(kwargs)
            if why is not None:
                self.refused = _refuse(why)
                STATS["eager_other"] += 1
                return call(self.dm, **kwargs)
            self.admitted = True
            STATS["planned_calls"] += 1
            self.rest_ids = {k: id(v) for k, v in rest.items()}
            dm = self.dm

            def fn(x, t, _rest=rest, _dm=dm, _call=call):
                return _call(_dm, x_noisy=x, t_hat_noise_level=t, **_rest)

            self.fn = fn
            self.cache = _make_cache(self.det)
            STATS["engaged_calls"] += 1
        elif self.rest_ids != {k: id(v) for k, v in rest.items()}:
            self.refused = _refuse("rollout_constants_rebound_mid_call")
            self._drop()
            STATS["eager_other"] += 1
            return call(self.dm, **kwargs)
        tm = STATS["time"]
        if i < self.head:
            STATS["eager_head"] += 1
            t0 = time.perf_counter()
            out = call(self.dm, **kwargs)
            tm["eager_calls"] += 1
            tm["eager_host_s"] += time.perf_counter() - t0
            return out
        x = kwargs["x_noisy"]
        seen = self.replays_seen
        ev = None
        if x.is_cuda and self.cache is not None and self._armed():
            import torch

            ev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            ev[0].record()
        t0 = time.perf_counter()
        out = self._graphed(x, kwargs["t_hat_noise_level"])
        dt = time.perf_counter() - t0
        if ev is not None:
            ev[1].record()
        if self.replays_seen == seen + 1 and self.replays_seen > 1 + (0 if self.det else 1):
            tm["replay_calls"] += 1
            tm["replay_host_s"] += dt
            if ev is not None:
                self.events.append(ev)
        return out

    def _graphed(self, x, t):
        import torch

        cache, fn = self.cache, self.fn
        before = cache.stats_["replays"]
        self.busy = True
        self.graphed_region = True
        try:
            oom = False
            try:
                out = cache.run(fn, x, t)
                # Keep the eager reference runs inside the try, since they can also run out of memory.
                if self.check_left and cache.stats_["replays"] > before:
                    ref, ref2 = fn(x, t), fn(x, t)
            except Exception as e:  # noqa: BLE001
                _end_if_unhealthy(e)
                if not _is_oom(e):
                    raise
                oom = True
            if oom:  # Handle OOM outside the except block so the exception's frames are freed.
                self.refused = _refuse("oom_at_capture")
                self._drop()
                torch.cuda.empty_cache()
                out = fn(x, t)
                STATS["eager_other"] += 1
                return out
        finally:
            self.busy = False
            self.graphed_region = False
        for pk in (cache.stats().get("per_key") or []) if not self.replays_seen else ():
            STATS["pool_mib_max"] = max(STATS["pool_mib_max"], int(pk.get("pool_bytes") or 0) >> 20)
        if cache.stats_["replays"] > before:
            self.replays_seen += 1
            # Check the first replay on new inputs against an eager re-run.
            if self.check_left and self.replays_seen == 1:
                self.check_left -= 1
                scale = max(float(ref.abs().max()), 1e-30)
                diff = float((out - ref).abs().max()) if bool(torch.isfinite(out).all()) else float("inf")
                spread = float((ref2 - ref).abs().max()) / scale
                rel = diff / scale
                bar = 0.0 if self.det else max(float(_env("RTOL", str(RTOL))), SPREAD_K * spread)
                STATS["tol_checks"] += 1
                STATS["tol_max_rel"] = max(STATS["tol_max_rel"], rel if rel == rel else float("inf"))
                STATS["eager_spread_max"] = max(STATS["eager_spread_max"], spread)
                if not (rel <= bar):  # On mismatch, discard the replay and return the eager result.
                    cache.disable(
                        f"tolerance check failed: relative difference {rel:.3e} > threshold {bar:.3e} "
                        f"(eager spread {spread:.3e})"
                    )
                    word = f"{MISMATCH_ASIDE}_hold_rel_{rel:.3e}_bar_{bar:.3e}"
                    STATS["verify_aside"] = STATS.get("verify_aside") or word
                    self.refused = _refuse(word)
                    return ref
            if self.probe_due and self._armed():
                self.probe_due = False
                self._poison_probe(x, t)
        elif getattr(cache, "disabled", None) is not None and self.refused is None:
            self._cache_disabled(str(cache.disabled))
        return out

    def _cache_disabled(self, why: str):
        word = note_cache_disabled(why)
        self.refused = STATS["why_last"]
        return word

    def _armed(self) -> bool:
        ents = getattr(self.cache, "_entries", None) or {}
        for ent in ents.values():
            if isinstance(ent, tuple) or getattr(ent, "armed", False):
                return True
        return False

    def _poison_probe(self, x, t):
        """Check that the graph reads its inputs by replaying on NaN coordinates."""
        import torch

        self.busy = True
        try:
            if hasattr(self.cache, "poison"):
                moved = self.cache.poison()
            else:
                probe = self.cache.run(self.fn, torch.full_like(x, float("nan")), t)
                moved = bool(torch.isnan(probe).any())
            STATS["poison_probe"] = "pass" if moved else "fail"
            if not moved:
                self.cache.disable("poison probe failed: the replay ignored a NaN in its static input")
                STATS["disabled"] = "poison_probe_failed"
                self.refused = _refuse("poison_probe_failed")
                STATS["failures"] += 1
        except Exception as e:  # noqa: BLE001
            if _is_oom(e):
                raise
            STATS["poison_probe"] = f"error:{type(e).__name__}"
        finally:
            self.busy = False

    def _drop(self):
        if self.cache is not None:
            try:
                self._harvest()
                self.cache.reset("item")
            except Exception as e:  # noqa: BLE001
                if _is_oom(e):
                    raise
                _log(f"failed to reset the CUDA graph cache: {e!r}")
            self.cache = None
        self.fn = None

    def _harvest(self):
        st = self.cache.stats()
        caps = int(st.get("captures", 0))
        if caps:
            STATS["recaptures"] += caps - (1 if STATS["captures"] == 0 else 0)
        STATS["captures"] += caps
        STATS["replays"] += int(st.get("replays", 0))
        STATS["held"] += int(st.get("verify_pass", 0))
        STATS["capture_s"] = round(STATS["capture_s"] + float(st.get("capture_s", 0.0)), 4)
        STATS["pool_mib_max"] = max(
            [STATS["pool_mib_max"]] + [int(pk.get("pool_bytes") or 0) >> 20 for pk in (st.get("per_key") or [])]
        )
        for k, v in st.items():
            if (k.startswith("refused_") or k.startswith("eager_") or k == "failures") and isinstance(v, int) and v:
                STATS["core"][k] = STATS["core"].get(k, 0) + v
        if st.get("disabled"):
            STATS["core"]["disabled"] = str(st["disabled"])[:200]
        for pk in (st.get("per_key") or [])[:2]:
            if len(STATS["keys"]) < 8 and isinstance(pk, dict):
                STATS["keys"].append(
                    {k: pk.get(k) for k in ("replays", "capture_s", "pool_bytes", "eager_s", "replay_s")}
                )

    def close(self):
        tm = STATS["time"]
        if self.events:
            try:
                import torch

                torch.cuda.synchronize()
                tm["replay_gpu_s"] += sum(a.elapsed_time(b) for a, b in self.events) / 1000.0
                tm["steps_timed"] += len(self.events)
            except Exception:  # noqa: BLE001
                pass
            self.events = []
        if self.n:
            tm["sampler_s"] += time.perf_counter() - self.t_enter
            tm["sampler_calls_timed"] += 1
        self._drop()


def _dm_call(self, *args, **kwargs):
    ctx = _CUR[0]
    if ctx is None or ctx.dm is not self or ctx.busy:
        return _ORIG["dm_call"](self, *args, **kwargs)
    return ctx.step(args, kwargs)


def _route_dm_call() -> bool:
    if STATS["routed"]:
        return True
    import torch

    mod = sys.modules.get(DM_MODULE) or __import__(DM_MODULE, fromlist=["_"])
    cls = getattr(mod, DM_CLASS)
    _ORIG["dm_class"] = cls
    _ORIG["dm_call"] = torch.nn.Module.__call__
    _ORIG["dm_had_call"] = "__call__" in cls.__dict__
    cls.__call__ = _dm_call
    STATS["routed"] = True
    return True


def _guidance_on(kw) -> bool:
    g = kw.get("guidance_configs")
    if g is None:
        return False
    try:
        from opendde.tfg import parse_tfg_config

        return bool(parse_tfg_config(g).enable)
    except Exception:  # noqa: BLE001
        return True  # If guidance can't be determined, fall back to the eager sampler.


def make_wrapper(orig):
    """Wrap `sample_diffusion` to replay a graphed denoiser step within each call."""

    def stepgraph_sample_diffusion(*args, **kw):
        import torch

        STATS["sampler_calls"] += 1
        dm = kw.get("denoise_net")
        why = None
        if STATS["disabled"] is not None:
            why = "disabled_for_process:" + str(STATS["disabled"])[:80]
        elif args or dm is None:
            why = "positional_sampler_call"
        elif _CUR[0] is not None:
            why = "nested_sampler_call"
        elif _guidance_on(kw):
            why = "guidance_enabled"
        else:
            try:
                _route_dm_call()
                if not isinstance(dm, _ORIG["dm_class"]):
                    why = "denoise_net_is_not_DiffusionModule"
            except Exception as e:  # noqa: BLE001
                if _is_oom(e):
                    raise
                why = f"route_failed:{type(e).__name__}"
            if why is None:
                try:
                    import torch.distributed as dist

                    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                        why = "distributed_world_size_gt_1"
                except Exception:  # noqa: BLE001
                    pass
        if why is not None:
            _refuse(why)
            return orig(*args, **kw)
        det = bool(torch.are_deterministic_algorithms_enabled())
        STATS["det"] = det
        ctx = _Ctx(dm, det=det)
        _CUR[0] = ctx
        try:
            out = orig(*args, **kw)
        finally:
            _CUR[0] = None
            replayed = ctx.replays_seen
            ctx.close()
        # Never return non-finite coordinates from a replayed call.
        if replayed and torch.is_tensor(out) and not bool(torch.isfinite(out).all()):
            STATS["disabled"] = "nonfinite_coordinates_after_replay"
            STATS["failures"] += 1
            if kw.get("rollout_seed") is None:
                raise RuntimeError(
                    f"[{TAG}] {LEVER}: non-finite coordinates after CUDA graph replay, disabling stepgraph for this "
                    "process. Cannot rerun the original sampler without a rollout_seed. Set "
                    f"MODEL_OPT_LEVERS_OFF={LEVER} to run without this optimization."
                )
            _log(
                "non-finite coordinates after CUDA graph replay, disabling stepgraph for this process and rerunning "
                "the original sampler for this call with the same rollout_seed"
            )
            STATS["nonfinite_reruns"] += 1
            out = orig(*args, **kw)
        return out

    stepgraph_sample_diffusion._orig = orig
    stepgraph_sample_diffusion._stepgraph = True
    return stepgraph_sample_diffusion


def _sync() -> None:
    p = STATS.get("patch")
    if p is not None:
        STATS["installed"], STATS["armed"] = p.state == "installed", p.state == "armed"


def install() -> None:
    """Patch `sample_diffusion` now, or when its module is imported. Idempotent."""
    _sync()
    if STATS["installed"] or STATS["armed"]:
        return
    from opt_core import autoload

    try:
        STATS["patch"] = autoload.patch_attr_at_import(TARGET, ATTR, make_wrapper, tag=TAG, name=LEVER)
    except autoload.PatchError as e:
        raise ActivationError(str(e)) from None
    _sync()


def remove() -> None:
    cls = _ORIG.get("dm_class")
    if cls is not None and cls.__dict__.get("__call__") is _dm_call and not _ORIG.get("dm_had_call"):
        del cls.__call__
    mod = _ORIG.pop("scatter_mod", None)
    orig = _ORIG.pop("scatter_sum", None)
    if mod is not None and orig is not None and getattr(mod, SCATTER_ATTR, None) is _scatter_sum_routed:
        setattr(mod, SCATTER_ATTR, orig)
    STATS["routed"] = False


def _reset() -> None:
    remove()
    STATS.clear()
    STATS.update(json.loads(json.dumps(_STATS0)))
    STATS["patch"] = None
    _PLAN["plan"] = None
    _CARD.update(sm=None, read=False)
    _CUR[0] = None


def replays() -> int:
    return int(STATS["replays"])


ASIDE_WORDS = (
    "positional_sampler_call", "nested_sampler_call", "guidance_enabled", "distributed_world_size_gt_1",
    "no_tensor_inputs", "autograd_on", "training_mode", "inplace_safe_false", "offload_unit_active",
    "dit_hoist_crosscheck_set", "structural_tokens_", "atom_to_token_idx_", "memory_est_", "positional_denoiser_call",
    "rollout_constants_rebound_mid_call", "oom_at_capture", "not_cuda", "disabled_for_process", MISMATCH_ASIDE,
)
# `ASIDE_WORDS` holds reason prefixes for expected eager fallbacks. Other reasons count as failures.


def _is_aside(why: str) -> bool:
    return any(why.startswith(w) for w in ASIDE_WORDS)


_DETAIL_RE = re.compile(r"'max_abs_diff': ([^,}\s]+).*?'stage': '([A-Za-z0-9_]+)'", re.S)


def note_cache_disabled(why: str) -> str:
    """Record why the capture cache disabled itself and return the reason.

    A capture mismatch is an expected fallback, and anything else is a failure.
    """
    why = str(why)
    if why.startswith(f"refused ({CAPTURE_CHECK_KIND})"):
        m = _DETAIL_RE.search(why)
        diff, stage = (m.group(1), m.group(2)) if m else ("unknown", "capture")
        try:
            diff = f"{float(diff):.3e}"
        except ValueError:
            pass
        word = f"{MISMATCH_ASIDE}_{stage}_maxabs_{diff}"
        STATS["verify_aside"] = STATS.get("verify_aside") or word
        return _refuse(word)
    STATS["disabled"] = "capture_failed:" + why[:160]
    STATS["failures"] += 1
    return _refuse("capture_failed_or_not_bit_exact")


def asides() -> dict:
    return {
        w: n
        for w, n in sorted((STATS.get("refused") or {}).items())
        if _is_aside(w) and not w.startswith("disabled_for_process")
    }


def aside_reason():
    """Return `aside:<reason>` if no call replayed and every fallback was expected."""
    a = asides()
    if not a or STATS["replays"] > 0 or STATS["disabled"] or fallbacks((LEVER,)):
        return None
    if STATS.get("verify_aside") and STATS.get("verify_aside") in a:
        return f"aside:{STATS['verify_aside']}"
    top = max(a.items(), key=lambda kv: kv[1])[0]
    return f"aside:{top}" + (f"+{len(a) - 1}_more" if len(a) > 1 else "")


def fallbacks(planned) -> list:
    """Return this optimization's failures, excluding expected fallbacks."""
    if LEVER not in planned:
        return []
    out = []
    if STATS["disabled"]:
        out.append(f"{LEVER}:disabled:{STATS['disabled']}")
    for why, n in sorted((STATS.get("refused") or {}).items()):
        if _is_aside(why):
            continue
        out.append(f"{LEVER}:refused:{why}(x{n})")
    return out


def kit_stats() -> dict:
    _sync()
    d = {k: v for k, v in STATS.items() if k != "patch"}
    tm = STATS.get("time") or {}
    if tm.get("replay_calls"):
        d["eager_ms"] = round(1000.0 * tm["eager_host_s"] / max(1, tm["eager_calls"]), 2)
        d["replay_host_ms"] = round(1000.0 * tm["replay_host_s"] / tm["replay_calls"], 2)
        d["replay_gpu_ms"] = (
            round(1000.0 * tm["replay_gpu_s"] / tm["steps_timed"], 2) if tm.get("steps_timed") else None
        )
        calls = STATS["eager_head"] + STATS["eager_other"] + STATS["captures"] + STATS["replays"]
        d["step_ms"] = round(1000.0 * tm["sampler_s"] / max(1, calls), 2)

    d["gate"] = gate()
    d["plan"] = planned()
    d["aside"] = asides()
    d["refused"] = {w: n for w, n in (STATS.get("refused") or {}).items() if not _is_aside(w)}
    return json.loads(json.dumps(d, default=str))
