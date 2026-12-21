"""Replay fixed-shape Evo 2 scoring forwards as CUDA graphs.

A shape runs eagerly at least twice before it can be captured. Replays return clones because the
next replay overwrites the graph's output buffer. Forwards over TOKENS_MAX tokens run eagerly
because each graph's memory pool grows with the token count.
"""

from __future__ import annotations

import sys

import torch

from evo2_opt import without_secrets
from evo2_opt._interrupts import from_signal_handler, record
from evo2_opt.kit.base import CTR

try:
    from evo2_opt.kit import ltsel as _LT
except ImportError:
    _LT = None

LEVER = "G1_forward_graph_replay"
PREFIX = "[evo2-kit]"
TOKENS_MAX = 16384
_graphs: dict = {}
_named: set = set()


def _name_once(tag: str, text: str) -> None:
    if tag not in _named:
        _named.add(tag)
        level = "WARNING: " if tag == "capture_failed" else ""
        print(
            f"{PREFIX} {level}Running the forward pass without a CUDA graph, because {text}.",
            file=sys.stderr,
            flush=True,
        )
    CTR[f"g1_eager:{tag}"] += 1


def _clone_out(out):
    if isinstance(out, torch.Tensor):
        return out.clone()
    if isinstance(out, tuple):
        return tuple(_clone_out(o) for o in out)
    if isinstance(out, list):
        return [_clone_out(o) for o in out]
    return out


def release() -> None:
    """Drop all captured graphs.

    Call this whenever buffers that the graphs use are freed, since the graphs hold their addresses.
    """
    _graphs.clear()


_capture_streams: dict = {}


def _capture_stream(device):
    """Return a stream with its cuBLAS workspace in a never-freed pool.

    This keeps captured graphs valid if other code clears the cuBLAS workspaces.
    """
    stream, holder = _capture_streams.get(device) or (torch.cuda.Stream(device, priority=-1), None)
    g = torch.cuda.CUDAGraph()

    def allocate_workspaces():
        x = torch.zeros(16, 16, dtype=torch.bfloat16, device=device)
        # Allocates the cuBLAS and cuBLASLt workspaces if they are missing.
        torch.nn.functional.linear(x @ x, x, x[0])

    with torch.cuda.stream(stream):
        record(g, allocate_workspaces, pool=holder and holder.pool(), capture_error_mode="thread_local")
    _capture_streams[device] = stream, holder or g
    return stream


def _key(x) -> tuple:
    return (tuple(x.shape), x.dtype, str(x.device), torch.is_inference_mode_enabled())


def is_recorded(x) -> bool:
    return bool(_graphs.get(_key(x), {}).get("graph"))


def graphed(orig_forward, gate, devices):
    """Wrap StripedHyena.forward to replay single-device scoring calls from a CUDA graph."""
    one_device = len({str(d) for d in devices}) == 1

    def forward(self, x, inference_params_dict=None, padding_mask=None, *args, **kwargs):
        eager = lambda: orig_forward(self, x, inference_params_dict, padding_mask, *args, **kwargs)  # noqa: E731
        if gate.mode != "kit" or inference_params_dict is not None or padding_mask is not None or args or kwargs:
            return eager()
        if not one_device:
            _name_once("multi_device", "the model is split across GPUs")
            return eager()
        if torch.is_grad_enabled():
            _name_once("grad", "gradients are on (the call is outside torch.no_grad() and torch.inference_mode())")
            return eager()
        if not (isinstance(x, torch.Tensor) and x.is_cuda and str(x.device) == str(devices[0])):
            _name_once("input_device", "the token IDs are not a tensor on the model's device")
            return eager()
        if torch.cuda.is_current_stream_capturing():
            return eager()
        if int(x.shape[0]) * int(x.shape[1]) > TOKENS_MAX:
            _name_once("tokens", f"the input of shape {tuple(x.shape)} has more than {TOKENS_MAX:,} tokens")
            return eager()
        key = _key(x)
        st = _graphs.get(key)
        if st is None:
            st = _graphs[key] = {"calls": 0, "graph": None, "ids": None, "out": None}
        st["calls"] += 1
        settled = getattr(_LT, "settled", lambda *a: True)(int(x.shape[0]), int(x.shape[1]), x.device)
        # Capture only after caches are warm and GEMM tuning has finished.
        if st["calls"] <= 2 or st["graph"] is False or (st["graph"] is None and not settled):
            CTR["g1_eager_call"] += 1
            return eager()
        if st["graph"] is None:
            out = eager()  # The GPU runs this while the host records the graph.
            # Keep original rotary tables alive for replays.
            st["rotary"] = [(m, m._cos_cached, m._sin_cached) for m in self.modules() if hasattr(m, "_cos_cached")]
            try:
                with torch.inference_mode(False), torch.no_grad():
                    # Allocate outside inference mode so the buffer stays writable whether or not inference mode is on.
                    st["ids"] = x.clone()
                g = torch.cuda.CUDAGraph()
                cur = torch.cuda.current_stream(x.device)
                side = _capture_stream(x.device)
                side.wait_stream(cur)
                with torch.cuda.stream(side):
                    try:
                        st["out"] = record(
                            g, lambda: orig_forward(self, st["ids"], None, None), capture_error_mode="thread_local"
                        )
                    finally:
                        # Restore the rotary tables, since any rebuilt during capture are uninitialized.
                        for m, cos, sin in st["rotary"]:
                            m._cos_cached, m._sin_cached = cos, sin
                cur.wait_stream(side)
                st["graph"] = g
                CTR["g1_capture"] += 1
            except Exception as e:  # noqa: BLE001
                st["graph"] = False
                st["ids"] = st["out"] = None
                torch.cuda.synchronize(x.device)
                if from_signal_handler(e):
                    st["graph"] = None
                    raise
                text = without_secrets(str(e))[:160]
                _name_once("capture_failed", f"recording the graph raised {type(e).__name__}: {text}")
            return out
        st["ids"].copy_(x)
        st["graph"].replay()
        CTR["g1_replay"] += 1
        return _clone_out(st["out"])

    forward.__wrapped_stock__ = getattr(orig_forward, "__wrapped_stock__", orig_forward)
    forward.__g1__ = True
    return forward


def resident() -> dict:
    return {
        str(k): {"calls": v["calls"], "graph": (v["graph"] is not None and v["graph"] is not False)}
        for k, v in _graphs.items()
    }
