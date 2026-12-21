"""CUDA-graph replay of the Enformer trunk in `exact` mode.

`KitV0` is not thread-safe.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import hashlib
import threading

WARMUPS = 2  # Forward passes that initialize cuDNN and cuBLAS before capture.
SEQ_LEN_REF = 196_608
CAPTURE_GIB_PER_WINDOW = 4.0  # Estimated capture memory per window of SEQ_LEN_REF bases.
CAPTURE_GIB_FIXED = 4.0
_CAPTURING = threading.RLock()


def empty_cache() -> None:
    """Wait for the GPUs in use, then release their cached memory."""
    import torch

    # Torch can't report a pluggable allocator's memory, and graphs aren't captured with it.
    if torch.cuda.get_allocator_backend() == "pluggable":
        return
    for device in range(torch.cuda.device_count()):
        if torch.cuda.memory_reserved(device):
            torch.cuda.synchronize(device)
    torch.cuda.empty_cache()


def free_gib(device) -> float:
    """Return GiB that torch can still allocate on `device`.

    Cached blocks that it cannot release, such as those in the graphs' pools, do not count.
    """
    import torch

    empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    return (
        min(free, torch.cuda.get_per_process_memory_fraction(device) * total - torch.cuda.memory_reserved(device))
        / 2**30
    )


def capture_fits(batch: int, seq_len: int, device):
    """Return (fits, need_gib, free_gib) for a trunk capture at `batch`."""
    need, free = CAPTURE_GIB_PER_WINDOW * batch * (seq_len / SEQ_LEN_REF) + CAPTURE_GIB_FIXED, free_gib(device)
    return need <= free, need, free


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


@functools.cache
def own_stream(device):
    """Reuse one stream per device, since torch recycles streams that other threads may be using."""
    import torch

    return torch.cuda.Stream(device)


def _drop_workspace(x) -> None:
    """Drop the cuBLAS workspace of the kit's stream.

    Torch 2.12 and later do that when a graph captured on the stream is reset.
    """
    import torch

    with torch.cuda.graph(
        graph := torch.cuda.CUDAGraph(), stream=own_stream(x.device), capture_error_mode="thread_local"
    ):
        x.zero_()  # This never runs, but without it torch warns of an empty graph.
    graph.reset()


class TrunkGraph:
    """CUDA graph of the patched trunk for one batch size."""

    def __init__(self, model, batch: int, seq_len: int, device):
        import torch

        self.static_in = torch.zeros(batch, seq_len, 4, dtype=torch.float32, device=device)
        s = own_stream(self.static_in.device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(WARMUPS):
                model(self.static_in, return_only_embeddings=True)
        torch.cuda.current_stream(device).wait_stream(s)
        empty_cache()  # Free warm-up activations so the capture pool doesn't double memory use.
        self.graph, collecting = torch.cuda.CUDAGraph(), gc.isenabled()
        gc.disable()  # Garbage-collecting another CUDA graph would break the capture.
        try:
            # Make this graph allocate its own cuBLAS workspace, since torch may free a shared one.
            _drop_workspace(self.static_in)
            with torch.cuda.graph(self.graph, stream=s, capture_error_mode="thread_local"), torch.no_grad():
                self.static_emb = model(self.static_in, return_only_embeddings=True)
            _drop_workspace(self.static_in)  # Drop the workspace again so no later call uses this graph's memory.
        except BaseException:
            self.graph.reset()
            del self.graph, self.static_in
            raise
        finally:
            if collecting:
                gc.enable()

    def __call__(self, x):
        self.static_in.copy_(x)
        self.graph.replay()
        return self.static_emb

    def release(self):
        g = self.__dict__.pop("graph", None)
        if g is not None:
            g.reset()
        self.static_in = self.static_emb = None


def method_snapshot(model) -> dict:
    snap = {}
    if not hasattr(model, "named_modules"):
        return snap
    for name, m in model.named_modules():
        fwd = m.__dict__.get("forward", None)
        snap[name] = (
            ("inst", id(fwd))
            if fwd is not None
            else ("cls", type(m).__name__, id(type(m).__dict__.get("forward", type(m).forward)))
        )
    return snap


LEVER_TARGETS = {
    "poscache": ("Attention",),
    "fused": ("AttentionPool", "Residual", "GELU", "BatchNorm1d", "Sequential"),
    "xattn": ("Attention",),
    "graph": (),
}
GRAPH_SCOPE = (
    "trunk (model(x, return_only_embeddings=True)) replayed per batch size; the stock heads run "
    "eagerly on the embedding"
)


@contextlib.contextmanager
def _hold_other_threads_waits():
    """Make other threads' device-wide synchronizations wait, since one during a capture fails in both threads."""
    import torch

    def in_turn(function, *args):
        with _CAPTURING:
            return function(*args)

    with _CAPTURING, contextlib.ExitStack() as stack:
        for name in "_cuda_synchronize", "_accelerator_synchronizeDevice":
            stack.callback(setattr, torch._C, name, function := getattr(torch._C, name))
            setattr(torch._C, name, functools.partial(in_turn, function))
        yield


def capture_or_none(model, batch: int, seq_len: int, device):
    """Return (TrunkGraph, None), or (None, reason) if capture is skipped or runs out of memory."""
    import torch

    if torch.cuda.get_allocator_backend() != "native":
        return None, "CUDA graphs need torch's default memory allocator"
    fits, need, free = capture_fits(batch, seq_len, device)
    if not fits:
        return (
            None,
            (
                f"a CUDA graph for batch size {batch} needs about {need:.0f} GiB of GPU memory, but "
                f"only {free:.0f} GiB is free"
            ),
        )
    try:
        with _hold_other_threads_waits():
            return TrunkGraph(model, batch, seq_len, device), None
    except torch.cuda.OutOfMemoryError:
        pass  # Clean up after the except block, once the exception's frames no longer hold the failed capture's memory.
    gc.collect()
    empty_cache()
    return None, f"capturing a CUDA graph for batch size {batch} ran out of GPU memory"


class KitV0:
    def __init__(self, kit, model, shapes, seq_len: int, device, pre_snapshot: dict | None = None, levers=None):
        import torch

        self.kit, self.model, self.shapes, self.replays = kit, model, tuple(shapes), 0
        self.levers = tuple(levers or ("poscache", "fused", "graph", "xattn"))
        self.pre_snapshot = pre_snapshot or {}
        self.post_snapshot = method_snapshot(model)
        self.patched_methods = (
            sorted(n for n, v in self.post_snapshot.items() if self.pre_snapshot.get(n) != v)
            if self.pre_snapshot
            else []
        )
        self.effective_checks = 0
        self.attentions = [(name, m) for name, m in model.named_modules() if hasattr(m, "to_rel_k")]
        self.device = torch.device(device)
        self.seq_len = seq_len
        self.lazy_capture = False
        self.lazy_captures = []
        self.ungraphed = {}
        self.graphs = {}
        if "graph" in self.levers:
            for b in self.shapes:
                g, why = capture_or_none(model, b, seq_len, self.device)
                if g is None:
                    self.ungraphed[b] = why
                else:
                    self.graphs[b] = g
        self.pinned_buffers = self._buffer_state() if "graph" in self.levers else {}

    def _buffer_state(self) -> dict:
        import torch

        st = {}
        if not hasattr(self.model, "named_modules"):
            return st
        for name, m in self.attentions:
            c = getattr(m, "_fastkit_relk", None)
            if c is not None:
                st[f"{name}._fastkit_relk"] = (int(c[1].data_ptr()), tuple(c[1].shape), str(c[1].device), str(c[0]))
            xc = m.__dict__.get("_xattn_relk") if hasattr(m, "__dict__") else None
            if isinstance(xc, dict):
                for k, t in xc.items():
                    if hasattr(t, "data_ptr"):
                        st[f"{name}._xattn_relk[{k}]"] = (int(t.data_ptr()), tuple(t.shape), str(t.device))
        p0 = next(iter(self.model.parameters()), None) if hasattr(self.model, "parameters") else None
        if p0 is not None:
            st["parameters.device"] = (str(p0.device),)
        for b, g in self.graphs.items():
            for nm in ("static_in", "static_emb"):
                t = getattr(g, nm, None)
                if torch.is_tensor(t):
                    st[f"graph[{b}].{nm}"] = (int(t.data_ptr()), tuple(t.shape), str(t.device))
        return st

    def check_buffers(self):
        """Raise if parameters moved or static buffers or cached positional keys were reallocated."""
        if not self.pinned_buffers:
            return
        now = self._buffer_state()
        changed = sorted(k for k in self.pinned_buffers if self.pinned_buffers[k] != now.get(k))
        if changed:
            raise RuntimeError(
                "cannot run the CUDA graph, because these tensors were moved or replaced after it "
                f"was captured: {changed[:6]}"
            )

    def embed(self, x):
        """Return the [B, 896, 3072] trunk embedding.

        With a graph, the next replay at this batch size overwrites it.
        """
        import torch

        if x.dim() != 3:
            raise RuntimeError(f"input has {x.dim()} dimensions, but embed() expects shape (batch, {self.seq_len}, 4)")
        b = int(x.shape[0])
        if "graph" not in self.levers or b in self.ungraphed or int(x.shape[1]) != self.seq_len:
            with torch.no_grad():
                return self.model(x, return_only_embeddings=True)
        if b not in self.graphs:
            if not self.lazy_capture:
                raise RuntimeError(
                    f"no CUDA graph was captured for batch size {b} (available batch sizes: {sorted(self.graphs)})"
                )
            g, why = capture_or_none(self.model, b, self.seq_len, self.device)
            if g is None:
                self.ungraphed[b] = why
                with torch.no_grad():
                    return self.model(x, return_only_embeddings=True)
            self.graphs[b] = g
            self.lazy_captures.append(b)
            self.pinned_buffers = self._buffer_state()
        self.check_buffers()
        with torch.no_grad():
            emb = self.graphs[b](x)
        self.replays += 1
        return emb

    def patches_effective(self) -> dict:
        now = method_snapshot(self.model)
        lost = [n for n in self.patched_methods if now.get(n) != self.post_snapshot.get(n)]
        missing = []
        if self.pre_snapshot:
            for lv in self.levers:
                targets = LEVER_TARGETS.get(lv, ())
                if targets and not any(
                    self.post_snapshot[n][1] in targets if self.post_snapshot[n][0] == "cls" else True
                    for n in self.patched_methods
                ):
                    missing.append(lv)
        self.effective_checks += 1
        if lost or missing:
            raise RuntimeError(
                f"some optimizations are not active (layers whose forward method changed: {lost[:5]}; "
                f"optimizations not applied: {missing})"
            )
        return {
            "n_patched_methods": len(self.patched_methods),
            "lost": lost,
            "levers_without_patch": missing,
            "checks": self.effective_checks,
        }

    def stamp(self) -> dict:
        st = dict(self.kit.stamp() if hasattr(self.kit, "stamp") else {})
        st.update(
            graph_scope=GRAPH_SCOPE,
            captured_shapes=sorted(self.graphs),
            lazy_captures=list(self.lazy_captures),
            ungraphed=dict(self.ungraphed),
            replays=self.replays,
            n_patched_methods=len(self.patched_methods),
            patched_methods=self.patched_methods[:64],
            n_pinned_buffers=len(self.pinned_buffers),
        )
        return st

    def release_graphs(self):
        import torch

        for g in list(self.graphs.values()):
            g.release()
        self.graphs = {}
        self.ungraphed = {}
        self.pinned_buffers = {}
        gc.collect()
        if torch.cuda.is_available():
            empty_cache()

    def close(self):
        """Restore upstream modules and free every graph's memory now."""
        import torch

        for g in list(self.graphs.values()):
            g.release()
        self.graphs = {}
        self.ungraphed = {}
        self.pinned_buffers = {}
        out = self.kit.close() if hasattr(self.kit, "close") else None
        gc.collect()
        if torch.cuda.is_available():
            empty_cache()
        return out
