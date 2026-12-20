# Restates code from vortex's model.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): replays the single-token decode step
# as CUDA graphs.
"""Replay the Evo 2 single-token decode step as CUDA graphs, matching upstream's outputs.

A generate() call runs its first decode step eagerly, captures the second and replays the graph for
later tokens. Short prompts decode eagerly. On one GPU the whole step is one graph. On several, each
device's consecutive blocks form one graph.

Because a graph cannot span devices, this module calls each device's blocks directly, the one place
it re-states an upstream loop (3 lines of vortex's `stateful_forward`).
"""

import sys
from evo2_opt import is_verbose, without_secrets
from evo2_opt._interrupts import from_signal_handler, record
from evo2_opt._oom import is_oom
import time
import weakref


from evo2_opt.gen._chain import chain_install, chain_next, chain_uninstall as _chain_uninstall

TAG = "[evo2-gen cudagraph]"


def chain_uninstall(obj, fn, prev):
    return _chain_uninstall(obj, fn, prev, tag=TAG)


LEVER = "cudagraph"
__all__ = [
    "arm", "install", "remove", "status", "Handle", "CaptureRefused", "TAG", "chain_install",
    "chain_next", "chain_uninstall",
]


class CacheFull(RuntimeError):
    """Raised when a step would overflow the KV cache. The step is not retried."""


class CaptureRefused(RuntimeError):
    """Raised when the decode step cannot be captured. `.reason` says why."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _say(word, reason, verbose=True):
    if verbose and (word in ("NOTE", "WARNING") or is_verbose()):
        print(f"{TAG} {word}: {without_secrets(reason)}", file=sys.stdout, flush=True)


def _striped(model):
    """Return the StripedHyena module from an Evo2 instance or the module itself."""
    inner = getattr(model, "model", model)
    if not hasattr(inner, "blocks") or not hasattr(inner, "block_idx_to_name"):
        raise TypeError(
            f"{TAG} install() expects an Evo2 instance or its StripedHyena module, got {type(model).__name__}"
        )
    return inner


class _Seg:
    """A device's consecutive blocks, or the whole forward if `blocks` is None."""

    def __init__(self, device, blocks):
        self.device = device
        self.blocks = blocks
        self.graph = None
        self.pool = None  # Private pool, kept alive by an empty sentinel graph so re-captures reuse it.
        self.sentinel = None
        self.static_in = None
        self.static_out = None
        self.entries = []  # Hyena state slots as (dict, key, static tensor).
        self.meta = []  # Transformer Engine FP8 scaling tensors.

    def drop(self):
        self.graph = None
        self.static_in = self.static_out = None
        self.entries = []
        self.meta = []


class _Runner:
    """Hook StripedHyena's forward and manage the decode-step graphs."""

    def __init__(self, sh, *, warmup, min_prompt_tokens, verbose, capture_error_mode, step_tokens=1):
        import torch  # noqa: F401

        self.sh = sh
        self.prev_forward = None
        self.block_prev = [None for _ in sh.blocks]
        self.warmup = int(warmup)
        self.step_tokens = int(step_tokens)  # Tokens per captured step (1 for ordinary decoding).
        self.verbose = verbose
        self.capture_error_mode = capture_error_mode
        self.min_prompt_tokens = min_prompt_tokens if min_prompt_tokens is not None else self._min_prompt_tokens(sh)
        self.segs = self._segments(sh)
        self.mode = "whole" if len(self.segs) == 1 else "segments"
        if self.mode == "whole":
            self.segs = [_Seg(self.segs[0].device, None)]
        self.devices = sorted({str(s.device) for s in self.segs})
        self.record = {
            "lever": LEVER,
            "armed": True,
            "installed": False,
            "mode": self.mode,
            "segments": [
                {"device": str(s.device), "blocks": (None if s.blocks is None else [s.blocks[0], s.blocks[-1]])}
                for s in self.segs
            ],
            "captures": 0,
            "replays": 0,
            "eager_decode_steps": 0,
            "prefills": 0,
            "refusals": [],
            "disabled": None,
            "capture_failures": 0,
            "fallbacks": 0,
            "captures_since_failure": 0,
            "last_capture": None,
            "warmup": self.warmup,
            "min_prompt_tokens": self.min_prompt_tokens,
            "devices": self.devices,
        }
        self.lens = {}  # Per-device static int32 `cache_seqlens` for flash-attn.
        self.mha_ref = None
        self.batch = None
        self.refused_mha = None
        self.pending_mha = None
        self.phase = "eager"  # State of the per-block hooks: "eager", "capture" or "replay".
        self.cur_ipd = None
        self.snaps = {}
        self.side_streams = {}
        if self.mode == "segments":
            self._install_hooks()

    @staticmethod
    def _segments(sh):
        import torch

        segs = []
        for idx in range(len(sh.blocks)):
            dev = torch.device(sh.block_idx_to_device[idx])
            if dev.type != "cuda":
                raise CaptureRefused(f"block {idx} is on {dev}, but CUDA graphs require a CUDA device")
            if segs and segs[-1].device == dev:
                segs[-1].blocks.append(idx)
            else:
                if any(s.device == dev for s in segs):
                    raise CaptureRefused(f"the blocks on {dev} must be consecutive, but block {idx} is not")
                segs.append(_Seg(dev, [idx]))
        return segs

    @staticmethod
    def _min_prompt_tokens(sh):
        longest = 0
        for idx, blk in enumerate(sh.blocks):
            name = sh.block_idx_to_name(idx)
            if name == "mha":
                mha = blk.inner_mha_cls
                if not getattr(mha, "use_flash_attn", False):
                    raise CaptureRefused("config.use_flash_attn must be True")
                if getattr(mha, "rotary_emb_dim", 0) % 16 != 0:
                    raise CaptureRefused(f"rotary_emb_dim must be a multiple of 16, got {mha.rotary_emb_dim}")
                continue
            filt = getattr(blk, "filter", None)
            if filt is None or not hasattr(filt, "short_filter_length"):
                raise CaptureRefused(f"block {idx} ({type(blk).__name__}) has no supported Hyena filter")
            longest = max(longest, int(filt.short_filter_length))
            if filt.fir_inner_filter_length is not None:
                longest = max(longest, int(filt.fir_inner_filter_length))
        try:
            from vortex.model.attention import local_flash_attn_with_kvcache
        except Exception as exc:  # pragma: no cover
            raise CaptureRefused(f"could not import vortex.model.attention: {exc!r}")
        if local_flash_attn_with_kvcache is None:
            raise CaptureRefused("FlashAttention's KV cache kernel (local_flash_attn_with_kvcache) is not available")
        return longest - 1

    def _install_hooks(self):
        anchors = {s.blocks[0]: s for s in self.segs}
        self.block_hooks = []
        for idx, blk in enumerate(self.sh.blocks):
            hook = self._make_hook(idx, blk, anchors.get(idx))
            self.block_prev[idx] = chain_install(blk, hook)
            self.block_hooks.append(hook)

    def _block_next(self, idx, *args, **kwargs):
        """Call block `idx`'s forward as it was before this hook."""
        return chain_next(self.sh.blocks[idx], self.block_prev[idx], *args, **kwargs)

    def _make_hook(self, idx, blk, seg):
        runner = self

        def hooked(u, inference_params=None, padding_mask=None, *args, **kwargs):
            if runner.phase == "eager" or padding_mask is not None:
                return runner._block_next(idx, u, inference_params, padding_mask, *args, **kwargs)
            if seg is None:
                return u, None  # This block already ran in the graph launched at its segment's first block.
            return runner._anchor(seg, u), None

        hooked._evo2_gen_cudagraph_idx = idx
        return hooked

    def _remove_hooks(self):
        for idx, blk in enumerate(self.sh.blocks):
            if idx < len(getattr(self, "block_hooks", [])):
                chain_uninstall(blk, self.block_hooks[idx], self.block_prev[idx])

    def _next(self, *args, **kwargs):
        """Call the model's forward as it was before this hook."""
        return chain_next(self.sh, self.prev_forward, *args, **kwargs)

    def forward(self, x, inference_params_dict=None, padding_mask=None):
        from evo2_opt.kit.guard import in_checked_call

        if inference_params_dict is None or padding_mask is not None or not in_checked_call(self.sh):
            return self._next(x, inference_params_dict=inference_params_dict, padding_mask=padding_mask)
        mha = inference_params_dict.get("mha") if isinstance(inference_params_dict, dict) else None
        decode = (
            mha is not None
            and x.dim() == 2
            and x.shape[1] == self.step_tokens
            and mha.seqlen_offset > 0
            and self.record["disabled"] is None
        )
        if not decode:
            if mha is not None and mha.seqlen_offset == 0:
                self.record["prefills"] += 1
            return self._next(x, inference_params_dict=inference_params_dict, padding_mask=padding_mask)
        if self.refused_mha is not None and self.refused_mha() is mha:
            self.record["eager_decode_steps"] += 1
            return self._next(x, inference_params_dict=inference_params_dict, padding_mask=padding_mask)
        import torch

        with torch.inference_mode():
            live = (
                self.mha_ref is not None
                and self.mha_ref() is mha
                and x.shape[0] == self.batch
                and all(s.graph is not None for s in self.segs)
                and self._slots_intact(inference_params_dict)
            )
            if not live:
                if self.pending_mha is None or self.pending_mha() is not mha:
                    # Run the first decode step eagerly to create the fp32 states the graph needs.
                    self.pending_mha = weakref.ref(mha)
                    self.record["eager_decode_steps"] += 1
                    return self._next(x, inference_params_dict=inference_params_dict, padding_mask=padding_mask)
                self.pending_mha = None
                try:
                    return self._capture(x, inference_params_dict)
                except CaptureRefused as exc:
                    self._refuse(exc.reason, mha)
                except Exception as exc:
                    if is_oom(exc) or from_signal_handler(exc):
                        raise
                    text = without_secrets(str(exc)).partition("\n")[0][:300]
                    reason = f"recording the graph raised {type(exc).__name__}: {text}"
                    self.record["capture_failures"] = self.record.get("capture_failures", 0) + 1
                    self._refuse(reason, mha)
                    raise CaptureRefused(
                        reason + ". Generation cannot use CUDA graphs in this environment. Unset EVO2_OPT to generate "
                        "with the original Evo 2."
                    ) from exc
                self._drop_graphs()
                self.record["eager_decode_steps"] += 1
                return self._next(x, inference_params_dict=inference_params_dict, padding_mask=padding_mask)
            self.pending_mha = None
            return self._replay(x, inference_params_dict)

    def _refuse(self, reason, mha):
        self.record["refusals"].append({"t": time.time(), "reason": reason})
        self.refused_mha = weakref.ref(mha) if mha is not None else None
        _say("WARNING", reason + ". This generate() call cannot be sped up with a CUDA graph.", self.verbose)

    def _slots_intact(self, ipd):
        for seg in self.segs:
            for d, k, static in seg.entries:
                if d.get(k) is not static:
                    return False
        return ipd.get("mha").lengths_per_sample is None

    def _drop_graphs(self):
        for seg in self.segs:
            seg.drop()
        self.mha_ref = None
        self.lens = {}
        self.phase = "eager"
        self.cur_ipd = None

    def _collect_entries(self, ipd, batch, block_indices, device):
        entries = []
        for idx in block_indices:
            blk = self.sh.blocks[idx]
            name = self.sh.block_idx_to_name(idx)
            if name == "mha":
                continue
            params = ipd.get(name)
            if params is None:
                raise CaptureRefused(f"inference_params_dict has no '{name}' entry")
            filt = blk.filter
            expect = {"fir_state_dict": int(filt.short_filter_length) - 1}
            if filt.fir_inner_filter_length is not None:
                expect["fir_inner_state_dict"] = int(filt.fir_inner_filter_length) - 1
            else:
                expect["state_dict"] = None
            for attr, full in expect.items():
                d = getattr(params, attr, None)
                if d is None or idx not in d:
                    raise CaptureRefused(f"{name}.{attr}[{idx}] was not filled when the prompt was processed")
                t = d[idx]
                if full is not None and t.shape[-1] != full:
                    raise CaptureRefused(
                        f"the prompt is shorter than {self.min_prompt_tokens} tokens "
                        f"({name}.{attr}[{idx}] has only {t.shape[-1]} of {full} values so far)"
                    )
                if t.shape[0] != batch:
                    raise CaptureRefused(f"{name}.{attr}[{idx}] has batch size {t.shape[0]}, but the input has {batch}")
                if t.device != device:
                    raise CaptureRefused(f"{name}.{attr}[{idx}] is on {t.device}, but its block is on {device}")
                entries.append((d, idx, t))
        return entries

    def _collect_meta(self, block_indices):
        import torch

        out, seen = [], set()
        for idx in block_indices:
            for m in self.sh.blocks[idx].modules():
                meta = getattr(m, "fp8_meta", None)
                if not isinstance(meta, dict):
                    continue
                for key in ("scaling_fwd", "scaling_bwd"):
                    obj = meta.get(key)
                    if obj is None:
                        continue
                    for attr in ("scale", "scale_inv", "amax_history"):
                        t = getattr(obj, attr, None)
                        if isinstance(t, torch.Tensor) and id(t) not in seen:
                            seen.add(id(t))
                            out.append(t)
        return out

    def _body(self, seg, ipd):
        """Run one segment and copy its new Hyena states into the static tensors."""
        mha = ipd["mha"]
        mha.lengths_per_sample = self.lens[str(seg.device)]
        try:
            if seg.blocks is None:
                out, _ = self._next(seg.static_in, inference_params_dict=ipd)
            else:
                u = seg.static_in
                for idx in seg.blocks:  # Repeat stateful_forward's per-block call for this segment's blocks.
                    u, _ = self._block_next(idx, u, inference_params=ipd[self.sh.block_idx_to_name(idx)])
                out = u
        finally:
            mha.lengths_per_sample = None
        for d, k, static in seg.entries:
            new = d[k]
            if new is not static:
                if new.shape != static.shape or new.dtype != static.dtype or new.device != static.device:
                    raise CaptureRefused(
                        f"the state of layer {k} changed shape, type or device during the step: {tuple(static.shape)} "
                        f"{static.dtype} {static.device} -> {tuple(new.shape)} {new.dtype} {new.device}"
                    )
                static.copy_(new)
                d[k] = static
        return out

    @staticmethod
    def _restore(seg, snap):
        states, metas = snap
        for (d, k, static), saved in zip(seg.entries, states):
            static.copy_(saved)
            d[k] = static
        for t, saved in zip(seg.meta, metas):
            t.copy_(saved)

    def _seg_capture(self, seg, ipd, u):
        """Warm up and capture `seg.graph`, leaving the states unchanged."""
        import torch

        if u.device != seg.device:
            raise CaptureRefused(f"the input is on {u.device}, but its blocks are on {seg.device}")
        seg.static_in = u.clone()
        snap = self.snaps[id(seg)]
        cur = torch.cuda.current_stream(seg.device)
        # Reuse one stream per device, as each new stream gets its own cuBLAS workspace.
        side = self._side_stream(seg.device)
        side.wait_stream(cur)
        try:
            with torch.cuda.device(seg.device):
                with torch.cuda.stream(side):
                    for _ in range(self.warmup):
                        self._body(seg, ipd)
                        self._restore(seg, snap)
                cur.wait_stream(side)
                self._ensure_pool(seg, side)
                torch.cuda.synchronize(seg.device)
                graph = torch.cuda.CUDAGraph()
                # Avoid `torch.cuda.graph`, which calls empty_cache() and makes the next prefill
                # re-map memory under expandable_segments.
                # A capture-only stream keeps the graph's cuBLAS workspace from being reused elsewhere.
                with torch.cuda.stream(
                    self.side_streams.setdefault(f"capture {seg.device}", torch.cuda.Stream(seg.device, priority=-1))
                ):
                    seg.static_out = record(
                        graph, lambda: self._body(seg, ipd), pool=seg.pool, capture_error_mode=self.capture_error_mode
                    )
                cur.wait_stream(side)
        except BaseException:
            graph = None
            self._heal_capture_state(seg.device)
            self._restore(seg, snap)
            ipd["mha"].lengths_per_sample = None
            raise
        self._restore(seg, snap)
        seg.graph = graph

    def _ensure_pool(self, seg, side):
        """Create the segment's memory pool and an empty graph that keeps it alive.

        Without that graph, re-capturing fails under expandable_segments.
        """
        import torch

        if seg.pool is not None and seg.sentinel is not None:
            return
        seg.pool = torch.cuda.graph_pool_handle()
        sentinel = torch.cuda.CUDAGraph()
        with torch.cuda.stream(side):
            record(sentinel, lambda: None, pool=seg.pool, capture_error_mode=self.capture_error_mode)
        seg.sentinel = sentinel

    def _side_stream(self, device):
        import torch

        key = str(device)
        if key not in self.side_streams:
            self.side_streams[key] = torch.cuda.Stream(device=device)
        return self.side_streams[key]

    @staticmethod
    def _heal_capture_state(device):
        """Take torch's CUDA RNG out of capture mode after a failed capture.

        Otherwise later sampling may raise.
        """
        import torch

        try:
            with torch.cuda.device(device):
                cur = torch.cuda.current_stream(device)
                if torch.cuda.is_current_stream_capturing():
                    try:
                        torch.cuda.CUDAGraph().capture_end()
                    except Exception:
                        pass
                torch.cuda.synchronize(device)
                g = torch.cuda.CUDAGraph()
                side = torch.cuda.Stream(device=device)
                side.wait_stream(cur)
                with torch.cuda.graph(g, pool=torch.cuda.graph_pool_handle(), stream=side):
                    pass
                cur.wait_stream(side)
                del g
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
            return True
        except Exception as exc:  # noqa: BLE001
            _say("NOTE", f"could not reset CUDA after failing to record a graph ({type(exc).__name__}: {exc})", True)
            return False

    def _seg_replay(self, seg, u):
        seg.static_in.copy_(u)
        seg.graph.replay()
        self.record["replays"] += 1
        return seg.static_out.clone()

    def _anchor(self, seg, u):
        if self.phase == "capture":
            self._seg_capture(seg, self.cur_ipd, u)
        return self._seg_replay(seg, u)

    def _fill_lens(self, off):
        for t in self.lens.values():
            t.fill_(off)

    def _capture(self, x, ipd):
        import torch

        t0 = time.perf_counter()
        mha = ipd["mha"]
        batch = int(x.shape[0])
        if batch > int(mha.max_batch_size):
            raise CaptureRefused(f"batch size {batch} exceeds inference_params.max_batch_size ({mha.max_batch_size})")
        if mha.lengths_per_sample is not None:
            raise CaptureRefused("inference_params.lengths_per_sample is set, which is not supported")
        if not mha.key_value_memory_dict:
            raise CaptureRefused(
                "mha.key_value_memory_dict is empty, because no prompt was processed with these inference_params"
            )
        self._drop_graphs()  # Free old graphs so their memory returns to the persistent pools.
        self.batch = batch
        for seg in self.segs:
            blocks = seg.blocks if seg.blocks is not None else list(range(len(self.sh.blocks)))
            seg.entries = self._collect_entries(ipd, batch, blocks, seg.device)
            seg.meta = self._collect_meta(blocks)
            self.lens[str(seg.device)] = torch.zeros(int(mha.max_batch_size), dtype=torch.int32, device=seg.device)
        for idx, kv in mha.key_value_memory_dict.items():
            want = self.sh.block_idx_to_device[idx]
            if kv.device != torch.device(want):
                raise CaptureRefused(f"the KV cache of layer {idx} is on {kv.device}, but its block is on {want}")
        self._fill_lens(int(mha.seqlen_offset))
        self.snaps = {
            id(seg): ([static.clone() for _, _, static in seg.entries], [t.clone() for t in seg.meta])
            for seg in self.segs
        }
        try:
            if self.mode == "whole":
                seg = self.segs[0]
                self._seg_capture(seg, ipd, x)
                logits = self._seg_replay(seg, x)
            else:
                self.phase, self.cur_ipd = "capture", ipd
                try:
                    logits, _ = self._next(x, inference_params_dict=ipd)
                finally:
                    self.phase, self.cur_ipd = "eager", None
        except BaseException:
            # Restore every segment, since earlier ones may already have replayed.
            for seg in self.segs:
                self._restore(seg, self.snaps[id(seg)])
            # Drop rotary tables rebuilt during capture, since they stay empty until replay.
            for m in self.sh.modules():
                if hasattr(m, "_cos_cached"):
                    m._cos_cached = None
            mha.lengths_per_sample = None
            raise
        finally:
            self.snaps = {}
        self.mha_ref = weakref.ref(mha)
        self.record["captures"] += 1
        self.record["captures_since_failure"] += 1
        self.record["installed"] = True
        cap = {
            "t": time.time(),
            "batch": batch,
            "seqlen_offset_at_capture": int(mha.seqlen_offset),
            "max_seqlen": int(mha.max_seqlen),
            "state_slots": sum(len(s.entries) for s in self.segs),
            "fp8_meta_tensors": sum(len(s.meta) for s in self.segs),
            "kv_layers": len(mha.key_value_memory_dict),
            "capture_s": round(time.perf_counter() - t0, 3),
            "warmup": self.warmup,
            "pool": "one persistent pool per segment",
            "mode": self.mode,
            "graphs": len(self.segs),
            "devices": self.devices,
            "memory_reserved_mib": {str(d): torch.cuda.memory_reserved(d) >> 20 for d in self.devices},
        }
        self.record["last_capture"] = cap
        what = (
            "the whole decode step as one CUDA graph"
            if self.mode == "whole"
            else f"the decode step as {cap['graphs']} CUDA graphs (segments {self.record['segments']})"
        )
        _say(
            "INSTALLED",
            f"captured {what} on {','.join(self.devices)} in {cap['capture_s']} s (batch size {batch}, "
            f"max_seqlen {cap['max_seqlen']})",
            self.verbose,
        )
        return logits, ipd

    def _replay(self, x, ipd):
        mha = ipd["mha"]
        off = int(mha.seqlen_offset)
        if off + 1 > int(mha.max_seqlen):
            raise CacheFull(
                f"{TAG} The KV cache is full (seqlen_offset={off}, max_seqlen={mha.max_seqlen}). "
                "It must have room for the prompt and all generated tokens."
            )
        self._fill_lens(off)
        if self.mode == "whole":
            return self._seg_replay(self.segs[0], x), ipd
        self.phase, self.cur_ipd = "replay", ipd
        try:
            logits, _ = self._next(x, inference_params_dict=ipd)
        finally:
            self.phase, self.cur_ipd = "eager", None
        return logits, ipd


class Handle:
    """Handle returned by `install`. `.record` is the live status."""

    name = LEVER
    generate = None

    def __init__(self, model, record, knobs, verbose):
        self._model = model
        self.record = record
        self.knobs = knobs
        self._verbose = verbose

    @property
    def armed(self):
        return bool(self.record.get("armed"))

    def describe(self):
        r = self.record
        return {
            "name": LEVER,
            "knobs": dict(self.knobs),
            "numerics_class": "exact",
            "armed": bool(r.get("armed")),
            "mode": r.get("mode"),
            "segments": r.get("segments"),
            "devices": r.get("devices"),
            "min_prompt_tokens": r.get("min_prompt_tokens"),
            "captures": r.get("captures", 0),
            "replays": r.get("replays", 0),
            "eager_decode_steps": r.get("eager_decode_steps", 0),
            "refusals": [x["reason"] for x in r.get("refusals", [])],
            "disabled": r.get("disabled"),
            "what": "Replays vortex's decode step from CUDA graphs during generate().",
        }

    def uninstall(self):
        remove(self._model, verbose=self._verbose)


WARMUP = 2  # Number of eager warm-up runs before each capture.


def install(
    model, *, warmup=WARMUP, min_prompt_tokens=None, verbose=True, capture_error_mode="thread_local", step_tokens=1
):
    """Enable CUDA-graph decoding on an Evo2 or StripedHyena instance and return a `Handle`.

    Only steps with exactly `step_tokens` tokens are captured. The rest run eagerly.
    """
    knobs = {
        "warmup": warmup,
        "min_prompt_tokens": min_prompt_tokens,
        "capture_error_mode": capture_error_mode,
        "step_tokens": step_tokens,
    }
    sh = _striped(model)
    existing = getattr(sh, "_evo2_gen_cudagraph", None)
    if existing is not None:
        return Handle(model, existing.record, knobs, verbose)
    try:
        import torch

        if not torch.cuda.is_available():
            raise CaptureRefused("torch.cuda is not available")
        runner = _Runner(
            sh,
            warmup=warmup,
            min_prompt_tokens=min_prompt_tokens,
            verbose=verbose,
            capture_error_mode=capture_error_mode,
            step_tokens=step_tokens,
        )
    except CaptureRefused as exc:
        record = {
            "lever": LEVER,
            "armed": False,
            "installed": False,
            "refusals": [{"t": time.time(), "reason": exc.reason}],
            "disabled": exc.reason,
        }
        sh._evo2_gen_cudagraph_record = record
        _say("NOTE", exc.reason + ". Generation will run without CUDA graphs, which is slower.", verbose)
        return Handle(model, record, knobs, verbose)
    sh._evo2_gen_cudagraph = runner
    runner.prev_forward = chain_install(sh, runner.forward)
    shape = (
        "one CUDA graph"
        if runner.mode == "whole"
        else f"{len(runner.segs)} CUDA graphs (segments {runner.record['segments']})"
    )
    _say(
        "ARMED",
        f"the decode step will be recorded as {shape} on {','.join(runner.devices)} "
        f"(after {runner.warmup} warm-up steps, for prompts of at least {runner.min_prompt_tokens} tokens)",
        verbose,
    )
    return Handle(model, runner.record, knobs, verbose)


arm = install


def remove(model, verbose=True):
    """Unhook the model and drop its graphs and pools."""
    sh = _striped(model)
    runner = getattr(sh, "_evo2_gen_cudagraph", None)
    if runner is None:
        return {"lever": LEVER, "armed": False, "removed": False}
    # Unhook first, since this raises if a later hook is still installed.
    chain_uninstall(sh, runner.forward, runner.prev_forward)
    runner._remove_hooks()
    runner._drop_graphs()
    for seg in runner.segs:
        seg.sentinel = None
        seg.pool = None
    del sh._evo2_gen_cudagraph
    runner.side_streams = {}
    rec = dict(runner.record, armed=False, removed=True)
    sh._evo2_gen_cudagraph_record = rec
    try:
        import torch

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception:
        pass
    _say(
        "REMOVED",
        f"restored the original forward pass after {rec['captures']} captures and {rec['replays']} replays",
        verbose,
    )
    return rec


def status(model):
    sh = _striped(model)
    runner = getattr(sh, "_evo2_gen_cudagraph", None)
    if runner is not None:
        return runner.record
    return getattr(
        sh, "_evo2_gen_cudagraph_record", {"lever": LEVER, "armed": False, "installed": False, "refusals": []}
    )
