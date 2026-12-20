"""Optimizations patched into Proteina-Complexa.

Call `install()` after importing proteinfoundation.proteina and before loading the checkpoint. An
optimization whose upstream function was edited (see REPLACED) is turned off with a warning.

- onehot_f32: replaces feature_utils.bin_and_one_hot to build one-hot features as float32 directly.
- target_hoist: in ConcatPairFeaturesFactory.forward, computes the target x target pair block once
  per sampling loop.
- pair_assembly: in the same method, builds the extended pair tensor by block copies when no mask
  is padded.
- loop_desync: patches ProductSpaceFlowMatcher.full_simulation and RDNFlowMatcher.simulation_step so
  that the sampling loop branches on a CPU copy of each step's time. It also patches
  rdn_flow_matcher.vf_to_score / score_to_vf. All four are re-created from their own source with a
  few lines rewritten.
- pair_bias_rows: in PairBiasAttention.forward, computes each layer's pair LayerNorm and bias on row
  blocks to save memory.
- pair_bias_fused: normalizes the pair representation once per forward and computes all layers'
  biases together, with the LayerNorm affine folded into the weights.
- attn_sdpa: replaces PairBiasAttention._attn with scaled_dot_product_attention, filling masked
  pairs in the bias with -1e4 as upstream's own flash variant does.

torch and proteinfoundation are imported inside functions so that this module imports without them.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import inspect
import math
import re
import sys
import textwrap
import traceback
import types
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import TAG

EXACT, TOLERANCE = "exact", "tolerance"


class LeverError(RuntimeError):
    """Raised when an optimization cannot be installed."""

    def __init__(self, lever: str, reason: str):
        super().__init__(f"{lever}: {reason}")
        self.lever, self.reason = lever, reason


class Lever:
    """Registry entry for one optimization and its installer."""

    __slots__ = ("name", "tier", "words", "installer", "zeroed")

    def __init__(self, name: str, tier: str, words: str, installer: Callable[[], None], zeroed: Sequence[str] = ()):
        self.name, self.tier, self.words, self.installer, self.zeroed = name, tier, words, installer, tuple(zeroed)


_STATS: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
_ORIG: dict = {}
# Original functions keyed by the id of their replacement, for calls from a user's subclass.
_STOCK: Dict[int, object] = {}
WHY_UNUSED: Dict[str, str] = {}
_ACTIVE: set = set()
_FAILED: set = set()
_UNTIL_EXIT = contextlib.ExitStack()
_SCOPE = types.SimpleNamespace(predicting=False, armed=False, store={}, fms=[], tails={})
# A user's code can change memoized values, so when it runs, recheck them at the first 4 network calls and every 50th.
_WATCH = types.SimpleNamespace(edited=False, user_code=False, calls=0, first=4, every=50, changing=set())
_COUNTS = {"predict_steps": 0, "forwards": 0, "rewards_failed": 0}
LAYER_NORM_MAX = 1 << 32  # The pinned PyTorch's layer_norm gives wrong results above this many elements.
ROWS_BYTES = {"pair_bias_rows": 64 << 20, "pair_bias_fused": 256 << 20}  # Approximate row-block sizes in bytes.


def _patch(owner, attr: str, new, lever: str) -> None:
    """Replace `owner.attr` by `new` once, keeping the original."""
    key = (owner, attr)
    if key in _ORIG:
        return
    if not hasattr(owner, attr):
        raise LeverError(lever, f"{getattr(owner, '__name__', owner)!r} has no attribute {attr!r} (upstream changed)")
    _ORIG[key] = _STOCK[id(new)] = getattr(owner, attr)
    setattr(owner, attr, new)


def _orig(owner, attr: str):
    return _ORIG[(owner, attr)]


def _is_users(namespace: dict) -> bool:
    """Return whether code with these globals is a user's, rather than upstream's, its libraries' or ours."""
    package = str(namespace.get("__name__")).partition(".")[0]
    return package not in ("proteinfoundation", "torch", "einops", "loralib", "complexa_opt", "opt_core")


def _hooked(*modules) -> bool:
    """Return whether any of `modules` has a forward hook of its own."""
    return any(m._forward_hooks or m._forward_pre_hooks for m in modules)


def _has_global_hook() -> bool:
    from torch.nn.modules.module import _global_forward_hooks, _global_forward_pre_hooks

    return bool(_global_forward_hooks or _global_forward_pre_hooks)


def _give_up(lever: str, what: str) -> None:
    WHY_UNUSED[lever] = f"it {what}"
    print(f"[{TAG}] WARNING: the {lever} optimization {what}, so this run goes on without it.", file=sys.stderr)


def _call_stock(replacement, *args, **kwargs):
    with _layer_norm_in_pieces():  # A user's script may call the model outside `predict_step`.
        return _STOCK[id(replacement)](*args, **kwargs)


def _or_stock(*levers: str):
    """If the decorated function raises, retry with upstream's, and keep using upstream's if that works."""

    def decorate(ours):
        @functools.wraps(ours)
        def run(*args, **kwargs):
            if run in _FAILED:
                return _call_stock(run, *args, **kwargs)
            try:
                return ours(*args, **kwargs)
            except (RuntimeError, LookupError, AttributeError, TypeError, ValueError) as e:
                if any(_is_users(frame.f_globals) for frame, _ in traceback.walk_tb(e.__traceback__)):
                    raise  # A hook or signal handler may mean to stop the run.
                what = f"failed ({type(e).__name__}: {' '.join(str(e).split())})"
            result = _call_stock(run, *args, **kwargs)
            _FAILED.add(run)
            for lever in filter(_ACTIVE.__contains__, levers):
                _give_up(lever, what)
            return result

        return run

    return decorate


CHECK = "check_"  # Counters with this prefix don't show that an optimization ran.


def _recheck(lever: str) -> bool:
    due = _WATCH.calls <= _WATCH.first or _WATCH.calls % _WATCH.every == 0
    return _WATCH.user_code and (due or lever in _WATCH.changing)


def _found_change(lever: str) -> None:
    if lever not in _WATCH.changing:
        _WATCH.changing.add(lever)
        late = " Earlier steps may have missed the change, so this batch's designs may be wrong. Use mode off."
        print(
            f"[{TAG}] WARNING: your code changes values that the {lever} optimization reuses during sampling, so they "
            f"are now checked at every step, which is slower.{late * (_WATCH.calls > _WATCH.first)}",
            file=sys.stderr,
        )


def _fingerprint(value) -> str:
    values = value if isinstance(value, tuple) else (value,)
    return str([x.sum(tuple(range(x.ndim - 1))).tolist() if hasattr(x, "shape") else x for x in values])


def _memo(key, fn, lever: str, counter: str = ""):
    """Return `fn()`, cached under `key` for the current sampling loop."""
    if not _SCOPE.armed:
        _STATS[lever][counter + "unscoped"] += 1
        return fn()
    if key not in _SCOPE.store:
        _SCOPE.store[key] = fn()
        _STATS[lever][counter + "computed"] += 1
    elif _recheck(lever):
        before = _fingerprint(_SCOPE.store.pop(key))
        _SCOPE.store[key] = fn()
        if _fingerprint(_SCOPE.store[key]) != before:
            _found_change(lever)
    else:
        _STATS[lever][counter + "served"] += 1
    return _SCOPE.store[key]


@contextlib.contextmanager
def loop_scope():
    """Memoize results for one sampling loop inside `predict_step`.

    Do not reuse results across loops, since batches of the same shape can have different masks.
    """
    _SCOPE.armed, _SCOPE.store = _SCOPE.predicting, {}
    if _WATCH.calls >= _WATCH.every:  # Short loops share one count, or all their calls would be rechecked.
        _WATCH.calls = 0
    try:
        yield _SCOPE
    finally:
        _SCOPE.armed, _SCOPE.store = False, {}
        for fm in _SCOPE.fms:
            fm.__dict__.pop("_kit_t_cpu", None)
        _SCOPE.fms, _SCOPE.tails = [], {}


def _retarget(func, module, edits: Sequence, lever: str, extra_globals=None):
    """Recompile func from its own source with regex edits applied.

    Raises LeverError if a pattern matches nothing.
    """
    try:
        src = textwrap.dedent(inspect.getsource(inspect.unwrap(func)))
    except (OSError, TypeError) as e:
        raise LeverError(
            lever, f"cannot read the source of {module.__name__}.{getattr(func, '__qualname__', func)}: {e}"
        ) from None
    for pattern, repl in edits:
        src, n = re.subn(pattern, repl, src, flags=re.M)
        if n < 1:
            raise LeverError(lever, f"{func.__qualname__} has been edited in a place that this speedup depends on")
    ns_glob = module.__dict__
    if extra_globals:
        ns_glob.update(extra_globals)
    ns: dict = {}
    exec(compile(src, f"<complexa_opt.levers:{module.__name__}.{func.__qualname__}>", "exec"), ns_glob, ns)
    return ns[func.__name__]


@_or_stock("onehot_f32")
def _bin_and_one_hot_f32(tensor, bin_limits):
    import torch

    idx = torch.bucketize(tensor, bin_limits)
    out = torch.zeros(*idx.shape, len(bin_limits) + 1, dtype=torch.get_default_dtype(), device=tensor.device)
    out.scatter_(-1, idx.unsqueeze(-1), 1.0)
    _STATS["onehot_f32"]["served"] += 1
    return out


def _install_onehot_f32():
    import importlib
    import pkgutil

    import proteinfoundation.nn.feature_factory as ffpkg
    import proteinfoundation.nn.feature_factory.feature_utils as fu

    stock = fu.bin_and_one_hot
    # Import all feature modules before patching, in case one fails.
    mods = [importlib.import_module(f"{ffpkg.__name__}.{m.name}") for m in pkgutil.iter_modules(ffpkg.__path__)]
    _patch(fu, "bin_and_one_hot", _bin_and_one_hot_f32, "onehot_f32")
    for mod in mods:  # Feature modules keep their own reference to the function, so patch those too.
        if mod is not fu and getattr(mod, "bin_and_one_hot", None) is stock:
            _patch(mod, "bin_and_one_hot", _bin_and_one_hot_f32, "onehot_f32")


@_or_stock("target_hoist", "pair_assembly")
def _cpf_forward(self, batch, orig_pair_rep, orig_seq_mask):
    """Extend the pair representation to include the target.

    Follows ConcatPairFeaturesFactory.forward for the protein-target configuration, statement for
    statement upstream's except the memoised target block / zero block (target_hoist) and the
    block-copy assembly under uniform masks (pair_assembly). Other configurations run
    upstream's forward.
    """
    import torch

    cls = type(self)
    stock = _STOCK[id(_cpf_forward)]
    if (cls, "forward") not in _ORIG:  # A subclass may compute different features at each step.
        WHY_UNUSED["target_hoist"] = WHY_UNUSED["pair_assembly"] = (
            "this model uses a custom class for its pair features"
        )
        return stock(self, batch, orig_pair_rep, orig_seq_mask)
    hoist, lean = "target_hoist" in _ACTIVE, "pair_assembly" in _ACTIVE
    if (
        not (self.enable_target and not self.enable_motif and not getattr(self, "enable_ligand", False))
        or self.coords_key not in batch
        or self.mask_key not in batch
    ):
        for n in ("target_hoist", "pair_assembly"):
            _STATS[n][NO_TARGET.counter] += 1
        _STATS["target_hoist" if hoist else "pair_assembly"]["fallback_stock"] += 1
        return stock(self, batch, orig_pair_rep, orig_seq_mask)
    from proteinfoundation.utils.tensor_utils import concat_padded_tensor

    memo = (lambda key, fn: _memo(key, fn, "target_hoist")) if hoist else (lambda key, fn: fn())
    _, _, _, pair_dim = orig_pair_rep.shape
    batch_with_chains = self._prepare_batch_with_chains(batch)
    ur_feat = self.upper_right_seq_sep
    if ur_feat.idx1_key != ur_feat.idx2_key:  # Upstream returns an all-zero block here.
        b_, n1 = orig_seq_mask.shape
        n2 = batch[self.mask_key].shape[1]
        upper_right_seq_sep = memo(
            ("ur_seq_sep_zeros", b_, n1, n2, ur_feat.seq_sep_dim, str(orig_pair_rep.device)),
            lambda: ur_feat(batch_with_chains),
        )
    else:
        upper_right_seq_sep = ur_feat(batch_with_chains)
    upper_right_combined = torch.cat(
        [
            upper_right_seq_sep,
            self.upper_right_xt_dist(batch_with_chains),
            self.upper_right_chain(batch_with_chains),
            self.upper_right_hotspots(batch_with_chains),
        ],
        dim=-1,
    )
    upper_right_projected = self.ln_out(self.linear_out(upper_right_combined))

    def _lower_right():
        lower_right_combined = torch.cat(
            [
                self.lower_right_seq_sep(batch_with_chains),
                self.lower_right_xt_dist(batch_with_chains),
                self.lower_right_chain(batch_with_chains),
                self.lower_right_hotspots(batch_with_chains),
            ],
            dim=-1,
        )
        return self.ln_out(self.linear_out(lower_right_combined))

    tgt = batch[self.coords_key]
    lower_right_projected = memo(("lower_right_projected", tuple(tgt.shape), str(tgt.device)), _lower_right)
    if self.dim_pair_out != pair_dim:
        raise ValueError(f"Configured output dimension {self.dim_pair_out} does not match pair dim {pair_dim}")
    concat_mask = batch[self.mask_key].sum(dim=-1).bool()
    uniform = False
    if lean:
        uniform = _memo(
            ("uniform_masks", tuple(orig_seq_mask.shape), tuple(concat_mask.shape)),
            lambda: bool(orig_seq_mask.all()) and bool(concat_mask.all()),
            "pair_assembly",
            CHECK,
        )
    if uniform:
        b_, n_o = orig_seq_mask.shape
        n_c = concat_mask.shape[1]
        out = torch.empty(b_, n_o + n_c, n_o + n_c, pair_dim, dtype=orig_pair_rep.dtype, device=orig_pair_rep.device)
        out[:, :n_o, :n_o] = orig_pair_rep
        out[:, :n_o, n_o:] = upper_right_projected
        out[:, n_o:, :n_o] = upper_right_projected.transpose(1, 2)
        out[:, n_o:, n_o:] = lower_right_projected
        _STATS["pair_assembly"]["assembled"] += 1
        return out
    if lean:
        _STATS["pair_assembly"]["padded"] += 1  # Some masks have padding, so use upstream's padded assembly.
    lower_left_projected = upper_right_projected.transpose(1, 2)
    orig_pair_rep = orig_pair_rep * orig_seq_mask[:, :, None, None] * orig_seq_mask[:, None, :, None]
    lower_left_projected = lower_left_projected * concat_mask[:, :, None, None] * orig_seq_mask[:, None, :, None]
    extended_pair_rep_left, extended_mask = concat_padded_tensor(
        a=orig_pair_rep, b=lower_left_projected, mask_a=orig_seq_mask, mask_b=concat_mask
    )
    upper_right_projected = upper_right_projected * orig_seq_mask[:, :, None, None] * concat_mask[:, None, :, None]
    lower_right_projected = lower_right_projected * concat_mask[:, :, None, None] * concat_mask[:, None, :, None]
    extended_pair_rep_right, extended_mask = concat_padded_tensor(
        a=upper_right_projected, b=lower_right_projected, mask_a=orig_seq_mask, mask_b=concat_mask
    )
    extended_pair_rep, extended_mask = concat_padded_tensor(
        a=extended_pair_rep_left.transpose(1, 2),
        b=extended_pair_rep_right.transpose(1, 2),
        mask_a=orig_seq_mask,
        mask_b=concat_mask,
    )
    extended_pair_rep = extended_pair_rep.transpose(1, 2)
    return extended_pair_rep * extended_mask[:, :, None, None] * extended_mask[:, None, :, None]


def _install_pair_factory(lever: str):
    from proteinfoundation.nn.feature_factory.concat_pair_feature_factory import ConcatPairFeaturesFactory

    _patch(ConcatPairFeaturesFactory, "forward", _cpf_forward, lever)


def _kit_set_t_cpu(psfm, ts, step):
    """Give each base flow matcher this step's time as a CPU value.

    Inserted into full_simulation right after `dt = ...`.
    """
    for dm in psfm.data_modes:
        bfm = psfm.base_flow_matchers[dm]
        # Keep this a 0-dim float32 tensor so that comparisons branch exactly as upstream's do.
        bfm._kit_t_cpu = ts[dm][step]
        if bfm not in _SCOPE.fms:
            _SCOPE.fms.append(bfm)


def _kit_pick_t(bfm, t, sampling_mode):
    """Return this step's time, using the CPU copy when possible."""
    t_cpu = getattr(bfm, "_kit_t_cpu", None)
    if t_cpu is not None and _recheck("loop_desync") and (t != t_cpu).any():
        _found_change("loop_desync")
    elif t_cpu is not None:
        _SCOPE.store["t"] = t, t_cpu
        _STATS["loop_desync"]["served"] += 1
        # vf_tsr does arithmetic on t, which would round differently on the CPU.
        return t.flatten()[0] if sampling_mode == "vf_tsr" else t_cpu
    import torch  # Outside full_simulation, fall back to upstream's logic.

    _STATS["loop_desync"]["fallback_stock"] += 1
    t_element = t.flatten()[0]
    assert torch.all(t_element == t), "Sampling only implemented for same time for all samples"
    return t_element


def _kit_on_cpu(t):
    """Return `t`, or its host copy if there is one, for asserts in vf_to_score and score_to_vf."""
    step_t, t_cpu = _SCOPE.store.get("t", (None, None))
    return t_cpu if t is step_t else t


def _install_loop_desync():
    import proteinfoundation.flow_matching.product_space_flow_matcher as psm
    import proteinfoundation.flow_matching.rdn_flow_matcher as rdn

    g = {"_kit_set_t_cpu": _kit_set_t_cpu, "_kit_pick_t": _kit_pick_t, "_kit_on_cpu": _kit_on_cpu}
    L = "loop_desync"
    full_sim = _retarget(
        psm.ProductSpaceFlowMatcher.full_simulation,
        psm,
        [
            (
                r"^(\s*)(dt = \{data_mode: ts\[data_mode\]\[step \+ 1\] - ts\[data_mode\]\[step\] for data_mode in self\.data_modes\})$",
                r"\1\2\n\1_kit_set_t_cpu(self, ts, step)",
            )
        ],
        L,
        g,
    )
    sim_step = _retarget(
        rdn.RDNFlowMatcher.simulation_step,
        rdn,
        [
            (
                r"^(\s*)t_element = t\.flatten\(\)\[0\]\n\s*assert torch\.all\(t_element == t\), \"Sampling only implemented for same time for all samples\"$",
                r"\1t_element = _kit_pick_t(self, t, sampling_mode)",
            )
        ],
        L,
        g,
    )
    v2s, s2v = (
        _retarget(f, rdn, [(r"(assert torch\.all\()t( [<>] [01]\.0\))", r"\1_kit_on_cpu(t)\2")], L, g)
        for f in (rdn.vf_to_score, rdn.score_to_vf)
    )
    _patch(psm.ProductSpaceFlowMatcher, "full_simulation", loop_scope()(full_sim), L)
    _patch(rdn.RDNFlowMatcher, "simulation_step", sim_step, L)
    _patch(rdn, "vf_to_score", v2s, L)
    _patch(rdn, "score_to_vf", s2v, L)


def _plain_bias(mha) -> bool:
    """Return whether `mha` computes its pair bias with upstream's kinds of layer, and no hook."""
    import loralib
    import torch

    norm, linear = mha.pair_norm, mha.to_bias
    return (
        getattr(norm.forward, "__func__", None) is torch.nn.LayerNorm.forward
        and getattr(linear.forward, "__func__", None) in (torch.nn.Linear.forward, loralib.Linear.forward)
        and not _hooked(norm, linear)
    )


class PairBiasBank:
    """Compute the pair attention biases for one LocalLatentsTransformer's layers."""

    def __init__(self, mhas):
        self.mhas, self.buf, self.fresh = mhas, None, False

    def reset(self):
        self.fresh, self.fingerprint = False, None

    @staticmethod
    def _rows(nbytes: int, n: int, d: int, itemsize: int, b: int = 1) -> int:
        return max(1, nbytes // max(1, b * n * d * itemsize))

    @staticmethod
    def _tail(mha, pair_feats):
        """Upstream's single matmul can round its last few rows unlike the rest. Return those pairs' indices, if any."""
        import torch

        count, width = pair_feats.shape[:3].numel(), pair_feats.shape[3]
        rows = pair_feats.as_strided((count, width), (width, 1))  # Their order doesn't matter here, so avoid a copy.
        last = rows[-(ROWS_BYTES["pair_bias_rows"] // rows[0].nbytes) :]
        size = int((mha.to_bias(rows)[-len(last) :] != mha.to_bias(last)).any(1).cumsum(0).count_nonzero())
        indices = torch.arange(count - size, count, device=rows.device)
        return torch.unravel_index(indices, pair_feats.shape[:3]) if 0 < size < len(last) // 2 else None

    def rows_bias(self, mha, pair_feats):
        import torch

        b, n = pair_feats.shape[:2]
        in_batch, in_design = (
            -(-part.numel() * part.element_size() // ROWS_BYTES["pair_bias_rows"])
            for part in (pair_feats, pair_feats[0])
        )
        out = torch.empty(b, mha.heads, n, n, dtype=pair_feats.dtype, device=pair_feats.device)

        def blocks(x):  # Split rows into blocks of near-equal size, since a small one can round differently.
            return [
                rows for designs in x.tensor_split(min(in_batch, b)) for rows in designs.tensor_split(in_design, dim=1)
            ]

        for bias, pairs in zip(blocks(out.permute(0, 2, 3, 1)), blocks(pair_feats)):
            bias.copy_(mha.to_bias(mha.pair_norm(pairs)))
        # A hook may expect the usual shape, and an expanded tensor can't be viewed as rows.
        if _plain_bias(mha) and not _has_global_hook() and all(pair_feats.stride()):
            if (key := (id(self), pair_feats.shape, pair_feats.device)) not in _SCOPE.tails:
                _SCOPE.tails[key] = self._tail(mha, pair_feats)
            if tail := _SCOPE.tails[key]:
                out.permute(0, 2, 3, 1)[tail] = mha.to_bias(mha.pair_norm(pair_feats[tail])).to(out.dtype)
        _STATS["pair_bias_rows"]["served"] += 1
        return out

    def _fold(self):
        import loralib
        import torch

        W, c = [], []
        for m in self.mhas:
            weight = m.to_bias.weight
            if isinstance(m.to_bias, loralib.Linear) and m.to_bias.r and not m.to_bias.merged:
                weight = weight + m.to_bias.lora_B @ m.to_bias.lora_A * m.to_bias.scaling
            W.append(weight * m.pair_norm.weight[None, :])
            c.append(weight @ m.pair_norm.bias)
        return torch.cat(W), torch.cat(c), self.mhas[0].pair_norm.eps

    def fused_bias(self, layer: int, pair_feats):
        import torch
        import torch.nn.functional as F

        if not self.fresh:
            b, n, _, d = pair_feats.shape
            # Weights can change between sampling loops.
            W, c, eps = _memo(("folded", id(self)), self._fold, "pair_bias_fused", CHECK)
            Lh = W.shape[0]
            if self.buf is None or tuple(self.buf.shape) != (b, Lh, n, n) or self.buf.device != pair_feats.device:
                self.buf = torch.empty(b, Lh, n, n, dtype=pair_feats.dtype, device=pair_feats.device)
                _STATS["pair_bias_fused"]["alloc"] += 1
            rows = self._rows(ROWS_BYTES["pair_bias_fused"], n, d, pair_feats.element_size(), b)
            for i0 in range(0, n, rows):
                ph = F.layer_norm(pair_feats[:, i0 : i0 + rows], (d,), None, None, eps)  # [b, r, n, d]
                r = ph.shape[1]
                blk = torch.matmul(W, ph.reshape(b, r * n, d).transpose(1, 2))  # [b, layers*heads, r*n]
                blk += c[None, :, None]
                self.buf[:, :, i0 : i0 + rows, :] = blk.view(b, Lh, r, n)
            self.fresh = pair_feats._kit_mark = _COUNTS["forwards"]  # Marks the tensor that these biases are for.
            _STATS["pair_bias_fused"]["computed"] += 1
        else:
            _STATS["pair_bias_fused"]["served"] += 1
        h = self.mhas[layer].heads
        return self.buf[:, layer * h : (layer + 1) * h]


@_or_stock("pair_bias_rows", "pair_bias_fused")
def _pba_forward(self, node_feats, pair_feats, mask):
    """Run pair-biased attention using the bias from the layer's PairBiasBank.

    Follows PairBiasAttention.forward: upstream's statements; only the source of the bias `b`
    differs (the bank wired at the transformer's first forward).
    """
    import torch
    from einops import rearrange

    bank, layer = getattr(self, "_kit_bank", None), getattr(self, "_kit_layer", None)
    if bank is None or pair_feats is None or torch.is_grad_enabled():
        _STATS["pair_bias_rows" if "pair_bias_rows" in _ACTIVE else "pair_bias_fused"]["fallback_stock"] += 1
        return _STOCK[id(_pba_forward)](self, node_feats, pair_feats, mask)
    other_pairs = bank.fresh and getattr(pair_feats, "_kit_mark", None) != bank.fresh
    if "pair_bias_fused" in _ACTIVE and not other_pairs and _recheck("pair_bias_fused"):
        if not bank.fresh:
            bank.fingerprint = _fingerprint(pair_feats)
        elif other_pairs := bank.fingerprint not in (None, _fingerprint(pair_feats)):
            _found_change("pair_bias_fused")
    if _hooked(self.pair_norm, self.to_bias) if "pair_bias_rows" in _ACTIVE else other_pairs or not _plain_bias(self):
        WHY_UNUSED["pair_bias_rows"] = WHY_UNUSED["pair_bias_fused"] = (
            "an attention layer has a hook or an adapter, or gets different pair features from the other layers"
        )
        return _call_stock(_pba_forward, self, node_feats, pair_feats, mask)
    node_feats = self.node_norm(node_feats)
    q, k, v = self.to_qkv(node_feats).chunk(3, dim=-1)
    q = self.q_layer_norm(q)
    k = self.k_layer_norm(k)
    g = self.to_g(node_feats)
    b = bank.rows_bias(self, pair_feats) if "pair_bias_rows" in _ACTIVE else bank.fused_bias(layer, pair_feats)
    h = self.heads
    q, k, v, g = map(lambda t: rearrange(t, "b ... (h d) -> b h ... d", h=h), (q, k, v, g))
    attn_feats = self._attn(q, k, v, b, mask)
    attn_feats = rearrange(torch.sigmoid(g) * attn_feats, "b h n d -> b n (h d)", h=h)
    return self.to_out_node(attn_feats)


def _install_pair_bias(lever: str):
    from proteinfoundation.nn.modules.pair_bias_attn import PairBiasAttention

    _patch(PairBiasAttention, "forward", _pba_forward, lever)


def _wire_bank(nn_module) -> None:
    """Attach a shared PairBiasBank to a transformer's PairBiasAttention layers."""
    from proteinfoundation.nn.modules.pair_bias_attn import PairBiasAttention

    lever = "pair_bias_rows" if "pair_bias_rows" in _ACTIVE else "pair_bias_fused"
    mhas = [getattr(getattr(layer, "mhba", None), "mha", None) for layer in nn_module.transformer_layers]
    if not all(type(m) is PairBiasAttention for m in mhas):
        _STATS[lever]["not_wired_attention_class"] += 1
        WHY_UNUSED[lever] = WHY_UNUSED["attn_sdpa"] = "this model uses another kind of attention layer"
        return
    if "pair_bias_fused" in _ACTIVE and getattr(nn_module, "update_pair_repr", False):
        # Per-layer pair updates change LayerNorm statistics, so do not fuse.
        _STATS[lever]["not_wired_pair_updates"] += 1
        WHY_UNUSED[lever] = "this model updates its pair representation between layers"
        return
    bank = PairBiasBank(mhas)
    for i, m in enumerate(mhas):
        m._kit_bank, m._kit_layer = bank, i
    nn_module._kit_bank = bank
    _STATS[lever]["wired"] += 1


@_or_stock("attn_sdpa")
def _attn_sdpa(self, q, k, v, b, mask):
    import torch
    import torch.nn.functional as F

    # Custom layers might use another scale or mask.
    if "attn_sdpa" in WHY_UNUSED or (type(self), "_attn") not in _ORIG:
        return _STOCK[id(_attn_sdpa)](self, q, k, v, b, mask)
    attn_mask = None
    if torch.is_tensor(b):
        attn_mask = b
        if mask is not None:
            uniform = _memo(("pair_mask_uniform", tuple(mask.shape), str(mask.device)), lambda: bool(mask.all()), "attn_sdpa", CHECK)
            if not uniform:
                attn_mask = b.masked_fill(~mask[:, None, :, :], -1e4)
                _STATS["attn_sdpa"]["masked"] += 1
        if attn_mask.dtype != q.dtype:
            attn_mask = attn_mask.to(q.dtype)
    elif mask is not None:
        attn_mask = mask[:, None, :, :]
    _STATS["attn_sdpa"]["served"] += 1
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)


def _install_attn_sdpa():
    from proteinfoundation.nn.modules.pair_bias_attn import PairBiasAttention

    _patch(PairBiasAttention, "_attn", _attn_sdpa, "attn_sdpa")


LEVERS: Dict[str, Lever] = {
    L.name: L
    for L in (
        Lever(
            "onehot_f32",
            EXACT,
            "one-hot featurization built as float32 directly (no int64 temporaries)",
            _install_onehot_f32,
        ),
        Lever(
            "target_hoist",
            EXACT,
            "target x target pair block computed once per sampling loop",
            lambda: _install_pair_factory("target_hoist"),
        ),
        Lever(
            "pair_assembly",
            EXACT,
            "extended pair tensor assembled by block copies under uniform masks",
            lambda: _install_pair_factory("pair_assembly"),
            zeroed=("assembled", "padded"),
        ),
        Lever(
            "loop_desync",
            EXACT,
            "sampling loop branches on the CPU schedule value (no per-step device read-back)",
            _install_loop_desync,
            zeroed=("fallback_stock",),
        ),
        Lever(
            "pair_bias_rows",
            EXACT,
            "per-layer pair LayerNorm->bias on row blocks (the [b,n,n,256] LayerNorm output never materialised)",
            lambda: _install_pair_bias("pair_bias_rows"),
        ),
        Lever(
            "pair_bias_fused",
            TOLERANCE,
            "pair LayerNorm statistics once per forward, all layers' biases in one folded GEMM",
            lambda: _install_pair_bias("pair_bias_fused"),
        ),
        Lever(
            "attn_sdpa",
            TOLERANCE,
            "pair-biased attention through scaled_dot_product_attention (bias+mask as one float mask)",
            _install_attn_sdpa,
        ),
    )
}
NEEDS_BANK = ("pair_bias_rows", "pair_bias_fused")
SOURCES = {  # Upstream files whose edits an optimization could miss, and their checksums at the pinned commit.
    "proteina.py": "3860f99b97cc8246",
    "nn/feature_factory/feature_utils.py": "b1ca6d9c8ef12a1a",
    "nn/feature_factory/concat_pair_feature_factory.py": "288b239150395982",
    "nn/feature_factory/pair_feats.py": "af3f12c336ea6ac2",
    "utils/tensor_utils.py": "9b9e151910960792",
    "flow_matching/product_space_flow_matcher.py": "86429d2a92eb941c",
    "flow_matching/rdn_flow_matcher.py": "0468929152d4263a",
    "nn/modules/pair_bias_attn.py": "c137015022c4a0a7",
    "nn/modules/attn_n_transition.py": "539af56b6f0d2c5e",
    "nn/local_latents_transformer.py": "39d42cdfbaeeea29",
    "nn/local_latents_transformer_v2.py": "719bc7aee773778d",
}
REPLACED = {  # Upstream function: (file, source checksum, optimizations to disable if edited).
    "bin_and_one_hot": ("nn/feature_factory/feature_utils.py", "5b39eecc545faceb", "onehot_f32"),
    "ConcatPairFeaturesFactory.forward": (
        "nn/feature_factory/concat_pair_feature_factory.py",
        "7ad35883971269cc",
        "target_hoist",
        "pair_assembly",
    ),
    "ProductSpaceFlowMatcher.full_simulation": (
        "flow_matching/product_space_flow_matcher.py",
        "21d04c4679993a74",
        "loop_desync",
    ),
    "RDNFlowMatcher.simulation_step": ("flow_matching/rdn_flow_matcher.py", "d218c22f898850f4", "loop_desync"),
    "PairBiasAttention.forward": (
        "nn/modules/pair_bias_attn.py",
        "c0c78f12659be37d",
        "pair_bias_rows",
        "pair_bias_fused",
        "attn_sdpa",
    ),
    "PairBiasAttention._attn": ("nn/modules/pair_bias_attn.py", "57ba4a99c48c567c", "attn_sdpa"),
}


def _checksum(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _edited_files() -> Dict[str, str]:
    import proteinfoundation

    texts = {name: Path(proteinfoundation.__path__[0], name).read_text("utf-8-sig", "replace") for name in SOURCES}
    return {name: text for name, text in texts.items() if _checksum(text) != SOURCES[name]}


def _replaced_in_memory(name: str, function: str) -> bool:
    """Return whether other code has replaced or wrapped `function` from upstream file `name`."""
    import importlib

    module = importlib.import_module("proteinfoundation." + name.removesuffix(".py").replace("/", "."))
    *classes, attr = function.split(".")
    owner = functools.reduce(getattr, classes, module)
    return getattr(_ORIG.get((owner, attr)) or getattr(owner, attr), "__globals__", None) is not vars(module)


def _edited(lever: str) -> List[str]:
    files, edited = _edited_files(), []
    for function, (name, checksum, *levers) in REPLACED.items():
        if lever in levers and name in files:
            node = ast.parse(files[name])
            for part in function.split("."):
                node = {getattr(n, "name", None): n for n in node.body}.get(part, ast.parse(""))
            if _checksum(ast.unparse(node)) != checksum:
                edited.append(function)
        if lever in levers and function not in edited and _replaced_in_memory(name, function):
            edited.append(function)
    return edited


def _turn_off(lever: str, edited) -> None:
    _STATS[lever][EDITED.counter] += 1
    print(
        f"[{TAG}] WARNING: {' and '.join(edited)} changed, so {lever} is off. The run may be "
        "slower or use more memory.",
        file=sys.stderr,
    )


def tier_of(names: Sequence[str]) -> str:
    """Return `exact` if every named optimization is exact, else `tolerance`."""
    return EXACT if all(LEVERS[n].tier == EXACT for n in names) else TOLERANCE


@contextlib.contextmanager
def _layer_norm_in_pieces():
    import torch.nn.functional as F
    from opt_core.mem.torch_hostpair import ln_rowsplit

    stock = F.layer_norm

    def layer_norm(input, normalized_shape, *args, **kwargs):
        if input.numel() <= LAYER_NORM_MAX:
            return stock(input, normalized_shape, *args, **kwargs)
        return ln_rowsplit(
            lambda rows: stock(rows, normalized_shape, *args, **kwargs),
            input.reshape(-1, *normalized_shape),
            LAYER_NORM_MAX // 16,
            normalized_ndim=len(normalized_shape),
        ).view(input.shape)

    layer_norm.__prepare_scriptable__ = lambda: stock  # torch.jit.script can't compile the wrapper
    F.layer_norm = layer_norm
    try:
        yield
    finally:
        F.layer_norm = stock


def _memo_is_for(network, inputs: dict) -> bool:
    """Return whether the memoized values belong to this network and inputs."""
    owner, first, values = _SCOPE.store.get("fixed", (None, {}, {}))
    if any(x is not first.get(key) for key, x in inputs.items()):
        first.clear()  # The caller replaces tensors, so compare their values from now on.
    return (
        owner is network
        and inputs.keys() == values.keys()
        and all(first or x.equal(values[key].to(x.device)) for key, x in inputs.items())
    )


@functools.cache
def _warn_of_hooks() -> None:
    print(
        f"[{TAG}] WARNING: the model has a hook, and the optimizations can miss some of what hooks do. If it is meant "
        "to change the designs, compare your results with mode off.",
        file=sys.stderr,
    )


def _runs_user_code(network) -> bool:
    """Return whether a file in SOURCES is edited, or the network or sampling step has a hook or a user's wrapper."""
    modules = list(network.modules())
    if _has_global_hook() or _hooked(*modules):
        _warn_of_hooks()
        return True
    frame, namespaces, functions = sys._getframe(), [], [getattr(module, "forward", None) for module in modules]
    while frame and frame.f_code.co_name not in ("full_simulation", "partial_simulation"):
        namespaces.append(frame.f_globals)
        frame = frame.f_back
    for flow_matcher in (frame and frame.f_locals.get("self"), *_SCOPE.fms):
        functions += [flow_matcher.simulation_step] if hasattr(flow_matcher, "simulation_step") else []
    namespaces += [getattr(function, "__globals__", {}) for function in functions]
    return _WATCH.edited or any(map(_is_users, namespaces))


def _llt_forward_wrapper(orig):
    @functools.wraps(orig)
    def forward(self, input, *args, **kwargs):
        import torch

        _COUNTS["forwards"] += 1
        _WATCH.calls += 1
        if _WATCH.calls in (1, _WATCH.every):
            _WATCH.user_code = _runs_user_code(self)
        # Skips x_t, x_sc and t, which are dicts and change at each step.
        fixed = {key: x for key, x in input.items() if torch.is_tensor(x)}
        if _SCOPE.armed and torch.is_grad_enabled():
            _SCOPE.store = {}  # Calls with gradients enabled share no memoized values with any other call.
        elif _SCOPE.armed and not _memo_is_for(self, fixed):
            # Reset the memoized values, since guidance can call another network or change the target's inputs.
            _SCOPE.store = {"fixed": (self, fixed, {key: x.clone() for key, x in fixed.items()})}
        if any(n in _ACTIVE for n in NEEDS_BANK):
            if not getattr(self, "_kit_wired", False):
                _wire_bank(self)
                self._kit_wired = True
            bank = getattr(self, "_kit_bank", None)
            if bank is not None:
                bank.reset()
                if _recheck("target_hoist"):
                    bank.buf = None  # Leave room to compute the target's pair features again.
        return orig(self, input, *args, **kwargs)

    return forward


def _predict_step_wrapper(orig):
    @functools.wraps(orig)
    def predict_step(self, *args, **kwargs):
        _COUNTS["predict_steps"] += 1
        _SCOPE.predicting = True
        try:
            return orig(self, *args, **kwargs)
        finally:
            _SCOPE.predicting = False

    return predict_step


def _reward_failed(why: str) -> None:
    _COUNTS["rewards_failed"] += 1
    print(f"[{TAG}] WARNING: {why}", file=sys.stderr, flush=True)


def _report_failed_rewards():
    from proteinfoundation.rewards import base_reward

    def warn(message, *args, **kwargs):  # base_reward.py warns only when a reward model fails.
        _reward_failed(
            f"{' '.join(str(message).split()).rstrip('.')}. That counts as a reward of 0, which "
            "can rank the design first."
        )

    def score(self, *args, **kwargs):
        result = _orig(base_reward.CompositeRewardModel, "score")(self, *args, **kwargs)
        reward = float(result["total_reward"])
        if math.isnan(reward) or reward == math.inf:  # Allow -inf, which users may return to reject a design.
            _reward_failed(f"a design's reward is {reward}, so the search may wrongly rank it first.")
        return result

    _patch(base_reward, "warnings", types.SimpleNamespace(warn=warn), "plumbing")
    _patch(base_reward.CompositeRewardModel, "score", score, "plumbing")


def _install_plumbing():
    import importlib
    from proteinfoundation.flow_matching.product_space_flow_matcher import ProductSpaceFlowMatcher
    from proteinfoundation.proteina import Proteina

    for modname in (
        "proteinfoundation.nn.local_latents_transformer",
        "proteinfoundation.nn.local_latents_transformer_v2",
    ):
        try:
            mod = importlib.import_module(modname)
        except ImportError:
            continue
        cls = mod.LocalLatentsTransformer
        _patch(cls, "forward", _llt_forward_wrapper(cls.forward), "plumbing")
    # _patch skips full_simulation if loop_desync has already wrapped it.
    for name in ("full_simulation", "partial_simulation"):
        _patch(ProductSpaceFlowMatcher, name, loop_scope()(getattr(ProductSpaceFlowMatcher, name)), "plumbing")
    _patch(Proteina, "predict_step", _predict_step_wrapper(_layer_norm_in_pieces()(Proteina.predict_step)), "plumbing")
    _report_failed_rewards()
    if files := _edited_files():
        _WATCH.edited = True
        print(
            f"[{TAG}] WARNING: the optimizations can miss your edits of {', '.join(files)}. Compare "
            "your results with mode off.",
            file=sys.stderr,
        )


def install(names: Sequence[str]) -> List[str]:
    """Install the named optimizations and the per-step hooks, once per process."""
    unknown = [n for n in names if n not in LEVERS]
    if unknown:
        raise LeverError(",".join(unknown), f"unknown optimization. Choose from: {', '.join(LEVERS)}")
    if sum(n in NEEDS_BANK for n in names) > 1:
        raise LeverError("pair_bias", "pair_bias_rows and pair_bias_fused can't be used together")
    for n in names:
        if n in _ACTIVE:
            continue
        try:
            if edited := _edited(n):
                _turn_off(n, edited)
            else:
                LEVERS[n].installer()
        except Exception as e:
            error = e if isinstance(e, LeverError) else LeverError(n, f"{type(e).__name__}: {e}")
            if error is e and (
                files := _edited_files().keys() & {name for name, _, *levers in REPLACED.values() if n in levers}
            ):
                _turn_off(n, sorted(files))  # An edit changed a line that this optimization rewrites.
            else:
                _give_up(n, f"failed to load ({error.reason})")
                _UNTIL_EXIT.enter_context(_layer_norm_in_pieces())  # For scripts, as in `_call_stock`.
                continue
        for k in LEVERS[n].zeroed:
            _STATS[n][k] += 0
        _ACTIVE.add(n)
    _install_plumbing()
    return [n for n in names]


def active() -> List[str]:
    return [n for n in LEVERS if n in _ACTIVE]


def counts() -> dict:
    return dict(_COUNTS)


def census() -> Dict[str, Dict[str, int]]:
    return {n: dict(_STATS.get(n, {})) for n in active()}


ENGAGED_KEYS = ("served", "computed", "assembled", "wired")


class Gate:
    """An expected reason for skipping an optimization."""

    __slots__ = ("counter", "reason", "words")

    def __init__(self, counter: str, reason: str, words: str):
        self.counter, self.reason, self.words = counter, reason, words


GATES: Dict[str, Gate] = {
    "pair_assembly": Gate(
        "padded",
        "padded_batches",
        "it needs every binder in a batch to have the same length. The designs are unaffected",
    ),
    "loop_desync": Gate(
        "fallback_stock",
        "other_loop",
        "this search uses a sampling loop that this optimization doesn't change, and the designs are unaffected",
    ),
}
EDITED = Gate("edited", "upstream_edited", "the Proteina-Complexa code that it replaces has been edited")
NO_TARGET = Gate(
    "no_protein_target", "no_protein_target", "it only applies to protein targets. The designs are unaffected"
)
GATE_REASONS = frozenset(g.reason for g in (*GATES.values(), EDITED, NO_TARGET))
NEVER_ENGAGED = "never_engaged"


def gate_of(name: str, counters: dict) -> Optional[Gate]:
    return next((g for g in (EDITED, NO_TARGET) if counters.get(g.counter)), GATES.get(name))


def engaged(name: str) -> bool:
    c = _STATS.get(name, {})
    return not c.get(EDITED.counter) and any(c.get(k, 0) > 0 for k in ENGAGED_KEYS)


def status(name: str) -> Tuple[str, Optional[str]]:
    """Return (state, reason) for an optimization from its counters."""
    if engaged(name):
        return "on", None
    g = gate_of(name, _STATS.get(name, {}))
    if g is not None and _STATS.get(name, {}).get(g.counter, 0) > 0:
        return "skipped", g.reason
    return "skipped", NEVER_ENGAGED


def gated(name: str) -> bool:
    state, reason = status(name)
    return state == "skipped" and reason in GATE_REASONS
