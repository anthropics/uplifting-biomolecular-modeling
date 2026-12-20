"""Run the design loop's ESMC pseudo-perplexity loss on a side stream, overlapping the fold.

When possible, the loss and its gradient are precomputed from the fold's `design` and `seed`. The
later loss call uses them only if its arguments match, and otherwise computes the loss normally.
Enable this after anything that replaces `compute_esmc_pseudoperplexity_nll`.
"""

from __future__ import annotations
import inspect
import sys
import types
import warnings
import torch

_ATTR = "_ef2_esmc_overlap"
FOLD, PPPL = "fold_and_get_distogram", "compute_esmc_pseudoperplexity_nll"
_REQ = object()
FOLD_PARAMS = (
    ("model", _REQ), ("target_seq", _REQ), ("target_one_hot", _REQ), ("design", _REQ), ("num_loops", 0),
    ("num_sampling_steps", 1), ("calculate_confidence", False), ("seed", None),
)
PPPL_PARAMS = (("esmc_model", _REQ), ("binder_design", _REQ), ("score_mask", _REQ), ("batch_size", 4), ("n_passes", 4))


class _Served(torch.autograd.Function):
    """Return the precomputed loss and pass its precomputed gradient to `binder_design`."""

    @staticmethod
    def forward(ctx, binder_design, loss, grad, stats):
        ctx.grad, ctx.n, ctx.stats = grad, loss.numel(), stats
        return loss.clone()

    @staticmethod
    def backward(ctx, g_out):
        grad, n, stats = ctx.grad, ctx.n, ctx.stats
        # Gradient that `.mean()` passes back for a [B] loss.
        expected = torch.ones((), dtype=g_out.dtype, device=g_out.device).expand(g_out.shape) / n
        if torch.equal(g_out, expected):
            return grad, None, None, None
        first = g_out.reshape(-1)[:1]
        if not torch.equal(g_out.reshape(-1), first.expand(g_out.numel())):
            raise RuntimeError(
                'ef2_esmc_overlap only supports the mean of the language model loss. Add '
                'ef2_esmc_overlap to MODEL_OPT_LEVERS_OFF'
            )
        stats["fallback"]["grad_output_rescaled"] = stats["fallback"].get("grad_output_rescaled", 0) + 1
        return grad * (first * n).to(grad.dtype), None, None, None


class _Overlap:
    def __init__(self, module, lm):
        # Upstream's `run_step` looks up the fold and loss functions in these globals on each call.
        self.G = vars(module)
        self.lm = lm
        self.inner_fold, self.inner_pppl = self.G[FOLD], self.G[PPPL]
        self.seed_context = self.G["seed_context"]
        self.stream = torch.cuda.Stream()
        self.ev_feat = None
        self.ref = None  # Dict of score_mask, batch_size and n_passes from the last loss call.
        self.pending = None
        self.paused = False  # Set once a caller seeds the loss differently from the fold.
        self.stats = {"served": 0, "computed": 0, "fallback": {}}
        trunk = getattr(lm, "esmc", lm)
        self.hook = trunk.register_forward_hook(self._after_trunk)
        self.waits = [m.register_forward_pre_hook(self._wait) for m in {trunk, getattr(trunk, "transformer", trunk)}]

    def _count(self, why):
        self.stats["fallback"][why] = self.stats["fallback"].get(why, 0) + 1

    @staticmethod
    def _bind(params, args, kw):
        out = {name: default for name, default in params if default is not _REQ}
        out.update(zip((name for name, _ in params), args))
        out.update(kw)
        return out

    def _wait(self, mod, args):
        """Keep another ESMC pass from running beside the early one, whose buffers it may share."""
        if self.pending is not None and not torch.cuda.is_current_stream_capturing():
            torch.cuda.current_stream().wait_event(self.pending["ev"])

    def _after_trunk(self, mod, args, out):
        if not torch.is_grad_enabled():
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream())
            self.ev_feat = ev

    def fold(self, *args, **kw):
        self.ev_feat = None
        self._drop_pending("superseded")  # Discard a precomputed loss that was never used.
        out = self.inner_fold(*args, **kw)
        try:
            self._launch_early(self._bind(FOLD_PARAMS, args, kw))
        except Exception as e:  # noqa: BLE001  # On failure, the loss call computes the loss normally.
            # The side stream may still have work queued from the failed launch.
            torch.cuda.current_stream().wait_stream(self.stream)
            self._count(f"early_failed:{type(e).__name__}")
        return out

    def _launch_early(self, p):
        design, seed = p.get("design"), p.get("seed")
        if self.ref is None:
            return self._count("no_reference_yet")
        if self.G[PPPL] is not self.own_pppl:
            warnings.warn(f"{PPPL} was modified, so steps run more slowly, without ef2_esmc_overlap", RuntimeWarning)
            return self._count("loss_replaced")
        if p.get("num_loops", 0) == 3 and (p.get("calculate_confidence") or not getattr(design, "requires_grad", True)):
            return self._count("not_design_fold")
        if self.paused:
            return self._count("paused")
        if seed is None:
            return self._count("unseeded_fold")
        if not (
            torch.is_tensor(design)
            and design.is_cuda
            and torch.is_grad_enabled()
            and not torch.is_inference_mode_enabled()
        ):
            return self._count("call_form")
        if torch.cuda.is_current_stream_capturing():
            return self._count("capturing")
        ref = self.ref
        main = torch.cuda.current_stream()
        s = self.stream
        if self.ev_feat is not None:
            s.wait_event(self.ev_feat)  # Start after the fold's ESMC feature pass.
        else:
            s.wait_stream(main)
        with torch.cuda.stream(s), self.seed_context(seed):
            rng_before = torch.cuda.get_rng_state()
            d_in = design.detach().clone().requires_grad_(True)
            loss = self.inner_pppl(
                esmc_model=self.lm,
                binder_design=d_in,
                score_mask=ref["score_mask"],
                batch_size=ref["batch_size"],
                n_passes=ref["n_passes"],
            )
            (grad,) = torch.autograd.grad(loss.mean(), d_in)
            rng_after = torch.cuda.get_rng_state()
            ev = torch.cuda.Event()
            ev.record(s)
        for t in (loss, grad, d_in):
            t.record_stream(main)
        self.pending = dict(
            d_in=d_in.detach(),
            loss=loss.detach(),
            grad=grad,
            ev=ev,
            rng_before=rng_before,
            rng_after=rng_after,
            batch_size=ref["batch_size"],
            n_passes=ref["n_passes"],
            score_mask=ref["score_mask"],
        )

    def _drop_pending(self, why=None):
        if self.pending is not None:
            torch.cuda.current_stream().wait_event(self.pending["ev"])
            self.pending = None
            if why:
                self._count(why)

    def pppl(self, *args, **kw):
        a = self._bind(PPPL_PARAMS, args, kw)
        lm, bd, sm, bs, npass = (
            a.get("esmc_model"),
            a.get("binder_design"),
            a.get("score_mask"),
            a.get("batch_size"),
            a.get("n_passes"),
        )
        pend, self.pending = self.pending, None
        why = None
        if pend is None:
            pass
        elif torch.cuda.is_current_stream_capturing():
            why = "capturing"
        elif lm is not self.lm:
            why = "other_lm"
        elif not torch.equal(torch.cuda.get_rng_state(), pend["rng_before"]):
            why, self.paused = "other_seed", True
        elif not (torch.is_grad_enabled() and torch.is_tensor(bd) and bd.is_cuda and bd.requires_grad):
            why = "call_form"
        elif (
            (bs, npass) != (pend["batch_size"], pend["n_passes"])
            or bd.shape != pend["d_in"].shape
            or bd.dtype != pend["d_in"].dtype
        ):
            why = "args_changed"
        elif not (
            torch.is_tensor(sm) and sm.shape == pend["score_mask"].shape and sm.dtype == pend["score_mask"].dtype
        ):
            why = "args_changed"
        if pend is not None and why is None:
            torch.cuda.current_stream().wait_event(pend["ev"])
            if not (
                torch.equal(bd.detach(), pend["d_in"])
                and torch.equal(sm.to(pend["score_mask"].device), pend["score_mask"])
            ):
                why = "inputs_differ"
        if torch.is_tensor(sm) and lm is self.lm:  # Save arguments for precomputing the next step's loss.
            self.ref = dict(score_mask=sm.detach().clone(), batch_size=bs, n_passes=npass)
        if pend is None or why is not None:
            if why:
                self._count(why)
            if pend is not None:
                torch.cuda.current_stream().wait_event(pend["ev"])
            self.stats["computed"] += 1
            return self.inner_pppl(*args, **kw)
        self.stats["served"] += 1
        torch.cuda.set_rng_state(pend["rng_after"])
        return _Served.apply(bd, pend["loss"], pend["grad"], self.stats)

    def install(self):
        self.G[FOLD] = self._mark(self.fold)
        self.G[PPPL] = self.own_pppl = self._mark(self.pppl)
        return self

    @staticmethod
    def _mark(fn):
        def wrapper(*args, **kw):
            return fn(*args, **kw)

        wrapper._ef2_esmc_overlap = True  # `disable` restores the original only where this wrapper is still installed.
        return wrapper

    def remove(self):
        self._drop_pending()
        self.stream.synchronize()
        for name, inner in ((FOLD, self.inner_fold), (PPPL, self.inner_pppl)):
            cur = self.G.get(name)
            if getattr(cur, "_ef2_esmc_overlap", False):
                self.G[name] = inner
        for hook in (self.hook, *self.waits):
            hook.remove()


def _resolve(target, esmc_model):
    if isinstance(target, types.ModuleType):
        module = target
    else:
        module = sys.modules.get(type(target).__module__) or inspect.getmodule(type(target))
        esmc_model = esmc_model if esmc_model is not None else getattr(target, "esmc_model", None)
    if module is None or FOLD not in vars(module) or PPPL not in vars(module) or "seed_context" not in vars(module):
        raise TypeError(
            f"enable() needs the original script's design app, or a module that defines {FOLD}, {PPPL} and seed_context"
        )
    if esmc_model is None or not isinstance(getattr(esmc_model, "esmc", None), torch.nn.Module):
        raise TypeError(
            'enable() needs the ESMCForMaskedLM that scores the designs (app.esmc_model, or pass esmc_model=)'
        )
    return module, esmc_model


def enable(target, esmc_model=None) -> _Overlap:
    module, lm = _resolve(target, esmc_model)
    h = getattr(module, _ATTR, None)
    if h is None:
        h = _Overlap(module, lm).install()
        setattr(module, _ATTR, h)
    return h


def disable(target, esmc_model=None) -> None:
    module, _ = _resolve(target, esmc_model)
    h = getattr(module, _ATTR, None)
    if h is not None:
        h.remove()
        delattr(module, _ATTR)


def handle(target, esmc_model=None):
    module, _ = _resolve(target, esmc_model)
    return getattr(module, _ATTR, None)
