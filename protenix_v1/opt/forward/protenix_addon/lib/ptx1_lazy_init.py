"""Skip random parameter initialization while Protenix constructs its model.

The strict checkpoint load that follows overwrites every parameter and persistent buffer, so the
random values are never read. With `load_strict` off, tensors that the checkpoint lacks are then
initialized as upstream does.

Deterministic initializers like zeros_ and constant_ still run because they may fill tensors the
checkpoint lacks.
"""

import contextlib
import hashlib
import os
import sys
import time
import weakref

_STATE = {
    "installed": False,
    "mode": None,
    "runner": None,
    "lazy_construct_s": None,
    "patched": None,
    "stock_construct_s": None,
    "recheck": None,
    "error": None,
    "constructs": 0,
}
_BUILT = []
UNSET = 0x7FC5A5A5  # The bits of a float32 NaN that no checkpoint holds.
RANDOM_INITS = (
    "trunc_normal_",
    "normal_",
    "xavier_uniform_",
    "xavier_normal_",
    "kaiming_uniform_",
    "kaiming_normal_",
    "uniform_",
)
HELPER_INITS = (
    "trunc_normal_init_",
    "lecun_normal_init_",
    "he_normal_init_",
    "glorot_uniform_init_",
    "normal_init_",
    "ipa_point_weights_init_",
)
MODULE_PREFIXES = ("protenix", "openfold")


def _noop_ret(t, *a, **k):
    return t


def _noop_none(*a, **k):
    return None


def _mark(*a, **k):
    import torch

    t = a[0] if a else k.get("weights", k.get("tensor"))
    first = t.data[(slice(1),) * t.ndim]
    first.view(torch.int32).fill_(UNSET) if t.dtype == torch.float32 else first.fill_(float("nan"))
    return t


def _collect_targets():
    """Return (module, attr, replacement) for each random initializer to patch."""
    import torch.nn as nn

    targets = [(nn.init, name, _noop_ret) for name in RANDOM_INITS if hasattr(nn.init, name)]
    for modname, mod in list(sys.modules.items()):
        if mod is None or not modname.startswith(MODULE_PREFIXES):
            continue
        for a in HELPER_INITS:
            f = getattr(mod, a, None)
            if f is not None and callable(f):
                targets.append((mod, a, _noop_none))
    return targets


@contextlib.contextmanager
def skip_random_init(mark=False):
    """Temporarily replace random initializers with no-ops, yielding the patched names.

    If `mark`, each skipped tensor gets one NaN to flag it as uninitialized.
    """
    targets = _collect_targets()
    saved = []
    for mod, a, rep in targets:
        saved.append((mod, a, getattr(mod, a)))
        setattr(mod, a, _mark if mark else rep)
    try:
        yield [f"{m.__name__}.{a}" for m, a, _ in targets]
    finally:
        for mod, a, orig in saved:
            setattr(mod, a, orig)


def state_hashes(model):
    import torch

    def h(t):
        t = t.detach().to("cpu").contiguous()
        raw = t.numpy().tobytes() if t.dtype == torch.bool else t.view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(raw).hexdigest() + f"|{tuple(t.shape)}|{t.dtype}"

    sd = model.state_dict(keep_vars=False)
    out = {k: h(v) for k, v in sd.items()}
    for k, v in model.named_buffers():
        if k not in sd:
            out["<nonpersistent>" + k] = h(v)
    return out


def install(runner_cls, mode="1", log=None, own_code=False):
    """Patch `runner_cls` to skip random init.

    Call before constructing the runner. Mode `recheck` also builds the model with random init
    enabled and compares tensor hashes after loading. Set `own_code` if the user's code may load
    the model, and call `fill_unset` once the runner is built.
    """
    if _STATE["installed"]:
        return dict(_STATE)
    if mode not in ("1", "recheck"):
        raise ValueError("ptx1_lazy_init.install: invalid mode %r, expected '1' or 'recheck'" % (mode,))
    import protenix.model.protenix  # noqa: F401
    import protenix.model.modules.primitives  # noqa: F401
    import protenix.model.triangular.layers  # noqa: F401

    say = log or (lambda s: print(s, flush=True))
    orig_init_model, stock_load = runner_cls.init_model, runner_cls.load_checkpoint

    def init_model(self, *a, **kw):
        if mode == "recheck" and _STATE["stock_construct_s"] is None:
            t = time.time()
            orig_init_model(self, *a, **kw)
            _STATE["stock_construct_s"] = round(time.time() - t, 2)
            t = time.time()
            orig_load(self)
            ck = round(time.time() - t, 2)
            _STATE["recheck"] = {"stock_hashes": state_hashes(self.model), "stock_ckpt_s": ck}
            del self.model
            try:
                import torch; torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
        t = time.time()
        strict = getattr(getattr(self, "configs", None), "load_strict", False)
        with skip_random_init(mark=own_code or not strict) as patched:
            orig_init_model(self, *a, **kw)
        if own_code:
            _BUILT[:] = [(weakref.ref(self.model), _unset(self.model), rebuild)]
        _STATE.update(
            lazy_construct_s=round(time.time() - t, 2), patched=list(patched), constructs=_STATE["constructs"] + 1
        )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            say(
                "[ptx1_lazy_init] Model built in %.1fs with random initialization skipped (%d init functions disabled)."
                % (_STATE["lazy_construct_s"], len(patched))
            )

    def load_every_tensor(self, *a, **kw):
        model, missing = self.model, set()
        with model.register_load_state_dict_post_hook(lambda _, keys: missing.update(keys.missing_keys)):
            stock_load(self, *a, **kw)
        if unset := missing and [k for k, p in model.named_parameters() if k in missing and p.isnan().any()]:
            rebuild(self, model, unset)

    def rebuild(self, model, unset):
        say(
            "[ptx1_lazy_init] The checkpoint is missing %d model tensors, such as %s. Rebuilding the model to "
            "get their original initial values." % (len(unset), unset[0])
        )
        kept = self.model  # Keep the existing model, since a caller may have changed it after construction.
        orig_init_model(self)
        spare, self.model = self.model, kept
        model.load_state_dict({k: v for k, v in spare.state_dict().items() if k in unset}, strict=False)

    init_model.__wrapped__, load_every_tensor.__wrapped__ = orig_init_model, stock_load
    runner_cls.init_model, runner_cls.load_checkpoint = init_model, load_every_tensor
    orig_load = runner_cls.load_checkpoint
    if mode == "recheck":

        def load_checkpoint(self, *a, **kw):
            orig_load(self, *a, **kw)
            rc = _STATE.get("recheck")
            if rc and "stock_hashes" in rc and "verdict" not in rc and _STATE["lazy_construct_s"] is not None:
                lazy = state_hashes(self.model)
                stock = rc.pop("stock_hashes")
                keys = sorted(set(stock) | set(lazy))
                neq = [k for k in keys if stock.get(k) != lazy.get(k)]
                rc.update(
                    n_tensors=len(keys),
                    n_equal=len(keys) - len(neq),
                    unequal=neq[:50],
                    verdict="IDENTICAL" if not neq else "DIFFERENT",
                )
                say(
                    "[ptx1_lazy_init] RECHECK: %d/%d tensors have identical sha256 checksums after the checkpoint "
                    "load, including non-persistent buffers. Result: %s"
                    % (rc["n_equal"], rc["n_tensors"], rc["verdict"])
                )

        load_checkpoint.__wrapped__ = orig_load
        runner_cls.load_checkpoint = load_checkpoint
    _STATE.update(installed=True, mode=mode, runner=f"{runner_cls.__module__}.{runner_cls.__name__}")
    return dict(_STATE)


def _unset(model):
    import torch

    firsts = {k: p.data.reshape(-1)[:1] for k, p in model.named_parameters() if p.dtype == torch.float32 and p.numel()}
    if len({x.device for x in firsts.values()}) != 1 or any(x.is_meta for x in firsts.values()):
        return []
    return [k for k, bits in zip(firsts, torch.cat([*firsts.values()]).view(torch.int32).tolist()) if bits == UNSET]


def fill_unset(runner):
    """Initialize any tensors that the user's own loader left out, unless it has loaded none yet."""
    if _BUILT:
        latest, marked, rebuild = _BUILT.pop()
        if (model := latest()) is not None and (unset := _unset(model)) and unset != marked:
            rebuild(runner, model, unset)


def report():
    out = {k: v for k, v in _STATE.items() if k != "patched"}
    out["patched"] = len(_STATE["patched"] or ())
    out["patched_names"] = list(_STATE["patched"] or ())
    if isinstance(out.get("recheck"), dict):
        out["recheck"] = {k: v for k, v in out["recheck"].items() if k != "stock_hashes"}
    return out
