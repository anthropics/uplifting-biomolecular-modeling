"""Skip Boltz-2's template module when there are no templates.

With an all-zero `template_mask` the module adds zero to the pair representation z, but XLA still
computes it because the mask is traced. The wrapped Boltz2 entry points check the mask before
tracing and mark eligible features. Results may differ bitwise from upstream's.
"""

import collections.abc
import contextlib
import functools
import importlib
import secrets
import sys

import numpy as np

LEVER = "E1"
NAME = "dead_template"
MODES = ("stock", "skip")
SETTING = "skip"
ENV_REQUIRED = {}
LICENCE_PREFIX = "dead_template_licence_"  # The marker's key is this prefix plus a per-install nonce.
TAG = "mosaic-opt"
ASIDES = ("real_template", "no_mask", "traced_mask", "unlicensed_loss_path", "stale_licence", "shape", "u_proj_bias")
CFG = {"mode": "stock", "nonce": None, "licensed": [], "refused": 0, "skips_traced": 0, "stock_traced": 0, "aside": {}}
_ORIG = {}


class LeverRefused(RuntimeError):
    """Raised when the optimization is not properly installed or configured."""


def _reset_counters():
    CFG.update({"licensed": [], "refused": 0, "skips_traced": 0, "stock_traced": 0, "aside": {}})


def _aside(reason: str, text: str) -> None:
    assert reason in ASIDES, reason
    n = CFG["aside"].get(reason, 0) + 1
    CFG["aside"][reason] = n
    if n == 1:
        sys.stderr.write(f"[{TAG}] {LEVER} {NAME}: {text}, so the template module is not skipped (aside={reason})\n")
        sys.stderr.flush()


def _aside_token() -> str:
    return ",".join(f"{r}:{n}" for r, n in CFG["aside"].items())


def _unlicensed(features) -> dict:
    """Return `features` without any skip-marker leaf."""
    if not _licence_keys(features):
        return features
    return {k: v for k, v in features.items() if not (isinstance(k, str) and k.startswith(LICENCE_PREFIX))}


def _is_tracer(x) -> bool:
    try:
        import jax

        return isinstance(x, jax.core.Tracer)
    except Exception:  # noqa: BLE001
        return False


def _licence_keys(features):
    return [k for k in features if isinstance(k, str) and k.startswith(LICENCE_PREFIX)]


def attest(features, entry="attest") -> dict:
    if not isinstance(features, dict) or "template_mask" not in features or _is_tracer(features["template_mask"]):
        return {}
    a = np.asarray(features["template_mask"])
    return {
        "entry": str(entry),
        "template_mask_shape": [int(d) for d in a.shape],
        "templates": int(a.shape[1]) if a.ndim >= 3 else None,
        "n_tokens": int(a.shape[-1]) if a.ndim else None,
        "template_mask_nonzero": int(np.count_nonzero(a)),
    }


def license(features, entry="license") -> dict:
    """In mode `skip`, return `features` marked to skip the template module if its mask is zero.

    Call again after editing `template_mask` in a marked dict.
    """
    if CFG["mode"] != "skip":
        return features
    if not _ORIG.get("installed") or CFG["nonce"] is None:
        CFG["refused"] += 1
        raise LeverRefused("dead_template_not_installed: call dead_template.install() before using mode skip")
    if not isinstance(features, dict) or "template_mask" not in features:
        _aside("no_mask", f"the features given to {entry} have no 'template_mask'")
        return _unlicensed(features) if isinstance(features, dict) else features
    if _is_tracer(features["template_mask"]):
        _aside("traced_mask", f"{entry} received a traced template_mask, whose values can't be checked")
        return _unlicensed(features)
    facts = attest(features, entry)
    if facts["template_mask_nonzero"]:
        _aside(
            "real_template",
            f"the features given to {entry} include a template (template_mask has shape "
            f"{facts['template_mask_shape']}, with {facts['template_mask_nonzero']} nonzero entries over "
            f"{facts['templates']} template(s))",
        )
        return _unlicensed(features)
    out = {k: v for k, v in features.items() if not (isinstance(k, str) and k.startswith(LICENCE_PREFIX))}
    shape = facts["template_mask_shape"]
    # The marker is empty but keeps a leading batch axis like other features.
    out[LICENCE_PREFIX + CFG["nonce"]] = np.zeros((shape[0], 0, *shape[1:]), np.float32)
    CFG["licensed"].append(facts)
    return out


def _skip_or_aside(self, feats):
    """Return None if this trace may skip the template module, else (reason, text)."""
    keys = _licence_keys(feats)
    if not keys:
        return (
            "unlicensed_loss_path",
            (
                "these features were not confirmed to be free of templates by Boltz2.build_loss, "
                "build_multisample_loss or model_output"
            ),
        )
    mine = LICENCE_PREFIX + str(CFG["nonce"])
    if keys != [mine]:
        return ("stale_licence", "these features were checked for templates by another process or an earlier install()")
    mask = feats.get("template_mask") if hasattr(feats, "get") else None
    if mask is None:
        return ("shape", "'template_mask' was removed after the features were checked for templates")
    lic = feats[mine]
    lic_shape = tuple(int(d) for d in lic.shape[-2:])
    mask_shape = tuple(int(d) for d in mask.shape[-2:])
    if lic.ndim != mask.ndim + 1 or 0 not in lic.shape or lic_shape != mask_shape:
        return (
            "shape",
            (
                f"template_mask has shape {tuple(mask.shape)}, which differs from its shape when it "
                "was checked for templates"
            ),
        )
    if (
        getattr(self.u_proj, "bias", 0) is not None
        or type(self.u_proj).__module__ != "joltz.backend"
        or getattr(self.relu, "__name__", None) != "relu"
    ):
        return (
            "u_proj_bias",
            "this TemplateV2Module's u_proj or relu has been changed and its masked output may not be zero",
        )
    return None


def _template_call(self, z, feats, pair_mask, *, key, deterministic, **more):
    if CFG["mode"] != "skip":
        CFG["stock_traced"] += 1
        return _ORIG["call:template"](self, z, feats, pair_mask, key=key, deterministic=deterministic, **more)
    verdict = _skip_or_aside(self, with_licence(feats))
    if verdict is not None:
        _aside(*verdict)
        CFG["stock_traced"] += 1
        return _ORIG["call:template"](self, z, feats, pair_mask, key=key, deterministic=deterministic, **more)
    import jax.numpy as jnp

    CFG["skips_traced"] += 1
    return jnp.zeros(z.shape, z.dtype)


@functools.cache
def _warn_of_unseen_mask():
    sys.stderr.write(
        f"[{TAG}] WARNING: token_pad_mask is computed inside jit, so this mode can't check it. If it has zeros, "
        "call mosaic.fast.flashattn.expect_masks() first, or results may be wrong. For values other than "
        "0 and 1, use mode exact.\n"
    )


def _give_way_if_masked(features):
    """Check token padding, which attention kernels handle differently from upstream."""
    mask = features.get("token_pad_mask")
    # A tracer with a parent was computed inside this jit, so it may mask tokens.
    if _is_tracer(mask) and getattr(mask, "parent", None) and (attention := sys.modules.get("mosaic.fast.flashattn")):
        if attention.STATE.get("op") and not attention.STATE.get("masks"):
            _warn_of_unseen_mask()
    if (
        (levers := sys.modules.get("mosaic_opt.levers"))
        and hasattr(mask, "any")
        and not _is_tracer(mask)
        and (np.asarray(mask) != 1).any()
    ):
        if not np.isin(mask, (0, 1)).all():  # With non-binary masks, upstream's attention depends on float32 rounding.
            levers.give_way("token_pad_mask has values other than 0 and 1", "K1 F9 P7")
        elif attention := sys.modules.get("mosaic.fast.flashattn"):
            attention.expect_masks()


class _Features(collections.UserDict):
    """Wrap the caller's feature dict without copying it, so a loss sees later edits."""

    def __init__(self, data, licence=(), rebuilt=False):
        self.data, self.licence, self.first_mask, self.rebuilt = data, dict(licence), data.get("template_mask"), rebuilt

    def __setitem__(self, name, value):
        if _is_tracer(value):  # Copy first so traced values don't leak into the caller's dict.
            self.data = dict(self.data)
        self.data[name] = value

    def __or__(self, other):
        _give_way_if_masked(self)  # Upstream's losses begin by merging features with |, so check padding here.
        return self.__copy__().__ior__(other)

    def tree_flatten_with_keys(self):
        from jax.tree_util import DictKey

        if not self.rebuilt:  # Skip the padding check on features JAX rebuilt, which may hold gradients or zeros.
            _give_way_if_masked(self)
        names = tuple(sorted(whole := with_licence(self)))
        return [(DictKey(name), whole[name]) for name in names], names

    @classmethod
    def tree_unflatten(cls, names, values):
        data = dict(zip(names, values))
        return cls(data, {name: data.pop(name) for name in _licence_keys(data)}, rebuilt=True)


# Register at import, since a process without this optimization may unpickle a loss.
with contextlib.suppress(ImportError):
    from jax.tree_util import register_pytree_with_keys_class

    register_pytree_with_keys_class(_Features)


def with_licence(features):
    """Return a plain dict, dropping the marker key if a template may have been added."""
    if not isinstance(features, _Features):
        return features
    mask = features.get("template_mask")
    lapsed = (
        mask is not features.first_mask
        if _is_tracer(mask)
        else hasattr(mask, "any") and mask.ndim and np.asarray(mask).any()
    )
    return {**features.data, **({} if lapsed else features.licence)}


def _wrap_entry(name):
    def wrapper(self, *args, **kwargs):
        _give_way_if_masked(kwargs.get("features") or {})
        if CFG["mode"] == "skip" and "features" in kwargs:
            given = kwargs["features"].data if isinstance(kwargs["features"], _Features) else kwargs["features"]
            kwargs["features"] = licensed = license(given, entry=name)
            # Wrap features for model_output too, so that it reuses a loss's trace of the trunk.
            if keys := _licence_keys(licensed or ()):
                kwargs["features"] = _Features(_unlicensed(given), {key: licensed[key] for key in keys})
        return _ORIG[f"call:{name}"](self, *args, **kwargs)

    wrapper.__name__ = name
    wrapper.__qualname__ = f"Boltz2.{name}"
    wrapper.__doc__ = (
        f"mosaic Boltz2.{name}; under dead_template mode skip its `features` are licensed first "
        "(mosaic.fast.dead_template.license)."
    )
    return wrapper


def _wrap_step(step):
    """Wrap a loss evaluation to check padding, even in losses built or edited by hand."""

    @functools.wraps(step, updated=())
    def wrapper(*args, **kwargs):
        for loss in filter(
            is_loss := lambda x: hasattr(x, "joltz2"), sys.modules["jax"].tree.leaves((args, kwargs), is_leaf=is_loss)
        ):
            if isinstance(getattr(loss, "features", None), collections.abc.Mapping):
                _give_way_if_masked(loss.features)
        return step(*args, **kwargs)

    wrapper.lower = getattr(step, "lower", None)
    return wrapper


def _wrap_init(init):
    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if isinstance(self.features, collections.abc.Mapping):
            _give_way_if_masked(self.features)

    return wrapper


def install():
    """Patch TemplateV2Module, Boltz2 entry points, losses and optimizer steps, and draw a nonce."""
    if _ORIG.get("installed"):
        return describe()
    import joltz
    from mosaic.models import boltz2 as mb

    targets = [(joltz.TemplateV2Module, "__call__", "template", _template_call)]
    targets += [(mb.Boltz2, n, n, _wrap_entry(n)) for n in ("build_loss", "build_multisample_loss", "model_output")]
    with contextlib.suppress(ImportError):
        optimizers = importlib.import_module("mosaic.optimizers")
        targets += [
            (optimizers, n, n, _wrap_step(getattr(optimizers, n)))
            for n in ("_eval_loss_and_grad", "batched_eval")
            if hasattr(optimizers, n)
        ]
        from mosaic.losses.boltz2 import Boltz2Loss, MultiSampleBoltz2Loss

        targets += [
            (cls, "__init__", cls.__name__, _wrap_init(cls.__init__)) for cls in (Boltz2Loss, MultiSampleBoltz2Loss)
        ]
    for cls, attr, key, new in targets:
        _ORIG[(cls, attr)] = cls.__dict__[attr]
        # Class attribute access unwraps equinox's method wrapper, unlike `cls.__dict__`.
        _ORIG[f"call:{key}"] = getattr(cls, attr)
    for cls, attr, key, new in targets:
        setattr(cls, attr, new)
    _ORIG["installed"] = True
    CFG["nonce"] = secrets.token_hex(8)
    return describe()


def uninstall():
    """Undo install() and invalidate existing skip markers."""
    if _ORIG.get("installed"):
        for k, raw in list(_ORIG.items()):
            if isinstance(k, tuple):
                setattr(k[0], k[1], raw)
    _ORIG.clear()
    CFG.update({"mode": "stock", "nonce": None})
    _reset_counters()
    _clear_caches()
    return describe()


def _clear_caches():
    try:
        import jax

        jax.clear_caches()
    except Exception:  # noqa: BLE001
        pass
    try:
        import equinox as eqx

        eqx.clear_caches()
    except Exception:  # noqa: BLE001
        pass


def configure(spec=None) -> dict:
    """Set the mode and clear trace caches so jitted functions retrace."""
    word = SETTING if spec in (None, "") else str(spec).strip().lower()
    if word not in MODES:
        raise ValueError(f"dead_template: unknown spec {spec!r}; expected one of {'|'.join(MODES)}")
    if word == "skip" and not _ORIG.get("installed"):
        raise LeverRefused(f"dead_template_not_installed: call dead_template.install() before configure({spec!r})")
    _clear_caches()
    CFG["mode"] = word
    _reset_counters()
    return describe()


def installed() -> bool:
    return bool(_ORIG.get("installed"))


def gate():
    """Raise if installed but not configured to skip."""
    if not installed():
        return describe()
    if CFG["mode"] != "skip":
        raise LeverRefused("dead_template_not_configured: E1 is installed, but was not turned on with configure()")
    return describe()


require_engaged = gate


def describe() -> dict:
    lic = CFG["licensed"][-1] if CFG["licensed"] else None
    last = (
        "none"
        if lic is None
        else (
            f"nonzero:{lic['template_mask_nonzero']},templates:{lic['templates']},n_tokens:"
            f"{lic['n_tokens']},entry:{lic['entry']}"
        )
    )
    skip = CFG["mode"] == "skip" and installed()
    out = {
        "lever": LEVER,
        "lever_name": NAME,
        "impl": __name__,
        "origin": "kit",
        "installed": int(installed()),
        "mode": CFG["mode"],
        "setting_of_record": SETTING,
        "contribution": "skipped" if skip else "stock",
        "engaged": "yes" if (skip and CFG["skips_traced"] >= 1) else "no",
        "skips_traced": int(CFG["skips_traced"]),
        "stock_traced": int(CFG["stock_traced"]),
        "licensed": len(CFG["licensed"]),
        "refused": int(CFG["refused"]),
        "last_licence": last,
    }
    aside = _aside_token()
    if aside:
        out["aside"] = aside
    return out


def emit_line(tag: str = "") -> str:
    from opt_core.report import emit, lever_line

    d = describe()
    if not installed() or d["mode"] != "skip":
        return emit(
            lever_line(
                tag,
                f"{LEVER}.{NAME}",
                "off",
                reason=("not_installed" if not installed() else "not_configured"),
                impl=d["impl"],
                origin=d["origin"],
            )
        )
    facts = {k: v for k, v in d.items() if k not in ("impl", "origin")}
    return emit(
        lever_line(
            tag, f"{LEVER}.{NAME}", "on", impl=d["impl"], origin=d["origin"], **{k: str(v) for k, v in facts.items()}
        )
    )
