"""Rebind joltz's DiffusionTransformer2.__call__ to unroll its scan over layers.

Unrolling lets XLA read each layer's weights without copying them. In mode `sampler`, the rebound
call runs upstream's bias reshaping verbatim, then applies the layers in order. Each layer is
checkpointed, as upstream checkpoints its scan body. Outputs are not bitwise equal to the scan,
since XLA can fuse across layers.
"""

LEVER = "E10"
NAME = "layer_unroll"
MODES = ("stock", "sampler")
SETTING = "sampler"
ENV_REQUIRED = {}
CFG = {"mode": "stock", "unrolled_traced": 0, "depths": []}
_ORIG = {}


class LeverRefused(RuntimeError):
    """Raised when the optimization is misconfigured or never used."""


def _dt2_call(self, a, s, bias=None, mask=None, to_keys=None, multiplicity=1):
    if CFG["mode"] != "sampler":
        return _ORIG["call:dt2"](self, a, s, bias=bias, mask=mask, to_keys=to_keys, multiplicity=multiplicity)
    import einops
    import equinox as eqx
    import jax

    if self.pair_bias_attn:  # Follows upstream's bias handling, verbatim (joltz DiffusionTransformer2.__call__).
        B, N, M, D = bias.shape
        L = self.depth
        bias = bias.reshape(B, N, M, L, D // L)
    bias = einops.rearrange(bias, "... l p -> l ... p")
    static = self.static

    @jax.checkpoint
    def layer_fn(params, a, b):
        layer = eqx.combine(static, params)
        return layer(a=a, s=s, bias=b, mask=mask, to_keys=to_keys)

    depth = int(self.depth)
    for i in range(depth):
        params_i = jax.tree.map(lambda x: x[i], self.stacked_parameters)
        a = layer_fn(params_i, a, bias[i])
    CFG["unrolled_traced"] += 1
    CFG["depths"].append(depth)
    return a


def install():
    if _ORIG.get("installed"):
        return describe()
    import joltz

    cls = joltz.DiffusionTransformer2
    _ORIG[(cls, "__call__")] = cls.__dict__["__call__"]
    _ORIG["call:dt2"] = getattr(cls, "__call__")
    setattr(cls, "__call__", _dt2_call)
    _ORIG["installed"] = True
    return describe()


def uninstall():
    if _ORIG.get("installed"):
        for k, raw in list(_ORIG.items()):
            if isinstance(k, tuple):
                setattr(k[0], k[1], raw)
    _ORIG.clear()
    CFG.update({"mode": "stock", "unrolled_traced": 0, "depths": []})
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
    word = SETTING if spec in (None, "") else str(spec).strip().lower()
    if word not in MODES:
        raise ValueError(f"layer_unroll: unknown spec {spec!r}; expected one of {'|'.join(MODES)}")
    if word != "stock" and not _ORIG.get("installed"):
        raise LeverRefused(f"layer_unroll_not_installed: call layer_unroll.install() before configure({spec!r})")
    _clear_caches()
    CFG.update({"mode": word, "unrolled_traced": 0, "depths": []})
    return describe()


def installed() -> bool:
    return bool(_ORIG.get("installed"))


def gate():
    """Raise LeverRefused if installed but not configured or never used."""
    if not installed():
        return describe()
    if CFG["mode"] == "stock":
        raise LeverRefused("layer_unroll_not_configured: E10 is installed, but was not turned on with configure()")
    if CFG["unrolled_traced"] < 1:
        raise LeverRefused(
            "layer_unroll_not_engaged: E10 is on, but no DiffusionTransformer2 call used it. The program may have "
            "been compiled earlier, or the model may not call joltz.DiffusionTransformer2."
        )
    return describe()


require_engaged = gate


def describe() -> dict:
    on = CFG["mode"] == "sampler" and installed()
    depths = ",".join(str(d) for d in sorted(set(CFG["depths"]))) or "none"
    return {
        "lever": LEVER,
        "lever_name": NAME,
        "impl": __name__,
        "origin": "kit",
        "installed": int(installed()),
        "mode": CFG["mode"],
        "setting_of_record": SETTING,
        "stacks": "DiffusionTransformer2" if on else "stock",
        "engaged": "yes" if (on and CFG["unrolled_traced"] >= 1) else "no",
        "unrolled_traced": int(CFG["unrolled_traced"]),
        "depths": depths,
    }


def emit_line(tag: str = "") -> str:
    from opt_core.report import emit, lever_line

    d = describe()
    if not installed() or d["mode"] == "stock":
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
