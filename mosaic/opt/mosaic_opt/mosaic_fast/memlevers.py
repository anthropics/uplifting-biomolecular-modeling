"""Memory-saving patches for joltz (Boltz-2 in JAX) in mosaic.

In a configure() spec, `tri<C>` runs TriangleAttention in chunks of C rows, `pf<G>` checkpoints the
Pairformer in groups of G layers, and `sub` checkpoints several sub-layers. Adding `fit` skips all
three when the estimated peak memory fits on the device. Reduction order can differ from upstream.
"""

from typing import Optional

import jax, jax.numpy as jnp, einops, equinox as eqx

MEM = {"triatt_chunk": None, "pf_group": None, "sub_remat": False}
_ORIG = {}
TRACES = []
STATE = {"requested": None, "configured_at": 0}
SPEC_WORDS = (
    "'stock' | 'tri<C>' | 'pf<G>' | 'sub' | 'fit' | any '+'-joined combination, e.g. 'tri64+pf8+sub', "
    "'pf8+sub+fit' (C, G integers >= 1)"
)
SETTING = "pf8+sub"
ENV_REQUIRED = {}
# Coefficients for estimating peak memory, and the usable fraction of JAX's memory pool.
FIT_GIB_PER_TOK2, FIT_GIB_CONST, FIT_FRACTION = 4.74e-5, 3.0, 0.90
FIT_ASIDE = "aside:fits"  # Recorded in TRACES when `fit` skips a patch.


def _pool_limit_gib():
    try:
        bl = (jax.local_devices()[0].memory_stats() or {}).get("bytes_limit")
        return float(bl) / 2**30 if bl else None
    except Exception:  # noqa: BLE001
        return None


def _fits(n) -> bool:
    """Return True if `fit` is on and the estimated peak for n tokens fits in device memory."""
    if not MEM.get("fit"):
        return False
    limit = _pool_limit_gib()
    return limit is not None and FIT_GIB_PER_TOK2 * float(n) * float(n) + FIT_GIB_CONST <= FIT_FRACTION * limit


def _trace(site, n, setting, mode):
    TRACES.append({"site": site, "n": int(n), "setting": setting, "mode": mode, "spec": spec_of()})


def _stock_triatt(fn):
    return (
        getattr(fn, "__module__", None) == "joltz" and getattr(fn, "__qualname__", "") == "TriangleAttention.__call__"
    )


def _triatt_call(self, x, mask, **more):
    C = MEM["triatt_chunk"]
    I = x.shape[-3] if self.starting else x.shape[-2]  # Row count after the ending-node variant's transpose.
    owner = _ORIG["triatt"]
    if C is None or more:
        _trace("triangle_attention", I, None, "stock")
        return owner(self, x, mask, **more)
    if _fits(x.shape[-2]):
        _trace("triangle_attention", I, C, FIT_ASIDE)
        return owner(self, x, mask)
    if C >= I:
        _trace("triangle_attention", I, C, "single_chunk")
        return owner(self, x, mask)
    if not _stock_triatt(owner):
        raise ValueError(
            f"memlevers_refused: triatt_chunk={C} can't be used with a replaced TriangleAttention "
            f"({getattr(owner, '__module__', '?')}.{getattr(owner, '__qualname__', '?')}). Use pf<G> or sub instead."
        )
    if not self.starting:
        x = einops.rearrange(x, "... I J C_in -> ... J I C_in")
        mask = einops.rearrange(mask, "... I J -> ... J I")
    x = self.layer_norm(x)
    mask_bias = (self.inf * (mask - 1))[..., :, None, None, :]  # [..., I, 1, 1, J]
    triangle_bias = einops.rearrange(self.linear(x), "... J I H -> ... 1 H J I")
    _trace("triangle_attention", I, C, "chunked")
    lead = x.shape[:-3]
    nl = len(lead)
    J, Cin = x.shape[-2], x.shape[-1]
    n_full, rem = I // C, I % C
    f = jax.checkpoint(lambda xc, mbc: self.mha(q_x=xc, kv_x=xc, biases=[mbc, triangle_bias]))
    xm = x[..., : n_full * C, :, :].reshape(*lead, n_full, C, J, Cin)
    mm = mask_bias[..., : n_full * C, :, :, :].reshape(*lead, n_full, C, 1, 1, mask_bias.shape[-1])
    xm = jnp.moveaxis(xm, nl, 0)
    mm = jnp.moveaxis(mm, nl, 0)
    ym = jax.lax.map(lambda a: f(a[0], a[1]), (xm, mm))  # [n_full, ..., C, J, Cin]
    ym = jnp.moveaxis(ym, 0, nl).reshape(*lead, n_full * C, J, Cin)
    if rem:
        yr = f(x[..., n_full * C :, :, :], mask_bias[..., n_full * C :, :, :, :])
        x = jnp.concatenate([ym, yr], axis=-3)
    else:
        x = ym
    if not self.starting:
        x = einops.rearrange(x, "... J I C_in -> ... I J C_in")
    return x


def _pairformer2_call(self, s, z, mask, pair_mask, *, key, deterministic=False):
    G = MEM["pf_group"]
    L = jax.tree_util.tree_leaves(self.stacked_parameters)[0].shape[0]

    @jax.checkpoint
    def _body(carry, params):  # This is joltz.Pairformer2's own scan body.
        s, z, key = carry
        return eqx.combine(self.static, params)(s, z, mask, pair_mask, key=key, deterministic=deterministic), None

    if G is not None and L > G and _fits(z.shape[-2]):
        _trace("pairformer", L, G, FIT_ASIDE)
        (s, z, key), _ = jax.lax.scan(_body, (s, z, key), self.stacked_parameters)
        return s, z
    if G is None or L <= G:
        _trace("pairformer", L, G, "stock" if G is None else "single_group")
        (s, z, key), _ = jax.lax.scan(_body, (s, z, key), self.stacked_parameters)
        return s, z
    n_full, rem = L // G, L % G
    _trace("pairformer", L, G, "grouped" if rem == 0 else "grouped+remainder")
    grouped = jax.tree_util.tree_map(
        lambda a: a[: n_full * G].reshape(n_full, G, *a.shape[1:]), self.stacked_parameters
    )

    @jax.checkpoint
    def _group(carry, gparams):
        return jax.lax.scan(_body, carry, gparams)[0], None

    (s, z, key), _ = jax.lax.scan(_group, (s, z, key), grouped)
    if rem:
        tail = jax.tree_util.tree_map(lambda a: a[n_full * G :], self.stacked_parameters)
        (s, z, key), _ = jax.lax.scan(_body, (s, z, key), tail)
    return s, z


SUB_SITES = {
    "trimul_out": "TriangleMultiplicationOutgoing",
    "trimul_in": "TriangleMultiplicationIncoming",
    "transition": "Transition",
    "pair_weighted_averaging": "PairWeightedAveraging",
    "outer_product_mean": "OuterProductMean",
}


def _remat_call(site, orig):
    """Wrap a sub-layer's __call__ with optional gradient checkpointing."""

    def call(self, *args, **kwargs):
        n = args[0].shape[-2] if args and hasattr(args[0], "shape") and len(args[0].shape) >= 2 else -1
        if not MEM["sub_remat"]:
            _trace(site, n, None, "stock")
            return orig(self, *args, **kwargs)
        if _fits(n):
            _trace(site, n, "sub", FIT_ASIDE)
            return orig(self, *args, **kwargs)
        _trace(site, n, "sub", "remat")
        # Use eqx.filter_checkpoint since the module has non-array leaves.
        return eqx.filter_checkpoint(lambda s_, *a: orig(s_, *a, **kwargs))(self, *args)

    call.__name__ = getattr(orig, "__name__", "__call__")
    call.__qualname__ = getattr(orig, "__qualname__", "__call__")
    return call


def install():
    import joltz

    if "installed" in _ORIG:
        return
    _ORIG["triatt"] = joltz.TriangleAttention.__call__
    _ORIG["pf2"] = joltz.Pairformer2.__call__
    joltz.TriangleAttention.__call__ = _triatt_call
    joltz.Pairformer2.__call__ = _pairformer2_call
    for site, cls_name in SUB_SITES.items():
        cls = getattr(joltz, cls_name)
        _ORIG["sub:" + site] = cls.__call__
        cls.__call__ = _remat_call(site, cls.__call__)
    _ORIG["installed"] = True


def installed():
    return "installed" in _ORIG


def parse(spec: Optional[str]):
    """Parse a spec such as 'tri64+pf8+sub' into a configuration dict."""
    out = {"triatt_chunk": None, "pf_group": None, "sub_remat": False}
    spec = SETTING if spec is None else spec
    for part in str(spec).split("+"):
        try:
            if part == "sub":
                out["sub_remat"] = True
            elif part == "fit": out["fit"] = True
            elif part.startswith("tri"):
                out["triatt_chunk"] = int(part[3:])
            elif part.startswith("pf"):
                out["pf_group"] = int(part[2:])
            elif part in ("stock", ""):
                continue
            else:
                raise ValueError(part)
        except ValueError:
            raise ValueError(f"memlevers_refused: unknown part {part!r} in {spec!r}. Expected {SPEC_WORDS}") from None
    bad = {k: v for k, v in out.items() if k in ("triatt_chunk", "pf_group") and v is not None and v < 1}
    if bad:
        raise ValueError(f"memlevers_refused: {bad} in {spec!r}: chunk and group sizes must be positive integers")
    if out.get("fit") and out["triatt_chunk"] is None and out["pf_group"] is None and not out["sub_remat"]:
        raise ValueError(f"memlevers_refused: 'fit' in {spec!r} must be combined with tri<C>, pf<G> or sub")
    return out


def configure(spec: Optional[str] = None):
    """Apply a spec (default SETTING) and return the active configuration."""
    new = parse(spec)
    MEM.update({"triatt_chunk": None, "pf_group": None, "sub_remat": False})
    MEM.pop("fit", None)
    # Clear jit caches so functions traced under the old configuration are not reused.
    jax.clear_caches()
    eqx.clear_caches()
    MEM.update(new)
    STATE["requested"] = spec_of(new)
    STATE["configured_at"] = len(TRACES)
    return dict(MEM)


def uninstall():
    """Undo install(), reset the configuration, and clear the jit caches."""
    if "installed" not in _ORIG:
        return
    import joltz

    joltz.TriangleAttention.__call__ = _ORIG.pop("triatt")
    joltz.Pairformer2.__call__ = _ORIG.pop("pf2")
    for site, cls_name in SUB_SITES.items():
        getattr(joltz, cls_name).__call__ = _ORIG.pop("sub:" + site)
    _ORIG.pop("installed")
    MEM.update({"triatt_chunk": None, "pf_group": None, "sub_remat": False})
    MEM.pop("fit", None)
    STATE["requested"] = None
    STATE["configured_at"] = 0
    jax.clear_caches()
    eqx.clear_caches()


def spec_of(config=None):
    c = MEM if config is None else config
    parts = (
        ([f"tri{c['triatt_chunk']}"] if c.get("triatt_chunk") is not None else [])
        + ([f"pf{c['pf_group']}"] if c.get("pf_group") is not None else [])
        + (["sub"] if c.get("sub_remat") else [])
        + (["fit"] if c.get("fit") else [])
    )
    return "+".join(parts) or "stock"


PATCHED = ("joltz.TriangleAttention.__call__", "joltz.Pairformer2.__call__") + tuple(
    f"joltz.{c}.__call__" for c in SUB_SITES.values()
)


def describe():
    """Return this optimization's state as report fields.

    Values must not contain whitespace.
    """
    census = {}
    for t in TRACES:
        k = f"{t['site']}.{t['mode'].replace('+', '_')}"
        census[k] = census.get(k, 0) + 1
    sites = [p.split(".")[1] for p in PATCHED] if installed() else []
    tok = lambda v: "none" if v is None else (int(v) if isinstance(v, bool) else v)
    return {
        "lever": "P5",
        "lever_name": "memlevers",
        "setting": SETTING,
        "installed": int(installed()),
        "triatt_chunk": tok(MEM["triatt_chunk"]),
        "pf_group": tok(MEM["pf_group"]),
        "sub_remat": int(bool(MEM["sub_remat"])),
        "spec": spec_of(),
        "requested": STATE["requested"] or "none",
        "patched": len(sites),
        "patched_sites": "+".join(sites) or "none",
        "traces": len(TRACES),
        "trace_census": ",".join(f"{k}={v}" for k, v in sorted(census.items())) or "none",
        **(
            {
                "fit": 1,
                "fit_model": f"{FIT_GIB_PER_TOK2:g}xN2+{FIT_GIB_CONST:g}GiB<={FIT_FRACTION:g}xpool",
                "pool_gib": (f"{_pool_limit_gib():.1f}" if _pool_limit_gib() else "none"),
            }
            if MEM.get("fit")
            else {}
        ),
    }


LEVER, NAME = "P5", "memlevers"
IN_FORCE = {
    "triatt_chunk": (
        "triangle_attention:chunked",
        lambda site, mode: site == "triangle_attention" and mode == "chunked",
    ),
    "pf_group": (
        "pairformer:grouped[+remainder]",
        lambda site, mode: site == "pairformer" and mode.startswith("grouped"),
    ),
    "sub_remat": ("<sub-layer site>:remat", lambda site, mode: site in SUB_SITES and mode == "remat"),
}
SPEC_PART = {"triatt_chunk": "tri", "pf_group": "pf", "sub_remat": "sub"}


class GateRefusal(RuntimeError):
    """Raised when the configuration check fails."""


def _census_since_configure():
    census = {}
    for t in TRACES[STATE["configured_at"] :]:
        k = f"{t['site']}:{t['mode']}"
        census[k] = census.get(k, 0) + 1
    return census


def emit_line(tag: str = "") -> str:
    from opt_core.report import emit, lever_line

    spec = spec_of()
    if not installed() or spec == "stock":
        return emit(
            lever_line(
                tag,
                f"{LEVER}.{NAME}",
                "off",
                reason=("not_installed" if not installed() else "not_configured"),
                impl="mosaic.fast.memlevers",
                origin="kit",
            )
        )
    ev = {k.replace(":", ".").replace("+", "_"): v for k, v in sorted(_census_since_configure().items())}
    return emit(
        lever_line(
            tag,
            f"{LEVER}.{NAME}",
            "on",
            impl="mosaic.fast.memlevers",
            origin="kit",
            spec=spec,
            requested=STATE["requested"] or "none",
            installed=int(installed()),
            traces=len(TRACES) - STATE["configured_at"],
            **ev,
        )
    )


def gate():
    """Raise GateRefusal if the configuration is missing, changed, or unused by code traced since configure()."""
    if not installed():
        return
    if STATE["requested"] is None:
        raise GateRefusal("memlevers_gate:not_configured: P5 is installed, but configure() was never called")
    spec = spec_of()
    if spec != STATE["requested"]:
        raise GateRefusal(
            f"memlevers_gate:spec_mismatch: the current setting is {spec!r}, but {STATE['requested']!r} was configured"
        )
    if spec == "stock":
        return
    recent = TRACES[STATE["configured_at"] :]
    stale = sorted({str(t.get("spec")) for t in recent if t.get("spec") != spec})
    if stale:
        raise GateRefusal(
            f"memlevers_gate:stale_spec_traces: programs were traced with other settings ({stale}) "
            f"after configure({spec!r})"
        )
    census = _census_since_configure()
    for key, (words, holds) in IN_FORCE.items():
        if MEM[key] in (None, False):
            continue
        if not any(holds(t["site"], t["mode"]) or t["mode"] == FIT_ASIDE for t in recent):
            raise GateRefusal(
                f"memlevers_gate:{SPEC_PART[key]}_not_in_force: {spec!r} was configured, but no program used {words} "
                f"(traced: {census or 'nothing'})"
            )


def traces():
    return [dict(t) for t in TRACES]
