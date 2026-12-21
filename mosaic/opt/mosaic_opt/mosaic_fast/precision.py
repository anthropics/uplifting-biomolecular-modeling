"""Override matmul precision in joltz's trunk, diffusion sampler or confidence module.

Overrides use `jax.default_matmul_precision` and can change results relative to upstream.
configure() clears JAX and Equinox caches so jitted code retraces.
"""

import contextlib

REGIONS = ("trunk", "diffusion", "confidence")
STOCK = "stock"
SETTING = "diffusion=high"
ENV_REQUIRED = {}
STOCK_WORDS = {"trunk": "default", "diffusion": "highest", "confidence": "default"}
JAX_WORDS = {"highest": "highest", "high": "tensorfloat32", "medium": "BF16_BF16_F32"}
TARGETS = {
    "trunk": (
        ("Joltz2", "embed_inputs"),
        ("Joltz2", "trunk_iteration"),
        ("DistogramModule2", "__call__"),
        ("DiffusionConditioning2", "__call__"),
    ),
    "diffusion": (("AtomDiffusion2", "sample"),),
    "confidence": (("ConfidenceModule2", "__call__"),),
}

PREC = {r: None for r in REGIONS}
_ORIG = {}


class PrecisionSpecError(ValueError):
    """Raised for an invalid precision spec."""


def words():
    from opt_core.precision.policy import MATMUL_PRECISIONS

    assert set(JAX_WORDS) == set(MATMUL_PRECISIONS), (sorted(JAX_WORDS), MATMUL_PRECISIONS)
    return tuple(MATMUL_PRECISIONS)


def parse(spec):
    """Parse a spec such as "diffusion=high" into {region: precision or None}."""
    out = {r: None for r in REGIONS}
    text = (SETTING if spec is None else str(spec)).strip()
    if not text:
        raise PrecisionSpecError(
            f"precision spec {spec!r} is empty. Expected None (the default setting {SETTING!r}), {STOCK!r}, or "
            "REGION=WORD[,REGION=WORD...]"
        )
    if text == STOCK:
        return out
    vocab = words()
    for item in text.split(","):
        region, sep, word = item.strip().partition("=")
        region, word = region.strip(), word.strip()
        if not sep or region not in REGIONS or word not in vocab:
            raise PrecisionSpecError(
                f"precision spec item {item!r} is invalid. Expected REGION=WORD with REGION in {REGIONS} and WORD in "
                f"{vocab} (or the spec {STOCK!r})"
            )
        out[region] = word
    return out


def canonical(prec=None):
    prec = PREC if prec is None else prec
    items = [f"{r}={prec[r]}" for r in REGIONS if prec.get(r)]
    return ",".join(items) if items else STOCK


def _context(region):
    word = PREC[region]
    if word is None:
        return contextlib.nullcontext()
    import jax

    return jax.default_matmul_precision(JAX_WORDS[word])


def _wrap(region, raw):
    def call(self, *args, **kwargs):
        bound = raw.__get__(self, type(self))
        with _context(region):
            return bound(*args, **kwargs)

    call.__precision_region__ = region
    call.__wrapped__ = raw
    return call


def _clear_caches():
    import jax
    import equinox as eqx

    jax.clear_caches()
    eqx.clear_caches()


def install():
    if _ORIG:
        raise RuntimeError("precision.install() called twice in one process (uninstall() first)")
    import joltz

    for region, targets in TARGETS.items():
        for cls_name, attr in targets:
            key = (cls_name, attr)
            cls = getattr(joltz, cls_name)
            raw = cls.__dict__[attr] if attr in cls.__dict__ else getattr(cls, attr)
            _ORIG[key] = raw
            setattr(cls, attr, _wrap(region, raw))
    return sorted(_ORIG)


def installed():
    return bool(_ORIG)


def uninstall():
    import joltz

    for (cls_name, attr), raw in list(_ORIG.items()):
        setattr(getattr(joltz, cls_name), attr, raw)
        del _ORIG[(cls_name, attr)]
    _clear_caches()


def configure(spec):
    prec = parse(spec)
    if any(prec.values()) and not installed():
        raise RuntimeError(
            "precision.configure(%r) before precision.install(): the region entry points are not wrapped" % (spec,)
        )
    import jax

    for word in filter(None, prec.values()):  # Fail at configure time if JAX rejects the precision name.
        with jax.default_matmul_precision(JAX_WORDS[word]):
            pass
    PREC.update(prec)
    _clear_caches()
    return describe()


def describe():
    rec = {
        "spec": canonical(),
        "setting_of_record": SETTING,
        "numerics_class": "stock" if canonical() == STOCK else "fast",
        "installed": installed(),
    }
    for r in REGIONS:
        rec[r] = PREC[r]
        rec["jax_" + r] = JAX_WORDS[PREC[r]] if PREC[r] else None
        rec["stock_" + r] = STOCK_WORDS[r]
    return rec


def line():
    d = describe()
    return (
        "precision "
        + " ".join(f"{r}={(d[r] + '(' + d['jax_' + r] + ')') if d[r] else 'stock'}" for r in REGIONS)
        + f" class={d['numerics_class']}"
    )
