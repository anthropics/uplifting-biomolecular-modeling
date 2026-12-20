"""Key JAX's persistent compilation cache on GPU model rather than machine."""

PREFIX = "[af3-jax-opt]"
EXPECTED_JAX = "0.10.2"
WORD = "device_kind"  # Value of `accelerator=` in the CACHEKEY log line.
MARK = "af3_jax_opt_accelerator"


TOPOLOGY = "topology"  # Must match det.CACHE_KEY_DEFAULT.


class Refused(RuntimeError):
    """Raised when the patch does not apply to this JAX."""


def install() -> str:
    """Hash device kinds instead of the topology fingerprint in cache keys."""
    import jax

    if jax.__version__ != EXPECTED_JAX:
        raise Refused(f"portable cache keys need jax {EXPECTED_JAX}, found jax {jax.__version__}")
    from jax._src import cache_key as ck

    if not callable(getattr(ck, "_hash_accelerator_config", None)) or not callable(getattr(ck, "_hash_devices", None)):
        raise Refused(
            "portable cache keys need jax._src.cache_key._hash_accelerator_config and _hash_devices, "
            f"as in jax {EXPECTED_JAX}, but they are missing"
        )
    if getattr(ck._hash_accelerator_config, MARK, None) == WORD:
        return WORD

    def _hash_accelerator_config(hash_obj, accelerators):
        ck._hash_devices(hash_obj, accelerators)

    setattr(_hash_accelerator_config, MARK, WORD)
    ck._hash_accelerator_config = _hash_accelerator_config
    print(
        f"{PREFIX} CACHEKEY accelerator={WORD} jax={jax.__version__} site=jax._src.cache_key._hash_accelerator_config",
        flush=True,
    )
    return WORD


def main_guard() -> str:
    """Install the patch, or log why it was skipped."""
    try:
        return install()
    except Refused as e:
        import jax

        print(
            f"{PREFIX} CACHEKEY accelerator={TOPOLOGY} jax={jax.__version__} reason={str(e).replace(' ', '_')}",
            flush=True,
        )
        return TOPOLOGY
    except ModuleNotFoundError as e:
        if e.name != "jax":
            raise
        print(f"{PREFIX} CACHEKEY accelerator=absent reason=jax_not_importable", flush=True)
        return "absent"
