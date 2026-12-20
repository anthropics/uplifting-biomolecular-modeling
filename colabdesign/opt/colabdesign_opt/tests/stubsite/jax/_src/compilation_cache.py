"""Test stub of `jax._src.compilation_cache` for the compile cache optimization."""

_cache_initialized = False
_cache = None


def reset_cache():
    global _cache_initialized, _cache
    _cache_initialized = False
    _cache = None
