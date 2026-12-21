"""Read a JAX device's compute capability and allocator memory limit.

JAX is imported lazily.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

from .arch import sm_of

__all__ = ["jax_sm", "jax_device_memory"]


def jax_sm(device=None, *, devices: Optional[Sequence] = None) -> Tuple[Optional[str], dict]:
    """Return the device's architecture (e.g. `sm90`, or None if unknown) and an info dict."""
    if device is None:
        if devices is None:
            try:
                import jax  # noqa: PLC0415
            except ImportError as e:
                return None, {"platform": None, "device_kind": None, "probe": "jax not found (%s)" % (e,)}
            devices = jax.devices()
        if not devices:
            return None, {"platform": None, "device_kind": None, "probe": "jax: no devices"}
        device = devices[0]
    platform = getattr(device, "platform", None)
    kind = getattr(device, "device_kind", None)
    cc = getattr(device, "compute_capability", None)
    sm = sm_of(cc) if (cc is not None and str(platform).lower() in ("gpu", "cuda")) else None
    return sm, {
        "platform": platform,
        "device_kind": kind,
        "probe": "jax" if sm else "jax: platform %s has no CUDA compute capability" % (platform,),
    }


def jax_device_memory(device=None) -> dict:
    """Return the XLA allocator's total and free bytes, or None fields if unavailable."""
    if device is None:
        try:
            import jax  # noqa: PLC0415
        except ImportError as e:
            return {"total_bytes": None, "free_bytes": None, "source": "jax not found (%s)" % (e,)}
        devs = jax.devices()
        if not devs:
            return {"total_bytes": None, "free_bytes": None, "source": "jax: no devices"}
        device = devs[0]
    stats = None
    try:
        stats = device.memory_stats()
    except Exception as e:  # noqa: BLE001
        return {
            "total_bytes": None,
            "free_bytes": None,
            "source": "jax: memory_stats unavailable (%s)" % (type(e).__name__,),
        }
    if not stats or "bytes_limit" not in stats:
        return {"total_bytes": None, "free_bytes": None, "source": "jax: memory_stats without bytes_limit"}
    limit = int(stats["bytes_limit"])
    used = int(stats.get("bytes_in_use", 0))
    return {"total_bytes": limit, "free_bytes": max(0, limit - used), "source": "jax"}
