"""Host-side helpers, including background output writing and faster model initialization."""

from .. import lazy_getattr

__all__ = ["bg_writer", "fast_init", "resident"]
__getattr__ = lazy_getattr(__name__)  # Import submodules lazily on first access.
