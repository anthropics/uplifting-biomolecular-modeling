"""Exception raised on unsupported inputs so that callers fall back to upstream."""

try:
    from fpf_engines import FPFFallback
except Exception:  # pragma: no cover

    class FPFFallback(Exception):
        def __init__(self, reason):
            super().__init__(reason)
            self.reason = reason


__all__ = ["FPFFallback"]
