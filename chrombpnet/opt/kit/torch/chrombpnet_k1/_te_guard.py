"""Ensure typing_extensions has the names torch needs, even if TensorFlow loaded an old one.

Call ensure_typing_extensions() before importing torch. If the names are missing, it installs the
kit's VENDORED copy (_vendor/typing_extensions.py, 4.13.2, PSF-2.0; VENDOR.json beside it) as
sys.modules['typing_extensions'].
"""

import os, sys, importlib, importlib.util

VENDORED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_vendor", "typing_extensions.py")
REQUIRED = ("deprecated", "TypeAliasType", "override")  # Names torch 2.4.1 imports from typing_extensions.
TE_GUARD = {"action": None, "detail": None, "required": REQUIRED}


def _has_required(mod):
    return all(hasattr(mod, n) for n in REQUIRED)


def ensure_typing_extensions():
    """Install the bundled typing_extensions if the loaded one lacks names torch needs."""
    if TE_GUARD["action"] is not None:
        return TE_GUARD
    loaded = sys.modules.get("typing_extensions")
    was_loaded = loaded is not None
    if loaded is None:
        try:
            loaded = importlib.import_module("typing_extensions")
        except Exception as e:
            loaded = None
            TE_GUARD["import_error"] = repr(e)[:120]
    if loaded is not None and _has_required(loaded):
        TE_GUARD.update(
            action="kept",
            detail=f"typing_extensions has {REQUIRED}, from {getattr(loaded, '__file__', '?')}"
            + (" (already imported)" if was_loaded else ""),
        )
        return TE_GUARD
    old_file = getattr(loaded, "__file__", None) if loaded is not None else None
    if not os.path.isfile(VENDORED):
        raise ImportError(
            f"[chrombpnet_k1] typing_extensions lacks {REQUIRED} (from {old_file}) and the bundled copy "
            f"is missing at {VENDORED}"
        )
    spec = importlib.util.spec_from_file_location("typing_extensions", VENDORED)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["typing_extensions"] = mod  # Register before exec so self-references resolve to this module.
    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        if loaded is not None:
            sys.modules["typing_extensions"] = loaded
        else:
            sys.modules.pop("typing_extensions", None)
        raise ImportError(f"[chrombpnet_k1] The bundled typing_extensions failed to load: {e!r}") from e
    if not _has_required(mod):
        sys.modules["typing_extensions"] = loaded if loaded is not None else sys.modules.pop("typing_extensions", None)
        raise ImportError(f"[chrombpnet_k1] The bundled typing_extensions lacks {REQUIRED}")
    TE_GUARD.update(
        action="replaced" if loaded is not None else "provided",
        detail=(
            f"typing_extensions from {old_file} lacks {tuple(n for n in REQUIRED if not hasattr(loaded, n))}"
            + (" (already imported)" if was_loaded else "")
            if loaded is not None
            else "no typing_extensions importable"
        )
        + f"; using the bundled 4.13.2 ({VENDORED})",
    )
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(f"[chrombpnet_k1] typing_extensions was {TE_GUARD['action']}: {TE_GUARD['detail']}", flush=True)
    return TE_GUARD
