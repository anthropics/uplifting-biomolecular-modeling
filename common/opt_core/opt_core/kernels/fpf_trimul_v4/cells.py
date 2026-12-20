"""Select and cache TriMul kernel launch configurations per GPU.

Sources, in order: the FPF_TRIMUL_V4_CFG environment variable, this package's or a kit's config
table, then safe settings.
"""

import os, sys, json, torch

# Absolute import, since this package is also loaded under another top-level name.
from opt_core.kernels import safe_settings as SAFE
from . import kernels as K
from . import table as T

TABLE_PATH = T.CORE_TABLE_PATH
_CFG_OVERRIDE = os.environ.get(T.CFG_ENV)  # JSON override: {"k1": {...}, "k3": {...}}.
KIT_TABLE_PATH = os.environ.get(T.KIT_TABLE_ENV) or None
_CELL_CACHE = {}
INFO = {}
_OFF = {"why": None}
SAFE_LEVER = "pair_fused:trimul"


def _log(msg):
    sys.stderr.write("[fpf_trimul_v4] %s\n" % msg)
    sys.stderr.flush()


def cells_sha():
    import hashlib

    try:
        with open(TABLE_PATH, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:16]
    except OSError:
        return "missing"


def triton_mm():
    try:
        import triton

        v = triton.__version__.split("+")[0].split(".")
        return "%s.%s" % (v[0], v[1])
    except Exception:
        return "?"


def has_desc() -> bool:
    """Return whether Triton supports the tensor-descriptor kernels."""
    try:
        import triton
    except ImportError:
        return False
    return bool(K.HAS_DESC and hasattr(triton, "set_allocator"))


def _net():
    from .generic import TrimulUnsupported

    return SAFE.SafeNet(SAFE_LEVER, refused=lambda msg: TrimulUnsupported("refused", msg))


class _LazyNet:
    _n = None

    def __getattr__(self, k):
        if _LazyNet._n is None:
            _LazyNet._n = _net()
        return getattr(_LazyNet._n, k)


NET = _LazyNet()


def safe_cfg(cc):
    srow = SAFE.safe_row(SAFE_LEVER, cc)
    if srow is None:
        return None
    return {"k1": dict(srow["settings"]["k1"]), "k3": dict(srow["settings"]["k3"]), "overrides": {}}


def lever_off(why):
    """Disable the kernel for the rest of the process."""
    if _OFF["why"] is None:
        _OFF["why"] = str(why)
        _log("cell=none: %s. This optimization is disabled for the rest of this process (cannot_run)." % why)
    for key in list(_CELL_CACHE):
        _CELL_CACHE[key] = None
        if key in INFO:
            INFO[key] = dict(INFO[key], cfg=None, source="none: %s" % _OFF["why"], key=None, kind=None, served_by=None)


def off_word():
    return None if _OFF["why"] is None else "none:%s" % _OFF["why"].split(":")[0].split(" ")[0]


def _key(device) -> str:
    """Return the cache key for a device without initializing CUDA."""
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device() if torch.cuda.is_initialized() else 0)
    return str(d)


def _device_name(device) -> str:
    try:
        return torch.cuda.get_device_name(device)
    except (RuntimeError, AssertionError):
        return "?"


def _kit_table():
    if not KIT_TABLE_PATH:
        return None, ""
    try:
        return T.load_table(KIT_TABLE_PATH), ""
    except (OSError, ValueError) as e:
        return None, "; kit table %s could not be read (%s: %s), using the package table only" % (
            KIT_TABLE_PATH,
            type(e).__name__,
            str(e)[:80],
        )


def cell_for(device):
    """Return the launch config for `device`, or None if nothing applies."""
    key = _key(device)
    if key in _CELL_CACHE:
        return _CELL_CACHE[key]
    cc, tmm = "%d.%d" % torch.cuda.get_device_capability(device), triton_mm()
    row_key = kind = served_by = kit_row = None
    if _OFF["why"] is not None:
        cfg, why = None, "none: %s" % _OFF["why"]
    elif _CFG_OVERRIDE:
        cfg, why, served_by = json.loads(_CFG_OVERRIDE), "%s override (for development only)" % T.CFG_ENV, "engineering"
    else:
        kit_table, kit_note = _kit_table()
        sel = T.select(T.load_table(TABLE_PATH), cc, tmm, kit_table=kit_table, has_desc=has_desc())
        kit_row = sel.kit_row
        skipped = ("; skipped: " + "; ".join(sel.skipped)) if sel.skipped else ""
        if kit_table is not None:
            kit_note = "; kit table %s: %s" % (
                os.path.basename(os.path.dirname(KIT_TABLE_PATH)) + "/" + os.path.basename(KIT_TABLE_PATH),
                ("verified entry %s" % kit_row) if kit_row else "no entry for this GPU (not verified by this kit)",
            )
        if sel.cfg is not None:
            cfg, row_key, kind, served_by = sel.cfg, sel.key, sel.kind, sel.source
            note = (
                ""
                if kind == "exact"
                else "; no entry for triton %s on cc %s, using the entry for any triton version" % (tmm, cc)
            )
            why = "table.json[%s] (%s match, source=%s, status=%s%s%s)%s" % (
                row_key,
                kind,
                sel.source,
                (sel.status or "").split(" (")[0].split(":")[0][:40],
                note,
                kit_note,
                skipped,
            )
        else:
            cfg = safe_cfg(cc)
            if cfg is not None:
                row_key, kind, served_by = "safe", "safe", "safe"
                srow = SAFE.safe_row(SAFE_LEVER, cc) or {}
                why = (
                    "safe settings (opt_core.kernels.safe_settings SAFE_ROWS[%s], status=%s, no "
                    "table.json entry for cc %s%s)%s" % (SAFE_LEVER, srow.get("status", "?"), cc, kit_note, skipped)
                )
                NET.engage("no_cell:%s|%s" % (cc, tmm), SAFE.where_word(cc, tmm))
            else:
                why = (
                    "no table.json entry and no safe settings for cc %s (triton %s), this GPU is "
                    "not supported (no-cell)%s%s" % (cc, tmm, kit_note, skipped)
                )
    INFO[key] = {
        "device": _device_name(device),
        "cc": cc,
        "triton": tmm,
        "cfg": cfg,
        "source": why,
        "key": row_key,
        "kind": kind,
        "served_by": served_by,
        "kit_table": KIT_TABLE_PATH,
        "kit_row": kit_row,
        "cells_sha": cells_sha(),
    }
    _CELL_CACHE[key] = cfg
    if (
        not cfg
        or served_by in ("safe", "engineering")
        or (kit_note and not kit_row)
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        _log(
            "kernel configuration for %s: %s. Result: %s"
            % (
                key,
                why,
                ("using %s%s" % (json.dumps({"k1": cfg["k1"], "k3": cfg["k3"]}), _desc_gate_word(cfg)))
                if cfg
                else "Falling back to the original TriMul for all calls",
            )
        )
    return cfg


def _desc_gate_word(cfg) -> str:
    from . import kdesc as KD

    return (
        " desc_gate=Np>=%d" % KD.N_MIN_DESC
        if T.needs_desc(cfg)
        and any(
            dict(v).get("impl") == "tma2" or (k.startswith("k3") and dict(v).get("impl") == "tma")
            for k, v in [("k1", cfg.get("k1") or {}), ("k3", cfg.get("k3") or {})]
            + list((cfg.get("overrides") or {}).items())
        )
        else ""
    )


def cell_word(device) -> str:
    if _OFF["why"] is not None:
        return "cell=" + off_word()
    info = INFO.get(_key(device))
    if info is None:
        return "cell=?"
    if info.get("served_by") == "safe":
        reason = NET.state.get("reason") or ""
        return (
            "cell=safe(uncertified %s|%s)" % (info.get("cc"), info.get("triton"))
            if reason.startswith("no_cell:")
            else "cell=safe(%s)" % reason
        )
    if info.get("cfg") is None:
        return "cell=no-cell"
    by = info.get("served_by") or "core"
    return "cell=%s%s" % (info.get("key"), "" if by == "core" else ":" + by)


def run(build, cfg, device):
    """Call `build(cfg)`, retrying with safe settings if the build fails.

    Raises TrimulUnsupported if safe settings are missing or fail to build.
    """
    from .generic import TrimulUnsupported

    key = _key(device)
    cc = (INFO.get(key) or {}).get("cc") or "%d.%d" % torch.cuda.get_device_capability(device)
    provider = lambda: (safe_cfg(cc) or _no_safe(cc))
    try:
        out = NET.run(build, cfg, provider, where=SAFE.where_word(cc, triton_mm()), explicit=bool(_CFG_OVERRIDE))
    except TrimulUnsupported as e:
        if e.reason != "refused":
            raise
        cause = e.__cause__
        lever_off(
            "%s (the safe configuration also failed to build after %s)"
            % (type(cause).__name__ if cause is not None else "BuildFailed", NET.state.get("reason"))
        )
        raise TrimulUnsupported("none", str(e)) from e
    except _NoSafe as e:
        lever_off("%s (no safe settings for cc %s)" % (NET.state.get("reason") or "build_failed", cc))
        raise TrimulUnsupported("none", str(e)) from e
    # If the build switched to safe settings, cache them for this device.
    if NET.on and (INFO.get(key) or {}).get("served_by") not in (None, "safe"):
        scfg = safe_cfg(cc)
        _CELL_CACHE[key] = scfg
        INFO[key] = dict(
            INFO[key],
            cfg=scfg,
            key="safe",
            kind="safe",
            served_by="safe",
            source="safe settings (%s)" % NET.state.get("reason"),
        )
    return out


class _NoSafe(LookupError):
    pass


def _no_safe(cc):
    raise _NoSafe("%s: no safe settings for cc %s" % (SAFE_LEVER, cc))
