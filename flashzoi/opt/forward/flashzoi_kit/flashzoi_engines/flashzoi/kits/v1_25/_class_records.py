"""Match a GPU to a known class by compute capability or name."""

MEMORY_TOL_MIB = 2048  # Memory difference above which `memory_note` reports a mismatch.


def _cc_tuple(cc):
    try:
        return tuple(int(x) for x in (cc.split(".") if isinstance(cc, str) else cc))
    except (TypeError, ValueError, AttributeError):
        return None


def class_serves(entry: dict, cc=None, memory_mib=None) -> bool:
    """Return True if the entry's `sm` matches `cc`, deliberately ignoring `memory_mib`."""
    sm = tuple(int(x) for x in ((entry or {}).get("sm") or ()))
    return cc is not None and bool(sm) and _cc_tuple(cc) == sm


def class_row(rows, cc=None, memory_mib=None):
    """Return the first row matching `cc`, preferring one with similar memory."""
    of_cc = [r for r in (rows or ()) if class_serves(r, cc, memory_mib)]
    near = [
        r
        for r in of_cc
        if memory_note(r, memory_mib) is None and r.get("memory_mib") is not None and memory_mib is not None
    ]
    return (near or of_cc or [None])[0]


def memory_note(entry: dict, memory_mib=None):
    mm = (entry or {}).get("memory_mib")
    if mm is None or memory_mib is None or abs(int(memory_mib) - int(mm)) <= MEMORY_TOL_MIB:
        return None
    return (
        f"this GPU has {int(memory_mib)} MiB, and the tested {entry.get('class') or list(entry.get('sm') or [])} has "
        f"{int(mm)} MiB (the same optimizations apply)"
    )


def record_serves(rec: dict, device_name: str, cc=None, memory_mib=None) -> bool:
    if not isinstance(rec, dict):
        return False
    if class_serves(rec, cc, memory_mib):
        return True
    return device_name in (rec.get("device_names") or ())


def pinned_serves(PINS: dict, device_name: str, cc=None, memory_mib=None) -> bool:
    return any(class_serves(c, cc, memory_mib) for c in (PINS.get("device_classes") or ())) or device_name in (
        PINS.get("device_names") or ()
    )
