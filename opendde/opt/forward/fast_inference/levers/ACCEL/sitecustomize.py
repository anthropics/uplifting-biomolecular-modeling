# Start-up script that enables the `odde_served_levers` hook when ODDE_SERVED_LEVERS=1.
# Put this directory first on PYTHONPATH.
from opt_core.oom import is_oom
import os, sys, importlib.util

# Track which sitecustomize.py files have run, so each runs only once.
_me = os.path.realpath(__file__)
_state = getattr(sys, "_odde_shim_chain", None)
_root = not (isinstance(_state, dict) and _state.get("live"))
if _root:
    _state = sys._odde_shim_chain = {"live": True, "ran": []}
_first = _me not in _state["ran"]
if _first:
    _state["ran"].append(_me)


def _replaced_by_served_levers(f):
    if os.environ.get("ODDE_SERVED_LEVERS", "0") in ("", "0"):
        return False
    return os.path.isdir(os.path.join(os.path.dirname(f), "odde_arm_t"))


def _chain_next(tag):
    """Run the next sitecustomize.py on sys.path."""
    entries = []
    for p in sys.path:
        try:
            entries.append(os.path.realpath(os.path.join(p or os.getcwd(), "sitecustomize.py")))
        except OSError:
            entries.append("")
    idx = entries.index(_me) if _me in entries else -1
    for rf in entries[idx + 1 :]:
        if not rf or rf == _me or rf in _state["ran"] or not os.path.isfile(rf) or _replaced_by_served_levers(rf):
            continue
        spec = importlib.util.spec_from_file_location("sitecustomize_chained_by_" + tag, rf)
        try:
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            print(f"[{tag}] chained sitecustomize {rf} failed: {e!r}", file=sys.stderr)
        if rf not in _state["ran"]:
            _state["ran"].append(rf)
        return


try:
    if _first:
        _chain_next("odde_served_levers")
        if os.environ.get("ODDE_SERVED_LEVERS", "0") not in ("", "0"):
            try:
                import odde_served_levers

                odde_served_levers.arm_hook()
            except Exception as e:  # noqa: BLE001
                if is_oom(e):
                    raise
                print(
                    "[odde_served_levers] failed to enable the optimizations, falling back to "
                    f"the original code: {e!r}",
                    file=sys.stderr,
                )
finally:
    if _root:
        _state["live"] = False
