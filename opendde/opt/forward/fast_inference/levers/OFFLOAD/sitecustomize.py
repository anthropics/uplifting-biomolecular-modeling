# Installs the offload patches when ODDE_OFFLOAD is set, then runs the next sitecustomize.py on sys.path.
from opt_core.oom import is_oom
import os, sys, importlib, importlib.util

# Every sitecustomize.py in this kit shares the sys._odde_shim_chain re-entry guard, so keep its name and layout.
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
    """Run the next sitecustomize.py on sys.path after this one."""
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
        if os.environ.get("ODDE_OFFLOAD"):
            try:
                import importlib

                if importlib.util.find_spec("opendde") is not None:
                    import odde_offload
                    import opendde.model.opendde  # noqa

                    odde_offload.install()
            except Exception as e:
                if is_oom(e):
                    raise
                print(f"[odde_offload] sitecustomize: install failed: {e!r}", file=sys.stderr, flush=True)
                if os.environ.get("ODDE_OFFLOAD_STRICT", "1") != "0":
                    print(f"[odde_offload] NOT ACTIVE: failed to enable ODDE_OFFLOAD={os.environ.get('ODDE_OFFLOAD')!r} ({e}), exiting. Set ODDE_OFFLOAD_STRICT=0 to continue without offloading.", file=sys.stderr, flush=True)
                    os._exit(3)  # Use os._exit so that exit status 3 survives site startup.
        _chain_next("odde_offload")
finally:
    if _root:
        _state["live"] = False
