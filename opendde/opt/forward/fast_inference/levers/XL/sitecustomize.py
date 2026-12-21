# Site hook that installs the XL optimizations after `opendde.model.opendde` is imported, if ODDE_XL is set.
from opt_core.oom import is_oom
import os, sys, importlib, importlib.abc, importlib.util

_WANT_XL = os.environ.get("ODDE_XL", "").strip() not in ("", "0", "off")
_TARGET = "opendde.model.opendde"


class _Hook(importlib.abc.MetaPathFinder):
    _busy = False

    def find_spec(self, fullname, path=None, target=None):
        if fullname != _TARGET or self._busy:
            return None
        self._busy = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._busy = False
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module, _orig=orig_exec):
            _orig(module)
            try:
                if _WANT_XL:
                    import odde_xl

                    odde_xl.install()
            except Exception as e:
                print(f"[odde_xl sitecustomize] INSTALL FAILED: {e!r}", file=sys.stderr, flush=True)
                if os.environ.get("ODDE_XL_STRICT", "1") == "1":
                    raise

        spec.loader.exec_module = exec_module
        return spec


# Run this file once, then chain to the next sitecustomize.py on sys.path.
# Keep this block identical in every sitecustomize.py of this kit.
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
        if _WANT_XL:
            sys.meta_path.insert(0, _Hook())
        _chain_next("odde_xl sitecustomize")
finally:
    if _root:
        _state["live"] = False
