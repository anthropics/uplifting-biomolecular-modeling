# Enable the trunk optimizations when ODDE_ARM_U or ODDE_ARM_Z is set.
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
        _chain_next("odde_arm_t")
        if any(os.environ.get(k, "0") not in ("", "0") for k in ("ODDE_ARM_U", "ODDE_ARM_Z")):
            # Install `odde_arm_t` once the pairformer module has been imported.
            import importlib.abc

            class _Hook(importlib.abc.MetaPathFinder):
                _busy = False

                def find_spec(self, name, path=None, target=None):
                    if name != "opendde.model.modules.pairformer" or _Hook._busy:
                        return None
                    _Hook._busy = True
                    try:
                        spec = None
                        for f in sys.meta_path:
                            if f is self or not hasattr(f, "find_spec"):
                                continue
                            spec = f.find_spec(name, path, target)
                            if spec is not None:
                                break
                        if spec is None or spec.loader is None:
                            return spec
                        _orig_exec = spec.loader.exec_module

                        def exec_module(module, _orig_exec=_orig_exec):
                            _orig_exec(module)
                            try:
                                sys.meta_path.remove(self)
                            except ValueError:
                                pass
                            try:
                                import odde_arm_t

                                odde_arm_t.install_from_env()
                            except Exception as e:  # noqa: BLE001
                                if is_oom(e):
                                    raise
                                print(
                                    "[odde_arm_t] Failed to enable the trunk optimizations, falling back to "
                                    f"the original code: {e!r}",
                                    file=sys.stderr,
                                )

                        spec.loader.exec_module = exec_module
                        return spec
                    finally:
                        _Hook._busy = False

            if "opendde.model.modules.pairformer" in sys.modules:
                import odde_arm_t

                odde_arm_t.install_from_env()
            else:
                sys.meta_path.insert(0, _Hook())
finally:
    if _root:
        _state["live"] = False
