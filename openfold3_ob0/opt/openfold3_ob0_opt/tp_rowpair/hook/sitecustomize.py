# Import hook that installs tensor-parallel patches in each rank of a multi-GPU run.
import importlib.abc as _abc
import importlib.util as _util
import os as _os
import sys as _sys

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PKG_PARENT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_HERE)))
if _PKG_PARENT not in _sys.path:
    _sys.path.insert(1, _PKG_PARENT)
_TARGET = "openfold3.projects.of3_all_atom.runner"
# Template featurizer module, patched separately because DataLoader workers import it but not the runner.
_DATA_TARGET = "openfold3.core.data.pipelines.featurization.template"


def _log(m):
    _sys.stderr.write(f"[tp_rowpair hook r{_os.environ.get('OF3TP_RANK', '-')}] {m}\n")
    _sys.stderr.flush()


if _os.environ.get("OF3_DETERMINISTIC") in ("1", "warn"):
    _os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch as _torch

        _torch.use_deterministic_algorithms(True, warn_only=(_os.environ.get("OF3_DETERMINISTIC") == "warn"))
        _log("deterministic algorithms ON")
    except Exception as _e:  # noqa: BLE001
        _log(f"deterministic setup failed: {_e!r}")


def _world() -> int:
    try:
        return int((_os.environ.get("OF3TP_WORLD") or "1").strip())
    except ValueError:
        return 1


def _install_data_patches():
    from openfold3_ob0_opt.tp_rowpair import data as _data

    if _data.install(loaded_only=True):
        _log(f"data patches installed in pid {_os.getpid()} (lazy template pair features)")


class _TPFinder(_abc.MetaPathFinder):
    """Run the install functions once, right after each target module finishes importing."""

    _targets = (_TARGET, _DATA_TARGET)

    def __init__(self):
        self.done = set()

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self._targets or fullname in self.done:
            return None
        _sys.meta_path.remove(self)
        try:
            spec = _util.find_spec(fullname)
        finally:
            _sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        finder = self

        class _Loader(_abc.Loader):
            def create_module(self, spec_):
                return loader.create_module(spec_) if hasattr(loader, "create_module") else None

            def exec_module(self, module):
                loader.exec_module(module)
                if fullname in finder.done:
                    return
                finder.done.add(fullname)
                if fullname == _DATA_TARGET:
                    _install_data_patches()
                else:
                    import openfold3_ob0_opt.tp_rowpair as _tp

                    names = _tp.install()
                    _log(f"installed {len(names)} patches: {', '.join(names)}")

        spec.loader = _Loader()
        return spec


if _world() > 1 and (_os.environ.get("OF3TP_RANK") or "").strip():
    _sys.meta_path.insert(0, _TPFinder())
    _log(
        f"armed: world={_world()} rank={_os.environ.get('OF3TP_RANK')} pid={_os.getpid()} (installs on import of "
        f"{_TARGET}; data patches on import of {_DATA_TARGET})"
    )

# Chain-load the next sitecustomize.py after this one. Scanning from the start of sys.path would
# recurse into earlier hooks.
_me = _os.path.abspath(__file__)
_cands = []
for _d in list(_sys.path):
    _c = _os.path.abspath(_os.path.join(_d or ".", "sitecustomize.py"))
    if _c not in _cands:
        _cands.append(_c)
for _cand in _cands[_cands.index(_me) + 1 :] if _me in _cands else _cands:
    if _os.path.isfile(_cand) and _cand != _me:
        _spec = _util.spec_from_file_location("sitecustomize_chained_" + str(abs(hash(_cand))), _cand)
        if _spec is not None and _spec.loader is not None:
            _mod = _util.module_from_spec(_spec)
            try:
                _spec.loader.exec_module(_mod)
            except Exception as _e:  # noqa: BLE001
                _log(f"failed to load chained sitecustomize {_cand}: {_e!r}")
                raise
        break
