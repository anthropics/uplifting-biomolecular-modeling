# Import hook that installs tensor parallelism in OpenFold3 rank processes when OF3TP_WORLD > 1.
import importlib.abc as _abc
import importlib.util as _util
import os as _os
import sys as _sys

_HERE = _os.path.dirname(_os.path.abspath(__file__))
# Lets `import openfold3_opt` work without installing.
_PKG_PARENT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_HERE)))
if _PKG_PARENT not in _sys.path:
    _sys.path.insert(1, _PKG_PARENT)
_TARGET = "openfold3.projects.of3_all_atom.runner"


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


class _TPFinder(_abc.MetaPathFinder):
    """Run `openfold3_opt.tp_rowpair.install()` once, after the runner module is imported.

    env.HOOK_FINDER_CLASSES refers to this class by name.
    """

    _targets = (_TARGET,)
    done = False

    def find_spec(self, fullname, path=None, target=None):
        if fullname != _TARGET or self.done:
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
                if not finder.done:
                    finder.done = True
                    import openfold3_opt.tp_rowpair as _tp

                    names = _tp.install()
                    _log(f"installed {len(names)} patches: {', '.join(names)}")

        spec.loader = _Loader()
        return spec


if _world() > 1 and (_os.environ.get("OF3TP_RANK") or "").strip():
    _sys.meta_path.insert(0, _TPFinder())
    _log(f"armed: world={_world()} rank={_os.environ.get('OF3TP_RANK')} (installs on import of {_TARGET})")

# Chain-load the next sitecustomize.py after this one on sys.path. Scanning from the start would
# re-execute earlier hooks and recurse.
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
