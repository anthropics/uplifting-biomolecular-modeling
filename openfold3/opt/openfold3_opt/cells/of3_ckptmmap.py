"""Load OpenFold3 checkpoints with torch.load(mmap=True) instead of copying them.

Wraps `openfold3.core.utils.checkpoint_loading_utils.load_checkpoint` and rebinds it in modules that
import it directly. Tensors match a plain load. Directory checkpoints and files that cannot be
memory-mapped use upstream's loader. Upstream versions with an unrecognized source hash are
left unpatched.

Upstream's own keyword arguments are kept per pinned version.
"""

from __future__ import annotations

import atexit
import hashlib
import inspect
import os
import sys
import textwrap
import time
import zipfile
from typing import Any, Dict

CONFIGURABLE = ("PREFIX", "ENV", "M_CKPT", "REBIND", "DIGESTS")
PREFIX = "[of3-opt/ckpt_mmap]"
ENV = ""
M_CKPT = ""
REBIND = ()  # Modules that use `from ... import load_checkpoint`.
DIGESTS: Dict[str, str] = {}  # Maps `load_checkpoint` source hashes to `KWARGS` keys.
# Upstream's torch.load keyword arguments for each version.
KWARGS = {"v041": {}, "v050": {"map_location": "cpu", "weights_only": False}}
VALUES = ("1",)
MARK = "__of3opt_ckpt_mmap__"
STATE: Dict[str, Any] = {
    "installed": False,
    "state": "off",
    "reason": "",
    "variant": "",
    "loads": 0,
    "mmap": 0,
    "fallback": 0,
    "load_s": 0.0,
}
ORIG: Dict[str, Any] = {}
_ATEXIT = {"registered": False}


def configure(**kw) -> None:
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise TypeError(f"configure: unknown setting {k}")
        globals()[k] = v


def _log(msg: str) -> None:
    try:
        sys.stderr.write(f"{PREFIX} {msg}\n")
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r}: expected one of {VALUES} or unset")
    return True


def serving() -> bool:
    return bool(STATE["installed"] and STATE["state"] == "on")


def census_line() -> str:
    return (
        f"{PREFIX} LEVER name=ckpt_mmap "
        f"state={STATE['state']}{(' reason=' + STATE['reason']) if STATE['reason'] else ''} loads={STATE['loads']} "
        f"mmap={STATE['mmap']} fallback={STATE['fallback']} load_s={STATE['load_s']:.2f}"
    )


def digest(fn) -> str:
    if hasattr(fn, "__wrapped__"):  # inspect.getsource would read the wrapped function instead.
        return "wrapped"
    return hashlib.sha256(textwrap.dedent(inspect.getsource(fn)).encode("utf-8")).hexdigest()[:16]


def make_load_checkpoint(orig, variant: str, torch=None):
    kwargs = dict(KWARGS[variant])

    def load_checkpoint(ckpt_path):
        from pathlib import Path

        nonlocal torch
        STATE["loads"] += 1
        t = time.perf_counter()
        try:
            p = Path(ckpt_path)
            if p.is_file():
                if torch is None:
                    import torch as _torch

                    torch = _torch
                try:
                    with zipfile.ZipFile(p) as archive:  # Check that the file is suitable for memory mapping.
                        for member in archive.infolist():
                            archive.open(member).close()
                            if member.compress_type:
                                raise NotImplementedError("a compressed member")
                    r = torch.load(p, mmap=True, **kwargs)
                    STATE["mmap"] += 1
                    return r
                except Exception as e:  # noqa: BLE001  # Fall back to upstream's loader, e.g. for legacy-format files.
                    STATE["fallback"] += 1
                    _log(
                        f"{p.name}: memory-mapped load failed ({type(e).__name__}), falling back "
                        "to the original torch.load"
                    )
            return orig(ckpt_path)
        finally:
            STATE["load_s"] += time.perf_counter() - t

    load_checkpoint.__wrapped__ = orig
    load_checkpoint.__doc__ = orig.__doc__
    setattr(load_checkpoint, MARK, True)
    return load_checkpoint


def patch_module(mod) -> None:
    fn = getattr(mod, "load_checkpoint", None)
    if fn is None or getattr(fn, MARK, False):
        return
    d = digest(fn)
    variant = DIGESTS.get(d)
    if variant is None:
        STATE.update(state="refused", reason=f"digest:load_checkpoint={d}")
        _log(
            f"{mod.__name__}.load_checkpoint does not match a supported version (sha256[:16] {d}, expected one of "
            f"{sorted(DIGESTS)}). Falling back to the original checkpoint loading."
        )
        return
    new = make_load_checkpoint(fn, variant)
    ORIG[mod.__name__] = fn
    mod.load_checkpoint = new
    for m2 in REBIND:
        mm = sys.modules.get(m2)
        if mm is not None and getattr(mm, "load_checkpoint", None) is fn:
            mm.load_checkpoint = new
    STATE.update(state="on", reason="", variant=variant)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(f"installed: {mod.__name__}.load_checkpoint uses torch.load(mmap=True) ({variant} arguments)")


class _CkptMmapFinder:
    """Import hook that patches `load_checkpoint` and rebinds it in `REBIND` modules."""

    def __init__(self):
        self._busy = set()

    def find_spec(self, fullname, path=None, target=None):
        if (fullname != M_CKPT and fullname not in REBIND) or fullname in self._busy:
            return None
        self._busy.add(fullname)
        try:
            spec = None
            for finder in sys.meta_path:
                if finder is self or type(finder).__name__ == type(self).__name__:
                    continue
                try:
                    spec = finder.find_spec(fullname, path, target)
                except Exception:  # noqa: BLE001
                    spec = None
                if spec is not None:
                    break
        finally:
            self._busy.discard(fullname)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        orig_exec = spec.loader.exec_module

        def exec_module(module, _orig=orig_exec, _name=fullname):
            _orig(module)
            try:
                if _name == M_CKPT:
                    patch_module(module)
                else:
                    src = sys.modules.get(M_CKPT)
                    if (
                        src is not None
                        and ORIG.get(M_CKPT) is not None
                        and getattr(module, "load_checkpoint", None) is ORIG[M_CKPT]
                    ):
                        module.load_checkpoint = src.load_checkpoint
            except Exception as e:  # noqa: BLE001
                STATE.update(state="refused", reason=f"patch_error:{type(e).__name__}")
                _log(
                    f"Failed to patch {_name} ({type(e).__name__}: {e}). Falling back to the "
                    "original checkpoint loading."
                )

        spec.loader.exec_module = exec_module
        return spec


FINDER = _CkptMmapFinder()


def install(environ=None) -> dict:
    environ = os.environ if environ is None else environ
    if STATE["installed"]:
        return STATE
    try:
        if not requested(environ):
            return STATE
        if not M_CKPT:
            raise RuntimeError(f"{PREFIX} is not configured: the kit must call configure(M_CKPT=) before install")
    except ValueError as e:
        STATE.update(installed=True, state="refused", reason="bad_word:" + str(e).split("=", 1)[0])
        _log(f"{e}. Falling back to the original checkpoint loading.")
        if not _ATEXIT["registered"]:
            atexit.register(lambda: sys.stderr.write(census_line() + "\n"))
            _ATEXIT["registered"] = True
        return STATE
    STATE.update(installed=True, state="armed", reason="")
    mod = sys.modules.get(M_CKPT)
    if mod is not None:
        patch_module(mod)
        for m2 in REBIND:
            mm = sys.modules.get(m2)
            if mm is not None and getattr(mm, "load_checkpoint", None) is ORIG.get(M_CKPT):
                mm.load_checkpoint = mod.load_checkpoint
    if any(n not in sys.modules for n in (M_CKPT,) + tuple(REBIND)):
        sys.meta_path[:] = [f for f in sys.meta_path if f is FINDER or type(f).__name__ != type(FINDER).__name__]
        if FINDER not in sys.meta_path:
            sys.meta_path.insert(0, FINDER)
    if not _ATEXIT["registered"]:
        from opt_core.report import print_status

        atexit.register(lambda: print_status(census_line()))
        _ATEXIT["registered"] = True
    return STATE


def uninstall() -> None:
    try:
        sys.meta_path.remove(FINDER)
    except ValueError:
        pass
    for mname, orig in list(ORIG.items()):
        mod = sys.modules.get(mname)
        if mod is not None:
            cur = getattr(mod, "load_checkpoint", None)
            mod.load_checkpoint = orig
            for m2 in REBIND:
                mm = sys.modules.get(m2)
                if mm is not None and getattr(mm, "load_checkpoint", None) is cur:
                    mm.load_checkpoint = orig
    ORIG.clear()
    STATE.update(installed=False, state="off", reason="", variant="", loads=0, mmap=0, fallback=0, load_s=0.0)
