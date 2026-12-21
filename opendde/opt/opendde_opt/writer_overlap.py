"""Overlap OpenDDE's output writing with inference of the next item.

DataDumper.dump copies predictions to host memory and runs upstream's own dump on a background
thread, so output files are unchanged. InferenceRunner.close drains pending writes. Failed writes go
to upstream's error file, as in inference.py:1826-1844, and are raised at close.
"""

from __future__ import annotations

import functools
import os
import sys
import threading
import time

RUNNER_MODULE = "runner.inference"
DUMPER_MODULE = "runner.dumper"
DUMP_ATTR = ("DataDumper", "dump")
CLOSE_ATTR = ("InferenceRunner", "close")
ERROR_REPORT = "_append_error_report"
DUMP_PARAMS = ("group_name", "pdb_id", "seed", "pred_dict", "atom_array", "entity_poly_type")
MAX_PENDING = 2  # Cap on unfinished writes, to limit host memory.
MODE = "thread"
MARK = "_opendde_opt_writer_overlap"
STATS = {
    "installed": False, "armed": False, "items": 0, "submitted": 0, "written": 0, "failed": 0, "sync": 0, "d2h_s": 0.0,
    "submit_s": 0.0, "write_s": 0.0, "queued_s": 0.0, "drain_s": 0.0, "drains": 0, "bytes": 0, "leaves": 0, "aside": {},
    "failures": [], "missing": [], "errors": 0,
}
_ST = {
    "orig_dump": None,
    "orig_close": None,
    "dumper_cls": None,
    "runner_cls": None,
    "writer": None,
    "raised": False,
    "module": None,
}
_OURS: list = []  # Installed wrappers, tracked by identity since functools.wraps copies the MARK attribute.
_LOCK = threading.Lock()


def _ours(fn) -> bool:
    for _ in range(16):
        if fn is None:
            return False
        if any(fn is w for w in _OURS):
            return True
        fn = getattr(fn, "__wrapped__", None)
    return False


class ActivationError(RuntimeError):
    """Raised when opt_core.host.outputs cannot be imported."""


def _emit(line: str, err: bool = False) -> None:
    if os.environ.get("RANK", "0") in ("0", ""):
        print(line, file=(sys.stderr if err else sys.stdout), flush=True)


def _prefix() -> str:
    try:
        from .report import PREFIX

        return PREFIX
    except Exception:  # noqa: BLE001
        return "[opendde-opt]"


def _cuda_leaves(tree) -> int:
    torch = sys.modules.get("torch")
    if torch is None:
        return 0
    n = 0
    stack = [tree]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, (list, tuple)):
            stack.extend(x)
        elif isinstance(x, torch.Tensor) and x.device.type != "cpu":
            n += 1
    return n


def host_tree(pred_dict):
    """Copy predictions to pageable host memory so the writer thread makes no CUDA calls."""
    from opt_core.host.outputs import to_host

    census = {}
    out = to_host(pred_dict, stats=census)
    return out, int(census.get("bytes") or 0), int(census.get("leaves") or 0)


def _write(item) -> None:
    orig, dumper, args, t_sub = item
    t0 = time.perf_counter()
    name, seed = args[1], args[2]
    try:
        orig(dumper, *args)
    except BaseException as e:
        with _LOCK:
            STATS["failed"] += 1
            STATS["failures"].append((str(name), seed, f"{type(e).__name__}: {e}"))
        _emit(f"{_prefix()} WRITER FAILED item={name} seed={seed} {type(e).__name__}: {e}", err=True)
        raise
    finally:
        dt = time.perf_counter() - t0
        with _LOCK:
            STATS["write_s"] += dt
            STATS["queued_s"] += max(0.0, t0 - t_sub)
    with _LOCK:
        STATS["written"] += 1
    _emit(f"{_prefix()} WRITER-DONE item={name} seed={seed} write_s={dt:.3f} queued_s={max(0.0, t0 - t_sub):.3f}")


def _writer():
    w = _ST["writer"]
    if w is None:
        from opt_core.host.outputs import AsyncWriter

        w = AsyncWriter(
            _write, workers=1, max_pending=MAX_PENDING, name="writer_overlap", copy_on_submit=False, mode=MODE
        )
        try:
            w.register_exit_tally(_prefix().strip("[]"), verbose_only=True)
        except Exception:  # noqa: BLE001
            pass
        _ST["writer"] = w
    return w


def _aside(reason: str, name) -> None:
    with _LOCK:
        STATS["sync"] += 1
        STATS["aside"][reason] = STATS["aside"].get(reason, 0) + 1
    _emit(f"{_prefix()} WRITER item={name} written synchronously by the original code: aside={reason}")


def _wrap_dump(orig):
    @functools.wraps(orig)
    def dump(self, *args, **kwargs):
        """Copy outputs to host and queue upstream's dump on the writer thread."""
        with _LOCK:
            STATS["items"] += 1
        rest = DUMP_PARAMS[len(args) :] if len(args) <= len(DUMP_PARAMS) else None
        if rest is None or set(kwargs) != set(rest):  # Unknown signature: run upstream's dump synchronously.
            _aside("signature", kwargs.get("pdb_id", args[1] if len(args) > 1 else "?"))
            return orig(self, *args, **kwargs)
        args = tuple(args) + tuple(kwargs[k] for k in rest)
        group_name, name, seed, pred_dict, atom_array, entity_poly_type = args
        t0 = time.perf_counter()
        try:
            host_pred, nbytes, leaves = host_tree(pred_dict)
            aa = atom_array.copy() if hasattr(atom_array, "copy") else atom_array
            ept = dict(entity_poly_type) if entity_poly_type is not None else entity_poly_type
        except Exception as e:  # noqa: BLE001
            _aside(f"host_copy:{type(e).__name__}", name)
            return orig(self, *args)
        if _cuda_leaves(host_pred):  # The writer thread must not touch CUDA tensors.
            _aside("cuda_leaf", name)
            return orig(self, *args)
        t1 = time.perf_counter()
        w = _writer()
        w.submit((orig, self, (group_name, name, seed, host_pred, aa, ept), t1))
        t2 = time.perf_counter()
        with _LOCK:
            STATS["submitted"] += 1
            STATS["d2h_s"] += t1 - t0
            STATS["submit_s"] += t2 - t1
            STATS["bytes"] += nbytes
            STATS["leaves"] += leaves
        _emit(
            f"{_prefix()} WRITER item={name} seed={seed} d2h_s={t1 - t0:.3f} submit_s={t2 - t1:.3f} "
            f"host_mib={nbytes / 2**20:.1f} leaves={leaves} pending={w.pending()}"
        )
        return None

    setattr(dump, MARK, True)
    _OURS.append(dump)
    return dump


def drain(where: str = "drain") -> list:
    """Wait for all pending writes and return the failures so far."""
    w = _ST["writer"]
    if w is None:
        return list(STATS["failures"])
    t0 = time.perf_counter()
    try:
        w.drain()
    except RuntimeError:  # Write failures are raised later by the close wrapper.
        pass
    except Exception:  # noqa: BLE001
        with _LOCK:
            STATS["errors"] += 1
    dt = time.perf_counter() - t0
    with _LOCK:
        STATS["drain_s"] += dt
        STATS["drains"] += 1
        t = (STATS["submitted"], STATS["written"], STATS["failed"])
    _emit(f"{_prefix()} WRITER DRAIN at={where} waited_s={dt:.3f} submitted={t[0]} written={t[1]} failed={t[2]}")
    return list(STATS["failures"])


def _report_failures(runner, fails: list) -> None:
    """Report failed writes in upstream's error files, as in inference.py:1836-1841."""
    mod = _ST["module"] or sys.modules.get(RUNNER_MODULE)
    rep = getattr(mod, ERROR_REPORT, None) if mod is not None else None
    err_dir = getattr(runner, "error_dir", None)
    if rep is None or not err_dir:
        return
    for name, seed, msg in fails:
        try:
            rep(err_dir, f"{name}.txt", f"[writer_overlap] output stage failed for {name} [seed:{seed}]: {msg}")
        except Exception:  # noqa: BLE001
            pass


def _wrap_close(orig):
    @functools.wraps(orig)
    def close(self, *args, **kwargs):
        """Drain pending writes before upstream's close, then raise if any failed."""
        fails = drain("close")
        try:
            return orig(self, *args, **kwargs)
        finally:
            if fails and not _ST["raised"]:
                _ST["raised"] = True
                _report_failures(self, fails)
                raise RuntimeError(
                    f"{len(fails)} inference sample(s) failed at the output stage (writer_overlap). "
                    f"First error:\n{fails[0][0]} [seed:{fails[0][1]}]: {fails[0][2]}"
                )

    setattr(close, MARK, True)
    _OURS.append(close)
    return close


def _bind(module) -> None:
    """Wrap upstream's DataDumper.dump and InferenceRunner.close."""
    _ST["module"] = module
    dm = sys.modules.get(DUMPER_MODULE)
    if dm is None:
        return
    cls = getattr(dm, DUMP_ATTR[0], None)
    fn = getattr(cls, DUMP_ATTR[1], None) if cls is not None else None
    if fn is None:
        if f"{DUMPER_MODULE}.{'.'.join(DUMP_ATTR)}" not in STATS["missing"]:
            STATS["missing"].append(f"{DUMPER_MODULE}.{'.'.join(DUMP_ATTR)}")
        return
    if not _ours(fn):
        _ST["orig_dump"], _ST["dumper_cls"] = fn, cls
        setattr(cls, DUMP_ATTR[1], _wrap_dump(fn))
    rcls = getattr(module, CLOSE_ATTR[0], None)
    cfn = getattr(rcls, CLOSE_ATTR[1], None) if rcls is not None else None
    if cfn is None:
        if f"{RUNNER_MODULE}.{'.'.join(CLOSE_ATTR)}" not in STATS["missing"]:
            # If InferenceRunner.close is missing, opt_core's exit handler drains the writer.
            STATS["missing"].append(f"{RUNNER_MODULE}.{'.'.join(CLOSE_ATTR)}")
    elif not _ours(cfn):
        _ST["orig_close"], _ST["runner_cls"] = cfn, rcls
        setattr(rcls, CLOSE_ATTR[1], _wrap_close(cfn))
    STATS["installed"] = True


def install() -> str:
    if STATS["installed"]:
        return "installed"
    try:
        import opt_core.host.outputs  # noqa: F401
    except Exception as e:  # noqa: BLE001
        raise ActivationError(f"writer_overlap: opt_core.host.outputs is not importable ({e!r})") from None
    from . import phase

    STATS["armed"] = True
    return phase.on_runner_module(_bind)


def uninstall() -> None:
    w = _ST["writer"]
    if w is not None:
        try:
            w.close()
        except Exception:  # noqa: BLE001
            pass
        _ST["writer"] = None
    if _ST["dumper_cls"] is not None and _ST["orig_dump"] is not None:
        if _ours(getattr(_ST["dumper_cls"], DUMP_ATTR[1], None)):
            setattr(_ST["dumper_cls"], DUMP_ATTR[1], _ST["orig_dump"])
    if _ST["runner_cls"] is not None and _ST["orig_close"] is not None:
        if _ours(getattr(_ST["runner_cls"], CLOSE_ATTR[1], None)):
            setattr(_ST["runner_cls"], CLOSE_ATTR[1], _ST["orig_close"])
    _OURS.clear()
    try:
        from . import phase

        if _bind in phase._SUBSCRIBERS:
            phase._SUBSCRIBERS.remove(_bind)
    except Exception:  # noqa: BLE001
        pass
    for k in ("orig_dump", "orig_close", "dumper_cls", "runner_cls", "module"):
        _ST[k] = None
    _ST["raised"] = False
    STATS["installed"] = False
    STATS["armed"] = False


def _reset() -> None:
    _reset_json()
    uninstall()
    for k, v in list(STATS.items()):
        if isinstance(v, bool):
            STATS[k] = False
        elif isinstance(v, (int, float)):
            STATS[k] = 0 if isinstance(v, int) else 0.0
        elif isinstance(v, dict):
            v.clear()
        elif isinstance(v, list):
            v.clear()


# json_oneshot: encode JSON in one json.dumps call, with the same output as upstream.
JSON_SITE = ("runner.dumper", "save_json")
FILE_IO = "opendde.utils.file_io"
JMARK = "_opendde_opt_json_oneshot"
JSTATS = {
    "installed": False,
    "armed": False,
    "files": 0,
    "bytes": 0,
    "encode_s": 0.0,
    "write_s": 0.0,
    "indent_files": 0,
    "missing": [],
    "errors": 0,
}
_JST = {"orig": None, "module": None, "map_values_to_list": None}


def save_json_oneshot(data, output_fpath, indent=4):
    """Save JSON as in opendde/utils/file_io.py:211-218 `save_json`, encoded in one pass."""
    import json

    t0 = time.perf_counter()
    data_json = data.copy()
    data_json = _JST["map_values_to_list"](data_json)
    text = json.dumps(data_json, indent=indent) if indent is not None else json.dumps(data_json)
    t1 = time.perf_counter()
    with open(output_fpath, "w") as f:
        f.write(text)
    t2 = time.perf_counter()
    with _LOCK:
        JSTATS["files"] += 1
        JSTATS["bytes"] += len(text)
        JSTATS["encode_s"] += t1 - t0
        JSTATS["write_s"] += t2 - t1
        if indent is not None:
            JSTATS["indent_files"] += 1


setattr(save_json_oneshot, JMARK, True)


def _bind_json(module) -> None:
    _JST["module"] = module
    dm = sys.modules.get(JSON_SITE[0])
    if dm is None:
        return
    cur = getattr(dm, JSON_SITE[1], None)
    fio = sys.modules.get(FILE_IO)
    mvl = getattr(fio, "map_values_to_list", None) if fio is not None else None
    if cur is None or mvl is None:
        name = f"{JSON_SITE[0]}.{JSON_SITE[1]}" if cur is None else f"{FILE_IO}.map_values_to_list"
        if name not in JSTATS["missing"]:
            JSTATS["missing"].append(name)
        return
    if getattr(cur, JMARK, False):
        JSTATS["installed"] = True
        return
    _JST["orig"], _JST["map_values_to_list"] = cur, mvl
    setattr(dm, JSON_SITE[1], save_json_oneshot)
    JSTATS["installed"] = True


def install_json() -> str:
    """Install save_json_oneshot now, or when the runner module is imported."""
    if JSTATS["installed"]:
        return "installed"
    from . import phase

    JSTATS["armed"] = True
    return phase.on_runner_module(_bind_json)


def uninstall_json() -> None:
    dm = sys.modules.get(JSON_SITE[0])
    if dm is not None and _JST["orig"] is not None and getattr(getattr(dm, JSON_SITE[1], None), JMARK, False):
        setattr(dm, JSON_SITE[1], _JST["orig"])
    try:
        from . import phase

        if _bind_json in phase._SUBSCRIBERS:
            phase._SUBSCRIBERS.remove(_bind_json)
    except Exception:  # noqa: BLE001
        pass
    _JST.update(orig=None, module=None, map_values_to_list=None)
    JSTATS["installed"] = False
    JSTATS["armed"] = False


def _reset_json() -> None:
    uninstall_json()
    JSTATS.update(installed=False, armed=False, files=0, bytes=0, encode_s=0.0, write_s=0.0, indent_files=0, errors=0)
    JSTATS["missing"].clear()


def kit_stats_json() -> dict:
    with _LOCK:
        out = dict(JSTATS)
        out["missing"] = list(JSTATS["missing"])
    out["mib"] = round(out.pop("bytes", 0) / 2**20, 1)
    out["encode_s"], out["write_s"] = round(float(out["encode_s"]), 3), round(float(out["write_s"]), 3)
    return out


def fallbacks_json(planned) -> list:
    if "json_oneshot" not in (planned or ()):
        return []
    out = [
        f"json_oneshot: {m} not found in the installed OpenDDE, so every document was written by the original code"
        for m in JSTATS["missing"]
    ]
    dm = sys.modules.get(JSON_SITE[0])
    if JSTATS["installed"] and dm is not None and not getattr(getattr(dm, JSON_SITE[1], None), JMARK, False):
        out.append("json_oneshot: runner.dumper.save_json was later replaced by code that bypasses this optimization")
    return out


def kit_stats() -> dict:
    with _LOCK:
        out = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in STATS.items()}
    out["bytes_mib"] = round(out.pop("bytes", 0) / 2**20, 1)
    out["mode"], out["max_pending"] = MODE, MAX_PENDING
    for k in ("d2h_s", "submit_s", "write_s", "queued_s", "drain_s"):
        out[k] = round(float(out[k]), 3)
    return out


def fallbacks(planned) -> list:
    if "writer_overlap" not in (planned or ()):
        return []
    out = []
    if STATS["failures"]:
        n, f = len(STATS["failures"]), STATS["failures"][0]
        out.append(f"writer_overlap: {n} write(s) failed (first: {f[0]} seed {f[1]}: {f[2]})")
    for m in STATS["missing"]:
        out.append(
            f"writer_overlap: {m} not found in the installed OpenDDE, so every output was written by the original code"
        )
    if STATS["sync"]:
        out.append(
            "writer_overlap: %d prediction(s) written synchronously by the original code (aside=%s)"
            % (STATS["sync"], ",".join(f"{k}x{v}" for k, v in sorted(STATS["aside"].items())))
        )
    cls = _ST["dumper_cls"]
    if STATS["installed"] and cls is not None and not _ours(getattr(cls, DUMP_ATTR[1], None)):
        out.append(
            "writer_overlap: runner.dumper.DataDumper.dump was later replaced by code that bypasses this optimization"
        )
    w = _ST["writer"]
    if w is not None and w.pending():
        out.append(f"writer_overlap: {w.pending()} write(s) still pending at the end of the run")
    if STATS["errors"]:
        out.append(f"writer_overlap: {STATS['errors']} error(s) while waiting for pending writes")
    return out
