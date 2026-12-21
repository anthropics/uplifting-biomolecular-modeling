"""Resolve tuned kernel launch settings by GPU compute capability (cc).

Tables are keyed "<cc>|<triton major.minor>", falling back to "<cc>|*". Tuned settings that fail to
compile are replaced by safe settings.
"""

from __future__ import annotations

import sys
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Union

CcLike = Union[None, str, Tuple[int, int]]


def cc_word(cc: CcLike) -> Optional[str]:
    if cc is None:
        return None
    if isinstance(cc, str):
        return cc
    return "%d.%d" % (int(cc[0]), int(cc[1]))


def where_word(cc: CcLike, triton_mm: Optional[str]) -> str:
    return "cc %s, triton %s" % (cc_word(cc) or "?", triton_mm or "?")


def resolve_key(table: Mapping[str, Any], cc: CcLike, triton_mm: Optional[str]) -> Optional[str]:
    """Return the "<cc>|<triton major.minor>" key if present, else "<cc>|*", else None."""
    w = cc_word(cc)
    if w is None:
        return None
    for key in (w + "|" + (triton_mm or ""), w + "|*"):
        if key in table:
            return key
    return None


def resolve_row(table: Mapping[str, Any], cc: CcLike, triton_mm: Optional[str], default: Any = None) -> Any:
    key = resolve_key(table, cc, triton_mm)
    return table[key] if key is not None else default


def resolve_cell(table: Mapping[str, Mapping], cc: CcLike, triton_mm: Optional[str], cell) -> Tuple[Optional[str], Any]:
    """Return (key, settings) for entry `cell`, trying the exact Triton version before "<cc>|*"."""
    w = cc_word(cc)
    if w is None:
        return None, None
    for key in (w + "|" + (triton_mm or ""), w + "|*"):
        row = table.get(key)
        if row is not None and cell in row:
            return key, row[cell]
    return None, None


def table_ccs(table: Mapping[str, Any]) -> list:
    return sorted(
        {str(k).split("|")[0] for k in table if str(k) and str(k)[0].isdigit()},
        key=lambda w: tuple(int(x) for x in w.split(".") if x.isdigit()),
    )


def triton_mm() -> str:
    """Return the installed Triton's "major.minor", or "" if unavailable."""
    try:
        import triton
    except ImportError:
        return ""
    return ".".join(str(getattr(triton, "__version__", "")).split("+")[0].split(".")[:2])


# Minimum Triton version for tensor-descriptor kernels.
SAFE_TMA_TRITON_MIN = (3, 5)


def has_safe_tma() -> bool:
    """Return whether tensor-descriptor (TMA) kernels may run with this Triton."""
    try:
        if tuple(int(p) for p in triton_mm().split(".")) < SAFE_TMA_TRITON_MIN:
            return False
        import triton
        import triton.language as tl
        from triton.tools.tensor_descriptor import TensorDescriptor  # noqa: F401
    except (ImportError, ValueError):
        return False
    return hasattr(tl, "make_tensor_descriptor") and hasattr(triton, "set_allocator")


def device_cc(device: Any = None) -> Optional[Tuple[int, int]]:
    """Return a CUDA device's compute capability (major, minor), or None without CUDA."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    if device is None:
        return tuple(torch.cuda.get_device_capability())
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if dev.type != "cuda":
        return None
    return tuple(torch.cuda.get_device_capability(dev))


def _device_slot(device: Any = None) -> tuple:
    try:
        import torch
    except ImportError:
        return ("none",)
    if not torch.cuda.is_available():
        return ("none",)
    if device is None:
        return ("cuda", torch.cuda.current_device())
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if dev.type != "cuda":
        return (dev.type,)
    return ("cuda", dev.index if dev.index is not None else torch.cuda.current_device())


def row_for_device(
    table: Mapping[str, Any], device: Any = None, default: Any = None, cache: Optional[Dict[tuple, Any]] = None
) -> Any:
    """Return the table row for `device`, memoized per device in `cache`."""
    if cache is None:
        return resolve_row(table, device_cc(device), triton_mm(), default=default)
    slot = _device_slot(device)
    if slot not in cache:
        cache[slot] = resolve_row(table, device_cc(device), triton_mm(), default=default)
    return cache[slot]


def key_for_device(table: Mapping[str, Any], device: Any = None) -> Optional[str]:
    return resolve_key(table, device_cc(device), triton_mm())


def pick_by_block(pairs, block: int):
    """Return the value of the first (max_block, value) pair covering `block`, else the last."""
    for max_block, value in pairs:
        if block <= max_block:
            return value
    return pairs[-1][1]


# Conservative launch settings per optimization, keyed by compute capability or "*".
#
# `when` bounds the shapes a row applies to, and `alternatives` are tried in order.
SAFE_ROWS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "pair_fused:transition": {
        "8.0": dict(
            settings={"BM": 16, "BH": 32, "num_warps": 4, "num_stages": 1, "IL": 0},
            status="SAFE",
            evidence="Conservative fallback settings for the fused transition kernel on A100 (cc 8.0).",
        ),
        "9.0": dict(
            settings={"BM": 16, "BH": 32, "num_warps": 4, "num_stages": 1, "IL": 0},
            status="SAFE:inferred",
            evidence=(
                "Fallback settings, the same as on the other GPUs. Not tested on H100, where every "
                "shape has tuned settings."
            ),
        ),
        "10.0": dict(
            settings={"BM": 16, "BH": 32, "num_warps": 4, "num_stages": 1, "IL": 0},
            status="SAFE",
            evidence=(
                "B200 (cc 10.0), torch 2.10 / triton 3.6 (ptxas-blackwell 12.9): the same conservative cell, "
                "measured in the 72-cfg sweep at (128, 512) — compiles, smem 20 KB, fp64 ratio 1.000 (bitwise == the "
                "torch statements under ln=stock), 13.9 ms vs torch 14.2 ms @N 2048 (the tuned row 3.4 ms)"
            ),
        ),
        "10.3": dict(
            settings={"BM": 16, "BH": 32, "num_warps": 4, "num_stages": 1, "IL": 0},
            status="SAFE",
            evidence="Conservative fallback settings for the fused transition kernel on B300 (cc 10.3).",
        ),
        "*": dict(
            settings={"BM": 16, "BH": 32, "num_warps": 4, "num_stages": 1, "IL": 0},
            status="SAFE:inferred",
            evidence=(
                "Conservative fallback settings for the fused transition kernel on other GPUs, sized to fit the "
                "shared memory of consumer GPUs."
            ),
        ),
    },
    "pair_fused:trimul": {  # Tile settings for the `k1` and `k3` trimul kernels.
        "8.0": dict(
            settings={
                "k1": {"BM": 128, "BN": 64, "num_warps": 8, "num_stages": 2},
                "k3": {"BM": 64, "BN": 64, "num_warps": 4, "num_stages": 1},
            },
            status="SAFE",
            evidence="Fallback tile settings for the trimul kernel on A100 (cc 8.0).",
        ),
        "9.0": dict(
            settings={
                "k1": {"BM": 128, "BN": 128, "num_warps": 8, "num_stages": 1},
                "k3": {"BM": 64, "BN": 64, "num_warps": 4, "num_stages": 1},
            },
            status="SAFE",
            evidence=(
                "Fallback tile settings for the trimul kernel on H100 (cc 9.0), using pointer loads instead of TMA."
            ),
        ),
        "10.0": dict(
            settings={
                "k1": {"BM": 128, "BN": 64, "num_warps": 4, "num_stages": 1},
                "k3": {"BM": 64, "BN": 64, "num_warps": 8, "num_stages": 1},
            },
            status="SAFE",
            evidence=(
                "Fallback single-stage tile settings for the trimul kernel on B200 (cc 10.0), the "
                "same as its tuned settings."
            ),
        ),
        "10.3": dict(
            settings={
                "k1": {"BM": 128, "BN": 64, "num_warps": 4, "num_stages": 1},
                "k3": {"BM": 64, "BN": 64, "num_warps": 8, "num_stages": 1},
            },
            status="SAFE",
            evidence="Fallback tile settings for the trimul kernel on B300 (cc 10.3).",
        ),
        "*": dict(
            settings={
                "k1": {"BM": 64, "BN": 32, "num_warps": 4, "num_stages": 1},
                "k3": {"BM": 64, "BN": 64, "num_warps": 4, "num_stages": 1},
            },
            status="SAFE:inferred",
            evidence=(
                "Fallback tile settings for the trimul kernel on other GPUs, sized to fit the shared "
                "memory of consumer GPUs."
            ),
        ),
    },
    "pair_fused:prologue": {
        "8.0": dict(
            settings={"BI": 8, "BJ": 8, "num_warps": 4, "num_stages": 2},
            status="SAFE",
            evidence=(
                "A100 (cc 8.0): valid (the equality class of the 9.0 rows: fp64-error ratio 1.08-1.10, q/k/v/bias "
                "bit-exact) at every swept shape — (128,4,32) and (64,4,16) full grids, (256,8,32) (256,4,64) "
                "(128,8,32) (64,2,32) reduced grids — never on a cliff, faster than the torch statements everywhere "
                "(x1.1 at c_z 256); NOT safe on sm_80: BI 8/BJ 16/w 4, BI 8/BJ 8/w 8 at c_z 256, BI 16/BJ 32/w 4 "
                "(run-to-run determinism broken)"
            ),
        ),
        "9.0": dict(
            settings={"BI": 8, "BJ": 8, "num_warps": 4, "num_stages": 2},
            status="SAFE:inferred beyond (128,4,32)",
            evidence="Fallback settings for the triangle attention prologue kernel on H100 (cc 9.0).",
        ),
        "10.0": dict(
            settings={"BI": 8, "BJ": 8, "num_warps": 4, "num_stages": 2},
            status="SAFE:inferred beyond (128,4,32) and (64,4,16)",
            evidence=(
                "B200 (cc 10.0), torch 2.10 / triton 3.6: measured valid at (128,4,32) and (64,4,16) in the 54-cfg "
                "sweeps (the 9.0 rows' equality class: block fp64 ratio 1.100 / 1.086, q/k/v/bias bit-exact under "
                "ln=stock), faster than the torch statements; other shapes inferred; NOT buildable on sm_100/sm_103: "
                "BI 16 x BJ 32 (tensor memory 768 > 512)"
            ),
        ),
        "10.3": dict(
            settings={"BI": 8, "BJ": 8, "num_warps": 4, "num_stages": 2},
            status="SAFE:inferred beyond (128,4,32) and (64,4,16)",
            evidence="Fallback settings for the triangle attention prologue kernel on B300 (cc 10.3).",
        ),
        "*": dict(
            settings={"BI": 8, "BJ": 8, "num_warps": 4, "num_stages": 2},
            status="SAFE:inferred",
            evidence=(
                "Fallback settings for the triangle attention prologue kernel on other GPUs, using the smallest tile."
            ),
        ),
    },
    "pair_fused:epilogue": {
        "8.0": dict(
            settings={"KVER": 2, "BI": 8, "BJ": 4, "num_warps": 4, "num_stages": 1, "EXP": "libdevice"},
            when={"c_z_max": 128, "H_max": 4},
            status="SAFE",
            evidence=(
                "Fallback settings for the triangle attention epilogue kernel on A100 (cc 8.0), for c_z up "
                "to 128 and up to 4 heads."
            ),
            alternatives=[
                dict(
                    settings={"KVER": 2, "BI": 8, "BJ": 8, "num_warps": 8, "num_stages": 1, "EXP": "libdevice"},
                    when={"c_z_max": 128, "H_max": 8},
                    status="SAFE",
                    evidence=(
                        "Alternative fallback settings for the triangle attention epilogue kernel on A100, for c_z "
                        "up to 128 and up to 8 heads."
                    ),
                )
            ],
            refusal="c_z_above_128_slower_than_stock_on_cc8.0",
        ),
        "9.0": dict(
            settings={"KVER": 2, "BI": 16, "BJ": 8, "num_warps": 4, "num_stages": 1, "EXP": "libdevice"},
            status="SAFE",
            evidence="Fallback settings for the triangle attention epilogue kernel on H100 (cc 9.0).",
        ),
        "10.0": dict(
            settings={"KVER": 2, "BI": 16, "BJ": 8, "num_warps": 4, "num_stages": 1, "EXP": "libdevice"},
            status="SAFE:inferred beyond (128,4,32) and (64,4,16)",
            evidence="Fallback settings for the triangle attention epilogue kernel on B200 (cc 10.0).",
        ),
        "10.3": dict(
            settings={"KVER": 2, "BI": 16, "BJ": 8, "num_warps": 4, "num_stages": 1, "EXP": "libdevice"},
            status="SAFE:inferred beyond (128,4,32) and (64,4,16)",
            evidence="Fallback settings for the triangle attention epilogue kernel on B300 (cc 10.3).",
        ),
        "*": dict(
            settings={"KVER": 2, "BI": 8, "BJ": 4, "num_warps": 4, "num_stages": 1, "EXP": "libdevice"},
            status="SAFE:inferred",
            evidence=(
                "Fallback settings for the triangle attention epilogue kernel on other GPUs, using the smallest "
                "tile and a single stage."
            ),
        ),
    },
    "lnl:transition": {
        "*": dict(
            settings={"BM": 64, "BH": 64, "num_warps": 4, "num_stages": 1},
            status="SAFE:inferred",
            evidence="Single-stage fallback settings for the fused LayerNorm transition kernel on any GPU.",
        ),
    },
    "lnl:ln_linear": {
        "*": dict(
            settings={"BM": 64, "num_warps": 4, "num_stages": 1},
            status="SAFE:inferred",
            evidence="Single-stage fallback settings for the fused LayerNorm-linear kernel on any GPU.",
        ),
    },
    "k2b": {
        "8.0": dict(
            settings={
                "BLOCK_M": 64,
                "BLOCK_N": 32,
                "ROWS": 1,
                "num_warps": 4,
                "num_stages": 1,
                "ORDER": 0,
                "MAXNREG": None,
            },
            status="SAFE",
            evidence="Fallback settings for the k2b triangle attention kernel on A100 (cc 8.0).",
        ),
        "*": dict(
            settings={
                "BLOCK_M": 64,
                "BLOCK_N": 32,
                "ROWS": 1,
                "num_warps": 4,
                "num_stages": 1,
                "ORDER": 0,
                "MAXNREG": None,
            },
            status="SAFE:inferred",
            evidence="Fallback settings for the k2b triangle attention kernel on other GPUs.",
        ),
    },
}


def _applies(when: Optional[Mapping[str, Any]], dims: Optional[Mapping[str, int]]) -> bool:
    """Return whether `dims` satisfies a row's `when` bounds."""
    if not when:
        return True
    if dims is None:
        return False
    for k, v in when.items():
        name, _, kind = str(k).rpartition("_")
        if name not in dims:
            return False
        if kind == "max" and not int(dims[name]) <= int(v):
            return False
        if kind == "min" and not int(dims[name]) >= int(v):
            return False
    return True


def safe_settings_for(
    lever: str, cc: CcLike, dims: Optional[Mapping[str, int]] = None
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Return (row, None) for the first safe row matching `dims`, else (None, reason).

    The reason is None when `lever` has no safe settings on `cc` at all.
    """
    row = safe_row(lever, cc)
    if row is None:
        return None, None
    for cand in [row] + list(row.get("alternatives") or []):
        if _applies(cand.get("when"), dims):
            return cand, None
    return None, str(row.get("refusal") or "no_safe_settings_for_this_shape")


def safe_row(lever: str, cc: CcLike) -> Optional[Dict[str, Any]]:
    """Return the safe row for `lever` on `cc`, falling back to "*"."""
    rows = SAFE_ROWS.get(str(lever), {})
    w = cc_word(cc)
    for key in ((w,) if w is not None else ()) + ("*",):
        if key in rows:
            return rows[key]
    return None


def safe_settings_of(lever: str, cc: CcLike) -> Callable[[], Any]:
    """Return a callable giving `lever`'s safe settings for `cc`."""

    def provider():
        row = safe_row(lever, cc)
        if row is None:
            raise LookupError("%s: no safe settings for %s" % (lever, where_word(cc, None).split(",")[0]))
        return row["settings"]

    return provider


_BUILD_MESSAGES = (
    "PassManager::run failed",
    "failed to legalize operation",
    "ptxas",
    "Internal Triton PTX codegen error",
)


def build_error_types() -> tuple:
    """Return Triton's compile-time exception classes available in this process."""
    out = []
    for modname, names in (
        ("triton.compiler.errors", ("CompilationError", "PTXASError")),
        ("triton.compiler", ("CompilationError",)),
        ("triton.runtime.errors", ("OutOfResources", "PTXASError")),
        ("triton.runtime.autotuner", ("OutOfResources",)),
        ("triton", ("CompilationError", "OutOfResources")),
    ):
        try:
            mod = __import__(modname, fromlist=list(names))
        except ImportError:
            continue
        for n in names:
            t = getattr(mod, n, None)
            if isinstance(t, type) and issubclass(t, BaseException) and t not in out:
                out.append(t)
    return tuple(out)


def catchable() -> tuple:
    return build_error_types() + (RuntimeError,)


def is_build_failure(e: BaseException) -> bool:
    """Return whether `e` is a Triton compile failure, excluding out-of-memory."""
    from ..oom import is_oom

    oom = is_oom(e)
    if oom:
        return False
    types_ = build_error_types()
    if types_ and isinstance(e, types_):
        return True
    return isinstance(e, RuntimeError) and any(m in str(e) for m in _BUILD_MESSAGES)


class SafeNet:
    """Track whether one optimization uses safe settings in this process.

    `refused` is the exception class raised when the safe settings also fail.
    """

    def __init__(self, lever: str, refused: Callable[[str], BaseException] = RuntimeError):
        self.lever = str(lever)
        self.refused = refused
        self.state: Dict[str, Any] = {
            "on": False,
            "reason": None,
            "where": None,
            "note": None,
            "wide": False,
            "cells": {},
        }

    @property
    def on(self) -> bool:
        return bool(self.state["on"])

    @property
    def wide(self) -> bool:
        """True once safe settings are used for every table entry."""
        return bool(self.state["wide"])

    @property
    def cells(self) -> Dict[str, str]:
        return dict(self.state["cells"])

    def serves_safe(self, cell: Any = None) -> bool:
        return bool(self.state["wide"]) or (cell is not None and str(cell) in self.state["cells"])

    def snapshot(self) -> Dict[str, Any]:
        snap = dict(self.state)
        snap["cells"] = dict(self.state["cells"])
        return snap

    def word(self) -> Optional[str]:
        return ("safe:%s" % self.state["reason"]) if self.state["on"] else None

    def note(self) -> Optional[str]:
        return self.state["note"]

    def reset(self) -> None:
        self.state.update(on=False, reason=None, where=None, note=None, wide=False, cells={})

    def inform(self, what: str, where: str, tuned=()) -> None:
        """Log once that default settings are used on a GPU with no table row."""
        if self.state["note"] is not None:
            return
        self.state["note"] = "default:no_row"
        tail = ("; tuned configurations exist for cc " + ", ".join(str(t) for t in tuned)) if tuned else ""
        print(
            "[opt_core/%s] using default settings (%s, %s)%s" % (self.lever, what, where, tail),
            file=sys.stderr,
            flush=True,
        )

    def engage(self, reason: str, where: str, cell: Any = None, *, wide: Optional[bool] = None) -> None:
        """Switch one shape, or all shapes, to safe settings."""
        reason = str(reason)
        if wide is None:
            wide = cell is None and not reason.startswith("no_cell:")
        if not wide and cell is None:
            cell = reason[len("no_cell:") :] if reason.startswith("no_cell:") else reason
        if wide:
            new = not self.state["wide"]
            self.state["wide"] = True
        else:
            new = str(cell) not in self.state["cells"]
            if new:
                self.state["cells"][str(cell)] = reason
        if not self.state["on"]:
            self.state.update(on=True, reason=reason, where=str(where))
        if new:
            print(
                "[opt_core/%s] falling back to safe settings (%s, %s)" % (self.lever, reason, where),
                file=sys.stderr,
                flush=True,
            )

    @staticmethod
    def _settings(safe_settings: Any) -> Any:
        return safe_settings() if callable(safe_settings) else safe_settings

    def _refuse(self, reason: str, where: str, e: BaseException) -> BaseException:
        return self.refused(
            "%s: the fallback settings also failed to build or run (%s, %s): %s: %s. Run the kit with `--mode off` "
            "or disable this optimization." % (self.lever, reason, where, type(e).__name__, str(e)[:200])
        )

    def run(
        self,
        build: Callable[[Any], Any],
        settings: Any,
        safe_settings: Any,
        *,
        where: str,
        explicit: bool = False,
        classify: Callable[[BaseException], bool] = is_build_failure,
        cell: Any = None,
    ) -> Any:
        """Build with `settings`, falling back to safe settings on a compile failure.

        With `explicit=True`, the error is raised instead.
        """
        catch = catchable()
        if not (self.serves_safe(cell) and not explicit):
            try:
                return build(settings)
            except catch as e:
                if explicit or not classify(e):
                    raise
                self.engage("build_failed:%s" % type(e).__name__, where, wide=True)
                e.__traceback__ = None  # It would keep every caller's tensors alive until the next garbage collection.
        try:
            return build(self._settings(safe_settings))
        except catch as e2:
            if not classify(e2):
                raise
            raise self._refuse(self.state["reason"] or ("build_failed:%s" % type(e2).__name__), where, e2) from e2

    def no_cell(
        self,
        shape_word: str,
        build: Callable[[Any], Any],
        safe_settings: Any,
        *,
        where: str,
        classify: Callable[[BaseException], bool] = is_build_failure,
    ) -> Any:
        """Build with safe settings for a shape that has no table entry."""
        self.engage("no_cell:%s" % shape_word, where, cell=str(shape_word))
        try:
            return build(self._settings(safe_settings))
        except catchable() as e:
            if not classify(e):
                raise
            raise self._refuse("no_cell:%s" % shape_word, where, e) from e


def serve(
    net: SafeNet,
    table: Mapping[str, Mapping],
    cc: CcLike,
    triton_mm_: Optional[str],
    cell,
    build: Callable[[Any], Any],
    safe_settings: Any,
    *,
    shape_word: Optional[str] = None,
    explicit_settings: Any = None,
    default_settings: Any = None,
) -> Tuple[str, Any]:
    """Resolve settings for `cell` and build the kernel, falling back to safe settings."""
    where = where_word(cc, triton_mm_)
    if explicit_settings is not None:
        return "explicit", net.run(build, explicit_settings, safe_settings, where=where, explicit=True)
    if net.wide:
        return "safe", net.run(build, None, safe_settings, where=where)
    key, settings = resolve_cell(table, cc, triton_mm_, cell)
    if key is None and default_settings is not None:
        if cc is not None and table:
            net.inform("no tuned configuration for cc %s" % cc_word(cc), where, tuned=table_ccs(table))
        key, settings = "default", default_settings
    if key is None:
        return "safe", net.no_cell(
            str(shape_word if shape_word is not None else cell), build, safe_settings, where=where
        )
    result = net.run(build, settings, safe_settings, where=where)
    return ("safe" if net.wide else key), result
