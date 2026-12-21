"""Environment checks that a kit runs before applying optimizations.

The version and checksum checks can fail, while the GPU checks are only informational.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import warnings
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional, Sequence, Tuple


def word(key: str, value=None, *parts) -> str:
    """Call `opt_core.report.word`, importing it lazily."""
    from .report import word as _word  # noqa: PLC0415

    return _word(key, value, *parts)


@dataclass
class Gate:
    name: str
    ok: bool
    reason: Optional[str] = None
    details: dict = field(default_factory=dict)
    forced: bool = False
    words: Tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "ok": self.ok,
            "reason": self.reason,
            "details": dict(self.details),
            "forced": self.forced,
            "words": list(self.words),
        }


def cannot_run(exc: BaseException) -> BaseException:
    """Mark `exc` as meaning that an optimization cannot run here."""
    try:
        exc.cannot_run = True  # type: ignore[attr-defined]
    except AttributeError:
        pass
    return exc


def is_cannot_run(exc: BaseException) -> bool:
    return bool(getattr(exc, "cannot_run", False))


def run_gates(checks: Sequence[Callable[[], Gate]]) -> list:
    out = []
    for check in checks:
        try:
            g = check()
        except Exception as e:  # noqa: BLE001
            g = Gate(
                name=getattr(check, "__name__", "gate"),
                ok=False,
                reason=f"{getattr(check, '__name__', 'gate')} raised {e!r}",
            )
        out.append(g)
    return out


def first_refusal(gates: Iterable[Gate]) -> Optional[str]:
    for g in gates:
        if not g.ok and not g.forced:
            return g.reason or f"{g.name} check failed"
    return None


def apply_force(gate: Gate, forced: bool) -> Gate:
    if forced and not gate.ok:
        gate.forced = True
    return gate


def dist_version(name: str) -> Optional[str]:
    try:
        from importlib import metadata

        return metadata.version(name)
    except Exception:  # noqa: BLE001
        return None


def load_pins(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def version_gate(
    pins: Mapping[str, str],
    found: Mapping[str, Optional[str]],
    *,
    force: bool = False,
    name: str = "versions",
    stock: Optional[Iterable[str]] = None,
) -> Gate:
    """Compare pinned package versions with installed ones.

    A mismatch in a package listed in `stock` fails. Other mismatches are recorded but pass.
    """
    stock_names = tuple(stock or ())
    details = {k: {"pinned": pins[k], "found": found.get(k), "drift": found.get(k) != pins[k]} for k in pins}
    details = dict(details, stock=list(stock_names))
    bad_stock = [k for k in pins if k in stock_names and found.get(k) != pins[k]]
    drift = [k for k in pins if k not in stock_names and found.get(k) != pins[k]]
    words = (word("stack", "drift", *[f"{k}:{found.get(k)}!={pins[k]}" for k in drift]),) if drift else ()
    if bad_stock:
        reason = "; ".join(f"{k}: expected {pins[k]}, found {found.get(k)}" for k in bad_stock)
        return apply_force(
            Gate(name=name, ok=False, reason=f"version mismatch: {reason}", details=details, words=words), force
        )
    return Gate(name=name, ok=True, details=details, words=words)


PROBE_KEYS = ("name", "cc", "sm", "memory_mib", "probe")


def _project(gpu: dict, keys: Optional[Sequence[str]]) -> dict:
    return gpu if keys is None else {k: gpu.get(k) for k in keys}


_CUDA_GPUS_CODE = """
import ctypes as c
cuda, name, cc, size, i = c.CDLL("libcuda.so.1"), c.create_string_buffer(256), (c.c_int * 2)(), c.c_size_t(), 0
while not (cuda.cuInit(0) or cuda.cuDeviceGetName(name, 256, i)
           or cuda.cuDeviceComputeCapability(cc, c.byref(cc, 4), i) or cuda.cuDeviceTotalMem_v2(c.byref(size), i)):
    print(f"{name.value.decode()}, {cc[0]}.{cc[1]}, {size.value >> 20}")
    i += 1
"""


def _cuda_gpus() -> list:
    """Return "name, compute capability, MiB" for each GPU that CUDA sees.

    Uses a subprocess to avoid initializing CUDA in this process.
    """
    try:
        return subprocess.run(
            [sys.executable or "", "-I", "-S", "-c", _CUDA_GPUS_CODE], capture_output=True, text=True, timeout=30
        ).stdout.splitlines()
    except (OSError, subprocess.TimeoutExpired):
        return []


def row_of_cuda_0(rows: Sequence[str]) -> str:
    """Return the nvidia-smi row for the same GPU model as CUDA's first GPU, or else the first.

    Each row must begin with the GPU name.
    """
    names = [row.split(",")[0].strip() for row in rows]
    if len(set(names)) > 1 and (seen := _cuda_gpus()) and (name := seen[0].split(",")[0].strip()) in names:
        return rows[names.index(name)]
    return rows[0]


def nvidia_smi_probe(timeout_s: float = 120, index: int = 0, *, keys: Optional[Sequence[str]] = None) -> dict:
    """Probe a GPU's name, compute capability and memory via nvidia-smi, without torch.

    If nvidia-smi can't use NVML, describe CUDA's first GPU instead and set
    TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC=0 unless it is already set.
    """
    empty = {"name": None, "cc": None, "sm": None, "memory_mib": None}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except Exception as e:  # noqa: BLE001
        return _project(dict(empty, probe=f"nvidia-smi unavailable ({type(e).__name__})"), keys)
    lines = [ln for ln in out.stdout.strip().splitlines() if ln.strip()]
    if out.returncode != 0 and "NVML" in out.stdout and (seen := _cuda_gpus()):
        # Without this, expandable segments need NVML in PyTorch 2.13+.
        os.environ.setdefault("TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC", "0")
        lines, index = seen, 0
    elif out.returncode != 0 or len(lines) <= index:
        return _project(dict(empty, probe=f"nvidia-smi rc={out.returncode}"), keys)
    parts = [x.strip() for x in (lines[index] if index else row_of_cuda_0(lines)).split(",")]
    name = parts[0]
    cc = parts[1] if len(parts) > 1 and parts[1] else None
    mem = None
    if len(parts) > 2:
        try:
            mem = int(float(parts[2]))
        except ValueError:
            mem = None
    return _project(
        {
            "name": name,
            "cc": cc,
            "sm": ("sm" + cc.replace(".", "")) if cc else None,
            "memory_mib": mem,
            "probe": "nvidia-smi",
        },
        keys,
    )


def torch_gpu_probe(index: int = 0, *, keys: Optional[Sequence[str]] = None) -> dict:
    import torch

    if not torch.cuda.is_available():
        return _project(
            {"name": None, "cc": None, "sm": None, "memory_mib": None, "probe": "torch: cuda not available"}, keys
        )
    p = torch.cuda.get_device_properties(index)
    cc = f"{p.major}.{p.minor}"
    return _project(
        {
            "name": torch.cuda.get_device_name(index),
            "cc": cc,
            "sm": f"sm{p.major}{p.minor}",
            "memory_mib": int(p.total_memory // (1024 * 1024)),
            "probe": "torch",
        },
        keys,
    )


def _mib(mem) -> str:
    return "memory_unknown" if mem is None else f"{int(mem)}MiB"


def _unprobed(gpu: Mapping) -> str:
    return word("card", "unprobed", gpu.get("probe") or "no_probe")


def gpu_name_check(
    gpu: Optional[Mapping], contains: Optional[str], *, name: str = "gpu", fold_case: bool = False
) -> Gate:
    """Record whether the GPU name contains `contains`, without ever failing."""
    gpu = dict(gpu or {})
    details = {
        "name": gpu.get("name"),
        "cc": gpu.get("cc"),
        "probe": gpu.get("probe"),
        "required": contains,
        "fold_case": bool(fold_case),
        "match": None,
    }
    if not gpu.get("name"):
        return Gate(name=name, ok=True, details=details, words=(_unprobed(gpu),) if contains else ())
    if not contains:
        return Gate(name=name, ok=True, details=details)
    found, want = (gpu["name"].lower(), contains.lower()) if fold_case else (gpu["name"], contains)
    details["match"] = want in found
    words = () if details["match"] else (word("card", "uncertified", gpu["name"]),)
    return Gate(name=name, ok=True, details=details, words=words)


def gpu_cc_check(gpu: Optional[Mapping], cc: Optional[str], *, name: str = "gpu_cc") -> Gate:
    """Record whether the compute capability equals `cc`, without ever failing."""
    gpu = dict(gpu or {})
    details = {"name": gpu.get("name"), "cc": gpu.get("cc"), "required": cc, "match": None}
    if cc is None:
        return Gate(name=name, ok=True, details=details)
    details["match"] = gpu.get("cc") == cc
    words = () if details["match"] else (word("card", "unlisted-cc", gpu.get("cc")),)
    return Gate(name=name, ok=True, details=details, words=words)


# Known GPU classes. `memory_mib_members` lists every memory size that a class covers.
# Memory-dependent choices should use the probed memory, not the class name.
GPU_CLASSES = {
    "H100": {"name_contains": "H100", "memory_mib": 81559, "cc": "9.0"},
    "A100": {"name_contains": "A100", "memory_mib": 81920, "cc": "8.0", "memory_mib_members": (81920, 40960)},
    "A100_80GB": {"name_contains": "A100", "memory_mib": 81920, "cc": "8.0"},
    "A100_40GB": {"name_contains": "A100", "memory_mib": 40960, "cc": "8.0"},
    "H200": {"name_contains": "H200", "memory_mib": 143771, "cc": "9.0"},
}
GPU_MEMORY_TOLERANCE_MIB = 1024


def class_memory_members(cls: Mapping) -> Tuple[int, ...]:
    members = cls.get("memory_mib_members")
    return tuple(int(m) for m in members) if members else (int(cls["memory_mib"]),)


def _memory_member(cls: Mapping, mem, tolerance_mib: int) -> Optional[int]:
    if mem is None:
        return None
    near = [m for m in class_memory_members(cls) if abs(int(mem) - m) <= tolerance_mib]
    return min(near, key=lambda m: abs(int(mem) - m)) if near else None


def gpu_memory_member(
    gpu: Optional[Mapping],
    target: str,
    *,
    tolerance_mib: int = GPU_MEMORY_TOLERANCE_MIB,
    classes: Mapping[str, Mapping] = GPU_CLASSES,
) -> Optional[int]:
    """Return which memory size of class `target` the probed GPU matches, or None."""
    gpu = dict(gpu or {})
    cls = classes.get(target)
    if cls is None or not gpu.get("name") or cls["name_contains"] not in gpu["name"]:
        return None
    return _memory_member(cls, gpu.get("memory_mib"), tolerance_mib)


def gpu_class_check(
    gpu: Optional[Mapping],
    target: Optional[str],
    *,
    tolerance_mib: int = GPU_MEMORY_TOLERANCE_MIB,
    classes: Mapping[str, Mapping] = GPU_CLASSES,
    name: str = "gpu_class",
) -> Gate:
    """Record whether the GPU name and memory match class `target`, without ever failing."""
    gpu = dict(gpu or {})
    details = {
        "target": target,
        "name": gpu.get("name"),
        "memory_mib": gpu.get("memory_mib"),
        "cc": gpu.get("cc"),
        "probe": gpu.get("probe"),
        "match": None,
        "memory_member": None,
    }
    if not target:
        return Gate(name=name, ok=True, details=details)
    cls = classes.get(target)
    if cls is None:
        return Gate(
            name=name,
            ok=True,
            details=dict(details, known=sorted(classes)),
            words=(word("target", "unlisted", target),),
        )
    if not gpu.get("name"):
        return Gate(name=name, ok=True, details=details, words=(_unprobed(gpu),))
    mem = gpu.get("memory_mib")
    member = _memory_member(cls, mem, tolerance_mib) if cls["name_contains"] in gpu["name"] else None
    details["match"] = member is not None
    details["memory_member"] = member
    if member is not None:
        return Gate(name=name, ok=True, details=details)
    return Gate(name=name, ok=True, details=details, words=(word("card", "uncertified", gpu["name"], _mib(mem)),))


CARRY_MANIFEST = "SHA256SUMS"  # Checksum manifest, with paths relative to its own directory.


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sums(path: str) -> dict:
    out: dict = {}
    with open(path, "r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split(None, 1)
            if len(parts) != 2 or len(parts[0]) != 64:
                raise ValueError(f"{path}: not a '<sha256>  <path>' line: {ln!r}")
            out[parts[1].strip()] = parts[0].lower()
    return out


def verify_sums(
    root: str, sums: Mapping[str, str], subset: Optional[Iterable[str]] = None, *, name: str = "sums"
) -> Gate:
    """Check files under `root` against their SHA-256 checksums in `sums`."""
    paths = list(subset) if subset is not None else list(sums)
    missing, mismatched, checked = [], {}, 0
    for rel in paths:
        if rel not in sums:
            mismatched[rel] = {"expected": None, "found": None}
            continue
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            missing.append(rel)
            continue
        found = sha256_file(p)
        checked += 1
        if found != sums[rel]:
            mismatched[rel] = {"expected": sums[rel], "found": found}
    details = {"checked": checked, "missing": missing, "mismatched": mismatched, "listed": len(sums)}
    if missing or mismatched:
        return Gate(
            name=name,
            ok=False,
            reason=f"{len(missing)} missing and {len(mismatched)} mismatched of {len(paths)} files listed under {root}",
            details=details,
        )
    return Gate(name=name, ok=True, details=details)


def carry_manifest_path(opt_dir: str) -> str:
    return os.path.join(opt_dir, CARRY_MANIFEST)


def carry_gate(opt_dir: str, subset: Optional[Iterable[str]] = None) -> Gate:
    """Verify bundled files in `opt_dir` against the SHA256SUMS in that directory."""
    path = carry_manifest_path(opt_dir)
    if not os.path.isfile(path):
        return Gate(name="carry", ok=False, reason=f"checksum file not found: {path}", details={"path": path})
    g = verify_sums(opt_dir, read_sums(path), subset, name="carry")
    g.details["path"] = path
    return g


BINARY_SUMS = CARRY_MANIFEST
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_SUMS_READ: dict = {}
_BINARY_VERDICTS: dict = {}
BINARIES_HELD: list = []


def binary_sums_for(path: str) -> Optional[Tuple[str, Optional[str]]]:
    """Return (SHA256SUMS path, key) for the nearest SHA256SUMS that lists `path`.

    If none lists it, return (nearest SHA256SUMS, None), or None if no SHA256SUMS is found.
    """
    p = os.path.abspath(path)
    d = os.path.dirname(p)
    inside = (d + os.sep).startswith(_PACKAGE_DIR + os.sep)
    nearest = None
    while True:
        cand = os.path.join(d, BINARY_SUMS)
        if os.path.isfile(cand):
            key = os.path.relpath(p, d).replace(os.sep, "/")
            if key in _sums_read(cand):
                return cand, key
            nearest = nearest or cand
        parent = os.path.dirname(d)
        if not inside or d == _PACKAGE_DIR or parent == d:
            return (nearest, None) if nearest else None
        d = parent


def _sums_read(sums_path: str) -> dict:
    doc = _SUMS_READ.get(sums_path)
    if doc is None:
        try:
            doc = read_sums(sums_path)
        except (OSError, ValueError):
            doc = {}
        _SUMS_READ[sums_path] = doc
    return doc


def binary_refusal(path: str, data: Optional[bytes] = None) -> Optional[str]:
    """Return why the binary at `path` fails its checksum, or None if it passes.

    Paths outside the package with no SHA256SUMS are not checked. Call this before loading the
    binary, and reject it on failure.
    """
    p = os.path.abspath(path)
    if p in _BINARY_VERDICTS:
        return _BINARY_VERDICTS[p]
    inside = p.startswith(_PACKAGE_DIR + os.sep)
    rel = os.path.relpath(p, _PACKAGE_DIR).replace(os.sep, "/") if inside else p
    found = binary_sums_for(p)
    reason: Optional[str] = None
    digest = None
    if found is None:
        if inside:
            reason = f"not listed in any {BINARY_SUMS} in its directory or above"
    else:
        sums_path, key = found
        want = _sums_read(sums_path).get(key) if key is not None else None
        srel = os.path.relpath(sums_path, _PACKAGE_DIR).replace(os.sep, "/") if inside else sums_path
        if want is None:
            reason = f"not listed in {srel}"
        else:
            try:
                digest = hashlib.sha256(data).hexdigest() if data is not None else sha256_file(p)
            except OSError as e:
                reason = f"unreadable ({type(e).__name__})"
            else:
                if digest != want:
                    reason = f"sha256 {digest[:16]} != {srel} {want[:16]}"
    _BINARY_VERDICTS[p] = reason
    if reason is None:
        if digest is not None:
            BINARIES_HELD.append((rel, digest[:16]))
    else:
        import sys  # noqa: PLC0415

        print(f"[opt_core] {BINARY_SUMS}: not loading {rel}: {reason}", file=sys.stderr, flush=True)
    return reason


PIN_TABLE = "opt_core"  # Table [tool.opt_core] in a kit's pyproject.toml.
PIN_KEYS = ("path", "version")  # `version` is the minimum opt_core version.
_PIN_LINE = re.compile(r'^\s*(path|version)\s*=\s*"([^"]*)"')


def version_tuple(text) -> tuple:
    return tuple(int(p) if p.isdigit() else -1 for p in str(text or "").strip().split("."))


def read_pin_table(pyproject_path: str) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = None
    if tomllib is not None:
        with open(pyproject_path, "rb") as fh:
            return dict(tomllib.load(fh).get("tool", {}).get(PIN_TABLE, {}))
    out, inside = {}, False
    with open(pyproject_path, "r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.split("#", 1)[0].strip()  # TOML allows a comment after a table header.
            if s.startswith("["):
                inside = s.replace(" ", "") == f"[tool.{PIN_TABLE}]"
                continue
            m = _PIN_LINE.match(ln) if inside else None
            if m:
                out[m.group(1)] = m.group(2)
    return out


def core_pin(pyproject_path: str) -> dict:
    pin = read_pin_table(pyproject_path)
    missing = [k for k in PIN_KEYS if not pin.get(k)]
    if missing:
        raise ValueError(f"{pyproject_path}: [tool.{PIN_TABLE}] is missing {', '.join(missing)}")
    pin["abs_path"] = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(pyproject_path)), pin["path"]))
    return pin


def imported_core() -> dict:
    import opt_core

    pkg_dir = os.path.dirname(os.path.abspath(opt_core.__file__))
    return {"version": opt_core.__version__, "package_dir": pkg_dir}


def core_pin_check(pyproject_path: str, *, force: bool = False) -> Gate:
    """Check that the imported opt_core is at least the kit's pinned version."""
    core = imported_core()
    try:
        pin = core_pin(pyproject_path)
    except Exception as e:  # noqa: BLE001
        return Gate(
            name="opt_core_pin",
            ok=True,
            details={"pinned": None, "imported": core, "unreadable": str(e)},
            words=(word("core_pin", "unreadable"),),
        )
    details = {"pinned": {k: pin[k] for k in PIN_KEYS}, "pinned_abs_path": pin["abs_path"], "imported": core}
    if version_tuple(core["version"]) < version_tuple(pin["version"]):
        g = Gate(
            name="opt_core_pin",
            ok=False,
            details=details,
            reason=(
                f"opt_core v{pin['version']} or newer is required (at {pin['path']}), but v{core['version']} was "
                f"imported from {core['package_dir']}"
            ),
        )
        return apply_force(g, force)
    return Gate(name="opt_core_pin", ok=True, details=details)


def before_capture() -> None:
    """Disable garbage_collection_threshold if it would break CUDA graph capture."""
    if "garbage_collection_threshold" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "") + os.environ.get(
        "PYTORCH_ALLOC_CONF", ""
    ):
        from .mem.torch_alloc import drop_threshold

        drop_threshold()


@functools.lru_cache(maxsize=None)
def guard_captures() -> None:
    """Patch PyTorch to close a CUDA graph capture if Ctrl-C interrupts its start.

    Otherwise the capture stays open and every later call fails.
    """
    import torch

    def undone_by(undo, begin, first=lambda: None):
        @functools.wraps(begin)
        def guarded(self, *args, **kwargs):
            first()
            try:
                return begin(self, *args, **kwargs)
            except KeyboardInterrupt:
                undo(self)
                raise

        return guarded

    if hasattr(cuda := getattr(torch, "cuda", None), "graph"):
        end = lambda graph: cuda.is_current_stream_capturing() and graph.capture_end()
        leave = lambda block: block.stream_ctx.src_prev_stream and (
            end(block.cuda_graph),
            block.stream_ctx.__exit__(None, None, None),
        )
        cuda.CUDAGraph.capture_begin = undone_by(end, cuda.CUDAGraph.capture_begin, before_capture)
        cuda.graph.__enter__, cuda.graph.__exit__ = (
            undone_by(leave, cuda.graph.__enter__),
            undone_by(leave, cuda.graph.__exit__),
        )


_TURN = threading.RLock()


def wait_for(lock):
    """Return `lock` for a `with` block, warning once if another thread keeps it for 10 seconds."""
    try:
        free = lock.acquire(timeout=10)
    finally:  # A script's time limit can be raised just as acquire() succeeds.
        try:
            lock.release()
        except RuntimeError:  # Another thread still holds it.
            pass
    if not free:
        from .lost import _warn

        _warn(
            "opt_core",
            "a thread is waiting for the model, which serves one thread at a time. To run in parallel, use one "
            "process per GPU. If a hook waits for that thread, the program will hang.",
        )
    return lock


def in_turn(fold):
    """Serialize calls to `fold`, since predictions share buffers and CUDA graphs."""

    @functools.wraps(fold)
    def call(*words, **named):
        with wait_for(_TURN):
            return fold(*words, **named)

    return call


def part_in_turn(part):
    """Like `in_turn`, but unlocked when grad is enabled, to avoid an autograd deadlock."""
    import torch

    locked = in_turn(part)
    return functools.wraps(part)(lambda *words, **named: (part if torch.is_grad_enabled() else locked)(*words, **named))


def torch_mode(kit: str = "opt_core") -> bool:
    """Return whether a TorchDispatchMode or a user's TorchFunctionMode is active.

    Custom kernels would bypass such a mode, and CUDA graphs captured under it would replay the
    mode's effects.
    """
    import torch

    ours = ("torch.utils._device", "opt_core.", kit + ".")
    return bool(torch._C._len_torch_dispatch_stack()) or any(
        not type(mode).__module__.startswith(ours) for mode in torch.overrides._get_current_function_mode_stack()
    )


_FIRST_GPU: dict = {}


def call_on_gpu_of(tensor, function, arguments: dict):
    """Return `function(**arguments)`, called with the tensor's GPU as the current device."""
    import torch  # noqa: PLC0415

    for kernel in ("exactln", "dit_exact"):  # Keep these for the current GPU, where kits load them directly.
        _FIRST_GPU.setdefault(kernel, torch.cuda.current_device())
    with torch.cuda.device(tensor.device):
        return function(**arguments)


def on_another_gpu(tensor, first_only: bool) -> bool:
    if getattr(tensor, "is_cuda", False) is not True:
        return False
    import torch  # noqa: PLC0415

    if not torch.cuda.is_initialized():
        return False
    gpu = tensor.get_device()
    return gpu != torch.cuda.current_device() or first_only and gpu != _FIRST_GPU.setdefault("index", gpu)


def loaded_on_another_gpu(kernel: str) -> bool:
    """Warn and return True if `kernel`, which loads once per process, was first used on another GPU."""
    import torch  # noqa: PLC0415

    if not torch.cuda.is_initialized():
        return False
    gpu = torch.cuda.current_device()
    if gpu == _FIRST_GPU.setdefault(kernel, gpu):
        return False
    warnings.warn(f"opt_core: the {kernel} kernel only runs on one GPU per process, so other GPUs use slower code.")
    return True


def keep_float32_sums() -> None:
    """Keep cuBLAS fp16 accumulation off for accuracy, ignoring later requests to enable it."""
    core = sys.modules.get("torch._C")
    if hasattr(core, "_set_cublas_allow_fp16_accumulation"):
        _ignore_fp16_accumulation(core._get_cublas_allow_fp16_accumulation())
        core._set_cublas_allow_fp16_accumulation(False)
        core._set_cublas_allow_fp16_accumulation = _ignore_fp16_accumulation


@functools.lru_cache(None)
def _ignore_fp16_accumulation(on) -> None:
    if on:
        print(
            "[opt_core] NOTE torch's allow_fp16_accumulation stays off in this process, as it would "
            "make this kit less accurate",
            file=sys.stderr,
            flush=True,
        )
