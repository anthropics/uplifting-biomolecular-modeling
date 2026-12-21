"""Load prebuilt CUDA cubins with the driver API and launch them on torch's current stream.

Kernels are never compiled at run time. A shipped cubin is used only if its source key and SHA-256
match the manifest.

    python ef2_nvjit.py cubins    # check shipped cubins on the CPU
"""

import ctypes
import hashlib
import os
import sys
import sysconfig
import tempfile
import time

__all__ = [
    "NvjitUnavailable", "include_dirs", "nvrtc_version", "header_versions", "shipped_dir", "shipped_manifest",
    "source_key", "shipped_cubin", "compile_cubin", "Cubin", "Kernel", "TensorMap", "require_device", "toolchain",
    "build_all", "check_shipped", "kernel_specs", "ptxas_stats", "require_spill_free", "elf_sections",
    "elf_sections_equal", "PREBUILD_MODULES", "records",
]

PREFIX = "[esmfold2-opt] nvrtc:"
ARCH = "sm_90a"
PREBUILD_MODULES = ()  # Modules that define `nvrtc_sources()`.
HERE = os.path.dirname(os.path.abspath(__file__))
SHIPPED_ROOT = os.path.join(HERE, "prebuilt")  # Shipped cubins and manifests, one directory per architecture.
MANIFEST = "manifest.json"
_STATE = dict(incs=None, nvrtc_version=None, header_versions=None)
_RECORDS = []  # One record per cubin loaded or compiled in this process.


class NvjitUnavailable(RuntimeError):
    """Raised when a kernel cannot be compiled, loaded or launched."""


def _nvidia_cu13_include():
    """Return the CUDA 13 wheels' include directory in the `nvidia` namespace package."""
    cands = []
    try:
        import nvidia

        cands += [os.path.join(d, "cu13", "include") for d in list(getattr(nvidia, "__path__", []))]
    except ImportError:
        pass
    cands += [os.path.join(sysconfig.get_paths()[k], "nvidia", "cu13", "include") for k in ("platlib", "purelib")]
    for d in cands:
        if os.path.isdir(os.path.join(d, "cccl")):
            return d
    return cands[0] if cands else os.path.join(sysconfig.get_paths()["platlib"], "nvidia", "cu13", "include")


def include_dirs():
    """Return the CUTLASS, CCCL and CUDA include directories for NVRTC."""
    if _STATE["incs"] is not None:
        return _STATE["incs"]
    try:
        import cutlass_library
    except ImportError:
        raise NvjitUnavailable(
            "ef2_nvjit: nvidia-cutlass (cutlass_library) is not installed: CuTe headers not found. See "
            "environment/requirements.lock for the required version."
        ) from None
    d_cu13 = _nvidia_cu13_include()
    d_cutlass = os.path.join(os.path.dirname(cutlass_library.__file__), "source", "include")
    d_cccl = os.path.join(d_cu13, "cccl")
    d_cuda = d_cu13
    for d, probe, wheel in (
        (d_cutlass, "cute/tensor.hpp", "nvidia-cutlass"),
        (d_cccl, "cuda/std/cstdint", "nvidia-cuda-cccl"),
        (d_cuda, "cuda_bf16.h", "nvidia-cuda-runtime"),
    ):
        if not os.path.exists(os.path.join(d, probe)):
            raise NvjitUnavailable(
                f"ef2_nvjit: header {probe} not found under {d} (wheel {wheel}, required version listed in "
                "environment/requirements.lock)"
            )
    _STATE["incs"] = [d_cutlass, d_cccl, d_cuda]
    return _STATE["incs"]


def header_versions():
    """Return versions of the wheels whose contents affect compiled cubins."""
    if _STATE["header_versions"] is None:
        from importlib import metadata

        out = {}
        for dist in ("nvidia-cutlass", "nvidia-cuda-cccl", "nvidia-cuda-runtime", "nvidia-cuda-nvrtc"):
            try:
                out[dist] = metadata.version(dist)
            except metadata.PackageNotFoundError:
                out[dist] = "absent"
        _STATE["header_versions"] = out
    return dict(_STATE["header_versions"])


def _drv():
    try:
        from cuda.bindings import driver as cu
    except ImportError as e:
        raise NvjitUnavailable(f"ef2_nvjit: cuda.bindings (the cuda-bindings wheel) is not importable: {e}") from None
    return cu


def _nvrtc():
    try:
        from cuda.bindings import nvrtc
    except ImportError as e:
        raise NvjitUnavailable(
            f"ef2_nvjit: cuda.bindings.nvrtc (the cuda-bindings / nvidia-cuda-nvrtc wheels) is not importable: {e}"
        ) from None
    return nvrtc


def _chk(res, what="call"):
    """Unpack a cuda-python result, raising NvjitUnavailable on a failing status."""
    if isinstance(res, tuple):
        err, vals = res[0], res[1:]
    else:
        err, vals = res, ()
    mod = type(err).__module__ or ""
    name = type(err).__name__
    if name == "CUresult":
        cu = _drv()
        if err != cu.CUresult.CUDA_SUCCESS:
            _, ename = cu.cuGetErrorName(err)
            raise NvjitUnavailable(
                f"ef2_nvjit: CUDA driver error {ename.decode() if isinstance(ename, bytes) else ename} in {what}"
            )
    elif name == "nvrtcResult":
        nvrtc = _nvrtc()
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise NvjitUnavailable(f"ef2_nvjit: NVRTC error {err} in {what}")
    elif "cuda" in mod:
        raise NvjitUnavailable(f"ef2_nvjit: unexpected status {err!r} in {what}")
    return vals[0] if len(vals) == 1 else vals


def nvrtc_version():
    if _STATE["nvrtc_version"] is None:
        _STATE["nvrtc_version"] = tuple(int(v) for v in _chk(_nvrtc().nvrtcVersion(), "nvrtcVersion"))
    return _STATE["nvrtc_version"]


def require_device(smem_bytes=0, who="ef2_nvjit"):
    """Return the current GPU's properties, raising unless it is sm_90 with enough shared memory."""
    import torch

    if not torch.cuda.is_available():
        raise NvjitUnavailable(f"{who}: no CUDA device found (the kernel requires {ARCH})")
    dev = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (dev.major, dev.minor) != (9, 0):
        raise NvjitUnavailable(
            f"{who}: {dev.name} is sm_{dev.major}{dev.minor}; the kernel runs only on {ARCH} (compute "
            "capability 9.0: H100, H200)"
        )
    optin = int(getattr(dev, "shared_memory_per_block_optin", 232448))
    if smem_bytes and smem_bytes > optin:
        raise NvjitUnavailable(
            f"{who}: needs {smem_bytes} B of dynamic shared memory per block, {dev.name} allows {optin} B"
        )
    return dev


def shipped_dir(arch=ARCH, root=None):
    return os.path.join(root or SHIPPED_ROOT, arch)


def shipped_manifest(arch=ARCH, root=None):
    """Load the manifest for `arch`, or {} if it is absent or unreadable."""
    p = os.path.join(shipped_dir(arch, root), MANIFEST)
    try:
        with open(p, encoding="utf-8") as f:
            import json

            m = json.load(f)
        return m if isinstance(m, dict) else {}
    except (OSError, ValueError):
        return {}


def toolchain():
    """Return (True, None) if NVRTC and the header wheels are usable, else (False, reason)."""
    try:
        include_dirs()
        nvrtc_version()
        return True, None
    except NvjitUnavailable as e:
        return False, str(e)


# ptxas -v changes the cubin's .note.nv.tkinfo section, so statistics come from a separate build
# that must match in every other section.
PTXAS_VERBOSE = "--ptxas-options=-v"
TKINFO_NOTE = ".note.nv.tkinfo"


def elf_sections(data):
    """Return {name: (type, sha256)} for each section of an ELF64 little-endian cubin."""
    import struct

    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise NvjitUnavailable("ef2_nvjit: not an ELF64 little-endian object")
    (e_shoff,) = struct.unpack_from("<Q", data, 0x28)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    hdrs = [struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    st = hdrs[e_shstrndx]
    strtab = data[st[4] : st[4] + st[5]]
    out = {}
    for name_off, typ, flags, addr, off, size, link, info, align, entsize in hdrs:
        name = strtab[name_off : strtab.index(b"\0", name_off)].decode()
        body = b"" if typ == 8 else data[off : off + size]  # SHT_NOBITS has no file content.
        out[name] = (typ, hashlib.sha256(body).hexdigest())
    return out


def elf_sections_equal(a, b, ignore=(TKINFO_NOTE,)):
    """Return (equal, differing sections) for two cubins, skipping sections in `ignore`."""
    sa, sb = elf_sections(a), elf_sections(b)
    names = sorted((set(sa) | set(sb)) - set(ignore))
    diff = [n for n in names if sa.get(n) != sb.get(n)]
    return (not diff), diff


def ptxas_stats(log):
    """Parse registers, stack, spills and advisories from a ptxas log. Missing numbers are None."""
    import re

    st = dict(
        regs=None,
        stack_bytes=None,
        spill_stores=None,
        spill_loads=None,
        c7512=("C7512" in (log or "")),
        lines=[],
        diagnostics=[],
    )
    for ln in (log or "").splitlines():
        if "ptxas" in ln or "bytes stack frame" in ln:
            st["lines"].append(ln.strip())
        m = re.search(r"\((C7\d\d\d)\)\s*(.*)$", ln)
        if m:
            st["diagnostics"].append(dict(code=m.group(1), text=m.group(2).strip()[:240]))
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", ln)
        if m:
            v = [int(t) for t in m.groups()]
            st["stack_bytes"] = max(st["stack_bytes"] or 0, v[0])
            st["spill_stores"] = max(st["spill_stores"] or 0, v[1])
            st["spill_loads"] = max(st["spill_loads"] or 0, v[2])
        m = re.search(r"Used (\d+) registers", ln)
        if m:
            st["regs"] = max(st["regs"] or 0, int(m.group(1)))
    return st


def require_build_policy(st, tag, spill_free=True):
    """Reject builds with missing ptxas statistics, or with disallowed spills or advisories."""
    if spill_free:
        return require_spill_free(st, tag)
    missing = [k for k in ("stack_bytes", "spill_stores", "spill_loads") if st.get(k) is None]
    if missing:
        raise NvjitUnavailable(f"ef2_nvjit: {tag}: the build log has no ptxas statistics ({', '.join(missing)})")
    bad = [f"{d['code']}({d['text'][:60]})" for d in st.get("diagnostics", []) if d["code"] != "C7517"]
    if bad:
        raise NvjitUnavailable(
            f"ef2_nvjit: {tag}: ptxas advisories {', '.join(bad)} in the build log (only C7517 is "
            "accepted), no cubin written"
        )
    return st


def require_spill_free(st, tag):
    """Raise unless ptxas reports no stack, no spills and no advisory other than C7517."""
    missing = [k for k in ("stack_bytes", "spill_stores", "spill_loads") if st.get(k) is None]
    if missing:
        raise NvjitUnavailable(
            f"ef2_nvjit: {tag}: no ptxas statistics in the build log ({', '.join(missing)}; built without "
            f"{PTXAS_VERBOSE}?), cannot verify that the build is spill-free"
        )
    bad = [f"{k}={st[k]}" for k in ("stack_bytes", "spill_stores", "spill_loads") if st[k] != 0]
    bad += [f"{d['code']}({d['text'][:60]})" for d in st.get("diagnostics", []) if d["code"] != "C7517"]
    if bad:
        raise NvjitUnavailable(f"ef2_nvjit: {tag}: build is not spill-free ({', '.join(bad)}), no cubin written")
    return st


def compile_options(arch=ARCH, macros=None, opts=()):
    """Return NVRTC options, excluding include paths, which vary by install."""
    options = [f"--gpu-architecture={arch}", "-std=c++17", "-default-device"]
    if str(arch).endswith("a"):
        options += ["-DCUTE_ARCH_MMA_SM90A_ENABLED", "-DCUTLASS_ARCH_MMA_SM90A_ENABLED=1"]
    options += [f"-D{k}={v}" for k, v in sorted((macros or {}).items())]
    options += [str(o) for o in opts]
    return options


def source_key(src, options):
    """Hash the kernel source and compile options. Needs no toolchain."""
    return hashlib.sha256((src + "\n" + "\n".join(options)).encode()).hexdigest()


def cubin_key(src, options, ver=None, headers=None):
    """Hash the source key together with the NVRTC and header wheel versions."""
    ver = nvrtc_version() if ver is None else ver
    headers = header_versions() if headers is None else headers
    text = (
        source_key(src, options)
        + "\n"
        + f"nvrtc={ver}"
        + "\n"
        + ",".join(f"{k}={v}" for k, v in sorted(headers.items()))
    )
    return hashlib.sha256(text.encode()).hexdigest()[:24]


def source_key_text(options):
    return ""


def stem_of(name):
    return os.path.splitext(os.path.basename(name))[0]


def cubin_filename(name, key):
    return f"{stem_of(name)}-{key}.cubin"


class Cubin:
    """Cubin bytes and where they came from."""

    __slots__ = (
        "data", "name", "tag", "key", "sha256", "source", "path", "secs", "log", "arch", "nvrtc", "options", "manifest",
        "skey", "ptxas", "spill_free",
    )

    def __init__(self, data, name, tag, key, source, path, secs, log, arch, nvrtc, options):
        self.data, self.name, self.tag, self.key = bytes(data), name, tag, key
        self.sha256 = hashlib.sha256(self.data).hexdigest()
        self.source, self.path, self.secs, self.log, self.arch, self.nvrtc, self.options = (
            source,
            path,
            float(secs),
            log,
            arch,
            tuple(nvrtc),
            list(options),
        )
        self.manifest = {}
        self.skey = source_key_text(options)  # Placeholder until the caller sets the real source key.
        self.ptxas = {}
        self.spill_free = True

    def record(self):
        return dict(
            tag=self.tag,
            name=self.name,
            file=(os.path.basename(self.path) if self.path else cubin_filename(self.name, self.key)),
            sha256=self.sha256,
            source=self.source,
            path=self.path,
            secs=round(self.secs, 1),
            arch=self.arch,
            nvrtc=f"{self.nvrtc[0]}.{self.nvrtc[1]}",
            bytes=len(self.data),
            source_key=self.skey,
        )


def records():
    return [dict(r) for r in _RECORDS]


def _say(text):
    print(f"{PREFIX} {text}", file=sys.stderr, flush=True)


def _nvrtc_compile(src, name, options):
    """Compile source with NVRTC and return (cubin bytes, log)."""
    nvrtc = _nvrtc()
    prog = _chk(nvrtc.nvrtcCreateProgram(src.encode(), name.encode(), 0, [], []), "nvrtcCreateProgram")
    try:
        res = nvrtc.nvrtcCompileProgram(prog, len(options), [o.encode() for o in options])
        err = res[0] if isinstance(res, tuple) else res
        log_size = _chk(nvrtc.nvrtcGetProgramLogSize(prog), "nvrtcGetProgramLogSize")
        log = b" " * log_size
        _chk(nvrtc.nvrtcGetProgramLog(prog, log), "nvrtcGetProgramLog")
        log = log.decode(errors="replace").strip("\x00").strip()
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            lines = log.split("\n")
            hits = [k for k, l in enumerate(lines) if " error" in l or l.startswith("error")]
            excerpt = "\n".join("\n".join(lines[max(0, k - 2) : k + 4]) for k in hits[:6]) or log[-3000:]
            raise NvjitUnavailable(f"ef2_nvjit: NVRTC compilation of {name} failed ({err}):\n{excerpt}")
        size = _chk(nvrtc.nvrtcGetCUBINSize(prog), "nvrtcGetCUBINSize")
        cubin = b" " * size
        _chk(nvrtc.nvrtcGetCUBIN(prog, cubin), "nvrtcGetCUBIN")
        return bytes(cubin), log
    finally:
        nvrtc.nvrtcDestroyProgram(prog)


def _write_atomic(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def shipped_cubin(src, name="kernel.cu", arch=ARCH, macros=None, opts=(), verbose=True, tag=None, audited_sha256=None):
    """Return the verified shipped cubin for this source and options. Never compiles."""
    tag = tag or name
    options = compile_options(arch, macros, opts)
    man = shipped_manifest(arch)
    ent = (man.get("cubins") or {}).get(stem_of(name))
    where = shipped_dir(arch)
    if not ent:
        raise NvjitUnavailable(
            f"ef2_nvjit: {tag}: no shipped cubin for {stem_of(name)} in {where} (manifest "
            f"{'absent' if not man else 'has ' + ','.join(sorted(man.get('cubins') or {})) or 'no entries'}). Build "
            "it with driver/prebuilt/build_prebuilt.py."
        )
    skey = source_key(src, options)
    if ent.get("source_key") != skey:
        raise NvjitUnavailable(
            f"ef2_nvjit: {tag}: shipped cubin {ent.get('file')} was built from source key "
            f"{str(ent.get('source_key'))[:12]}, but the {stem_of(name)} source in this checkout has source key "
            f"{skey[:12]}. Rebuild it with driver/prebuilt/build_prebuilt.py."
        )
    path = os.path.join(where, ent.get("file") or "")
    if not os.path.isfile(path):
        raise NvjitUnavailable(
            f"ef2_nvjit: {tag}: the manifest in {where} lists {ent.get('file')}, but the file is absent "
            "(incomplete kit checkout)"
        )
    with open(path, "rb") as f:
        data = f.read()
    try:  # Check the cubin against the SHA256SUMS file in its directory.
        from opt_core.gates import BINARY_SUMS, binary_refusal, binary_sums_for  # noqa: PLC0415
    except ImportError as e:
        raise NvjitUnavailable(
            f"ef2_nvjit: {tag}: cannot verify cubin {path}: failed to import the SHA256SUMS check from opt_core ({e})"
        )
    why = (
        binary_refusal(path, data)
        if binary_sums_for(path) is not None
        else f"not listed in any {BINARY_SUMS} file in {where}"
    )
    if why:
        raise NvjitUnavailable(f"ef2_nvjit: {tag}: shipped cubin {path} is not usable: {why}")
    sha = hashlib.sha256(data).hexdigest()
    if sha != ent.get("cubin_sha256"):
        raise NvjitUnavailable(
            f"ef2_nvjit: {tag}: shipped cubin {path} has sha256 {sha[:12]}, expected "
            f"{str(ent.get('cubin_sha256'))[:12]}. Rebuild it with driver/prebuilt/build_prebuilt.py."
        )
    if audited_sha256 and sha != audited_sha256:
        raise NvjitUnavailable(f"ef2_nvjit: {tag}: cubin {path} has sha256 {sha[:12]}, expected {audited_sha256[:12]}")
    rec = {k: ent.get(k) for k in ("stack_bytes", "spill_stores", "spill_loads")}
    strict = bool(ent.get("spill_free_required", True))
    if (
        any(v is None for v in rec.values())
        or (strict and any(int(v) != 0 for v in rec.values()))
        or any(d.get("code") != "C7517" for d in (ent.get("diagnostics") or []))
    ):
        raise NvjitUnavailable(
            f"ef2_nvjit: {tag}: the manifest in {where} does not record an acceptable build for {ent.get('file')} "
            f"(stack_bytes/spill_stores/spill_loads = {rec}, spill-free required = {strict}, advisories "
            f"{[d.get('code') for d in (ent.get('diagnostics') or [])]})"
        )
    nv = tuple(int(v) for v in str(ent.get("nvrtc") or "0.0").split(".")[:2]) if ent.get("nvrtc") else (0, 0)
    cub = Cubin(data, name, tag, skey[:24], "shipped", path, 0.0, "", arch, nv, options)
    cub.manifest = dict(ent)
    cub.skey = skey
    cub.ptxas = dict(rec, regs=ent.get("regs_ptxas"), c7512=bool(ent.get("c7512")))
    _RECORDS.append(cub.record())
    if verbose:
        _say(
            f"{tag}: loaded bundled cubin {os.path.basename(path)} from {where} (sha256 {sha[:12]}, {len(data)} B, "
            f"nvrtc {ent.get('nvrtc')}, source key {str(ent.get('source_key'))[:12]}, "
            f"{ent.get('regs_ptxas')} registers, stack {rec['stack_bytes']} B, spill "
            f"{rec['spill_stores']}/{rec['spill_loads']} B)"
        )
    return cub


def compile_cubin(
    src,
    name="kernel.cu",
    arch=ARCH,
    macros=None,
    opts=(),
    verbose=True,
    tag=None,
    dest_dir=None,
    spill_free=True,
    audited_sha256=None,
):
    """Compile a cubin with NVRTC into `dest_dir`, for the build script only."""
    tag = tag or name
    options = compile_options(arch, macros, opts)
    dopts = " ".join(o for o in options if o.startswith("-D") and "ARCH_MMA" not in o) or "no -D"
    ok, why_tool = toolchain()
    if not ok:
        raise NvjitUnavailable(f"ef2_nvjit: {tag}: cannot build with NVRTC in this interpreter ({why_tool})")
    ver = nvrtc_version()
    incs = include_dirs()
    key = cubin_key(src, options, ver, header_versions())
    fn = cubin_filename(name, key)
    if verbose:
        _say(f"{tag}: compiling {name} with NVRTC {ver[0]}.{ver[1]} for {arch} ({dopts}) ...")
    t0 = time.time()
    data, log = _nvrtc_compile(src, name, options + [f"-I{d}" for d in incs])  # Cubin to ship.
    # Same build with ptxas -v, for statistics only.
    twin, twin_log = _nvrtc_compile(src, name, options + [PTXAS_VERBOSE] + [f"-I{d}" for d in incs])
    secs = time.time() - t0
    same, diff = elf_sections_equal(data, twin)
    if not same:
        raise NvjitUnavailable(
            f"ef2_nvjit: {tag}: the ptxas statistics build differs from the shipped build outside {TKINFO_NOTE} "
            f"(sections {diff}), no cubin written"
        )
    st = require_build_policy(ptxas_stats(twin_log), tag, spill_free)
    st["twin_sha256"] = hashlib.sha256(twin).hexdigest()
    st["twin_note"] = (
        f"ptxas statistics read from a twin build with {PTXAS_VERBOSE}; every ELF section but "
        f"{TKINFO_NOTE} identical to the shipped cubin"
    )
    log = (log or "") + "\n---- statistics twin (" + PTXAS_VERBOSE + ") ----\n" + (twin_log or "")
    dest = dest_dir or tempfile.mkdtemp(prefix="ef2_nvjit_")
    path = os.path.join(dest, fn)
    if audited_sha256 and hashlib.sha256(data).hexdigest() != audited_sha256:
        raise NvjitUnavailable(
            f"ef2_nvjit: {tag}: build has sha256 {hashlib.sha256(data).hexdigest()[:12]} ({len(data)} B, nvrtc "
            f"{ver[0]}.{ver[1]}), expected {audited_sha256[:12]}, no cubin written. The toolchain, headers or options "
            "differ. Compare with elf_sections before shipping a different cubin."
        )
    _write_atomic(path, data)
    with open(path[:-6] + ".log", "w") as f:
        f.write(log or "")
    cub = Cubin(data, name, tag, key, "compiled", path, secs, log, arch, ver, options)
    cub.skey = source_key(src, options)
    cub.ptxas = st
    cub.spill_free = bool(spill_free)
    _RECORDS.append(cub.record())
    if verbose:
        _say(
            f"{tag}: compiled in {secs:.1f}s and saved to {path} (sha256 {cub.sha256[:12]}, {len(data)} B; ptxas: "
            f"{st['regs']} registers, stack {st['stack_bytes']} B, spill {st['spill_stores']}/{st['spill_loads']} "
            f"B){(' log: ' + log[-800:]) if log else ''}"
        )
    return cub


class TensorMap:
    """TMA descriptor for a 2-D to 5-D tensor view.

    `dims` and `box` are innermost first, `strides_bytes` covers dims 1 and up, and `swizzle` is 0,
    32, 64 or 128 bytes.
    """

    def __init__(self, tensor, dims, strides_bytes, box, swizzle=128, dtype="bf16", l2=128, keep=True):
        cu = _drv()
        dt = {
            "bf16": cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            "f32": cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
            "f16": cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
        }[dtype]
        sw = {
            0: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
            32: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B,
            64: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B,
            128: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        }[swizzle]
        l2p = {
            0: cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
            64: cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_64B,
            128: cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            256: cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        }[l2]
        rank = len(dims)
        if not (2 <= rank <= 5 and len(strides_bytes) == rank - 1 and len(box) == rank):
            raise NvjitUnavailable(
                f"ef2_nvjit.TensorMap: rank {rank} dims/strides/box {dims}/{strides_bytes}/{box} inconsistent"
            )
        ptr = tensor.data_ptr() if hasattr(tensor, "data_ptr") else int(tensor)
        if ptr % 16:
            raise NvjitUnavailable("ef2_nvjit.TensorMap: the TMA base address must be 16-byte aligned")
        self.tm = _chk(
            cu.cuTensorMapEncodeTiled(
                dt,
                rank,
                ptr,
                [cu.cuuint64_t(d) for d in dims],
                [cu.cuuint64_t(s) for s in strides_bytes],
                [cu.cuuint32_t(b) for b in box],
                [cu.cuuint32_t(1)] * rank,
                cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
                sw,
                l2p,
                cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            ),
            "cuTensorMapEncodeTiled",
        )
        buf = (ctypes.c_uint64 * 16)()
        ctypes.memmove(buf, int(self.tm.getPtr()), 128)
        self.cbuf = buf
        # Use keep=False for activation buffers so the descriptor does not keep them alive.
        self.keep = tensor if keep else None


class Kernel:
    """A function loaded from a cubin, called as `k(grid, block, *args, stream=None)`."""

    def __init__(self, cubin, func_name, smem_bytes=0, cluster=None):
        import torch

        cu = _drv()
        torch.cuda.init()
        torch.empty(1, device="cuda")  # Ensure a current CUDA context.
        data = cubin.data if isinstance(cubin, Cubin) else bytes(cubin)
        self.module = _chk(cu.cuModuleLoadData(data), f"cuModuleLoadData({func_name})")
        self.func = _chk(cu.cuModuleGetFunction(self.module, func_name.encode()), f"cuModuleGetFunction({func_name})")
        if smem_bytes > 48 * 1024:
            _chk(
                cu.cuFuncSetAttribute(
                    self.func, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes
                ),
                "cuFuncSetAttribute(smem)",
            )
        self.smem = smem_bytes
        self.cluster = tuple(cluster) if cluster else None
        if self.cluster and (self.cluster[0] * self.cluster[1] * self.cluster[2]) > 8:
            _chk(
                cu.cuFuncSetAttribute(
                    self.func, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1
                ),
                "cuFuncSetAttribute(cluster)",
            )
        self.regs = _chk(
            cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, self.func),
            "cuFuncGetAttribute(regs)",
        )
        self.lmem = _chk(
            cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.func),
            "cuFuncGetAttribute(lmem)",
        )
        man = (cubin.manifest or {}) if isinstance(cubin, Cubin) else {}
        strict = bool(man.get("spill_free_required", True)) if man else bool(getattr(cubin, "spill_free", True))
        if strict and int(self.lmem) != 0:
            raise NvjitUnavailable(
                f"ef2_nvjit: {func_name}: the loaded kernel uses {int(self.lmem)} B of local memory per thread "
                "(register spill or stack), but it must be spill-free"
            )
        # Register and local memory use must match the manifest's recorded values.
        for key, got in (("regs", int(self.regs)), ("spill_bytes", int(self.lmem))):
            want = man.get(key)
            if want is not None and int(want) != got:
                raise NvjitUnavailable(
                    f"ef2_nvjit: {func_name}: the loaded kernel reports {key}={got}, but the manifest records "
                    f"{int(want)}. This cubin is not verified with this driver."
                )
        self.name = func_name
        self.cubin_sha256 = cubin.sha256 if isinstance(cubin, Cubin) else hashlib.sha256(data).hexdigest()
        self.source = cubin.source if isinstance(cubin, Cubin) else "bytes"
        self.compile_secs = cubin.secs if isinstance(cubin, Cubin) else 0.0
        self.log = cubin.log if isinstance(cubin, Cubin) else ""

    def evidence(self):
        """Return the cubin hash, source, arch and resource usage for logging."""
        return dict(
            cubin=self.cubin_sha256[:12],
            cubin_source=self.source,
            regs=int(self.regs),
            spill_bytes=int(self.lmem),
            smem=int(self.smem),
            arch=ARCH,
        )

    def max_active_clusters(self, grid_x, block_x):
        cu = _drv()
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid_x, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block_x, 1, 1
        cfg.sharedMemBytes = self.smem
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        attr.value.clusterDim.x, attr.value.clusterDim.y, attr.value.clusterDim.z = self.cluster or (1, 1, 1)
        cfg.attrs = [attr]
        cfg.numAttrs = 1
        return _chk(cu.cuOccupancyMaxActiveClusters(self.func, cfg), "cuOccupancyMaxActiveClusters")

    def __call__(self, grid, block, *args, smem=None, stream=None):
        import torch

        cu = _drv()
        holders, ptrs = [], []
        for a in args:
            if isinstance(a, torch.Tensor):
                h = ctypes.c_uint64(a.data_ptr())
            elif isinstance(a, TensorMap):
                h = a.cbuf
            elif isinstance(a, bool):
                h = ctypes.c_int32(int(a))
            elif isinstance(a, int):
                h = ctypes.c_int32(a)
            elif isinstance(a, float):
                h = ctypes.c_float(a)
            elif isinstance(
                a, (ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64, ctypes.c_float, ctypes.c_double, ctypes.c_uint32)
            ):
                h = a
            elif a is None:
                h = ctypes.c_uint64(0)
            else:
                raise TypeError(f"ef2_nvjit.Kernel: unsupported argument type {type(a)}")
            holders.append(h)
            ptrs.append(ctypes.addressof(h))
        arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        st = stream if stream is not None else torch.cuda.current_stream().cuda_stream
        sm = self.smem if smem is None else smem
        if self.cluster:
            cfg = cu.CUlaunchConfig()
            cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid
            cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block
            cfg.sharedMemBytes = sm
            cfg.hStream = cu.CUstream(st)
            attr = cu.CUlaunchAttribute()
            attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            attr.value.clusterDim.x, attr.value.clusterDim.y, attr.value.clusterDim.z = self.cluster
            cfg.attrs = [attr]
            cfg.numAttrs = 1
            _chk(cu.cuLaunchKernelEx(cfg, self.func, arr, 0), f"cuLaunchKernelEx({self.name})")
        else:
            _chk(
                cu.cuLaunchKernel(self.func, grid[0], grid[1], grid[2], block[0], block[1], block[2], sm, st, arr, 0),
                f"cuLaunchKernel({self.name})",
            )
        return holders


def kernel_specs(modules=PREBUILD_MODULES):
    """Return the build specs from each module's nvrtc_sources()."""
    import importlib

    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    out = []
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        for spec in mod.nvrtc_sources():
            out.append(dict(spec, module=mod_name))
    return out


def check_shipped(arch=ARCH, modules=PREBUILD_MODULES):
    """Verify shipped cubins against this kit's kernel sources, without a GPU."""
    specs = kernel_specs(modules)
    if not specs:
        return []
    man = shipped_manifest(arch)
    if not man.get("cubins"):
        raise NvjitUnavailable(
            f"ef2_nvjit: cubin manifest {os.path.join(shipped_dir(arch), MANIFEST)} is missing, unreadable or empty. "
            "Create it with driver/prebuilt/build_prebuilt.py."
        )
    out = []
    for spec in specs:
        cub = shipped_cubin(
            spec["src"],
            spec["name"],
            arch=arch,
            macros=spec.get("macros"),
            opts=tuple(spec.get("opts") or ()),
            verbose=False,
            tag=spec.get("tag") or spec["name"],
            audited_sha256=spec.get("audited_sha256"),
        )
        out.append(
            dict(
                cub.record(),
                module=spec["module"],
                regs=cub.manifest.get("regs"),
                regs_ptxas=cub.manifest.get("regs_ptxas"),
                stack_bytes=cub.manifest.get("stack_bytes"),
                spill_stores=cub.manifest.get("spill_stores"),
                spill_loads=cub.manifest.get("spill_loads"),
                loadcheck=cub.manifest.get("loadcheck"),
            )
        )
    return out


def build_all(dest, arch=ARCH, modules=PREBUILD_MODULES, verbose=True):
    """Compile every kernel spec with NVRTC into `dest`. Needs no GPU."""
    out = []
    for spec in kernel_specs(modules):
        cub = compile_cubin(
            spec["src"],
            spec["name"],
            arch=arch,
            macros=spec.get("macros"),
            opts=tuple(spec.get("opts") or ()),
            verbose=verbose,
            tag=spec.get("tag") or spec["name"],
            dest_dir=dest,
            spill_free=bool(spec.get("spill_free", True)),
            audited_sha256=spec.get("audited_sha256"),
        )
        out.append((spec, cub))
    return out


def _main(argv):
    import argparse

    ap = argparse.ArgumentParser(prog="ef2_nvjit.py", description="Check that the shipped sm_90a cubins are intact.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser(
        "cubins",
        help=(
            "Check that each shipped cubin exists and matches its manifest entry and the current "
            "kernel source. No GPU needed."
        ),
    )
    sub.add_parser("list", help="Print the manifest entries of the shipped cubins.")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        man = shipped_manifest()
        for stem, ent in sorted((man.get("cubins") or {}).items()):
            print(
                f"{PREFIX} shipped {shipped_dir()}/{ent.get('file')} sha256={str(ent.get('cubin_sha256'))[:12]} "
                f"bytes={ent.get('bytes')} source_key={str(ent.get('source_key'))[:12]} nvrtc={ent.get('nvrtc')} "
                f"regs={ent.get('regs')} spill_bytes={ent.get('spill_bytes')} smem={ent.get('smem')}",
                file=sys.stderr,
            )
        return 0
    try:
        recs = check_shipped()
    except NvjitUnavailable as e:
        print(f"{PREFIX} ERROR: shipped cubin check did not pass: {e}", file=sys.stderr)
        return 1
    print(
        f"{PREFIX} shipped cubins in {shipped_dir()} match this checkout: "
        + ", ".join(
            f"{r['file']} sha256={r['sha256'][:12]} ({r['bytes']} B, source_key={r['source_key'][:12]}, ptxas "
            f"regs={r['regs_ptxas']} stack={r['stack_bytes']} spill={r['spill_stores']}/{r['spill_loads']}, "
            f"device regs={r['regs']})"
            for r in recs
        ),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
