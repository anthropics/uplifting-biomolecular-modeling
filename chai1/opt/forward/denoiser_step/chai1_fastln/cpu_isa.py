"""Check whether a machine's CPU has the instruction sets that an AOTInductor package was built for.

PyTorch compiles a package's C++ code for the CPU that builds it, even for a GPU model. It will still load the package
on a CPU that lacks some of those instructions, where an illegal instruction can then kill the process.
"""

from __future__ import annotations

import json, os, zipfile
from typing import Dict, Optional, Tuple

WORD = "cpu_isa_mismatch"
ENV_HOST_ISA = "CHAI1_OPT_AOTI_HOST_ISA"  # Overrides the detected host ISA name, e.g. "AVX2".
# Order follows torch._inductor.cpu_vec_isa.supported_vec_isa_list, best first.
_ORDER = ("avx512 avx512_vnni amx_tile", "avx512 avx512_vnni", "avx512", "avx2")
_AVX512_FLAGS = ("avx512f", "avx512dq", "avx512vl", "avx512bw")  # Same flags as torch.cpu._is_avx512_supported.


def built_for(path: str) -> Optional[str]:
    """Return PyTorch's name for the kind of machine that the package needs, or None if that can't be read.

    The name is in upper case, with single spaces. This never raises, and runs nothing from the package.
    """
    # PyTorch's AotCodeCompiler.compile saves the name in two identical metadata files, so read either one.
    try:
        with zipfile.ZipFile(path) as archive:
            member = next(name for name in archive.namelist() if name.endswith("_metadata.json"))
            metadata = json.loads(archive.read(member))
        return " ".join(metadata["AOTI_CPU_ISA"].upper().split()) or None
    except Exception:
        return None


def loadable(package: Optional[str], host: Optional[str]) -> Optional[bool]:
    """Return whether a package can be used on a host, or None if `package` is empty.

    Both are names like those of `built_for`, in any case and spacing. Equal names give True, and names
    that say too little to tell give False.
    """
    needed = set((package or "").upper().split())
    available = set((host or "").upper().split())
    if not needed:
        return None
    # A CPU with AVX512 also runs AVX2 code, as PyTorch's choose_cpu_impl assumes.
    if "AVX512" in available:
        available.add("AVX2")
    # The host must have every instruction set in the package's name, as in PyTorch's valid_vec_isa_list.
    # True is not a guarantee: PyTorch builds with -march=native, which can add instructions that the name leaves out.
    return needed <= available


def cpuinfo_flags(text: Optional[str] = None) -> set:
    if text is None:
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except Exception:  # noqa: BLE001
            return set()
    for line in text.splitlines():
        if line.lower().startswith("flags") and ":" in line:
            return {w.strip().lower() for w in line.split(":", 1)[1].split() if w.strip()}
    return set()


def cpuinfo_isa(flags: Optional[set] = None) -> str:
    """Return torch's ISA name for this host from /proc/cpuinfo, without importing torch."""
    f = cpuinfo_flags() if flags is None else {str(x).lower() for x in flags}
    have = set()
    if "avx2" in f:
        have.add("avx2")
    if all(x in f for x in _AVX512_FLAGS):
        have.add("avx512")
    if "avx512" in have and ("avx512_vnni" in f or "avx512vnni" in f):
        have.add("avx512_vnni")
    if "amx_tile" in f:
        have.add("amx_tile")
    for cand in _ORDER:
        if all(w in have for w in cand.split()):
            return cand.upper()
    return "INVALID_VEC_ISA"


def torch_isa() -> Optional[str]:
    import sys

    t = sys.modules.get("torch")
    if t is None:
        return None
    try:
        from torch._inductor import cpu_vec_isa as V  # noqa: PLC0415

        w = " ".join(str(V.pick_vec_isa()).split()).upper()
    except Exception:  # noqa: BLE001
        try:
            w = str(t.backends.cpu.get_cpu_capability()).upper()
        except Exception:  # noqa: BLE001
            w = ""
    return w if w and w not in ("INVALID_VEC_ISA", "DEFAULT", "NO AVX") else None


_HOST: Dict[str, Tuple[str, str]] = {}


def host_isa(environ=None) -> Tuple[str, str]:
    env = os.environ if environ is None else environ
    ov = str(env.get(ENV_HOST_ISA) or "").strip()
    if ov:
        return " ".join(ov.split()).upper(), "env"
    import sys

    key = "torch" if "torch" in sys.modules else "cpuinfo"
    if key not in _HOST:
        w = torch_isa() if key == "torch" else None
        _HOST[key] = (w, "torch") if w else (cpuinfo_isa(), "cpuinfo")
    return _HOST[key]


def verdict(path: str, environ=None) -> Dict[str, object]:
    pw = built_for(path)
    hw, src = host_isa(environ)
    return {"ok": loadable(pw, hw), "package": pw, "host": hw, "source": src, "word": WORD}
