"""Build the fused residual+LayerNorm extension from kernels.cu.

Usage:
    python -m esmc_opt.kits.residual_ln.build [--sm 80,90] [--out DIR]

torch is imported lazily so this module loads on hosts without it.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PIN_FILE = "EXTENSION.json"
ARCH_ENV = "TORCH_CUDA_ARCH_LIST"


def pin(kit_dir: str = HERE) -> dict:
    """Load EXTENSION.json."""
    with open(os.path.join(kit_dir, PIN_FILE)) as f:
        return json.load(f)


def recipe(kit_dir: str = HERE) -> dict:
    """Return the extension name, source, build tool and build flags from EXTENSION.json."""
    p = pin(kit_dir)
    b = dict(p["build"])
    return {
        "extension": p["extension"],
        "source": p["source"],
        "tool": b["tool"],
        "extra_cuda_cflags": list(b.get("extra_cuda_cflags") or []),
        "extra_cflags": list(b.get("extra_cflags") or []),
        "extra_ldflags": list(b.get("extra_ldflags") or []),
    }


def source_sha256(kit_dir: str = HERE) -> str:
    with open(os.path.join(kit_dir, pin(kit_dir)["source"]), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def cache_tag(kit_dir: str = HERE) -> str:
    """Hash the source and build recipe to key cached binaries."""
    with open(os.path.join(kit_dir, pin(kit_dir)["source"]), "rb") as f:
        h = hashlib.sha256(f.read())
    h.update(json.dumps(recipe(kit_dir), sort_keys=True).encode())
    return h.hexdigest()


def key_dir(key: dict) -> str:
    return f"torch{key['torch']}__cuda{key['cuda']}__sm{key['sm']}__py{key['python']}"


def arch_of(sm: str) -> str:
    """Convert sm '90' to TORCH_CUDA_ARCH_LIST form '9.0'."""
    sm = str(sm)
    if not sm.isdigit() or len(sm) < 2:
        raise ValueError(f"Invalid compute capability {sm!r}. Use digits only, such as '90' for 9.0.")
    return f"{sm[:-1]}.{sm[-1]}"


def runtime_key() -> dict:
    """Return this process's torch, CUDA, sm and Python versions (sm is '?' without a GPU)."""
    import torch

    sm = "".join(str(x) for x in torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else "?"
    return {
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda)[:4],
        "sm": sm,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
    }


def _nvcc_version(nvcc: str) -> str | None:
    try:
        out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    lines = [l.strip() for l in out.stdout.splitlines() if l.strip()]
    return lines[-1] if lines else None


def stack_cuda_include() -> list:
    """Return CUDA header dirs from torch's nvidia wheels, for toolkits without dev headers."""
    import sysconfig

    out = []
    for base in {sysconfig.get_paths().get("purelib"), sysconfig.get_paths().get("platlib")}:
        if not base:
            continue
        root = os.path.join(base, "nvidia")
        if not os.path.isdir(root):
            continue
        for d in sorted(os.listdir(root)):
            inc = os.path.join(root, d, "include")
            if d.startswith("cu") and os.path.isfile(os.path.join(inc, "cublas_v2.h")) and inc not in out:
                out.append(inc)
    return out


def toolchain() -> dict:
    """Report whether nvcc, ninja, a C++ compiler and Python headers exist."""
    import sysconfig
    import torch.utils.cpp_extension as ce

    cuda_home = ce.CUDA_HOME
    nvcc = os.path.join(cuda_home, "bin", "nvcc") if cuda_home else None
    nvcc = nvcc if nvcc and os.path.isfile(nvcc) else None
    nvcc_version = _nvcc_version(nvcc) if nvcc else None
    try:
        ninja = bool(ce.is_ninja_available())
    except Exception:  # noqa: BLE001
        ninja = False
    cxx = shutil.which("c++") or shutil.which("g++")
    inc = sysconfig.get_paths().get("include") or ""
    python_h = os.path.isfile(os.path.join(inc, "Python.h"))
    missing = []
    if not nvcc or not nvcc_version:
        missing.append(f"nvcc (the CUDA toolkit compiler; CUDA_HOME={cuda_home})")
    if not ninja:
        missing.append("ninja")
    if not cxx:
        missing.append("a host C++ compiler (c++/g++)")
    if not python_h:
        missing.append(f"the Python headers ({inc}/Python.h)")
    return {
        "cuda_home": cuda_home,
        "nvcc": nvcc,
        "nvcc_version": nvcc_version,
        "ninja": ninja,
        "cxx": cxx,
        "python_h": python_h,
        "missing": missing,
    }


def build(build_dir: str, sm: str, kit_dir: str = HERE, verbose: bool = False) -> dict:
    """Build kernels.cu for capability `sm` into `build_dir` and import it."""
    import torch.utils.cpp_extension as ce

    r = recipe(kit_dir)
    if r["tool"] != "torch.utils.cpp_extension.load":
        raise ValueError(f"{PIN_FILE}: build.tool must be 'torch.utils.cpp_extension.load'; got {r['tool']!r}")
    arch = arch_of(sm)
    os.makedirs(build_dir, exist_ok=True)
    prev = os.environ.get(ARCH_ENV)
    os.environ[ARCH_ENV] = arch
    t0 = time.time()
    try:
        mod = ce.load(
            name=r["extension"],
            sources=[os.path.join(kit_dir, r["source"])],
            extra_cflags=r["extra_cflags"],
            extra_cuda_cflags=r["extra_cuda_cflags"],
            extra_ldflags=r["extra_ldflags"],
            extra_include_paths=stack_cuda_include(),
            build_directory=build_dir,
            verbose=verbose,
            is_python_module=True,
        )
    finally:
        if prev is None:
            os.environ.pop(ARCH_ENV, None)
        else:
            os.environ[ARCH_ENV] = prev
    wall = round(time.time() - t0, 2)
    so_path = os.path.join(build_dir, r["extension"] + ".so")
    if not os.path.isfile(so_path):
        cands = sorted(f for f in os.listdir(build_dir) if f.startswith(r["extension"]) and f.endswith((".so", ".pyd")))
        if not cands:
            raise RuntimeError(f"The build finished, but {r['extension']}.so was not found in {build_dir}")
        so_path = os.path.join(build_dir, cands[0])
    with open(so_path, "rb") as f:
        so_sha = hashlib.sha256(f.read()).hexdigest()
    tc = toolchain()
    return {
        "module": mod,
        "so_path": so_path,
        "so_sha256": so_sha,
        "size": os.path.getsize(so_path),
        "wall_s": wall,
        "arch": f"{ARCH_ENV}={arch}",
        "nvcc": tc.get("nvcc_version"),
        "recipe": r,
        "cuda_include": stack_cuda_include(),
    }


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m esmc_opt.kits.residual_ln.build", description="Build the CUDA extension that exact mode uses."
    )
    ap.add_argument(
        "--sm",
        default=None,
        help=(
            "compute capabilities to build for, separated by commas (default: that of GPU 0, or "
            "80,90 if there is no GPU)"
        ),
    )
    ap.add_argument(
        "--out",
        default=None,
        help="build in this directory instead of the cache, and print the build details (one compute capability only)",
    )
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    sms = [x.strip() for x in a.sm.split(",") if x.strip()] if a.sm else None
    if a.out:
        sm = (sms or [runtime_key()["sm"]])[0]
        if sm == "?":
            print("build: no GPU found. Pass the compute capability to build for, such as --sm 90.", file=sys.stderr)
            return 2
        rec = build(os.path.abspath(a.out), sm, verbose=not a.quiet)
        rec.pop("module", None)
        print(json.dumps(rec, indent=1))
        return 0
    from esmc_opt.kits import residual_ln

    try:
        residual_ln.build_cache(sms)
    except residual_ln.KitRefused as e:
        print(f"build: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
