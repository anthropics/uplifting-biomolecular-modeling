#!/usr/bin/env python3
"""Build the sm_90a flash transition extension for the current Python and PyTorch ABI.

Run on an sm_90 GPU:

    CUTLASS_INC=<dir with cute/ and cutlass/>  python build_flash_prebuilt.py [--note TEXT]

Sources, nvcc flags and the PyTorch, CUDA and CUTLASS versions must match the flash_sm90a manifest.
The binary and manifest are written to flash_prebuilt/.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SEALED = os.path.join(HERE, "flash_sm90a")
STORE = os.path.join(HERE, "flash_prebuilt")


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="")
    ap.add_argument("--build-dir", default=None)
    a = ap.parse_args()
    import torch
    from torch.utils import cpp_extension

    spec = importlib.util.spec_from_file_location("sealed_build", os.path.join(SEALED, "csrc", "build.py"))
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    inc = os.environ.get("CUTLASS_INC", "")
    if not (inc and os.path.isfile(os.path.join(inc, "cute", "tensor.hpp"))):
        sys.exit("CUTLASS_INC must point at the CUTLASS include directory (cute/tensor.hpp not found)")
    sealed_key = "torch%s-cu%s" % (torch.__version__.split("+")[0], (torch.version.cuda or "none").replace(".", ""))
    sealed_man = json.load(open(os.path.join(SEALED, "prebuilt", sealed_key, "manifest.json"), encoding="utf-8"))
    src = os.path.join(SEALED, "csrc", B.SRC)
    sources = {B.SRC: _sha256(src), "build.py": _sha256(os.path.join(SEALED, "csrc", "build.py"))}
    for fn, d in sources.items():  # Build only from the sources recorded in the flash_sm90a manifest.
        if sealed_man["source_sha256"].get(fn) != d:
            sys.exit(
                "[build_flash_prebuilt] Checksum mismatch for csrc/%s: got %s..., expected %s..."
                % (fn, d[:12], sealed_man["source_sha256"].get(fn, "?")[:12])
            )
    if list(B.FLAGS_CUDA) != list(sealed_man["cuda_flags"]):
        sys.exit(
            "[build_flash_prebuilt] The nvcc flags in flash_sm90a/csrc/build.py do not match the flash_sm90a manifest."
        )
    soabi = sysconfig.get_config_var("SOABI") or ("cpython-%d%d" % sys.version_info[:2])
    key = "torch%s-%s-sm90" % (torch.__version__, soabi)
    out = os.path.join(STORE, key)
    os.makedirs(out, exist_ok=True)
    bdir = a.build_dir or tempfile.mkdtemp(prefix="build_")
    os.makedirs(bdir, exist_ok=True)
    # Compile a temporary copy, as the flash_sm90a build does.
    stage = os.path.join(tempfile.mkdtemp(), "protenix_fpf_flash_transition", "csrc")
    os.makedirs(stage, exist_ok=True)
    staged = os.path.join(stage, B.SRC)
    shutil.copy(src, staged)
    pmap = ["-Xcompiler=-ffile-prefix-map=%s=csrc" % stage, "-Xcompiler=-ffile-prefix-map=%s=cutlass" % inc]
    t0 = time.time()
    mod = cpp_extension.load(
        name=B.NAME,
        sources=[staged],
        extra_include_paths=[inc],
        extra_cuda_cflags=list(B.FLAGS_CUDA) + pmap,
        extra_cflags=["-O3", "-std=c++17"] + [f.split("=", 1)[1] for f in pmap],
        extra_ldflags=["-L/usr/local/cuda/lib64/stubs", "-lcuda"],
        build_directory=bdir,
        verbose=True,
    )
    so_name = B.NAME + ".so"
    shutil.copy(mod.__file__, os.path.join(out, so_name))
    nvcc_v = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    cutlass_ver = "?"
    vf = os.path.join(inc, "cutlass", "version.h")
    if os.path.isfile(vf):
        import re

        txt = open(vf).read()
        mm = [re.search(r"#define CUTLASS_%s (\d+)" % k, txt) for k in ("MAJOR", "MINOR", "PATCH")]
        if all(mm):
            cutlass_ver = ".".join(m.group(1) for m in mm)
    if cutlass_ver != sealed_man.get("cutlass_headers"):
        sys.exit(
            "[build_flash_prebuilt] CUTLASS header version mismatch: got %s, expected %s"
            % (cutlass_ver, sealed_man.get("cutlass_headers"))
        )
    ent = {
        "so": "%s/%s" % (key, so_name),
        "so_sha256": _sha256(os.path.join(out, so_name)),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python_tag": "cp%d%d" % sys.version_info[:2],
        "soabi": soabi,
        "arch": ["sm_90a"],
        "cuda_flags": list(B.FLAGS_CUDA),
        "cutlass_headers": cutlass_ver,
        "nvcc": nvcc_v,
        "gpu_at_build": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_s": round(time.time() - t0, 1),
        "smem_bytes": int(mod.smem_bytes()),
        "hidden_chunk": int(mod.hidden_chunk()),
        "note": a.note,
    }
    if (ent["smem_bytes"], ent["hidden_chunk"]) != (sealed_man["smem_bytes"], sealed_man["hidden_chunk"]):
        sys.exit("[build_flash_prebuilt] smem_bytes or hidden_chunk does not match the flash_sm90a manifest.")
    man_p = os.path.join(STORE, "manifest.json")
    man = (
        json.load(open(man_p, encoding="utf-8"))
        if os.path.isfile(man_p)
        else {"unit": "flash_sm90a", "module_name": B.NAME, "sources": sources, "binaries": {}}
    )
    if man.get("sources") != sources:
        sys.exit(
            "[build_flash_prebuilt] Cannot add this build to flash_prebuilt/manifest.json: the source checksums differ."
        )
    man["binaries"][key] = ent
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, sort_keys=True)
        f.write("\n")
    # Load the extension in a fresh interpreter and check SiLU against torch on all bf16 values.
    chk = r'''
import sys, json, torch
import torch.nn.functional as F
sys.path.insert(0, %r)
from opt_core.kernels import transition as T
E = T._flash_ext()
dev = torch.device("cuda")
bits = torch.arange(65536, dtype=torch.int32, device=dev).to(torch.int16).view(torch.bfloat16)
want = F.silu(bits); got = torch.empty(65536, dtype=torch.bfloat16, device=dev); E.silu_table(got)
nan2 = want.isnan() & got.isnan()
bad = int(((want.view(torch.int16) != got.view(torch.int16)) & ~nan2).sum())
print(json.dumps({"loaded_from": E.__file__, "abi_key": T.flash_abi_key(), "silu_mismatch": bad, "smem_bytes": int(E.smem_bytes()), "hidden_chunk": int(E.hidden_chunk())}))
sys.exit(1 if bad else 0)
''' % os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
    r = subprocess.run([sys.executable, "-c", chk], capture_output=True, text=True)
    print(r.stdout.strip())
    print(r.stderr.strip()[-2000:], file=sys.stderr)
    if r.returncode != 0:
        sys.exit("[build_flash_prebuilt] Load check failed in a new Python process.")
    rec = json.loads(r.stdout.strip().splitlines()[-1])
    ent["loadcheck"] = {"silu_mismatch": rec["silu_mismatch"], "fresh_interpreter": True}
    man["binaries"][key] = ent
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({"key": key, "entry": ent}, indent=1))


if __name__ == "__main__":
    main()
