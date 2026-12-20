#!/usr/bin/env python3
"""Build and verify the prebuilt dit_attn_exact.so for this GPU and the installed torch.

Usage:
    python3 build_prebuilt.py [--out prebuilt/<key>]

Needs ninja and nvcc matching torch.version.cuda.
"""

import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
import torch
from opt_core.kernels.apb import dit_exact as L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--build-dir", default=None)
    a = ap.parse_args()
    from torch.utils.cpp_extension import load

    cc = torch.cuda.get_device_capability()
    arch = f"{cc[0]}{cc[1]}"
    garch = arch + "a" if cc == (9, 0) else arch  # The kernel uses sm_90a instructions (wgmma, setmaxnreg).
    key = L.stack_key()
    out = a.out or L.prebuilt_dir(key)
    modname = f"dit_attn_exact_v7_sm{arch}"
    bdir = a.build_dir or tempfile.mkdtemp(prefix="build_")
    os.makedirs(bdir, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    # Stage the source so the binary embeds no build-host paths.
    stage = os.path.join(bdir, "protenix_fpf_dit_attn_exact")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    shutil.copy(os.path.join(HERE, "csrc", "dit_attn_exact.cu"), os.path.join(stage, "dit_attn_exact.cu"))
    src = os.path.join(stage, "dit_attn_exact.cu")
    pmap = f"-ffile-prefix-map={bdir}/=./"
    flags = [
        "-O3",
        "-std=c++17",
        f"-gencode=arch=compute_{garch},code=sm_{garch}",
        "--expt-relaxed-constexpr",
        "-Xptxas=-O3",
        "-Xcompiler",
        pmap,
    ]
    t0 = time.time()
    cwd = os.getcwd()
    os.chdir(bdir)
    try:
        mod = load(
            name=modname,
            sources=[os.path.relpath(src, bdir)],
            extra_cuda_cflags=flags,
            extra_cflags=["-O3", "-std=c++17", pmap],
            build_directory=bdir,
            verbose=True,
        )
    finally:
        os.chdir(cwd)
    build_s = round(time.time() - t0, 1)
    so_built = mod.__file__
    so_name = "dit_attn_exact.so"
    blob = open(so_built, "rb").read()
    for needle in (bdir.encode(), HERE.encode(), b"/work/", os.path.expanduser("~").encode()):
        if len(needle) > 1 and needle in blob:
            sys.exit(f"build failed: the binary contains the build path {needle!r} despite -ffile-prefix-map")
    mod.init()
    sc = L.run_loadcheck(mod, None)
    if not sc["bit_equal_vs_sdpa"]:
        sys.exit(f"build check failed: output is not bit-identical to SDPA in the build process: {sc}")
    nvcc = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    man = {
        "lever": "dit_attn_exact",
        "kernel_version": str(mod.version),
        "module_name": modname,
        "so": so_name,
        "so_sha256": L._sha_file(so_built),
        "source_sha256": L.source_sha256(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "arch": [f"sm{arch}"],
        "python": sys.version.split()[0],
        "gpu": torch.cuda.get_device_name(0),
        "nvcc": nvcc,
        "nvcc_flags": [f for f in flags if f != "-Xcompiler" and not f.startswith("-ffile-prefix-map")]
        + ["-Xcompiler -ffile-prefix-map=<build dir>/=./"],
        "build_s": build_s,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "loadcheck_cases": sc["cases"],
        "loadcheck_digests": sc["digests"],
        "loadcheck_bit_equal_vs_sdpa_at_build": sc["bit_equal_vs_sdpa"],
    }
    shutil.copy(so_built, os.path.join(out, so_name + ".new"))
    # Replace atomically, since a running process may have the old file mapped.
    os.replace(os.path.join(out, so_name + ".new"), os.path.join(out, so_name))
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        f.write(f"{man['so_sha256']}  {so_name}\n")
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    open(os.path.join(out, "PROVENANCE.md"), "w").write(
        f"# dit_attn_exact prebuilt ({key})\n\n"
        f"- built from `csrc/dit_attn_exact.cu` (sha256 {man['source_sha256']['dit_attn_exact.cu']}) by "
        "`build_prebuilt.py`\n"
        f"- torch {man['torch']}, CUDA {man['cuda']}, {nvcc}; flags: {' '.join(man['nvcc_flags'])}; arch sm_{arch}; "
        f"python {man['python']}\n"
        f"- device at build: {man['gpu']}; built {man['built_utc']} in {build_s} s\n"
        f"- {so_name} sha256 {man['so_sha256']}\n"
        f"- load-time check: {sc['cases']} cases bit-identical to torch.nn.functional.scaled_dot_product_attention "
        "(fp32, memory-efficient kernel) at build; output digests recorded in manifest.json\n"
    )
    L._MOD = None
    m2 = L.load_prebuilt(key)
    print(json.dumps({"out": out, "manifest": man, "reload_loadcheck": L.STATS["loadcheck"]}, indent=1))


if __name__ == "__main__":
    main()
