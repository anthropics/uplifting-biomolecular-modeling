#!/usr/bin/env python3
"""Build the prebuilt triangle attention extension for this torch, Python and GPU.

Also write a manifest and confirm that a fresh interpreter loads the build. Run on the target GPU
with nvcc on PATH:

    python build_prebuilt.py [--out DIR] [--copy-to DIR] [--note TEXT]
"""

import argparse, glob, json, os, shutil, subprocess, sys, sysconfig, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
PKG = os.path.basename(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "prebuilt"))
    ap.add_argument("--copy-to", default="", help="Also copy the build output to this directory.")
    ap.add_argument("--note", default="", help="Free text to record in manifest.json, such as the builder or machine.")
    a = ap.parse_args()
    import torch
    import importlib

    T = importlib.import_module(PKG)  # Import this package by its directory name.
    key = T.stack_key()
    dst = os.path.join(a.out, key)
    os.makedirs(dst, exist_ok=True)
    bdir = tempfile.mkdtemp(prefix="triattn_build_")
    t0 = time.time()
    mod = T.build_ext(build_dir=bdir, verbose=True)
    built = time.time() - t0
    sos = glob.glob(os.path.join(bdir, T.EXT_NAME + "*.so"))
    assert len(sos) == 1, sos
    so_name = T.EXT_NAME + ".so"
    shutil.copy2(sos[0], os.path.join(dst, so_name))
    T._EXT = mod
    hashes = T.bake_loadcheck(os.path.join(dst, "loadcheck.pt"))
    nvcc = subprocess.run("nvcc --version | tail -1", shell=True, capture_output=True, text=True).stdout.strip()
    man = {
        "so": so_name,
        "module_name": T.EXT_NAME,
        "so_sha256": T._sha(os.path.join(dst, so_name)),
        "stack_key": key,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python_soabi": sysconfig.get_config_var("SOABI"),
        "python": sys.version.split()[0],
        "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability()),
        "nvcc": nvcc,
        "nvcc_flags": T.NVCC_FLAGS,
        "source_sha256": T.source_sha256(),
        "loadcheck_sha256_16": hashes,
        "loadcheck_cases": list(hashes),
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_s": round(built, 1),
        "note": a.note,
    }
    json.dump(man, open(os.path.join(dst, "manifest.json"), "w"), indent=1, sort_keys=True)
    print(f"[build_prebuilt] wrote {dst}: {os.listdir(dst)} ({built:.0f}s build)")
    # Check that a fresh interpreter loads the prebuilt extension and passes every bitwise check.
    code = (
        f"import sys, json, importlib; sys.path.insert(0, {os.path.dirname(HERE)!r}); T = "
        f"importlib.import_module({PKG!r}); r = T.install(prebuilt_root={os.path.abspath(a.out)!r}); "
        "print(json.dumps(r, default=str)); assert r['route'] == 'prebuilt' and r['loadcheck']['ok'] and "
        "all(c.get('bitwise') for c in r['loadcheck']['cases'].values()), r"
    )
    r = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code], cwd=os.path.dirname(HERE), capture_output=True, text=True
    )
    print(
        "[build_prebuilt] install check in a new process:",
        r.stdout.strip()[-1500:],
        r.stderr.strip()[-600:] if r.returncode else "",
    )
    if r.returncode:
        sys.exit("[build_prebuilt] failed to load the prebuilt binary in a new process (see output above)")
    if a.copy_to:
        cdst = os.path.join(a.copy_to, key)
        os.makedirs(a.copy_to, exist_ok=True)
        if os.path.exists(cdst):
            shutil.rmtree(cdst)
        shutil.copytree(dst, cdst)
        print(f"[build_prebuilt] copied to {cdst}")
    print("[build_prebuilt] OK", key, man["so_sha256"][:16])


if __name__ == "__main__":
    main()
