"""Write JIT_IDENTITY.json for a Triton cache folder. Run this after all kernels are compiled.

Usage: python -m chrombpnet_k1.cache_identity <cache_dir>"""

import os
import json
import hashlib
import sys, json
from .forward import build_cache_record


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 2
    rec = build_cache_record(argv[0])
    print(
        json.dumps({k: rec[k] for k in ("triton", "torch", "cudnn", "device", "kernels_sha256_16")}, indent=1),
        "entries",
        len(rec.get("entries") or []),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())


def kernels_jit_sources(path):
    """Return [(name, source)] for the @triton.jit functions in kernels.py."""
    import ast

    src = open(path).read()
    t = ast.parse(src)
    out = []
    for n in t.body:
        if isinstance(n, ast.FunctionDef):
            for d in n.decorator_list:
                name = (
                    d.attr
                    if isinstance(d, ast.Attribute)
                    else (
                        d.id
                        if isinstance(d, ast.Name)
                        else (
                            (getattr(d.func, "attr", None) or getattr(d.func, "id", None))
                            if isinstance(d, ast.Call)
                            else None
                        )
                    )
                )
                if name == "jit":
                    out.append((n.name, ast.get_source_segment(src, n)))
                    break
    return out


def kernels_jit_sha256_16(path):
    return hashlib.sha256("\n".join(f"{n}\n{s}" for n, s in kernels_jit_sources(path)).encode()).hexdigest()[:16]


def pin_gate(torch_dir, list_name="triton_cache_of_record.json"):
    """Raise unless every cache in `list_name` was built from the current kernels.py."""
    kp = os.path.join(torch_dir, "chrombpnet_k1", "kernels.py")
    mine = hashlib.sha256(open(kp, "rb").read()).hexdigest()[:16]
    mine_jit = kernels_jit_sha256_16(kp)
    lst = json.load(open(os.path.join(torch_dir, list_name)))
    report = []
    bad = []
    for e in lst.get("entries", []):
        d = os.path.join(torch_dir, e["dir"])
        rp = os.path.join(d, "JIT_IDENTITY.json")
        if not os.path.isfile(rp):
            bad.append(f"{e['dir']}: no JIT_IDENTITY.json")
            continue
        r = json.load(open(rp))
        theirs = r.get("kernels_sha256_16")
        theirs_jit = r.get("kernels_jit_sha256_16")
        row = {
            "dir": e["dir"],
            "arch": e.get("arch"),
            "record_kernels_sha256_16": theirs,
            "package_kernels_sha256_16": mine,
            "record_kernels_jit_sha256_16": theirs_jit,
            "package_kernels_jit_sha256_16": mine_jit,
            "pin_equal": theirs == mine,
        }
        report.append(row)
        if theirs != mine:
            bad.append(
                f"{e['dir']} ({e.get('arch')}): built for checksum {theirs}, found {mine} (kernel sources "
                f"{'match' if theirs_jit == mine_jit else 'differ' if theirs_jit else 'unknown'}: "
                f"{theirs_jit} vs {mine_jit})"
            )
    if bad:
        raise RuntimeError(
            "The precompiled kernels do not match kernels.py: "
            + "; ".join(bad)
            + ". Rebuild the cache from the current kernels.py."
        )
    return report
