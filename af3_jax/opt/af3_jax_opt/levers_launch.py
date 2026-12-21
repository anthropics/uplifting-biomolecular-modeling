#!/usr/bin/env python
"""Run a script as __main__ with the Pallas optimizations applied.

Usage: levers_launch.py <levers dir> <script.py> [flags...]
"""

import hashlib
import os
import runpy
import sys

PREFIX = "[af3-jax-opt]"


# Defined here because this script's interpreter doesn't have the kit's package installed.
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install(levers_dir, script):
    """Apply the Pallas optimizations from `levers_dir` and log which are active."""
    levers_dir, script = os.path.abspath(levers_dir), os.path.abspath(script)
    module = os.path.join(levers_dir, "af3_pallas_levers.py")
    for p in (module, script):
        if not os.path.isfile(p):
            sys.exit(f"{PREFIX} LEVERS FAILED: no such file {p}")
    sys.path.insert(0, os.path.dirname(script))
    sys.path.insert(0, levers_dir)
    import af3_pallas_levers  # noqa: E402

    levers = af3_pallas_levers.apply_levers()
    active = sorted(k for k in levers if not k.startswith("_"))
    print(
        f"{PREFIX} LEVERS active={'+'.join(active) or 'none'} af3_pallas_levers.py={sha256(module)} "
        f"script={os.path.basename(script)} sha256={sha256(script)}",
        flush=True,
    )
    return levers


def main(argv):
    if len(argv) < 3 or not argv[2].endswith(".py"):
        sys.exit(f"usage: {os.path.basename(argv[0])} <pallas patches dir> <script.py> [flags...]")
    script = os.path.abspath(argv[2])
    install(argv[1], script)
    from fpf_launch import install_cache_key, install_template_guard

    install_cache_key()  # Install before the script compiles anything.
    install_template_guard()
    sys.argv = [script] + list(argv[3:])
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv)
