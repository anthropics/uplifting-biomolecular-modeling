"""Add a `-seed` option to predict_pdb.py in a temporary copy of the checkout. Seed 0 matches upstream."""

import os
import shutil
import subprocess
import tempfile

PATCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "levers", "04_seed_switch.diff")
DRIVER = "predict_pdb.py"
FLAG = "-seed"


def seeded_dir(af2ig_dir: str) -> dict:
    dest = os.path.join(tempfile.mkdtemp(prefix="af2ig_seeded_"), "af2_initial_guess")
    try:
        shutil.copytree(af2ig_dir, dest, symlinks=True, ignore=shutil.ignore_patterns("*.npz", "*.tar", "*.pdb"))
        return _patch(dest)
    except BaseException:
        remove({"dir": dest})
        raise


def remove(seeded: dict) -> None:
    shutil.rmtree(os.path.dirname(seeded["dir"]), ignore_errors=True)


def _patch(dest: str) -> dict:
    # No fuzz, so a stale patch fails instead of corrupting the driver.
    r = subprocess.run(["patch", "-p2", "-s", "--fuzz=0", "-i", PATCH], cwd=dest, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"--seed: the patch did not apply to predict_pdb.py: {(r.stdout + r.stderr).strip()[:300]}")
    driver = os.path.join(dest, DRIVER)
    try:
        compile(open(driver, encoding="utf-8").read(), driver, "exec")
    except SyntaxError as e:
        raise RuntimeError(f"--seed: the patched predict_pdb.py does not compile: {e}") from None
    return {"dir": dest, "driver": driver}
