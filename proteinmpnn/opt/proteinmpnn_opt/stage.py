"""Stage kit files into a scratch directory and build the low-memory worker.

The kit's own files are not modified. The low-memory worker inlines lowmem.py and runs the staged worker.
"""

from __future__ import annotations

import os
import shutil
from typing import Dict

from . import core_gate

core_gate()

# Imported after core_gate() because some of these modules import opt_core.
from . import lowmem, modes, stack  # noqa: E402

OVERLAY_BASE = ("mpnn_worker2.py",)
LOWMEM_WORKER = "mpnn_worker2_lowmem.py"  # Low-memory worker script: lowmem.py followed by LAUNCHER.
LAUNCHER = """
import os, sys
os.environ["MPNN_UTILS_DIR"] = {utils_dir!r}
sys.path.insert(0, {worker_dir!r})
import mpnn_worker2, protein_mpnn_utils
mpnn_worker2.decoding_order_mask = mask_attend
mpnn_worker2.main(lowmem_sites=install(protein_mpnn_utils) + ["Worker.decoder_scores", "Worker.sample"])
"""


def _copytree(src: str, dst: str) -> int:
    shutil.copytree(
        src, dst, symlinks=False, dirs_exist_ok=False, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    for folder, _, _ in os.walk(dst):  # The kit's own folders may be write-protected.
        os.chmod(folder, 0o700)
    return sum(len(fs) for _, _, fs in os.walk(dst))


def stage_base(stage_dir: str) -> Dict[str, str]:
    """Copy the kit directories, stage the workers, and return the staged paths."""
    os.makedirs(stage_dir, exist_ok=True)
    paths: Dict[str, str] = {}
    for sub in (modes.PARSER_DIR, modes.WORKER_DIR):
        src, dst = os.path.join(stack.kit_home(), sub), os.path.join(stage_dir, sub)
        _copytree(src, dst)
        paths[sub] = dst
    parser, worker = paths[modes.PARSER_DIR], paths[modes.WORKER_DIR]
    for f in OVERLAY_BASE:
        src, dst = os.path.join(worker, "addon", f), os.path.join(parser, "kit", f)
        shutil.copy2(src, dst)
    paths["worker"] = os.path.join(parser, "kit", "mpnn_worker2.py")
    paths.update(stage_lowmem(paths))
    paths["fast_parse"] = os.path.join(parser, "kit", "fast_parse.py")
    return paths


def stage_lowmem(paths: Dict[str, str]) -> Dict[str, str]:
    """Write the low-memory worker next to the staged one and return {"worker_lowmem": path}."""
    worker_dir = os.path.dirname(os.path.abspath(paths["worker"]))
    with open(lowmem.__file__, encoding="utf-8") as fh:
        src = fh.read() + LAUNCHER.format(utils_dir=os.path.join(stack.stock_dir(), "src"), worker_dir=worker_dir)
    dst = os.path.join(os.path.dirname(paths["worker"]), LOWMEM_WORKER)
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(src)
    return {"worker_lowmem": dst}


def remove(stage_dir: str) -> None:
    shutil.rmtree(stage_dir, ignore_errors=True)
