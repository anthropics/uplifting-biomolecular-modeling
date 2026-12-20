"""Run xfold's `run_alphafold.py` CLI.

The data pipeline is disabled, so inputs must already include MSAs and templates.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import stat as stat_mode
import tarfile
import tempfile
import time
from typing import List, Optional

from opt_core.gates import sha256_file

from . import stack
from .report import emit, line

ENV_STOCK_PY = "AF3_TORCH_STOCK_PY"
ARCHIVE_MEMBER = "run_alphafold.py"
LAUNCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stock_launch.py")
LAUNCHER_COMPAT = "of3.OF3=True,loaders-as-lists,cached_ccd-as-Ccd"
PASS_THROUGH_FLAGS = ("--run_data_pipeline=false",)
# Match log lines printed by the upstream archive's run_alphafold.py.
#
# The two patterns are the archive's format strings.
UPSTREAM_FOLD_RX = re.compile(r"^Processing fold input (?P<name>.+?)\s*$")
UPSTREAM_SEED_RX = re.compile(
    r"^Running model inference for seed (?P<seed>-?\d+) took\s+(?P<t>\d+(?:\.\d+)?) seconds\.\s*$"
)


def kit_patches() -> str:
    """Return IDs of declared patches to the bundled xfold package, or 'none'."""
    return (
        ",".join(
            p["id"]
            for p in stack.pins()["kit_patches"]["patches"]
            if any(t.startswith("af3_torch/xfold/") for t in p["touches"])
        )
        or "none"
    )


def stock_item_teer(emit_line=None):
    """Return a log-line callback that emits one STOCK-ITEM line per (fold, seed) timing."""
    state = {"name": None}
    items = []

    def on_line(raw: str) -> None:
        text = raw.rstrip("\n")
        m = UPSTREAM_FOLD_RX.match(text)
        if m:
            state["name"] = m.group("name")
            return
        m = UPSTREAM_SEED_RX.match(text)
        if m:
            rec = (state["name"] if state["name"] is not None else "UNKNOWN", int(m.group("seed")), float(m.group("t")))
            items.append(rec)
            (emit_line or (lambda **kv: emit(line("STOCK-ITEM", **kv))))(
                name=rec[0], seed=rec[1], inference_s=m.group("t")
            )

    on_line.items = items
    return on_line


def stock_python() -> Optional[str]:
    return os.environ.get(ENV_STOCK_PY) or None


def interpreter_refusal(stock_py: str, uid: Optional[int] = None, lstat=os.lstat, stat=os.stat) -> Optional[str]:
    """Return why the `stock_py` interpreter should not run, or None.

    Unless running as root, paths must be owned by root or the current user. Directories must not be
    world-writable.
    """
    uid = os.geteuid() if uid is None else uid
    entry = stack.absolute(stock_py)
    bindir = os.path.dirname(entry)
    venv = os.path.dirname(bindir)
    for p, st in ((entry, lstat(entry)), (entry, stat(entry)), (bindir, lstat(bindir)), (venv, lstat(venv))):
        if uid != 0 and st.st_uid not in (uid, 0):
            return (
                f"{ENV_STOCK_PY}={stock_py}: {p} belongs to uid {st.st_uid}, but must belong to you (uid {uid}) or "
                "root. Change its owner, or create your own environment with 'python -P -m af3_torch_opt.stock_venv "
                f"--dest DIR' and set {ENV_STOCK_PY}=DIR/bin/python"
            )
        if p != entry and stat_mode.S_ISDIR(st.st_mode) and st.st_mode & 0o002:
            return (
                f"{ENV_STOCK_PY}={stock_py}: {p} is writable by others (mode {st.st_mode & 0o7777:04o}). Fix "
                f"this with: chmod o-w {p}"
            )
    return None


def venv_record(stock_py: str) -> dict:
    p = os.path.join(os.path.dirname(os.path.dirname(stock_py)), "stock_venv.json")
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}


def extract_cli(work: str) -> dict:
    """Extract `run_alphafold.py` from the pinned upstream archive into `work`."""
    up = stack.pins()["upstream"]
    arch = up["archive"]
    src = os.path.join(stack.home(), "stock", arch["file"])
    if not os.path.isfile(src):
        raise FileNotFoundError(
            f"stock/{arch['file']} not found. Run 'bash run.sh install' to download it from "
            f"{up['repo']}/archive/{up['commit']}.tar.gz"
        )
    os.makedirs(work, exist_ok=True)
    with tarfile.open(src) as t:
        members = [m for m in t.getmembers() if m.name.count("/") == 1 and m.name.endswith("/" + ARCHIVE_MEMBER)]
        if len(members) != 1:
            raise RuntimeError(f"{src}: expected one <root>/{ARCHIVE_MEMBER}, found {[m.name for m in members]}")
        data = t.extractfile(members[0]).read()
    path = os.path.join(work, ARCHIVE_MEMBER)
    open(path, "wb").write(data)
    return {
        "path": path,
        "archive": arch["file"],
        "member": members[0].name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
    }


def argv_for(
    stock_py: str, cli_path: str, json_path: Optional[str], input_dir: Optional[str], output_dir: str
) -> List[str]:
    """Build the command for one CLI process.

    The CLI keeps only the last `--json_path`, so pass one input per process.
    """
    if bool(json_path) == bool(input_dir):
        raise ValueError("exactly one of json_path and input_dir must be given")
    argv = [stock_py, LAUNCH, cli_path]
    argv += ["--json_path", json_path] if json_path else ["--input_dir", input_dir]
    argv += ["--output_dir", output_dir, "--model_dir", stack.checkpoint_path()]
    argv += list(PASS_THROUGH_FLAGS)
    return argv


def env_for() -> dict:
    env = stack.model_process_env()
    env["PYTHONPATH"] = os.path.join(stack.kit_home(), "af3_torch")
    return env


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json_path", type=stack.input_path, action="append", default=[], help="an input JSON file (can be repeated; each runs in its own process)")
    p.add_argument("--input_dir", type=stack.input_path, default=None, help="a directory of input JSON files (cannot be combined with --json_path)")
    p.add_argument("--output_dir", required=True)


def run(a, run_step) -> int:
    """Run the upstream CLI once per `--json_path`, or once on `--input_dir`."""
    if not a.json_path and not a.input_dir:
        emit(line("USAGE", error="no input files. Use --json_path or --input_dir."))
        return 2
    if a.json_path and a.input_dir:
        emit(line("USAGE", error="--json_path and --input_dir cannot be used together"))
        return 2
    if a.input_dir and not os.path.isdir(a.input_dir):
        if not (folders := sorted(filter(os.path.isdir, glob.glob(a.input_dir)))):
            emit(line("USAGE", error=f"--input_dir is not a folder: {a.input_dir}"))
            return 2
        emit(
            f"{stack.PREFIX} NOTE There is no folder {a.input_dir}, so --input_dir is read as a pattern. It "
            f"matches {', '.join(folders)}."
        )
    stock_py = stock_python()
    # The kit's interpreters aren't used here, so they need not be executable.
    why = [w for w in stack.gates() if not w.startswith(("AF3_TORCH_PY=", "AF3_TORCH_JAX_PY="))]
    if not stock_py or not os.access(stock_py, os.X_OK):
        why.append(
            f"{ENV_STOCK_PY}={stock_py or '<unset>'} is not an executable interpreter. Create one with 'python -P -m "
            f"af3_torch_opt.stock_venv --dest DIR', then set {ENV_STOCK_PY}=DIR/bin/python"
        )
    else:
        refusal = interpreter_refusal(stock_py)
        if refusal:
            why.append(refusal)
    if why:
        emit(line("NOT ACTIVE", reason="; ".join(why)))
        return 3
    # Extract the script to a private temporary directory, not --output_dir.
    with tempfile.TemporaryDirectory(prefix="af3_torch_stock.") as private:
        return _run_cli(a, run_step, stock_py, extract_cli(private))


def _run_cli(a, run_step, stock_py: str, cli: dict) -> int:
    out = stack.absolute(a.output_dir)
    work = os.path.join(out, "_stock_cli")
    os.makedirs(work, exist_ok=True)
    runs = [(stack.absolute(p), None) for p in a.json_path]
    if a.input_dir:  # Escape an existing folder's path so names like run[1] aren't treated as glob patterns.
        runs = [(None, glob.escape(stack.absolute(a.input_dir)) if os.path.isdir(a.input_dir) else a.input_dir)]
    argvs = [argv_for(stock_py, cli["path"], jp, d, out) for jp, d in runs]
    vr = venv_record(stock_py)
    weights = stack.weights_record(stack.checkpoint_path())
    emit(
        line(
            "STOCK-CLI",
            entry=cli["member"],
            cli_sha256=cli["sha256"],
            interpreter=stock_py,
            of3_layout_flag="set-by-launcher",
            launcher_sha256=sha256_file(LAUNCH),
            non_default=",".join(PASS_THROUGH_FLAGS),
            params=os.path.basename(argvs[0][argvs[0].index("--model_dir") + 1]),
            weights=stack.weights_word(weights),
            xfold_package=os.path.join(stack.kit_home(), "af3_torch", "xfold"),
            kit_patches=kit_patches(),
            launcher_compat=LAUNCHER_COMPAT,
            venv_strategy=vr.get("strategy", "?"),
            venv_compat=",".join(vr.get("compat_modules") or []) or "none",
            n_processes=len(argvs),
        )
    )
    stack.warn_unpinned(weights)
    t0 = time.time()
    rc = 0
    for i, argv in enumerate(argvs):
        rec = run_step(
            "stock_cli",
            argv,
            env_for(),
            os.path.join(work, "stock_cli.log" if len(argvs) == 1 else f"stock_cli.{i}.log"),
            None,
            on_line=stock_item_teer(),
        )
        if not rec["ok"] and rc == 0:
            rc = rec["rc"]
    emit(
        line(
            "DONE" if rc == 0 else "FAILED",
            step="stock_cli",
            rc=rc,
            n_processes=len(argvs),
            wall_s=round(time.time() - t0, 1),
            output_dir=out,
        )
    )
    return 0 if rc == 0 else 1
