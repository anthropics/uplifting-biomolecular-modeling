"""Build a GPU venv that runs xfold's run_alphafold.py.

The torch venv lacks alphafold3 and absl, and the JAX venv has a CPU-only torch. By default this
copies the JAX venv and overlays every distribution from the torch venv. The overlay assumes both
venvs use the same CPython and numpy versions.

    python -P -m af3_torch_opt.stock_venv --dest <dir> [--jax-venv <venv> --torch-venv <venv> --jax-repo <checkout>]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional

from . import stack

PREFLIGHT = (
    "import json, sys; import alphafold3.cpp, alphafold3.model.post_processing, alphafold3.data.featurisation, "
    "alphafold3.common.folding_input, alphafold3.model.components.base_model, alphafold3.model.diffusion.model, "
    "alphafold3.model.features, alphafold3.data.pipeline, jax, absl.app, absl.flags, numpy, torch, triton; "
    "print(json.dumps({'python': sys.version.split()[0], 'torch': torch.__version__, 'triton': "
    "triton.__version__, 'jax': jax.__version__, 'numpy': numpy.__version__, 'cuda_available': "
    "torch.cuda.is_available(), 'cuda': torch.version.cuda}))"
)


COMPAT = {  # Shim modules for names that xfold's run_alphafold.py imports.
    "alphafold3/model/components/base_model.py": (
        "from typing import Any, Mapping\n"
        "from alphafold3.model.model import InferenceResult\n"
        "from alphafold3.model import model as _model\n"
        "ModelResult = getattr(_model, 'ModelResult', Mapping[str, Any])\n"
    ),
    "alphafold3/model/diffusion/__init__.py": "",
    "alphafold3/model/diffusion/model.py": "from alphafold3.model.model import Model as Diffuser\n",
}


def write_compat(dest: str) -> List[str]:
    site = site_packages(dest)
    written = []
    for rel, body in COMPAT.items():
        p = os.path.join(site, rel)
        if os.path.exists(p):
            raise SystemExit(f"stock_venv: cannot add the compatibility module {p}, because that file already exists")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w", encoding="utf-8").write(body)
        written.append(rel)
    return written


def site_packages(venv: str) -> str:
    cands = sorted(d for d in __import__("glob").glob(os.path.join(venv, "lib", "python3.*", "site-packages")))
    if len(cands) != 1:
        raise SystemExit(f"stock_venv: expected one site-packages under {venv}, found {cands}")
    return cands[0]


def distributions(site: str) -> Dict[str, dict]:
    """Map each installed distribution to its dist-info dir and the files in its RECORD."""
    out = {}
    for d in sorted(os.listdir(site)):
        if not d.endswith(".dist-info"):
            continue
        name = d[: -len(".dist-info")].split("-")[0].lower().replace("_", "-")
        rec = os.path.join(site, d, "RECORD")
        files = []
        if os.path.isfile(rec):
            for ln in open(rec, encoding="utf-8", errors="replace"):
                p = ln.split(",")[0].strip()
                if p and not p.startswith(".."):
                    files.append(p)
        out[name] = {"dist_info": d, "files": files}
    return out


def _remove(site: str, files: List[str]) -> int:
    n = 0
    tops = set()
    for rel in files:
        p = os.path.join(site, rel)
        tops.add(rel.split("/")[0])
        if os.path.isfile(p) or os.path.islink(p):
            os.remove(p)
            n += 1
    for t in sorted(tops):
        p = os.path.join(site, t)
        if os.path.isdir(p):
            for d, dirs, fs in os.walk(p, topdown=False):
                if not os.listdir(d):
                    os.rmdir(d)
    return n


def overlay(jax_venv: str, torch_venv: str, dest: str) -> dict:
    t0 = time.time()
    if os.path.exists(dest):
        raise SystemExit(f"stock_venv: {dest} already exists. Choose a new directory for --dest.")
    shutil.copytree(jax_venv, dest, symlinks=True)
    site_d, site_t = site_packages(dest), site_packages(torch_venv)
    base, top = distributions(site_d), distributions(site_t)
    replaced, added = [], []
    for name, info in top.items():
        if name in base:
            _remove(site_d, base[name]["files"])
            shutil.rmtree(os.path.join(site_d, base[name]["dist_info"]), ignore_errors=True)
            replaced.append({"dist": name, "from": base[name]["dist_info"], "to": info["dist_info"]})
        else:
            added.append(info["dist_info"])
        seen = set()
        for rel in info["files"]:
            top_ = rel.split("/")[0]
            if top_ in seen:
                continue
            seen.add(top_)
            src, dst = os.path.join(site_t, top_), os.path.join(site_d, top_)
            if os.path.isdir(src):
                if os.path.isdir(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst, symlinks=True)
            elif os.path.isfile(src):
                shutil.copy2(src, dst)
    return {
        "strategy": "overlay",
        "jax_venv": jax_venv,
        "torch_venv": torch_venv,
        "dest": dest,
        "replaced": replaced,
        "added": added,
        "compose_s": round(time.time() - t0, 1),
    }


def uv_install(torch_venv: str, jax_repo: str, dest: str) -> dict:
    t0 = time.time()
    shutil.copytree(torch_venv, dest, symlinks=True)
    py = os.path.join(dest, "bin", "python")
    cmd = ["uv", "pip", "install", "--python", py, jax_repo, "absl-py"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return {
        "strategy": "uv",
        "torch_venv": torch_venv,
        "jax_repo": jax_repo,
        "dest": dest,
        "cmd": cmd,
        "rc": r.returncode,
        "tail": (r.stdout + r.stderr)[-2000:],
        "compose_s": round(time.time() - t0, 1),
    }


def preflight(dest: str) -> dict:
    py = os.path.join(dest, "bin", "python")
    r = subprocess.run(
        [py, "-P", "-c", PREFLIGHT], capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    )
    rep = {"rc": r.returncode, "stderr_tail": r.stderr[-1500:]}
    if r.returncode == 0:
        rep.update(json.loads(r.stdout.strip().splitlines()[-1]))
    return rep


def venv_of(python: Optional[str]) -> Optional[str]:
    return os.path.dirname(os.path.dirname(python)) if python else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", required=True)
    ap.add_argument("--jax-venv", default=venv_of(stack.jax_python()), help="the JAX venv to copy (default: AF3_TORCH_JAX_PY's venv)")
    ap.add_argument("--torch-venv", default=venv_of(stack.torch_python()), help="the PyTorch venv whose packages are added to the copy (default: AF3_TORCH_PY's venv)")
    ap.add_argument("--jax-repo", default=stack.jax_repo(), help="path to the sokrypton/alphafold3 checkout, for --strategy uv (default: AF3_TORCH_JAX_REPO)"); ap.add_argument("--strategy", choices=("overlay", "uv"), default="overlay")
    ap.add_argument("--expect-torch", default=None, help="fail unless the new environment has this version of PyTorch")
    a = ap.parse_args(argv)
    need = (
        (("--jax-venv", "AF3_TORCH_JAX_PY", a.jax_venv), ("--torch-venv", "AF3_TORCH_PY", a.torch_venv))
        if a.strategy == "overlay"
        else (("--torch-venv", "AF3_TORCH_PY", a.torch_venv), ("--jax-repo", "AF3_TORCH_JAX_REPO", a.jax_repo))
    )
    missing = [f"{flag} (or {var})" for flag, var, val in need if not val]
    if missing:
        ap.error("the following are required: " + ", ".join(missing))
    rec = (
        overlay(a.jax_venv, a.torch_venv, a.dest)
        if a.strategy == "overlay"
        else uv_install(a.torch_venv, a.jax_repo, a.dest)
    )
    rec["compat_modules"] = write_compat(a.dest)
    rec["preflight"] = preflight(a.dest)
    ok = rec["preflight"]["rc"] == 0 and (a.expect_torch is None or rec["preflight"].get("torch") == a.expect_torch)
    rec["ok"] = ok
    json.dump(rec, open(os.path.join(a.dest, "stock_venv.json"), "w"), indent=1)
    print(
        json.dumps(
            {k: rec[k] for k in ("strategy", "dest", "compose_s", "compat_modules", "ok")}
            | {"preflight": {k: v for k, v in rec["preflight"].items() if k != "stderr_tail"}}
        )
    )
    if not ok:
        print(rec["preflight"]["stderr_tail"], file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
