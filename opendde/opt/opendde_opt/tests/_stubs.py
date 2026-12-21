"""Stub upstream `opendde` and `runner` packages for CPU tests without torch."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

TREE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
with open(os.path.join(TREE, "stock", "PINS.json")) as _fh:
    PINNED = json.load(_fh)["upstream"]["version"]
ADMIT_ALL = (
    f"import opendde_opt.registry as _R, opendde_opt.stack as _S; _R.TESTED_ON[{PINNED!r}] = frozenset(_R.LEVERS); "
    "_R.LINES_ON_HOLD.clear(); _S.stack_mismatch = lambda tree=None: None\n"
)


def make_site(root: str, version: str = PINNED, with_runner: bool = True) -> str:
    """Create `<root>/site` with the stub packages and return its path.

    Put the returned path first on sys.path or PYTHONPATH so it shadows any installed package.
    """
    site = os.path.join(root, "site")
    os.makedirs(os.path.join(site, "opendde", "model"), exist_ok=True)
    open(os.path.join(site, "opendde", "__init__.py"), "w").write("")
    open(os.path.join(site, "opendde", "version.py"), "w").write(f'__version__ = "{version}"\n')
    open(os.path.join(site, "opendde", "model", "__init__.py"), "w").write("")
    open(os.path.join(site, "opendde", "model", "opendde.py"), "w").write(
        "class OpenDDE:\n"
        "    def __init__(self, *a, **kw):\n        pass\n"
        + "".join(
            f"    def {m}(self, *a, **kw):\n        return None\n"
            for m in (
                "run_sample_diffusion_stage",
                "prepare_diffusion_cache_for_sampling",
                "expand_to_structural_tokens",
                "get_pairformer_output",
                "select_pair_output_branch",
                "run_confidence_head_stage",
                "run_confidence_head",
                "compute_distogram_contact_probs",
                "_bound_pairformer_chunk_size",
                "_main_inference_loop",
                "forward",
            )
        )
    )
    os.makedirs(os.path.join(site, "opendde", "model", "triangular"), exist_ok=True)
    open(os.path.join(site, "opendde", "model", "triangular", "__init__.py"), "w").write("")
    open(os.path.join(site, "opendde", "model", "triangular", "triangular.py"), "w").write(
        textwrap.dedent("""
        class TriangleMultiplicationOutgoing:
            def forward(self, z, mask=None, **kw):
                return ("stock_out", z)
        class TriangleMultiplicationIncoming:
            def forward(self, z, mask=None, **kw):
                return ("stock_in", z)
        """)
    )
    di = os.path.join(site, f"opendde-{version}.dist-info")
    os.makedirs(di, exist_ok=True)
    open(os.path.join(di, "METADATA"), "w").write(f"Metadata-Version: 2.1\nName: opendde\nVersion: {version}\n")
    open(os.path.join(di, "RECORD"), "w").write("")
    if with_runner:
        os.makedirs(os.path.join(site, "runner"), exist_ok=True)
        open(os.path.join(site, "runner", "__init__.py"), "w").write(
            textwrap.dedent("""
            import sys
            SHIM_LOADED_DURING_BODY = "odde_served_levers" in sys.modules  # The hook must run after the body of this module.
            """)
        )
        open(os.path.join(site, "runner", "inference.py"), "w").write(
            textwrap.dedent("""
            class InferenceRunner:
                def __init__(self, configs=None):
                    self.configs = configs
                    self.model = object()
            """)
        )
        open(os.path.join(site, "runner", "cli.py"), "w").write(
            textwrap.dedent("""
            def opendde_cli():
                pass
            """)
        )
        open(os.path.join(site, "runner", "batch_inference.py"), "w").write(
            textwrap.dedent("""
            from runner.cli import opendde_cli                       # upstream re-exports the same group object here
            from runner.inference import InferenceRunner
            def get_default_runner(**kw):
                return InferenceRunner(kw)
            """)
        )
    return site


def run_py(
    code: str, env: dict | None = None, cwd: str | None = None, pythonpath: list[str] | None = None
) -> subprocess.CompletedProcess:
    e = dict(os.environ)
    for k in list(e):
        if k.startswith(("ODDE_", "OPENDDE_OPT", "DIT_", "CUEQ_", "CUBLAS_", "PYTORCH_CUDA")):
            e.pop(k)
    e.update(env or {})
    e["MODEL_OPT"] = TREE
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    e.pop("PYTHONPATH", None)
    if pythonpath:
        e["PYTHONPATH"] = os.pathsep.join(pythonpath + ([e["PYTHONPATH"]] if e.get("PYTHONPATH") else []))
    return subprocess.run([sys.executable, "-c", code], env=e, cwd=cwd, capture_output=True, text=True, timeout=120)


def fake_stock_cli(args) -> int:
    import json as _json

    def last(*flags):
        v = None
        for i, a in enumerate(args[:-1]):
            if a in flags:
                v = args[i + 1]
        return v

    out, q = last("-o", "--out_dir"), last("-i", "--input")
    seeds = [s for s in str(last("--seeds") or "101").split(",") if s]
    n = int(last("--sample", "-e") or 5)
    for j in _json.load(open(q)):
        for s in seeds:
            d = os.path.join(out, j["name"], f"seed_{s}", "predictions")
            os.makedirs(d, exist_ok=True)
            for k in range(n):
                open(os.path.join(d, f"{j['name']}_seed_{s}_sample_{k}.cif"), "w").write("data_stub\n")
    return 0


def weights_root(dirpath: str) -> str:
    from opendde_opt import frozen

    sizes = frozen.managed_sizes(TREE)  # Upstream checks CCD file sizes, so stubs match them.
    for rel in frozen.REQUIRED_FILES:
        p = os.path.join(dirpath, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p):
            with open(p, "wb") as fh:
                if rel in sizes:
                    fh.truncate(sizes[rel])
                else:
                    fh.write(b"x")
    return dirpath


TEARDOWN_SIGSEGV = -11  # A CPU process using torch and Triton may segfault at exit.


def verdict_ok(r, line: str, rc: int = 0) -> bool:
    if line not in r.stdout:
        return False
    return r.returncode == rc or r.returncode == TEARDOWN_SIGSEGV
