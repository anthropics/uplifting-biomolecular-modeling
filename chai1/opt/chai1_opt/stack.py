"""Check files, pinned versions, weights and the GPU, then activate a Chai-1 mode.

Activation through `chai1_opt.enable()` or CHAI1_OPT must happen before the first fold.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import platform
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

from . import ActivationError, __version__
from . import det as _det
from . import _core, _servers
from . import changes, guard, hoist, letters, modes, registry
from . import alloc as _alloc
from . import precision as _precision
from . import pairtrack as _pairtrack
from . import report as _report

ENV = modes.ENV
ENV_HOME, ENV_KIT, ENV_EAGER, ENV_DSTEP, ENV_WORKER = (
    "CHAI1_OPT_HOME",
    "CHAI1_OPT_KIT",
    "CHAI1_OPT_EAGER",
    "CHAI1_OPT_DSTEP",
    "CHAI1_OPT_WORKER",
)
ENV_ESM_MEMO_SCOPE = "CHAI1_OPT_ESM_MEMO_SCOPE"
ESM_MEMO_SCOPES = ("global", "input")
# Set to 1 to reject an unpinned torch/CUDA stack. Must match ENV_STRICT_STACK in stock/check_pins.py.
ENV_STRICT_STACK = "CHAI1_OPT_STRICT_STACK"
ENV_ALLOW_PARTIAL = "CHAI1_OPT_ALLOW_PARTIAL"  # Set to 1 to allow partial activation when CHAI1_OPT enables a mode.
ENV_AOTI_HOST_ISA = "CHAI1_OPT_AOTI_HOST_ISA"  # Overrides the detected host CPU ISA for AOT packages.
# All CHAI1_OPT* variables that this package reads. Must match the list in `_autoload`.
DECLARED_ENV = (
    ENV, ENV_HOME, ENV_KIT, ENV_EAGER, ENV_DSTEP, ENV_WORKER, ENV_ESM_MEMO_SCOPE, ENV_STRICT_STACK,
    ENV_ALLOW_PARTIAL, ENV_AOTI_HOST_ISA,
)
# All CHAI1_BIG_* variables that this package reads. Must match the list in `_autoload`.
DECLARED_BIG_ENV = (
    "CHAI1_BIG_MSA_CHUNK_MIN_N",
    "CHAI1_BIG_NOGRAPH_MIN_N",
    "CHAI1_BIG_TRUNK_CHUNK_MIN_N",
    "CHAI1_BIG_OPM_CHUNK_MIN_N",
    "CHAI1_BIG_HOIST2_MAX_N",
)
ENV_LEVERS_OFF = modes.ENV_LEVERS_OFF  # Lists optimizations to disable.
UPSTREAM_DIST = "chai_lab"
TRIGGER_MODULE = "chai_lab.chai1"
ESM_MODULE = "chai_lab.data.dataset.embeddings.esm"
T0 = time.time()

_STATE: Dict[str, object] = {"report": None, "namespace": None, "eager": None}


def tree_home() -> str:
    for k in (ENV_HOME, "MODEL_OPT"):
        v = os.environ.get(k)
        # Use MODEL_OPT only if it points at this kit, since another kit may set it.
        if v and (k == ENV_HOME or os.path.isdir(os.path.join(v, "opt", "chai1_opt"))):
            return os.path.abspath(v)
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def kit_home() -> str:
    v = os.environ.get(ENV_KIT)
    return os.path.abspath(v) if v else os.path.join(tree_home(), "opt", "forward", "fast_inference")


def eager_home() -> str:
    v = os.environ.get(ENV_EAGER)
    return os.path.abspath(v) if v else os.path.join(tree_home(), "opt", "forward", "eager_trunk")


def dstep_home() -> str:
    v = os.environ.get(ENV_DSTEP)
    return os.path.abspath(v) if v else os.path.join(tree_home(), "opt", "forward", "denoiser_step")


def worker_home() -> str:
    v = os.environ.get(ENV_WORKER)
    return os.path.abspath(v) if v else os.path.join(tree_home(), "opt", "forward", "fold_worker")


def kit_pkg_dir() -> str:
    return os.path.join(kit_home(), "kit")


def driver_path() -> str:
    return os.path.join(worker_home(), modes.WORKER_RELPATH)


def eager_stack_path() -> str:
    return os.path.join(eager_home(), modes.EAGER_STACK_RELPATH)


def dstep_stackx_path() -> str:
    return os.path.join(dstep_home(), modes.DSTEP_STACKX_RELPATH)


def kit_present() -> Tuple[bool, str]:
    """Check that the kit's main source files exist."""
    p = os.path.join(kit_home(), modes.PROTO_RELPATH)
    if not os.path.isfile(p):
        return (
            False,
            f"kit file not found: {p} (set {ENV_KIT} or {ENV_HOME}; the kit is expected in opt/forward/fast_inference)",
        )
    p = os.path.join(worker_home(), modes.WORKER_RELPATH)
    if not os.path.isfile(p):
        return (
            False,
            (
                f"worker file not found: {p} (set {ENV_WORKER} or {ENV_HOME}; the worker is expected "
                "in opt/forward/fold_worker)"
            ),
        )
    p = os.path.join(eager_home(), modes.EAGER_STACK_RELPATH)
    if not os.path.isfile(p):
        return (
            False,
            (
                f"eager trunk file not found: {p} (set {ENV_EAGER} or {ENV_HOME}; the eager trunk is expected in "
                "opt/forward/eager_trunk)"
            ),
        )
    p = os.path.join(dstep_home(), modes.DSTEP_STACKX_RELPATH)
    if not os.path.isfile(p):
        return (
            False,
            (
                f"DSTEP optimization file not found: {p} (set {ENV_DSTEP} or {ENV_HOME}; the DSTEP optimization is "
                "expected in opt/forward/denoiser_step)"
            ),
        )
    return True, kit_home()


def pins() -> dict:
    with open(os.path.join(tree_home(), "stock", "PINS.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _check_pins_module():
    p = os.path.join(tree_home(), "stock", "check_pins.py")
    spec = importlib.util.spec_from_file_location("chai1_stock_check_pins", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pins_check() -> Tuple[List[str], dict]:
    """Return (errors, details) from stock/check_pins.py, allowing unpinned torch/CUDA versions."""
    return _check_pins_module().check(strict=False)


def stack_pinning(environ=None) -> dict:
    """Return a record of whether the installed torch and CUDA versions are pinned."""
    environ = os.environ if environ is None else environ
    mod = _check_pins_module()
    strict = mod.strict_stack((), environ)
    try:
        t = mod.stack_verdict(pins())
    except Exception as e:  # noqa: BLE001
        return {
            "stack_pinned": None,
            "stack_line": f"STACK unknown: stock/check_pins.py failed to check the torch and CUDA versions: {e!r}",
            "stack_strict": strict,
        }
    return {"stack_pinned": bool(t["pinned"]), "stack_line": t["line"], "stack_strict": strict}


def dist_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _metadata_cuda() -> Optional[str]:
    try:
        return _check_pins_module().torch_build()[1]
    except Exception:  # noqa: BLE001
        return None


def torch_version() -> Optional[str]:
    if "torch" in sys.modules:
        return getattr(sys.modules["torch"], "__version__", None)
    try:
        return _check_pins_module().torch_build()[0]
    except Exception:  # noqa: BLE001
        return dist_version("torch")


def gpu_info(use_torch: bool = False) -> dict:
    """Describe GPU 0 via torch if CUDA has started or `use_torch` is set, else nvidia-smi."""
    if use_torch or ("torch" in sys.modules and getattr(sys.modules["torch"].cuda, "is_initialized", lambda: True)()):
        try:
            import torch

            if torch.cuda.is_available():
                p = torch.cuda.get_device_properties(0)
                return {
                    "visible": True,
                    "name": p.name,
                    "cc": f"{p.major}.{p.minor}",
                    "mem_mib": int(p.total_memory // 2**20),
                    "source": "torch",
                    "cuda": torch.version.cuda,
                }
            return {
                "visible": False,
                "name": None,
                "cc": None,
                "mem_mib": None,
                "source": "torch",
                "cuda": torch.version.cuda,
            }
        except Exception as e:  # noqa: BLE001
            return {"visible": False, "name": None, "cc": None, "mem_mib": None, "source": f"torch: {e!r}"}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        rows = r.stdout.strip().splitlines()
        if r.returncode == 0 and rows:
            from opt_core.gates import row_of_cuda_0

            name, cc, mem = [x.strip() for x in row_of_cuda_0(rows).split(",")[:3]]
            # A MIG slice may not report its memory size.
            return {
                "visible": True,
                "name": name,
                "cc": cc,
                "mem_mib": int(mem) if mem.isdigit() else None,
                "source": "nvidia-smi",
            }
        return _driver_info() or {
            "visible": False,
            "name": None,
            "cc": None,
            "mem_mib": None,
            "source": "nvidia-smi: " + (r.stderr.strip()[:120] or "no device"),
        }
    except Exception as e:  # noqa: BLE001
        return _driver_info() or {
            "visible": False,
            "name": None,
            "cc": None,
            "mem_mib": None,
            "source": f"nvidia-smi: {e!r}",
        }


ASK_THE_DRIVER = """import ctypes as c
cuda, numbers, name = c.CDLL("libcuda.so.1"), (c.c_int * 3)(), c.create_string_buffer(99)
if not (cuda.cuInit(0) or cuda.cuDeviceGetCount(numbers) or cuda.cuDeviceGetName(name, 99, 0) or cuda.cuDeviceComputeCapability(c.byref(numbers, 4), c.byref(numbers, 8), 0)):
    print(*numbers, name.value.decode())"""


def _driver_info() -> Optional[dict]:
    """Ask the CUDA driver about GPU 0 when nvidia-smi fails.

    The query runs in a child process so that CUDA is not initialized in this one.
    """
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        if said := subprocess.run(
            [sys.executable, "-I", "-S", "-c", ASK_THE_DRIVER], capture_output=True, text=True, timeout=60
        ).stdout.strip():
            # Keep torch's allocator from calling NVML, the library behind nvidia-smi.
            os.environ.setdefault("TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC", "0")
            _, major, minor, name = said.split(maxsplit=3)
            return {
                "visible": True,
                "name": name,
                "cc": f"{major}.{minor}",
                "mem_mib": None,
                "source": "the CUDA driver",
            }
    return None


def stack_key(torch_v: Optional[str] = None, cuda: Optional[str] = None, cc: Optional[str] = None) -> str:
    """Return a stack label such as `torch2.13.0-cu130-sm90`."""
    tv = torch_v or torch_version() or "unknown"
    tv = tv.split("+")[0]
    if cuda is None:
        m = re.search(r"\+cu(\d+)", torch_v or torch_version() or "")
        cuda = m.group(1) if m else (gpu_info().get("cuda") or _metadata_cuda() or "").replace(".", "") or "unknown"
    cc = (cc or gpu_info().get("cc") or "unknown").replace(".", "")
    return f"torch{tv}-cu{str(cuda).replace('.', '')}-sm{cc}"


NO_ESM = False  # Set by `pred` for a call that won't load ESM-2.


def _weight_files(d: str) -> list:
    return [
        w
        for w in pins()["weights"]["files"]
        if not (NO_ESM and w["local"].startswith("esm/")) or os.path.isfile(os.path.join(d, w["local"]))
    ]


def weights_check(downloads_dir: Optional[str] = None) -> Tuple[bool, str, List[str]]:
    """Check that CHAI_DOWNLOADS_DIR holds the needed weight files."""
    d = downloads_dir or os.environ.get("CHAI_DOWNLOADS_DIR")
    if not d:
        return (
            False,
            (
                "CHAI_DOWNLOADS_DIR is not set. Set it to the chai-lab downloads directory that contains the "
                "weight files listed in stock/PINS.json, for example: export "
                "CHAI_DOWNLOADS_DIR=/data/chai_downloads (see README.md)"
            ),
            [],
        )
    if not os.path.isdir(d):
        return False, f"CHAI_DOWNLOADS_DIR={d} does not exist", []
    missing = [w["local"] for w in _weight_files(d) if not os.path.isfile(os.path.join(d, w["local"]))]
    if missing:
        return (
            False,
            (
                f"CHAI_DOWNLOADS_DIR={d} is missing {len(missing)} of the weight files listed in stock/PINS.json: "
                f"{missing[:3]}{'...' if len(missing) > 3 else ''}"
            ),
            missing,
        )
    return True, d, []


def esm_memo_scope(environ=None) -> str:
    """Return the scope of the ESM embedding cache, `global` (default) or `input`."""
    environ = os.environ if environ is None else environ
    v = str(environ.get(ENV_ESM_MEMO_SCOPE, "") or "global").strip().lower()
    if v not in ESM_MEMO_SCOPES:
        raise ActivationError(
            f"{ENV_ESM_MEMO_SCOPE}={environ.get(ENV_ESM_MEMO_SCOPE)!r} is not one of {'|'.join(ESM_MEMO_SCOPES)}"
        )
    return v


ESM_SCOPE_STATS = {"scope": None, "clears": 0}


def install_esm_memo_scope(chai1_mod, namespace: Optional[dict], scope: str) -> None:
    """If `scope` is `input`, clear the ESM embedding cache before each input is featurized."""
    ESM_SCOPE_STATS["scope"] = scope
    if scope != "input":
        return
    if not isinstance(namespace, dict) or "levels" not in namespace:
        raise ActivationError(
            f"{ENV_ESM_MEMO_SCOPE}=input: the namespace passed to install_esm_memo_scope is "
            "not the kit's (no `levels`), so the ESM embedding cache cannot be limited to one input"
        )
    cache = namespace.get("ESM_CACHE")
    if "W5" in set(namespace["levels"]) and not isinstance(cache, dict):
        raise ActivationError(
            f"{ENV_ESM_MEMO_SCOPE}=input: W5 is enabled but its cache (ESM_CACHE) is not in the kit's namespace, so "
            "the cache cannot be limited to one input"
        )
    cur = chai1_mod.make_all_atom_feature_context
    if getattr(cur, "chai1_opt_esm_scope", False):
        return
    orig = cur

    def make_all_atom_feature_context(*args, **kw):
        if isinstance(cache, dict):
            cache.clear()
            ESM_SCOPE_STATS["clears"] += 1
        return orig(*args, **kw)

    for attr in ("chai1_opt_lever",):  # Copy the msa_form wrapper's marker so install_msa_form still sees it.
        if hasattr(orig, attr):
            setattr(make_all_atom_feature_context, attr, getattr(orig, attr))
    make_all_atom_feature_context.chai1_opt_esm_scope = True
    make_all_atom_feature_context.__wrapped__ = orig
    chai1_mod.make_all_atom_feature_context = make_all_atom_feature_context


def esm_scope_tally_fields() -> list:
    sc = ESM_SCOPE_STATS["scope"]
    return [f"esm_memo_scope={sc} esm_memo_clears={ESM_SCOPE_STATS['clears']}"] if sc else []


MSA_FORMS: List[dict] = []


def install_msa_form(chai1_mod, mode: str = "exact") -> None:
    """Wrap feature building to pick the MSA directory as mode `off` does.

    Outside `exact`, inputs with no protein and no MSA files get no MSA directory, so RNA and DNA
    are not read as amino acids. Pass `fasta_file` and `msa_directory` by keyword.
    """
    from . import stock_fold as _stock_fold

    orig = chai1_mod.make_all_atom_feature_context
    if getattr(orig, "chai1_opt_lever", None) == "msa_form":
        return

    def make_all_atom_feature_context(*args, **kw):
        fasta = kw.get("fasta_file")
        given = kw.get("msa_directory")
        d, present, n_chains = _stock_fold.msa_directory_for(str(fasta), str(given) if given is not None else None)
        depth_chains, depths = _stock_fold.msa_depths(str(fasta), str(given) if given is not None else None)
        if mode != "exact" and not present and not _stock_fold.has_protein(fasta):
            d = None
        kw["msa_directory"] = d
        item = os.path.basename(str(fasta))
        MSA_FORMS.append(
            {
                "item": item,
                "msa_form": "directory" if d else "none",
                "aligned_pqt_present": len(present),
                "n_chains": n_chains,
                "depths": list(depths),
            }
        )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            sys.stderr.write(
                f"[{_core.TAG}] MSA form={'directory' if d else 'none'} item={item} "
                f"aligned_pqt={len(present)}/{n_chains} (same rule as chai-lab and mode off)\n"
            )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            sys.stderr.write(_report.msa_depth_line(f"[{_core.TAG}]", item, depth_chains, depths, given) + "\n")
        return orig(*args, **kw)

    make_all_atom_feature_context.chai1_opt_lever = "msa_form"
    chai1_mod.make_all_atom_feature_context = make_all_atom_feature_context


def msa_form_fields() -> Optional[str]:
    if not MSA_FORMS:
        return None
    n_dir = sum(1 for r in MSA_FORMS if r["msa_form"] == "directory")
    return f"msa_form_directory={n_dir} msa_form_none={len(MSA_FORMS) - n_dir}"


def weights_memo_dir() -> str:
    return os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "chai1_opt"
    )


def memo_dir_unwritable(memo_dir: str) -> Optional[str]:
    import tempfile

    try:
        os.makedirs(memo_dir, exist_ok=True)
        fd, probe = tempfile.mkstemp(prefix=".probe.", dir=memo_dir)
        os.close(fd)
        os.unlink(probe)
        return None
    except OSError as e:
        return f"{memo_dir}: {e.strerror or e.__class__.__name__}"


def weights_memo_note(wid: dict) -> Optional[str]:
    if not wid or not wid.get("memo_unwritable"):
        return None
    return (
        f"WEIGHTS checksum cache not writable ({wid['memo_unwritable']}): checksums are computed "
        "on each run and not cached"
    )


def weights_match(d: str, afresh: bool = False) -> dict:
    """Compare the SHA-256 hashes of the weight files with stock/PINS.json."""
    from . import digest_memo

    t0 = time.time()
    unknown = []
    n = 0
    cached_utcs = []
    memo_dir = weights_memo_dir()
    unwritable = memo_dir_unwritable(memo_dir)
    for w in _weight_files(d):
        if unwritable:
            digest, cached_utc = digest_memo.sha256_file(digest_memo.real_path(os.path.join(d, w["local"]))), None
        else:
            digest, cached_utc = digest_memo.digest(os.path.join(d, w["local"]), memo_dir, refresh=afresh)
        n += 1
        if cached_utc is not None:
            cached_utcs.append(str(cached_utc))
        if digest != w["sha256"]:
            unknown.append({"local": w["local"], "sha256": digest})
    status = "unknown" if unknown else "pinned"
    cached_utc = min(cached_utcs) if cached_utcs else None
    return {
        "status": status,
        "files": n,
        "unknown": unknown,
        "seconds": round(time.time() - t0, 1),
        "hashed": n - len(cached_utcs),
        "cached": len(cached_utcs),
        "cached_utc": cached_utc,
        "afresh": bool(afresh) or bool(unwritable),
        "memo": os.path.join(memo_dir, digest_memo.MEMO_NAME),
        "memo_unwritable": unwritable,
        "words": digest_memo.word(status, cached_utc),
    }


def weights_digest_token(wid: dict) -> str:
    return "fresh" if not wid.get("cached") else f"cached@{wid.get('cached_utc')}"


def weights_note(wid: dict) -> Optional[str]:
    if not wid or wid.get("status") != "unknown":
        return None
    named = ", ".join(f"{u['local']}:{u['sha256'][:12]}" for u in wid["unknown"][:3]) + (
        " …" if len(wid["unknown"]) > 3 else ""
    )
    return (
        f"WEIGHTS unknown sha={named} ({len(wid['unknown'])}/{wid['files']} files do not match the expected checksums "
        "in stock/PINS.json), continuing"
    )


def kit_lever_statements(path: Optional[str] = None) -> Tuple[List[ast.stmt], str]:
    """Return the AST nodes and source text of the caching code in chai_worker.py."""
    path = path or driver_path()
    src = open(path, "r", encoding="utf-8").read()
    tree = ast.parse(src, filename=path)
    start = end = None
    for i, node in enumerate(tree.body):
        if (
            start is None
            and isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_MODULE_CACHE" for t in node.targets)
        ):
            start = i
        if (
            start is not None
            and isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Constant)
            and node.test.left.value == "W5"
        ):
            end = i
            break
    if start is None or end is None:
        raise ActivationError(
            f"the W1/W5 block of the kit driver was not found in {path}: the file is not the "
            "version this package expects"
        )
    nodes = tree.body[start : end + 1]
    lines = src.splitlines()
    return nodes, "\n".join(lines[nodes[0].lineno - 1 : nodes[-1].end_lineno])


def apply_kit_levers(levels, chai1_mod, esm_mod, torch_mod) -> dict:
    """Execute chai_worker.py's caching code with the given `levels` and return its namespace."""
    nodes, _ = kit_lever_statements()
    ns = {
        "__name__": "chai1_opt.kit_levers",
        "__file__": driver_path(),
        "levels": set(levels),
        "chai1": chai1_mod,
        "esm_mod": esm_mod,
        "torch": torch_mod,
        "time": time,
        "os": os,
        "sys": sys,
    }
    code = compile(ast.Module(body=nodes, type_ignores=[]), driver_path(), "exec")
    exec(code, ns)  # noqa: S102
    return ns


def classify(chai1_mod=None, esm_mod=None) -> Dict[str, List[str]]:
    """Split the optimizations into applied and not applied, judged by the current module state."""
    applied, off = [], []
    h = _STATE["eager"]
    for name, (_, modname, attr, fn) in registry.ATTR_PROBES.items():
        mod = sys.modules.get(modname)
        if modname == "chai_lab.chai1" and chai1_mod is not None:
            mod = chai1_mod
        if modname == ESM_MODULE and esm_mod is not None:
            mod = esm_mod
        obj = getattr(mod, attr, None) if mod is not None else None
        if h is not None and obj is not None and obj is getattr(h, "loader", None):
            obj = getattr(h, "orig", None)
        (applied if getattr(obj, "__name__", None) == fn else off).append(name)
    mod = chai1_mod if chai1_mod is not None else sys.modules.get(TRIGGER_MODULE)
    le = getattr(mod, "load_exported", None) if mod is not None else None
    for name, (_, levers) in registry.EAGER_PROBES.items():
        (applied if eager_installed_levers(h, le) == levers else off).append(name)
    installed_dstep = dstep_installed_levers(h, le)
    for name, (_, lever) in registry.DSTEP_PROBES.items():
        (applied if lever in installed_dstep else off).append(name)
    for name in registry.PAIRTRACK_PROBES:
        (applied if name in _pairtrack.applied() else off).append(name)
    torch_mod = sys.modules.get("torch")
    for name in registry.FLAG_PROBES:
        (applied if torch_mod is not None and _precision.probe(name, torch_mod) else off).append(name)
    for name in registry.ENV_PROBES:
        (applied if _alloc.applied() else off).append(name)
    if registry.BIG_PROBES:
        from . import big as _big

        rec = _big.record()
        on = set(rec.levers) if rec is not None and not rec.refused else set()
        for name, (_, lever) in registry.BIG_PROBES.items():
            (applied if lever in on else off).append(name)
    return {"applied": applied, "off": off}


def optin_env(optin: Tuple[str, ...]) -> Dict[str, str]:
    """Return environment variables that opt-in optimizations need in a child process."""
    rows: Dict[str, str] = {}
    if "alloc" in optin:
        rows.update(_alloc.env_row())
    return rows


def apply_optin_pre(optin: Tuple[str, ...], torch, *, export_alloc: bool = True) -> dict:
    """Apply opt-in `tf32` and `alloc` settings before the eager stack is installed.

    Graph capture reads the TF32 flag, and `alloc` must be exported before the first CUDA allocation.
    """
    facts = dict(_precision.apply(tuple(n for n in optin if n in registry.FLAG_PROBES), torch))
    if "alloc" in optin and export_alloc:
        facts.update(_alloc.export())
    return facts


def dstep_installed_levers(handle, load_exported) -> Tuple[str, ...]:
    if handle is None or load_exported is None or load_exported is not getattr(handle, "loader", None):
        return ()
    dw = (getattr(handle, "parts", None) or {}).get("diffusion")
    if dw is None:
        return ()
    out = []
    if getattr(dw, "hoister", "base") == "hoist2":
        out.append("hoist2")
    if getattr(dw, "compile", None) and not getattr(dw, "compile_failed", None):
        out.append("compiled")
    if getattr(dw, "dit_attn", None) is not None:
        out.append("dit_attn")
    return tuple(out)


def eager_installed_levers(handle, load_exported) -> Optional[str]:
    """Return `tier1` if the eager trunk is installed, else None."""
    if handle is None or load_exported is None or load_exported is not getattr(handle, "loader", None):
        return None
    trunk = (getattr(handle, "parts", None) or {}).get("trunk")
    if trunk is None:
        return None
    return "tier1"


def eager_module():
    home = eager_home()
    if home not in sys.path:
        sys.path.insert(0, home)
    mod = importlib.import_module(modes.EAGER_PACKAGE + ".stack")
    want = eager_stack_path()
    if not os.path.samefile(mod.__file__, want):
        raise ActivationError(f"{modes.EAGER_PACKAGE}.stack resolved to {mod.__file__}, expected the bundled {want}")
    return mod


def dstep_module():
    home = dstep_home()
    if home not in sys.path:
        sys.path.insert(0, home)
    eager_module()  # Put chai1_eager on sys.path first, since the DSTEP package imports it.
    mod = importlib.import_module(modes.DSTEP_PACKAGE + ".stackx")
    want = dstep_stackx_path()
    if not os.path.samefile(mod.__file__, want):
        raise ActivationError(f"{modes.DSTEP_PACKAGE}.stackx resolved to {mod.__file__}, expected the bundled {want}")
    return mod


def apply_eager(
    levers: str,
    device: str = "cuda:0",
    dstep: Tuple[str, ...] = (),
    pairtrack: Tuple[str, ...] = (),
    mode: str = "fast",
):
    """Install the eager stack by patching `chai1.load_exported` and return its handle.

    Call this after applying any deterministic settings, since they disable CUDA graphs.
    """
    # Install the mode's host-side optimizations.
    _pp = tuple(modes.kit_mode(mode).postproc) if mode in modes.KIT_MODES else ()
    if _pp:
        from . import featfast as _featfast, postproc as _postproc

        _postproc.install(tuple(n for n in _pp if n in _postproc.LEVERS))
        _featfast.install(tuple(n for n in _pp if n in _featfast.LEVERS))

    S = eager_module()
    if levers not in S.LEVERS or levers == "stock":
        raise ActivationError(f"invalid eager optimization {levers!r}, expected one of ({', '.join(S.LEVERS)})")
    if _STATE["eager"] is not None:
        raise ActivationError(
            "the eager trunk is already installed in this process (only one mode per process is supported)"
        )
    from . import big

    if not dstep:
        # Without an override, the eager stack decides whether to use CUDA graphs.
        h = S.install(levers=levers, device=device, graphed=big.graphed_override())
        hoist.adopt(h.parts, S, handle=h)
        if pairtrack:  # Trunk optimizations must precede the memory optimizations.
            _pairtrack.install(h, S, tuple(pairtrack), mode=mode)
        big.on_adopted(h.parts, S)
        _STATE["eager"] = h
        return h
    X = dstep_module()
    bad = [lv for lv in dstep if lv not in X.ALL_LEVERS]
    if bad:
        raise ActivationError(
            f"invalid DSTEP optimization(s) {','.join(bad)}, expected one of ({', '.join(X.ALL_LEVERS)})"
        )
    import torch  # noqa: PLC0415

    graphed = not torch.are_deterministic_algorithms_enabled()
    if big.graphed_override() is not None:
        graphed = big.graphed_override()  # `big` can disable CUDA graphs.
    comps = S.Components(device=device)
    base = {levers: S.build_parts(comps, levers, graphed=graphed)}
    parts = X.build_lever_parts(comps, base, levers, tuple(dstep), graphed=graphed, mode=mode)
    loader = S.make_loader(comps, parts)
    comps.C1.load_exported = loader
    h = S.StackHandle(comps.C1, comps.orig_load, loader, parts)
    hoist.adopt(parts, S, handle=h)
    if pairtrack:
        _pairtrack.install(h, S, tuple(pairtrack), mode=mode)
    big.on_adopted(parts, S)
    _STATE["eager"] = h
    return h


def dstep_stand_down(lever: str, on: bool) -> Optional[str]:
    """Suspend the denoiser's `hoist2` optimization if `on` is true, else restore it."""
    h = _STATE["eager"]
    dw = (getattr(h, "parts", None) or {}).get("diffusion") if h is not None else None
    if dw is None or getattr(dw, "hoister", "base") != lever:
        return None
    dw.stand_down = "base" if on else None
    return dw.hoister_now() if hasattr(dw, "hoister_now") else (dw.stand_down or dw.hoister)


def eager_stats() -> Optional[dict]:
    """Return the eager stack's counters, or None if it is not installed."""
    h = _STATE["eager"]
    if h is None:
        return None
    try:
        out = h.stats()
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}
    dw = (getattr(h, "parts", None) or {}).get("diffusion")
    if dw is not None and getattr(dw, "dit_attn", None) is not None:
        try:
            DA = sys.modules.get("chai1_fastln.dit_attn")
            out["dstep_dit_attn"] = DA.report() if DA is not None else {"installed": True}
        except Exception:  # noqa: BLE001
            out["dstep_dit_attn"] = {"installed": True}
    if dw is not None and getattr(dw, "compile", None):
        out["dstep_compile"] = {
            "mode": dw.compile,
            "failed": getattr(dw, "compile_failed", None),
            "cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR") or "(inductor default)",
        }
        if getattr(dw, "aoti", None) is not None:
            try:
                out["dstep_aoti"] = dw.aoti.report()
            except Exception:  # noqa: BLE001
                out["dstep_aoti"] = {"n_loaded": 0, "n_asked": 0}
    hs = hoist.stats(dw)
    if hs is not None:
        out["hoist"] = hs
    return out


def official_weights(rep: dict) -> bool:
    """Return whether the weight files match the checksums in stock/PINS.json.

    With other weights, a failure to load the kit stops the run, since the kit may have rejected a file.
    """
    return (rep.get("weights") or {}).get("status") == "pinned"


def warn_of_losses(mode: str) -> None:
    from opt_core import lost

    from . import pairtrack, postproc

    failed = {name.rpartition(":")[2]: why for name, why in pairtrack.failures().items() if why != "no_calls"}
    denoiser = _STATE["eager"] and _STATE["eager"].parts["diffusion"]
    if why := getattr(denoiser, "compile_failed", None):
        failed["compiled"] = why
    for _, event, _ in getattr(denoiser, "events", ()):
        if event.startswith("graph_capture_failed:"):
            failed["CUDA graphs"] = event.partition(":")[2]
    if why := postproc.verdict():
        failed["rankcc"] = why
    if (dit_attn := sys.modules.get("chai1_fastln.dit_attn")) and (why := dit_attn.STATS.get("refusal")):
        failed["dit_attn"] = why
    if aoti := sys.modules.get("chai1_fastln.aoti"):
        if why := aoti.STATS["refused"] + [error for error in aoti.STATS["errors"] if error.startswith("attach:")]:
            failed["warm's packages"] = why[0]
    if getattr(denoiser, "compile_aside", None) == "torch_too_old":
        failed["compiled"] = "it needs PyTorch 2.4 or later"
    lost.go_on(_report.PREFIX, mode, failed)


def late_activation_reason(chai1_mod, esm_mod) -> Optional[str]:
    if getattr(esm_mod, "_esm_model", None):
        return (
            "the traced ESM model is already loaded (a prediction has started): enable() must run "
            "before the first prediction"
        )
    le = getattr(chai1_mod, "load_exported", None)
    if getattr(le, "__module__", None) != "chai_lab.chai1":
        return (
            f"chai1.load_exported is {getattr(le, '__module__', None)}.{getattr(le, '__name__', None)}, not the "
            "original chai-lab function (already patched by an optimization or another module)"
        )
    return None


def _refuse(rep: dict, reason: str, strict: bool, dry_run: bool) -> dict:
    rep.update(active=False, reason=reason)
    _report.print_activation(rep)
    prev = _STATE["report"]
    # Never replace an active mode's report with a rejection.
    if not dry_run and not (prev is not None and prev.get("active")):
        _STATE["report"] = rep
    if strict and not dry_run:
        raise ActivationError(reason)
    return rep


def base_report(
    mode: str, trigger: Optional[str], dry_run: bool, det: int = 0, optin: Tuple[str, ...] = (), n_gpu: int = 1
) -> dict:
    ok, kh = kit_present()
    try:
        cert = stack_pinning()
    except Exception as e:  # noqa: BLE001
        cert = {"stack_pinned": None, "stack_line": f"STACK unknown: {e}", "stack_strict": None}
    modes.apply_levers_off()
    return {
        "active": False,
        "mode": mode,
        "optin": list(optin),
        "n_gpu": int(n_gpu),
        "levers_off_env": list(modes.levers_off_for(mode)),
        "levels": modes.driver_levels(mode) if mode in modes.KIT_MODES else None,
        "eager": modes.eager_lever(mode) if mode in modes.KIT_MODES else None,
        "dstep": modes.kit_mode(mode).dstep_arg if mode in modes.KIT_MODES and modes.kit_mode(mode).dstep else None,
        "route": "in-process",
        "levers_applied": [],
        "levers_not_applicable": [],
        "levers_off": [],
        "partial": False,
        "chai_lab_version": dist_version(UPSTREAM_DIST),
        "torch_version": torch_version(),
        "python": platform.python_version(),
        "package_version": __version__,
        "kit_home": kh if ok else None,
        "tree_home": tree_home(),
        "trigger": trigger,
        "dry_run": dry_run,
        "det": int(det),
        "gpu": None,
        "stack_key": None,
        "target_gpu": os.environ.get("MODEL_OPT_TARGET_GPU") or None,
        "stack_pinned": cert["stack_pinned"],
        "stack_line": cert["stack_line"],
        "stack_strict": cert["stack_strict"],
        "notes": [],
        "reason": None,
        "t_s": round(time.time() - T0, 2),
    }


def strict_stack_refusal(rep: dict) -> Optional[str]:
    """Return the error from the torch/CUDA version check, or None.

    Versions that could not be checked are rejected even without CHAI1_OPT_STRICT_STACK=1.
    """
    if "stack_pinned" not in rep:
        rep.update(stack_pinning())
    if rep.get("stack_pinned") is None:
        return (
            f"{rep.get('stack_line') or 'STACK unknown'} (cannot continue without checking the torch and CUDA versions)"
        )
    if rep.get("stack_strict") and not rep["stack_pinned"]:
        return (
            f"{rep['stack_line']}: {ENV_STRICT_STACK}=1 requires the expected torch and CUDA versions. Unset it to "
            "run with the installed versions"
        )
    return None


def gates(rep: dict, need_gpu: bool = True, use_torch: bool = False) -> Optional[str]:
    """Run the activation checks and return the first error, or None."""
    from . import _autoload

    bad = _autoload.undeclared(os.environ)
    if bad:
        return f"unknown variable(s) {', '.join(bad)} (supported: {', '.join(DECLARED_ENV + DECLARED_BIG_ENV)})"
    try:
        rep["esm_memo_scope"] = esm_memo_scope()
    except ActivationError as e:
        return str(e)
    ok, why = kit_present()
    if not ok:
        return why
    from opt_core.oom import is_oom

    try:
        bad, detail = pins_check()
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise  # noqa: E701
        return f"version check (stock/check_pins.py) failed to run: {e!r}"
    rep["pins"] = detail
    if bad:
        return "version check failed: " + "; ".join(bad)
    why = strict_stack_refusal(rep)
    if why:
        return why
    global NO_ESM
    NO_ESM &= rep.get("trigger") == "pred"  # Outside `pred`, require the ESM weights, since user code may load them.
    wok, wwhy, _ = weights_check()
    rep["weights_dir"] = wwhy if wok else None
    if not wok:
        return wwhy
    # Dry runs ignore cached hashes, except for the preflight check in `pred`.
    afresh = bool(rep.get("dry_run")) and rep.get("trigger") != "pred"
    wid = weights_match(wwhy, afresh=afresh)
    if wid is not None:
        rep["weights"] = wid
        own = [
            os.path.join(wwhy, file["local"])
            for file in wid["unknown"]
            if rep.get("asked_mode", rep.get("mode")) != "off"
        ]
        if other := [file for file in own if changes.code_sum(file) not in (None, *changes.ORIGINAL_CODE)]:
            rep["other_code"] = other
            return (
                f"the code in {other[0]} does not match the official file, so the kit will not run it. If you "
                "trust that file, use mode off"
            )
        # Print a warning too, since a run without the kit's optimizations prints no `ACTIVE` log line.
        if note := weights_note(wid):
            sys.stderr.write(
                f"{_report.PREFIX} WARNING: {note}. Fast and big modes can be less accurate with other weights, "
                "so compare a few results with mode off\n"
            )
        for note in (weights_note(wid), weights_memo_note(wid)):
            if note:
                rep.setdefault("notes", []).append(note)
    g = gpu_info(use_torch=use_torch)
    rep["gpu"] = g
    rep["stack_key"] = stack_key(cc=g.get("cc")) if g.get("visible") else None
    if need_gpu and not g.get("visible"):
        return f"no CUDA device visible ({g.get('source')})"
    note = target_gpu_note(rep.get("target_gpu"), g)
    if note:
        rep.setdefault("notes", []).insert(0, note)
    return None


C_COMPILERS = ("cc", "gcc", "clang")  # Triton needs a C compiler to build its kernel launchers.


def c_compiler() -> Optional[str]:
    cc = os.environ.get("CC")
    found = shutil.which(cc) if cc else None
    for name in C_COMPILERS:
        found = found or shutil.which(name)
    return found


def mode_stack_check(km, compiler: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """Check for a C compiler if the mode needs one, and return (error, note)."""
    if getattr(km, "stack_rule", None) != "triton":
        return None, None
    compiler = compiler if compiler is not None else c_compiler()
    if not compiler:
        return (
            f"mode {km.name} requires a C compiler for its Triton kernels, but none was found on PATH ($CC / "
            f"{' / '.join(C_COMPILERS)}). --mode exact and --mode off do not need one"
        ), None
    return None, None


def target_gpu_note(target: Optional[str], g: Optional[dict]) -> Optional[str]:
    name = (g or {}).get("name")
    if target and name and target.lower() not in name.lower():
        return f"MODEL_OPT_TARGET_GPU={target} does not match the GPU ({name})"
    return None


PARTIAL_ENV_NOTE = (
    "partial activation requested: {env}={raw!r} disables optimization(s) {off} of mode {mode} for this run. "
    "Continuing with the remaining optimizations"
)
PARTIAL_NOTE = "partial activation: optimization(s) {off} disabled by this run's settings, continuing without them"
PARTIAL_REFUSAL = (
    "partial activation: optimization(s) {off} of mode {mode} disabled by this run's settings. To run without "
    "them, pass --allow-partial to pred, or set " + ENV_ALLOW_PARTIAL + "=1 if you use " + ENV + " to select the mode"
)


def allow_partial_from_env(environ=None) -> bool:
    """Parse CHAI1_OPT_ALLOW_PARTIAL, which applies only when CHAI1_OPT enables a mode."""
    v = (os.environ if environ is None else environ).get(ENV_ALLOW_PARTIAL)
    if v is None or v == "" or v == "0":
        return False
    if v == "1":
        return True
    raise ValueError(f"{ENV_ALLOW_PARTIAL} must be 1 (allow partial activation), 0 or unset, got {v!r}")


def partial_reason(rep: dict, allow_partial: bool = False) -> Optional[str]:
    """Return an error if some of the mode's optimizations did not apply, unless `allow_partial`.

    Optimizations disabled by MODEL_OPT_LEVERS_OFF are not an error.
    """
    env_off = [n for n in (rep.get("levers_off_env") or [])]
    if env_off:
        merged = list(rep.get("levers_off") or [])
        rep["levers_off"] = merged + [n for n in env_off if n not in merged]
        rep["partial"] = True
    if not rep.get("partial"):
        return None
    off = ",".join(rep.get("levers_off") or []) or "?"
    state_off = [n for n in (rep.get("levers_off") or []) if n not in env_off]
    if state_off and not allow_partial:
        return PARTIAL_REFUSAL.format(off=",".join(state_off), mode=rep.get("mode"))
    rep["partial_note"] = (
        PARTIAL_NOTE.format(off=off)
        if state_off
        else PARTIAL_ENV_NOTE.format(
            env=modes.ENV_LEVERS_OFF, raw=os.environ.get(modes.ENV_LEVERS_OFF, ""), off=off, mode=rep.get("mode")
        )
    )
    if allow_partial:
        rep["allow_partial"] = True
    return None


def _disarm() -> bool:
    hooks = [hook for hook in sys.meta_path if type(hook).__module__ == "chai1_opt._autoload"]
    for hook in hooks:
        hook.fired = "enable"
    return bool(hooks)


def activate(
    mode: str,
    *,
    strict: bool = False,
    trigger: Optional[str] = None,
    dry_run: bool = False,
    det: int = 0,
    route: Optional[str] = None,
    allow_partial: bool = False,
    optin=None,
    n_gpu=None,
    asked_mode: Optional[str] = None,
) -> dict:
    """Resolve, check and, unless `dry_run`, apply a mode in this process."""
    from . import ngpu

    mode = (mode or "").strip().lower()
    asked_mode = asked_mode or mode  # Mode the caller requested, before any fallback to `exact`.
    route = route or ("driver" if dry_run else "in-process")
    modes.apply_levers_off()  # Apply MODEL_OPT_LEVERS_OFF before reading the mode tables.
    optin = modes.with_implied(mode, modes.parse_optin(optin))
    rep = base_report(mode, trigger, dry_run, det, optin)
    rep["route"] = route
    if mode not in modes.MODES:
        return _refuse(rep, f"unknown mode {mode!r} (expected {'|'.join(modes.MODES)})", strict, dry_run)
    why = modes.levers_off_refusal(mode)
    if why:
        return _refuse(rep, why, strict, dry_run)
    import io

    sink = io.StringIO()
    try:  # Check the opt_core version before importing anything from it.
        facts = _core.core_gate(stream=sink)
    except SystemExit:
        return _refuse(rep, sink.getvalue().strip().split(" NOT ACTIVE: ", 1)[-1], strict, dry_run)
    refusal = _core.producers_refusal()
    if refusal is not None:
        return _refuse(rep, refusal, strict, dry_run)
    rep["opt_core"] = {"ok": True, "version": facts["installed"]["version"], "pinned": facts["pinned"]["version"]}
    from opt_core.oom import is_oom

    why = modes.optin_refusal(mode, optin)
    if why:
        return _refuse(rep, why, strict, dry_run)
    try:
        rep["n_gpu"] = ngpu.resolve(n_gpu, mode)
    except ValueError as e:
        return _refuse(rep, f"usage: {e}", strict, dry_run)
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise  # noqa: E701
        return _refuse(rep, str(getattr(e, "reason", e)), strict, dry_run)
    if mode != "off" and mode_stack_check(modes.kit_mode(mode))[0]:
        _report.warn(
            f"using exact mode instead of {mode} mode, which needs a C compiler ({', '.join(C_COMPILERS)} or $CC) "
            f"that was not found. This run may be slower{' and need more GPU memory' * (mode == 'big')}, but it keeps "
            f"{mode} mode's fixes for bugs in the original code"
        )
        if modes.levers_off_names():  # Mode `exact` rejects optimization names it lacks.
            os.environ[modes.ENV_LEVERS_OFF] = ",".join(modes.levers_off_for("exact"))
        return activate(
            "exact",
            strict=strict,
            trigger=trigger,
            dry_run=dry_run,
            det=det,
            route=route,
            allow_partial=allow_partial,
            n_gpu=n_gpu,
            asked_mode=mode,
        )
    prev = _STATE["report"]
    if prev is not None and prev.get("active") and not dry_run:
        if (first := prev.get("asked_mode", prev["mode"])) == asked_mode:
            return prev
        return _refuse(
            rep,
            f"mode {first} is already active in this process, and only one mode per process is supported",
            strict,
            dry_run,
        )
    if not dry_run:
        _servers.gate()
    if mode == "off":
        rep.update(
            active=False,
            reason="off: original code, no optimizations applied and no environment variables set",
            levels=None,
        )
        _report.print_activation(rep)
        if not dry_run:
            _STATE["report"] = rep
            _det.apply(_disarm() and _det.level_from_env() or det)
        return rep
    why = modes.refusal(mode, in_process=(route == "in-process"))
    if why:
        return _refuse(rep, why, strict, dry_run)
    km = modes.kit_mode(mode)
    why = gates(rep, need_gpu=dry_run)  # User code may predict on the CPU.
    if why:
        # Force `strict` if a weight file contains unexpected code.
        return _refuse(rep, why, strict or "other_code" in rep, dry_run)
    if other := changes.edited(for_pred=route == "driver"):
        from opt_core import lost

        lost.as_off(
            _report.PREFIX, asked_mode, f"the code in {other[0]} has been edited", loses_fixes=asked_mode != "exact"
        )
        return activate("off", trigger=trigger, dry_run=dry_run, det=det)
    rep["levers_not_applicable"] = [] if route == "driver" else [n for n in km.lever_names if n not in km.in_process]
    if km.memory or km.memory_gated:
        from . import big

        why = big.refusal()
        if why:
            return _refuse(rep, why, strict, dry_run)
        if dry_run:
            rep["big"] = big.dry_run_fields(mode)
    if dry_run:
        rep.update(
            active=False,
            reason=None,
            levers_applied=(list(km.lever_names) if route == "driver" else list(km.in_process)) + list(optin),
        )
        partial_reason(rep, allow_partial)
        _report.print_activation(rep, dry_run=True)
        return rep
    _report.register_exit_tally()
    if _disarm():
        det = rep["det"] = det or _det.level_from_env()
    try:
        import torch

        chai1_mod = importlib.import_module(TRIGGER_MODULE)
        esm_mod = importlib.import_module(ESM_MODULE)
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise  # noqa: E701
        return _refuse(rep, f"failed to import chai-lab: {e!r}", strict, dry_run)
    rep["torch_version"] = torch.__version__
    late = late_activation_reason(chai1_mod, esm_mod)
    if late:
        return _refuse(rep, "activation too late: " + late, strict, dry_run)
    if not hasattr(chai1_mod, "ModuleWrapper"):
        return _apply(rep, km, optin, det, allow_partial, torch, chai1_mod, esm_mod, strict)
    left_out, tf32 = {"W5"}, "tf32" in optin  # User code may modify ESM-2, so cached ESM embeddings are not reused.
    if "alloc" in optin and not _alloc.applied():
        if (
            torch.cuda.is_initialized()
            or torch.cuda.device_count() > 1
            or {"PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"} & {*os.environ}
        ):
            _report.warn(
                "large inputs may need more GPU memory, because this program sees several GPUs, has already started "
                "CUDA, or has its own allocator settings. To avoid this, set CUDA_VISIBLE_DEVICES to one GPU and "
                "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
            )
            left_out.add("alloc")
        else:
            _alloc.export()
    rep["levers_not_applicable"] += sorted(left_out)

    def load_kit() -> bool:  # Omit opt-ins here: the allocator is already configured and guard.py sets TF32.
        loaded = _apply(
            rep, modes.without(km, {*left_out, "alloc"}), (), det, allow_partial, torch, chai1_mod, esm_mod,
            not official_weights(rep),
        )["active"]
        if loaded and tf32:
            _precision.keep_rotation_in_float32(torch)
        return loaded

    _det.apply(det, torch), letters.mend(asked_mode), guard.install(torch, chai1_mod, esm_mod, load_kit, tf32)
    rep.update(
        active=True, asked_mode=asked_mode, levers_applied=[n for n in (*km.in_process, *optin) if n not in left_out]
    )
    _STATE["report"] = rep
    return rep


def _apply(rep: dict, km, optin, det: int, allow_partial: bool, torch, chai1_mod, esm_mod, strict: bool) -> dict:
    from opt_core.oom import is_oom

    mode, dry_run = km.name, False
    driver_levers = [n for n in km.in_process if n in modes.DRIVER_LEVERS]
    try:
        ns = apply_kit_levers(driver_levers, chai1_mod, esm_mod, torch)
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise  # noqa: E701
        return _refuse(rep, f"the kit's W1/W5 optimization code failed: {e!r}", strict, dry_run)
    _STATE["namespace"] = ns
    from . import forward_timer as _ft

    _ft.install(chai1_mod, _report.PREFIX)
    install_esm_memo_scope(chai1_mod, ns, rep["esm_memo_scope"])
    c = classify(chai1_mod, esm_mod)
    if not [n for n in c["applied"] if n in driver_levers]:
        rep.update(levers_applied=c["applied"], levers_off=[n for n in c["off"] if n in km.in_process], partial=True)
        return _refuse(rep, "no optimization is applied after running the kit's W1/W5 code", strict, dry_run)
    try:
        # Apply deterministic settings after installing the caches, as chai_worker.py does.
        rep["det_applied"] = _det.apply(det, torch)
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise  # noqa: E701
        return _refuse(rep, f"failed to apply the deterministic settings (det={det}): {e!r}", strict, dry_run)
    try:
        # Must precede the eager stack's graph capture and first CUDA allocation.
        rep["optin_applied"] = apply_optin_pre(optin, torch)
    except _alloc.LeverUnavailable as e:
        return _refuse(rep, str(e), strict, dry_run)
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise  # noqa: E701
        return _refuse(rep, f"optimization(s) {','.join(optin)} could not be applied: {e!r}", strict, dry_run)
    if km.memory or km.memory_gated:
        from . import big

        try:
            big.apply_line(rep, mode=mode, allow_partial=allow_partial, opt_out=f"{ENV_ALLOW_PARTIAL}=1")
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise  # noqa: E701
            return _refuse(rep, f"failed to apply the memory optimizations: {e}", strict, dry_run)
    if km.eager and km.eager in km.in_process:
        try:
            from . import jit as _jit

            rep["jit"] = _jit.apply()
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                sys.stderr.write(f"{_report.PREFIX} NOTE {_jit.note(rep['jit'])}\n")
            # Install the eager stack after the deterministic settings, which it reads.
            apply_eager(km.eager, dstep=km.dstep, pairtrack=km.pairtrack, mode=km.name)
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise  # noqa: E701
            return _refuse(
                rep,
                f"the eager trunk ({km.eager}{'+' + km.dstep_arg if km.dstep else ''}"
                f"{'+' + ','.join(km.pairtrack) if km.pairtrack else ''}) failed to install: {e!r}",
                strict,
                dry_run,
            )
    rep["numerics"] = _precision.numerics(torch)
    c = classify(chai1_mod, esm_mod)
    wanted = tuple(km.in_process) + optin
    rep.update(
        levers_applied=[n for n in (*km.in_process, *rep["optin"]) if n in c["applied"]],
        levers_off=[n for n in c["off"] if n in wanted],
        partial=bool(set(wanted) - set(c["applied"])),
    )
    missing = [
        n
        for n in ((km.eager,) if km.eager else ()) + km.dstep + km.pairtrack
        if n in km.in_process and n not in c["applied"]
    ]
    if missing:
        return _refuse(rep, f"optimizations {','.join(missing)} were not enabled after installation", strict, dry_run)
    missing = [n for n in optin if n not in c["applied"]]
    if missing:
        return _refuse(
            rep, f"opt-in optimizations {','.join(missing)} were not applied by precision.apply", strict, dry_run
        )
    why = partial_reason(rep, allow_partial)
    if why:
        return _refuse(rep, why, strict, dry_run)
    rep.update(active=True, reason=None)
    warm_imports(rep)
    _report.print_activation(rep)
    _STATE["report"] = rep
    return rep


# Import torch before libraries that link against it.
WARM_LIBRARIES = ("torch", "cuequivariance_ops_torch", "cuequivariance_torch")


def warm_imports(rep=None) -> dict:
    """Import the heavy model libraries early through opt_core, before the first fold."""
    import opt_core

    words = opt_core.warm_imports(libraries=WARM_LIBRARIES, origin="chai1_opt")
    if rep is not None:
        rep["warm_imports"] = dict(words)
    return words


def status() -> dict:
    rep = _STATE["report"]
    return rep if rep is not None else {"active": False, "reason": "enable() has not run in this process"}


def kit_namespace() -> Optional[dict]:
    return _STATE["namespace"]


def reset_for_tests() -> None:
    _STATE["report"] = None
    _STATE["namespace"] = None
    _STATE["eager"] = None
    modes.apply_levers_off()
    _pairtrack.reset_for_tests()
    from . import featfast as _featfast, postproc as _postproc

    _postproc.reset_for_tests()
    _featfast.reset_for_tests()
