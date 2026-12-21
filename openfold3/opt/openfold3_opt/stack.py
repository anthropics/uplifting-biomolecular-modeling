"""Activate a mode by setting environment variables and installing import hooks.

Call `activate()` before CUDA initializes and before OpenFold3's model is imported.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

from . import ActivationError, __version__
from . import env as _env
from . import hooks as _hooks
from . import manifest as _manifest
from . import modes
from . import report as _report
from . import restart
from .registry import LEVERS

ENV_MODE, ENV_HOME, ENV_TARGET_GPU = "OPENFOLD3_OPT", "OPENFOLD3_OPT_HOME", "MODEL_OPT_TARGET_GPU"
MODEL_MODULE, MODEL_CLASS = _report.MODEL_MODULE, _report.MODEL_CLASS  # Upstream's OpenFold3 model class.
MIN_CC = 8.0  # Minimum compute capability for the kit's kernels.

_REPORT: Optional[dict] = None
_INSTANCES = {"wrapped": False}
_COUNTER_FINDER = None
DS4SCI_OP = "evoformer_attn"  # DeepSpeed's DS4Sci evoformer attention op.
DS4SCI_OPS_RECORD = "git_version_info_installed.py"  # DeepSpeed's build record, which lists its prebuilt ops.


def evoformer_attn_op(spec=None) -> Tuple[Optional[bool], str]:
    """Return (installed, detail) for DeepSpeed's evoformer_attn op without importing DeepSpeed."""
    import ast
    import importlib.util

    try:
        spec = spec or importlib.util.find_spec("deepspeed")
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.origin:
        return None, "deepspeed is not installed"
    rec = os.path.join(os.path.dirname(spec.origin), DS4SCI_OPS_RECORD)
    if not os.path.isfile(rec):
        return None, f"{DS4SCI_OPS_RECORD} not found in deepspeed at {os.path.dirname(spec.origin)}"
    ops = version = None
    try:
        with open(rec, encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), rec)
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id == "installed_ops":
                    ops = ast.literal_eval(node.value)
                elif node.targets[0].id == "version":
                    version = ast.literal_eval(node.value)
    except Exception as e:  # noqa: BLE001
        return None, f"{rec} unreadable: {type(e).__name__}: {e}"
    if not isinstance(ops, dict):
        return None, f"{rec} has no installed_ops table"
    got = bool(ops.get(DS4SCI_OP))
    return got, f"deepspeed {version or '?'}: installed_ops[{DS4SCI_OP!r}] = {ops.get(DS4SCI_OP)!r} ({rec})"


DS4SCI_OP_SO = "evoformer_attn_op*.so"  # The evoformer_attn extension module under DeepSpeed's ops/.
_FATBIN_MAGIC = 0xBA55ED50  # CUDA fat binary container magic number.
_FATBIN_SECTIONS = (".nv_fatbin", "__nv_relfatbin")


def _elf_sections(data: bytes) -> List[Tuple[str, int, int]]:
    """Return [(name, offset, size)] for each section of an ELF64 little-endian file."""
    import struct

    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not an ELF64 little-endian file")
    (e_shoff,) = struct.unpack_from("<Q", data, 0x28)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    rows = [struct.unpack_from("<IIQQQQ", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    stroff = rows[e_shstrndx][4]
    return [
        (data[stroff + r[0] : data.index(b"\0", stroff + r[0])].decode("ascii", "replace"), r[4], r[5]) for r in rows
    ]


def fatbin_code(blob: bytes) -> Tuple[List[int], List[int]]:
    """Return sorted, unique (cubin, PTX) arch numbers from fat binaries in `blob`.

    Each CUDA fat binary container is parsed as the container header (magic, version, header size,
    payload size) then one entry per embedded object: kind (1 = PTX, 2 = cubin) at +0, the entry's
    header size at +4, its padded payload size at +8 and its `sm` number (80, 90, 100 …) at +28, the
    layout `cuobjdump --list-elf/--list-ptx` reads.
    """
    import struct

    cubin, ptx, pos, n = set(), set(), 0, len(blob)
    while pos + 16 <= n:
        magic, _version, hsize, size = struct.unpack_from("<IHHQ", blob, pos)
        if magic != _FATBIN_MAGIC:
            pos += 8
            continue
        end, e = pos + hsize + size, pos + hsize
        while e + 32 <= min(end, n):
            kind, _v, ehsize = struct.unpack_from("<HHI", blob, e)
            (padded,) = struct.unpack_from("<Q", blob, e + 8)
            (arch,) = struct.unpack_from("<I", blob, e + 28)
            if ehsize == 0:
                break
            (ptx if kind == 1 else cubin if kind == 2 else set()).add(int(arch))
            e += ehsize + padded
        pos = end + (-end % 8)
    return sorted(cubin), sorted(ptx)


def evoformer_attn_op_code(spec=None) -> Tuple[Optional[List[int]], Optional[List[int]], str]:
    """Return (cubin archs, PTX archs, detail) of the installed evoformer_attn op.

    Reads the .so without importing DeepSpeed or torch. Archs are None when unknown.
    """
    import glob
    import importlib.util

    try:
        spec = spec or importlib.util.find_spec("deepspeed")
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.origin:
        return None, None, "deepspeed is not installed"
    sos = sorted(glob.glob(os.path.join(os.path.dirname(spec.origin), "ops", DS4SCI_OP_SO)))
    if not sos:
        return None, None, f"{DS4SCI_OP_SO} not found in {os.path.join(os.path.dirname(spec.origin), 'ops')}"
    try:
        with open(sos[0], "rb") as fh:
            data = fh.read()
        cubin, ptx = set(), set()
        for name, off, size in _elf_sections(data):
            if name in _FATBIN_SECTIONS:
                c, p = fatbin_code(data[off : off + size])
                cubin.update(c)
                ptx.update(p)
    except Exception as e:  # noqa: BLE001
        return None, None, f"{sos[0]} unreadable: {type(e).__name__}: {e}"
    if not cubin and not ptx:
        return None, None, f"{sos[0]}: no CUDA fat binary found"
    return (
        sorted(cubin),
        sorted(ptx),
        (
            f"{sos[0]}: cubin {','.join(f'sm_{a}' for a in sorted(cubin)) or 'none'}; PTX "
            f"{','.join(f'compute_{a}' for a in sorted(ptx)) or 'none'}"
        ),
    )


def device_code_serves(cc, cubin: Optional[List[int]], ptx: Optional[List[int]]) -> Optional[bool]:
    """Return whether the given code can run on compute capability `cc`, or None if unknown."""
    if cubin is None and ptx is None:
        return None
    try:
        major, minor = (int(cc[0]), int(cc[1])) if isinstance(cc, (tuple, list)) else divmod(round(float(cc) * 10), 10)
    except (TypeError, ValueError, IndexError):
        return None
    dev = major * 10 + minor
    return any(a // 10 == major and a % 10 <= minor for a in (cubin or ())) or any(a <= dev for a in (ptx or ()))


DS4SCI_NOT_LOADED = "DS4Sci evoformer attention did not load"


def ds4sci_load(builder=None) -> Tuple[bool, str]:
    """Load DeepSpeed's evoformer_attn op as upstream does, returning (ok, file or reason).

    This imports DeepSpeed and torch.
    """
    try:
        if builder is None:
            from deepspeed.ops.op_builder import EvoformerAttnBuilder as builder  # noqa: N813
        mod = builder().load(verbose=False)
    except BaseException as e:  # noqa: BLE001
        # Failed JIT builds raise different exceptions across DeepSpeed versions. Some raise
        # SystemExit, so catch BaseException here.
        return False, f"{type(e).__name__}: {str(e).strip()[:300]}"
    return True, str(getattr(mod, "__file__", None) or getattr(mod, "__name__", "loaded"))


def status() -> dict:
    if not _REPORT:
        return {"active": False, "reason": "openfold3_opt.enable() has not run in this process"}
    rep = dict(_REPORT)
    if rep.get("active"):
        rep.update(levers_record(rep))
    return rep


def instances() -> int:
    from opt_core import instances as _inst

    return int(_inst.instance_check(MODEL_MODULE, MODEL_CLASS).get("built", 0))


def gpu_probe(environ: Optional[dict] = None) -> dict:
    """Probe the GPU and mark it supported if cc >= MIN_CC."""
    from opt_core import gates as _gates

    g = dict(_gates.nvidia_smi_probe())
    try:
        g["supported"] = float(g.get("cc")) >= MIN_CC
    except (TypeError, ValueError):
        g["supported"] = None
    return g


def version_gate(home: str) -> Optional[str]:
    pinned = _env.pins(home)["openfold3_version"]
    have = modes.openfold3_version()
    if have is None:
        return f"openfold3 is not installed (required version {pinned})"
    if have != pinned:
        return f"openfold3 {have} is installed, but version {pinned} is required"
    return None


def pinned_weights(home: Optional[str] = None) -> Tuple[str, str]:
    """Return (file name, sha256) of the pinned weights."""
    home = home or _env.tree_home()
    w = _env.pins(home)["weights"]
    return w["file"], w["sha256"]


def cache_root(environ=None) -> str:
    """Return the package's cache directory, which holds cached checkpoint hashes."""
    environ = os.environ if environ is None else environ
    return os.path.join(
        environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "openfold3_opt"
    )


def weights_gate(ckpt: Optional[str], home: Optional[str] = None, hash_it: bool = True, refresh: bool = False) -> dict:
    """Compare the checkpoint's sha256 with the pinned weights.

    `is_pinned` is None if the file is missing or `hash_it` is False.
    """
    home = home or _env.tree_home()
    name, pinned = pinned_weights(home)
    out = {
        "path": ckpt,
        "exists": bool(ckpt) and os.path.isfile(ckpt),
        "bytes": None,
        "sha256": None,
        "hashed": False,
        "pinned_file": name,
        "pinned_sha256": pinned,
        "is_pinned": None,
        "digest_cached_utc": None,
        "digest_memo": None,
    }
    if out["exists"]:
        out["bytes"] = os.path.getsize(ckpt)
        if hash_it:
            from . import digest_memo

            memo_dir = cache_root()
            out["digest_memo"] = os.path.join(memo_dir, digest_memo.MEMO_NAME)
            hasher = lambda p: _manifest.sha256_file(p, strict=True)  # noqa: E731
            unwritable = memo_dir_unwritable(memo_dir)
            if unwritable is None:
                try:
                    out["sha256"], out["digest_cached_utc"] = digest_memo.digest(
                        ckpt, memo_dir, refresh=refresh, hasher=hasher
                    )
                except OSError as e:  # If the cache can't be written, hash the checkpoint directly.
                    if not str(getattr(e, "filename", "") or "").startswith(memo_dir):
                        raise  # Errors reading the checkpoint itself propagate.
                    unwritable = f"{type(e).__name__}: {e}"
            if unwritable is not None:
                out["digest_memo_unwritable"] = unwritable
                sys.stderr.write(
                    f"{_report.PREFIX} WEIGHTS checksum cache not written: {out['digest_memo']} ({unwritable}). "
                    "Computing the checksum again.\n"
                )
                sys.stderr.flush()
                out["sha256"], out["digest_cached_utc"] = hasher(digest_memo.real_path(ckpt)), None
            out["hashed"] = True
            # Also accept upstream's `setup_openfold` download, which contains the same weights.
            out["is_pinned"] = out["sha256"] in (pinned, _env.pins(home)["weights"]["registry_sha256"])
    return out


def memo_dir_unwritable(memo_dir: str) -> Optional[str]:
    """Return None if the cache directory is writable, else the reason."""
    try:
        os.makedirs(memo_dir, exist_ok=True)
    except OSError as e:
        return f"{type(e).__name__}: {e}"
    if not os.access(memo_dir, os.W_OK | os.X_OK):
        return "read-only directory"
    return None


def late_activation_gate() -> Optional[str]:
    t = _hooks.targets_imported()
    if t:
        return f"late activation: {', '.join(t)} already imported. Enable the kit before importing the listed module(s)"
    if instances() > 0:
        return f"late activation: {instances()} {MODEL_CLASS} instance(s) already built in this process"
    pre = _env.kit_hooks_installed()
    if pre:
        return (
            f"a kit hook is already installed through PYTHONPATH ({', '.join(pre)}). Use only one "
            "activation method per process"
        )
    return None


# The `_p_*` probes below report whether an optimization was applied.
def _mod(name: str):
    return sys.modules.get(name)


def _code_file(fn) -> Optional[str]:
    while getattr(fn, "__globals__", {}).get("__name__") == "opt_core.of3_scripts":
        fn = fn.__wrapped__
    code = getattr(fn, "__code__", None)
    return getattr(code, "co_filename", None) if code is not None else None


def _under(path: Optional[str], d: Optional[str]) -> bool:
    if not path or not d:
        return False
    from opt_core.stock_proof import _under as _core_under

    return _core_under(path, [os.path.realpath(d)])


def _patched_from(hook_dir: str, module_name: str, attr_path: str) -> Optional[bool]:
    """Return whether `module.attr` is now a function defined under `hook_dir`."""
    m = _mod(module_name)
    if m is None:
        return None
    obj = m
    for a in attr_path.split("."):
        obj = getattr(obj, a, None)
        if obj is None:
            return False
    return _under(_code_file(obj), hook_dir)


def _p_fast_init(home: str) -> Optional[bool]:
    m = _mod("of3_fastinit")
    return None if m is None else bool(getattr(m, "_ENABLED", False))


def _p_cuda_graphs(home: str) -> Optional[bool]:
    m = _mod("of3_graphs")
    st = getattr(m, "_STATE", None) if m is not None else None
    return None if not isinstance(st, dict) else bool(st.get("enabled"))


def _p_graphs_strict(home: str) -> Optional[bool]:
    g = _p_cuda_graphs(home)
    return None if g is None else bool(g and os.environ.get("OF3_GRAPHS_STRICT") == "1")


def _line_hook_dir(home: str, kit: str) -> str:
    rep = _REPORT or {}
    for k, d in zip(rep.get("hooks") or [], rep.get("hook_dirs") or []):
        if k == kit:
            return d
    return modes.hook_dir(home, kit)


def _p_trunk(home: str, module_name: str, attr_path: str) -> Optional[bool]:
    if _mod("of3t_levers") is None:
        return None
    return _patched_from(_line_hook_dir(home, "trunk_kernels"), module_name, attr_path)


def _p_templ_distinct(home: str) -> Optional[bool]:
    wrapped = _p_trunk(home, "openfold3.core.model.latent.template_module", "TemplatePairStack.forward")
    if wrapped is None:
        return None
    # The wrapper has no effect unless OF3T_TEMPL_DISTINCT=1.
    return bool(wrapped and os.environ.get("OF3T_TEMPL_DISTINCT") == "1")


def _p_paircache(home: str) -> Optional[bool]:
    if _mod("of3t_paircache") is None:
        return None
    return _patched_from(
        _line_hook_dir(home, "trunk_kernels"),
        "openfold3.core.model.layers.diffusion_conditioning",
        "DiffusionConditioning.forward",
    )


def tp_state() -> Optional[dict]:
    m = sys.modules.get("openfold3_opt.tp_rowpair.model")
    rec = getattr(m, "GROUP", None) if m is not None else None
    return dict(rec) if rec else None


def _p_tp_shard(home: str) -> Optional[bool]:
    m = sys.modules.get("openfold3_opt.tp_rowpair.model")
    if m is None:
        return None
    rec = getattr(m, "GROUP", None) or {}
    return bool(int(rec.get("world", 0) or 0) > 1 and rec.get("group_ready") and m.PATCHES.names())


def _p_tp_triatt(home: str) -> Optional[bool]:
    m = sys.modules.get("openfold3_opt.tp_rowpair.pairstack")
    rec = getattr(m, "TRIATT", None) if m is not None else None
    if not rec or not rec.get("bound"):
        return None
    from .tp_rowpair.env import TRIATT_DOOR_WORD

    return rec.get("kernel") in ("cueq", "flash_triattn", TRIATT_DOOR_WORD)


def _p_tp_trimul(home: str) -> Optional[bool]:
    m = sys.modules.get("openfold3_opt.tp_rowpair.pairstack")
    rec = getattr(m, "TRIMUL", None) if m is not None else None
    if not rec or not rec.get("bound"):
        return None
    return rec.get("kernels") == "fpf_v4"


def _p_sample_loop(home: str) -> Optional[bool]:
    m = _mod("openfold3_opt.sample_loop")
    if m is None or not getattr(m, "LAST", None):
        return None
    return True


def _p_off(check):
    def probe(home: str) -> Optional[bool]:
        m = _mod("of3_offload")
        if m is None or not getattr(m, "_APPLIED", False):
            return None if m is None else False
        try:
            return bool(check(m))
        except Exception:
            return False

    return probe


def _reachable(current, target, _seen=None) -> bool:
    """Return whether `current` is `target` or wraps it via `__wrapped__` or closures."""
    seen = _seen if _seen is not None else set()
    if current is None or id(current) in seen:
        return False
    seen.add(id(current))
    if current is target:
        return True
    w = getattr(current, "__wrapped__", None)
    if w is not None and _reachable(w, target, seen):
        return True
    for cell in getattr(getattr(current, "__func__", current), "__closure__", None) or ():
        try:
            val = cell.cell_contents
        except ValueError:
            continue
        if callable(val) and _reachable(val, target, seen):
            return True
    return False


def _is_fn(cls_path: str, attr: str, fn) -> bool:
    modname, cls = cls_path.rsplit(".", 1)
    c = getattr(_mod(modname), cls, None)
    if c is None:
        return False
    bound = getattr(c, attr, None)
    return bound is fn or _reachable(bound, fn)


def _fn_bound_desc(cls_path: str, attr: str) -> str:
    modname, cls = cls_path.rsplit(".", 1)
    c = getattr(_mod(modname), cls, None)
    if c is None:
        return "absent"
    bound = getattr(c, attr, None)
    if bound is None:
        return "absent"
    owner = getattr(bound, "__module__", "?")
    qual = getattr(bound, "__qualname__", getattr(bound, "__name__", "?"))
    return f"{owner}.{qual}"


def _p_conf_chunked(m) -> Optional[bool]:
    conf = (m.STATE or {}).get("conf")
    if not conf:
        return None
    return conf.get("path") == "chunked" and not (getattr(_mod("of3o_confidence"), "CENSUS", {}) or {}).get(
        "native_fallback_elements"
    )


def _p_alloc(m) -> Optional[bool]:
    """Return whether the allocator uses expandable segments, or None before CUDA initializes."""
    want = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments:True" not in want:
        return False
    if "torch" not in sys.modules:
        return None
    from opt_core.mem.torch_alloc import effective

    return effective().get("expandable")


def _p_rollout(home: str) -> Optional[bool]:
    m = _mod("openfold3_opt.cells.rollout")
    st = getattr(m, "STATE", None) if m is not None else None
    if st and st.get("installed"):
        return True
    return False if MODEL_MODULE in sys.modules else None


def _p_dit_attn(home: str) -> Optional[bool]:
    m = _mod("openfold3_opt.cells.dit_attn")
    st = getattr(m, "STATE", None) if m is not None else None
    if st and st.get("installed"):
        return True
    return False if MODEL_MODULE in sys.modules else None


def _p_cell(module: str, want_on: bool = False):
    def probe(home: str) -> Optional[bool]:
        m = _mod("openfold3_opt.cells." + module)
        st = getattr(m, "STATE", None) if m is not None else None
        if st and st.get("installed") and (not want_on or st.get("state") == "on"):
            return True
        return False if MODEL_MODULE in sys.modules else None

    return probe


def _p_pairfused(lever: str):
    """Return a probe for whether the `pairfused` module installed `lever`."""

    def probe(home: str) -> Optional[bool]:
        m = _mod("openfold3_opt.cells.pairfused")
        st = getattr(m, "STATE", None) if m is not None else None
        if st and st.get("installed"):
            return lever in (st.get("levers") or [])
        return False if MODEL_MODULE in sys.modules else None

    return probe


def _p_pairprovider(home: str) -> Optional[bool]:
    """Probe whether `triatt_block` is installed with its kernel dispatcher set."""
    m = _mod("openfold3_opt.cells.pairfused")
    st = getattr(m, "STATE", None) if m is not None else None
    if st and st.get("installed"):
        return "triatt_block" in (st.get("levers") or []) and st.get("provider") is not None
    return False if MODEL_MODULE in sys.modules else None


def _p_trimulprovider(home: str) -> Optional[bool]:
    """Probe whether `trimul_v4` is installed with its kernel dispatcher set."""
    m = _mod("openfold3_opt.cells.pairfused")
    st = getattr(m, "STATE", None) if m is not None else None
    if st and st.get("installed"):
        return "trimul_v4" in (st.get("levers") or []) and st.get("trimul_provider") is not None
    return False if MODEL_MODULE in sys.modules else None


def _p_confhead(home: str) -> Optional[bool]:
    """Probe whether the row-block confidence head is installed and used."""
    from . import confhead as _confhead  # Import lazily so that this file can be loaded without torch.

    inst = _confhead.installed()
    if not inst:
        return inst
    m = _mod("of3_offload")
    if m is None or not (getattr(m, "STATE", None) or {}).get("conf"):
        return None
    return int(_confhead.census().get("blocks", 0)) > 0


# Optimization name to (class path, attribute, expected of3_offload function).
_OFFLOAD_FN_TARGETS = {
    "trimul_hostsnap": (
        "openfold3.core.model.layers.triangular_multiplicative_update.TriangleMultiplicativeUpdate",
        "_inference_forward",
        "trimul_inference_forward",
    ),
    "triatt_lean": (
        "openfold3.core.model.latent.base_blocks.PairBlock",
        "tri_att_start_end",
        "pairblock_tri_att_start_end",
    ),
    "trans_inplace": ("openfold3.core.model.latent.base_blocks.PairBlock", "forward", "pairblock_forward"),
    "cond_once": (
        "openfold3.core.model.layers.diffusion_conditioning.DiffusionConditioning",
        "forward",
        "diffusion_conditioning_forward",
    ),
    "input_rows": (
        "openfold3.core.model.feature_embedders.input_embedders.InputEmbedderAllAtom",
        "forward",
        "input_embedder_forward",
    ),
    "recycle_rows": ("openfold3.projects.of3_all_atom.model.OpenFold3", "run_trunk", "run_trunk"),
    "templ_host": (
        "openfold3.core.model.latent.template_module.TemplateEmbedderAllAtom",
        "forward",
        "template_embedder_forward",
    ),
}


def _offload_fn_detail(name: str) -> Optional[str]:
    t = _OFFLOAD_FN_TARGETS.get(name)
    if t is None:
        return None
    cls_path, attr, _ = t
    return _fn_bound_desc(cls_path, attr)


OFFLOAD_PROBES = {
    **{
        name: _p_off((lambda cls_path, attr, fn_attr: lambda m: _is_fn(cls_path, attr, getattr(m, fn_attr)))(*t))
        for name, t in _OFFLOAD_FN_TARGETS.items()
    },
    "conf_chunked": _p_off(_p_conf_chunked),
    "bigln_guard": _p_off(
        lambda m: bool(
            getattr(
                getattr(_mod("openfold3.core.model.primitives.normalization"), "LayerNorm", None), "_of3o_lnsafe", False
            )
        )
    ),
    # Check the allocation count, since the pool's buffers are freed before the exit report runs.
    "host_pool": _p_off(lambda m: m._PIN_BYTES.get("allocs", 0) > 0 or bool(m.STATE.get("pageable"))),
    "chunk_pin": _p_off(lambda m: bool(os.environ.get("OF3O_CHUNK", "").strip()) and bool(m.STATE.get("tuned"))),
    "alloc_expandable": lambda home: _p_alloc(None),
}


def offload_census() -> Optional[dict]:
    """Return of3_offload's counters, or None if it isn't loaded."""
    m = _mod("of3_offload")
    if m is None:
        return None
    try:
        return m.census()
    except Exception as e:
        return {"error": repr(e)[:200]}


def offload_partial(c: Optional[dict]) -> List[str]:
    if not c or "error" in c:
        return [] if not c else [f"failed to read offload statistics: {c['error']}"]
    out = [f"offload fallback {k} x{v}" for k, v in sorted(c.get("fallbacks", {}).items())]
    n = (c.get("conf_census") or {}).get("native_fallback_elements", 0)
    if n:
        out.append(f"offload: confidence head used the native TM backend for {n} element(s)")
    return out


_PROBES = {
    **OFFLOAD_PROBES,
    "confhead": _p_confhead,
    "fast_init": _p_fast_init,
    "cuda_graphs": _p_cuda_graphs,
    "graphs_strict": _p_graphs_strict,
    "templ_distinct": _p_templ_distinct,
    "paircache": _p_paircache,
    "trimul_cueq": lambda home: _p_trunk(home, "openfold3.core.model.latent.base_blocks", "PairBlock.tri_mul_out_in"),
    "trimul_v4": _p_pairfused("trimul_v4"),
    "triatt_block": _p_pairfused("triatt_block"),
    "pair_transition": _p_pairfused("pair_transition"),
    "rollout_bf16": _p_rollout,
    "dit_attn": _p_dit_attn,
    "dit_glue": _p_cell("dit_glue"),
    "token_agg": _p_cell("token_agg", want_on=True),
    "atom_window": _p_cell("atom_window", want_on=True),
    "atom_hoist": _p_cell("atom_hoist", want_on=True),
    "apb_trunk": _p_cell("apb_trunk"),
    "templ_embed": _p_cell("templ_embed", want_on=True),
    "castcache": _p_cell("castcache", want_on=True),
    "exactln": _p_cell("exactln", want_on=True),
    "ln_provider": _p_cell("ln_provider", want_on=True),
    "apb_hoist": _p_cell("apb_hoist", want_on=True),
    "trunk_graph": _p_cell("trunk_graph", want_on=True),
    "post_release": _p_cell("post_release", want_on=True),
    "tuner_guard": _p_cell("tuner_guard", want_on=True),
    "sync_hoist": _p_cell("sync_hoist", want_on=True),
    "fastjson": _p_cell("fastjson", want_on=True),
    "writer_overlap": _p_cell("writer_overlap", want_on=True),
    "hostfeat": _p_cell("hostfeat", want_on=True),
    "ckpt_mmap": _p_cell("ckpt_mmap", want_on=True),
    "postfwd_mem": _p_cell("postfwd_mem", want_on=True),
    "loader_workers": _p_cell("loader_workers", want_on=True),
    "triatt_exact": _p_cell("triatt_exact", want_on=True),
    "trimul_exact": _p_cell("trimul_exact", want_on=True),
    "trimul_form": _p_cell("trimul_form", want_on=True),
    "transition_exact": _p_cell("transition_exact", want_on=True),
    "triatt_provider": _p_pairprovider,
    "trimul_provider": _p_trimulprovider,
    "tp_shard_s": _p_tp_shard,
    "sample_loop": _p_sample_loop,
    "tp_triatt": _p_tp_triatt,
    "tp_trimul": _p_tp_trimul,
}
# Modules that must load from the mode's `fast_inference` hook directory.
CARRIER_MODULES = ("of3_fastinit", "of3_graphs")


def carrier_dir(res, home: Optional[str] = None) -> Optional[str]:
    """Return the mode's `fast_inference` hook directory, or None.

    Don't derive it from the hook-chaining environment variables, since each points only to the next hook.
    """
    hooks = list(getattr(res, "hooks", None) or [])
    if "fast_inference" not in hooks:
        return None
    dirs = list(getattr(res, "hook_dirs", None) or [])
    if len(dirs) == len(hooks):
        return dirs[hooks.index("fast_inference")]
    return modes.hook_dir(home or _env.tree_home(), "fast_inference")


def lever_applied(name: str, home: Optional[str] = None) -> Optional[bool]:
    """Return whether the optimization was applied, or None if unknown."""
    probe = _PROBES.get(name)
    if probe is None:
        return None
    try:
        return probe(home or _env.tree_home())
    except Exception:
        return None


def _aside_for_users_code(name: str) -> bool:
    """Return whether the optimization was bypassed in favor of the user's own code."""
    if name in ("host_pool", "conf_chunked", "confhead"):
        return bool((users := _mod("opt_core.of3_users_code")) and users.BIG_HEADS in users.TOLD)
    cell = _mod(f"{__package__}.cells.{name}") or _mod(f"{__package__}.{name}")
    return str(getattr(cell, "STATE", {}).get("reason")).endswith("wrapped")


def _set_allocator_late(exports: dict) -> None:
    """Pass the allocator setting to PyTorch directly if importing OpenFold3 has already started CUDA."""
    import warnings

    from opt_core.mem import torch_alloc

    state = torch_alloc.torch_state()
    late = torch_alloc.ENV in exports and state["cuda_initialized"] and state["runtime_api"]
    if late and torch_alloc.effective() == {"expandable": False, "source": "snapshot"}:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            torch_alloc.write_conf(exports[torch_alloc.ENV], via="runtime_api")


def _aside_for_the_allocator(name: str) -> bool:
    """Warn if PyTorch isn't using expandable segments."""
    from opt_core import of3_users_code
    from opt_core.mem.torch_alloc import custom_allocator, effective

    # A pluggable allocator still counts as a failure.
    if name != "alloc_expandable" or custom_allocator():
        return False
    if (found := effective())["expandable"] is not False or found["source"] == "no-cuda":
        return False
    of3_users_code.tell(
        name,
        "PyTorch's allocator isn't using expandable segments, so large inputs can need more GPU memory. "
        "To avoid that, set PYTORCH_CUDA_ALLOC_CONF to just expandable_segments:True before starting Python",
    )
    return True


# Reasons an optimization can stay off safely. Any other may mean edited or half-patched code.
_SAFE = "no_cueq|no_cuda_device|no CUDA device|NVRTC|no-provider|bad_word"


def _keep_fixes(off: list) -> None:
    """Install the accuracy fixes that usually come with the optimizations in `off`."""
    import torch
    from opt_core.of3_sampler import rotation

    if "rollout_bf16" in off:
        rotation.install(torch, sys.modules["openfold3.core.model.structure.diffusion_module"])
    if "trimul_v4" in off and modes.OF3O_HOOK not in _REPORT["hooks"]:  # With offloading, this would cost memory.
        from . import pair_sums

        pair_sums.install_without_kernels()


def failed_graphs() -> List[str]:
    sampler = getattr(_mod("of3_graphs"), "_STATE", {}).get("stats", {}).get("fallbacks")
    trunk = getattr(_mod("opt_core.of3_trunk.trunk_graph"), "STATE", {}).get("fallback", ())
    return ["cuda_graphs"] * bool(sampler) + ["trunk_graph"] * any("capture_failed" in word for word in trunk)


def only_lost_speed(rep: dict) -> bool:
    """Return whether only safe fallbacks occurred, warning of each."""
    import re

    from opt_core import lost

    record = levers_record(rep)
    # Unlike the sampler, the trunk keeps running if CUDA graph capture fails.
    causes = dict.fromkeys(
        {"trunk_graph"} & {*failed_graphs()}, "a CUDA graph couldn't be captured (see the error above)"
    )
    state_of = lambda name: getattr(_mod(f"{__package__}.cells.{name}"), "STATE", {})
    for name in record["levers_applied"]:
        state = state_of(name)
        counts = [state.get(key) for key in ("errors", "fallback", "reasons", "bits_differ")]
        counts.append(state_of("pairfused").get("reasons", {}).get(name))
        if name in ("apb_trunk", "dit_attn", "dit_glue"):
            module = _mod(f"{__package__}.cells.{name}" if name == "dit_attn" else f"opt_core.of3_sampler.{name}")
            counts.append(getattr(getattr(module, "_CORE", {}).get("mod"), "CENSUS", {}).get("fallback"))
        if name == "trimul_exact":
            counts.append([*state.get("bits_differ", {}).values()])
        for word in (str(word) for count in counts if isinstance(count, (dict, list)) for word in count):
            if re.search(r"error:|exactln:\w*Error:|build_failed|import:", word):
                causes.setdefault(name, f"a GPU kernel failed ({word})")
        if name in ("exactln", "ln_provider") and state.get("nvrtc", "") is None:
            causes.setdefault(name, f"NVRTC couldn't be loaded ({state['health']})")
    for name in record["levers_unavailable"]:
        state = state_of(name)
        reason = state.get("reason") if state.get("state") in ("refused", "off") else None
        if reason and re.search(_SAFE, reason):
            causes[name] = "cuEquivariance isn't available" if "no_cueq" in reason else reason
    lost.go_on(_report.PREFIX, rep["mode"], causes)
    return not ({*record["levers_unavailable"]} - {*causes} or record["off_carrier"] or record.get("offload_events"))


def levers_record(rep: Optional[dict] = None, home: Optional[str] = None) -> dict:
    """Return which requested optimizations were applied, unavailable or pending."""
    rep = rep if rep is not None else (_REPORT or {})
    home = home or rep.get("home") or _env.tree_home()
    requested = list(rep.get("levers_requested") or rep.get("levers") or [])
    applied, unavailable, pending, evidence = [], [], [], {}
    for name in requested:
        lv = LEVERS.get(name)
        target = lv.target if lv is not None else ""
        if not target:
            pending.append(name)
            evidence[name] = "no import target: not applied by a hook"
            continue
        if target not in sys.modules:
            pending.append(name)
            evidence[name] = f"pending: {target} not imported"
            continue
        got = lever_applied(name, home)
        if got:
            applied.append(name)
            evidence[name] = "applied: confirmed by the kit"
        elif _aside_for_the_allocator(name):
            pending.append(name)
            evidence[name] = "pending: PyTorch did not take the allocator setting"
        elif _aside_for_users_code(name):
            applied.append(name)
            evidence[name] = "applied, but skipped in favor of user code"
        else:
            unavailable.append(name)
            if got is False:
                detail = _offload_fn_detail(name)
                evidence[name] = (
                    f"unavailable: not applied ({detail} is installed in its place)"
                    if detail
                    else "unavailable: not applied"
                )
            else:
                evidence[name] = f"unavailable: {target} imported, but the kit has no record"
    carrier = rep.get("carrier")
    off_carrier = []
    if carrier:
        for mn in CARRIER_MODULES:
            m = sys.modules.get(mn)
            f = getattr(m, "__file__", None) if m is not None else None
            if f and not _under(f, carrier):
                off_carrier.append(f"{mn} loaded from {f}, expected {carrier}")
    census = offload_census()
    off_events = offload_partial(census)
    partial = bool(unavailable) or bool(off_carrier) or bool(off_events)
    out = {
        "levers_requested": requested,
        "levers_applied": applied,
        "levers_unavailable": unavailable,
        "levers_pending": pending,
        "partial": partial,
        "arm_complete": False if partial else (True if not pending else None),
        "lever_evidence": evidence,
        "carrier": carrier,
        "off_carrier": off_carrier,
    }
    if census is not None:
        out["offload"] = census
        out["offload_events"] = off_events
    return out


def _wrap_model_class(module) -> bool:
    """Wrap `OpenFold3` for instance counting and forward timing, and install other patches.

    Idempotent.
    """
    cls = getattr(module, MODEL_CLASS, None)
    if cls is None or _INSTANCES["wrapped"]:
        return False
    from opt_core import instances as _inst
    from opt_core import lost

    _inst.register_instance_counter(MODEL_MODULE, MODEL_CLASS)
    _report.wrap_forward_timer(cls, route="kit")
    fwd = getattr(cls, "forward", None)
    if fwd is not None:

        def forward(self, *a, _orig=fwd, **k):
            if not _INSTANCES.get("ready"):
                _INSTANCES["ready"] = True
                _report.log_ready()
            try:
                return lost.interruptible(_orig)(self, *a, **k)
            except Exception as error:
                restart.check_early(error)
                raise

        cls.forward = forward
        if (_REPORT or {}).get("mode") in ("fast", "big"):
            from . import has_clash

            has_clash.install(_report.TAG)
    if hasattr(cls, "_rollout"):
        # Older GPUs always run without the kernels, and would be slower with these fixes.
        if _REPORT and _REPORT["gpu"].get("supported") is not False:
            if not {*restart.KERNELS} & {*_REPORT.get("levers", ())}:
                _keep_fixes(_REPORT.get("levers_off") or [])
        from opt_core import of3_guard
        from opt_core.mem.torch_hostpair import LayerNormGuard

        LayerNormGuard().install()
        of3_guard.install(cls, exact=(_REPORT or {}).get("mode") == "exact")
    _INSTANCES["wrapped"] = True
    return True


class _CounterFinder:
    """Import hook that wraps `OpenFold3` right after its module is imported.

    `busy` makes re-entrant calls return None, since other finders also walk `sys.meta_path`.
    """

    def __init__(self):
        self.done = False
        self.busy = False
        self.wraps = 0

    def find_spec(self, fullname, path=None, target=None):
        if self.done or self.busy or fullname != MODEL_MODULE:
            return None
        self.busy = True
        try:
            spec = None
            for finder in sys.meta_path:
                if finder is self:
                    continue
                try:
                    spec = finder.find_spec(fullname, path, target)
                except Exception:
                    spec = None
                if spec is not None:
                    break
            if spec is None or spec.loader is None:
                return None
            self.wraps += 1
            orig = spec.loader.exec_module

            def exec_module(module, _orig=orig):
                from opt_core import of3_scripts

                of3_scripts.before_levers()
                _orig(module)
                self.done = True
                _wrap_model_class(module)

            spec.loader.exec_module = exec_module
            return spec
        finally:
            self.busy = False


def register_instance_counter() -> str:
    global _COUNTER_FINDER
    m = sys.modules.get(MODEL_MODULE)
    if m is not None:
        return "wrapped" if _wrap_model_class(m) else "already"
    if _COUNTER_FINDER is None:
        _COUNTER_FINDER = _CounterFinder()
        sys.meta_path.insert(0, _COUNTER_FINDER)  # This finder is never consulted if placed after Python's PathFinder.
    return "armed"


# Maps optimization name to (opt_core kernel name, import alias).
CORE_KERNEL_ROUTES: Dict[str, Tuple[str, str]] = {}
# The opt_core kernels to expose as top-level modules, keyed by optimization.
# Don't add the `triattn` dispatcher here, since it would shadow another bundled package of the same name.
CORE_CELL_LEVERS: Dict[str, Tuple[str, ...]] = {
    "trimul_v4": ("fpf_trimul_v4",),
    "triatt_block": ("flash_triattn", "fpf_triatt_pro", "fpf_triatt_epi", "lnl_fused"),
    "pair_transition": ("fpf_transition", "lnl_fused"),
    "dit_attn": ("dtk_kernels", "apb_attn"),
    "dit_glue": ("dtk_kernels", "apb_attn"),
    "apb_trunk": ("apb_attn",),
    "token_agg": ("dtk_kernels",),
    "atom_window": ("atom_window",),
    "templ_embed": ("templ_embed",),
    "tp_triatt": ("flash_triattn",),
    "tp_trimul": ("fpf_trimul_v4",),
    "triatt_provider": ("fpf_triatt_k2b", "flash_triattn"),
    "trimul_provider": ("fpf_trimul_v4",),
    "exactln": ("ln",),
    "ln_provider": ("ln",),
    "transition_exact": ("fpf_transition",),
}
CORE_KERNEL_EXPORTS: Dict[str, Dict[str, str]] = {}


def core_routes(levers) -> Dict[str, Tuple[str, str]]:
    return {l: CORE_KERNEL_ROUTES[l] for l in levers if l in CORE_KERNEL_ROUTES}


def core_cell_levers(levers) -> Dict[str, Tuple[str, ...]]:
    return {l: CORE_CELL_LEVERS[l] for l in levers if l in CORE_CELL_LEVERS}


def core_carried_exports() -> Dict[str, str]:
    from opt_core.attn import pair_fused as PF

    return dict(PF.carried_exports())


def core_route_gate(name: str, environ: Optional[dict] = None):
    """Point `import <name>` at opt_core's copy and check the import and environment variables."""
    from opt_core import kernels

    kernels.route(name)
    return kernels.route_check(name, environ=environ)


class CoreAliasFinder:
    def __init__(self, name: str, alias: str, path: str):
        self.name, self.alias, self.path = name, alias, path

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.alias:
            return None
        import importlib.util

        return importlib.util.spec_from_file_location(self.alias, self.path)


def apply_core_route(name: str, alias: str) -> str:
    """Make `import <alias>` load opt_core's copy of kernel `name`, and return its path."""
    from opt_core import kernels

    kernels.route(name)
    path = kernels.carried_path(name)
    sys.meta_path[:] = [f for f in sys.meta_path if not (isinstance(f, CoreAliasFinder) and f.alias == alias)]
    sys.meta_path.insert(0, CoreAliasFinder(name, alias, path))
    stale = sys.modules.get(alias)
    if stale is not None and os.path.abspath(getattr(stale, "__file__", "") or "") != os.path.abspath(path):
        del sys.modules[alias]
    return path


def activate(
    mode: str,
    *,
    strict: bool = False,
    trigger: Optional[str] = None,
    dry_run: bool = False,
    home: Optional[str] = None,
    environ: Optional[dict] = None,
    log: bool = True,
    n_tokens: Optional[int] = None,
    n_gpu=None,
) -> dict:
    global _REPORT
    _log = _report.log_activation if log else (lambda rep, stream=None: _report.activation_line(rep))
    environ = os.environ if environ is None else environ
    home = home or _env.tree_home(environ)
    try:
        mode = modes.check_mode(mode)
    except ValueError as e:
        rep = {"active": False, "mode": mode, "reason": str(e), "package_version": __version__}
        _log(rep)
        if strict:
            raise ActivationError(str(e))
        return rep
    if _REPORT is not None and not dry_run:
        if _REPORT.get("mode") == mode and (
            mode not in modes.MODE_LINES or _REPORT.get("line") == modes.line_arg(mode, environ, n_gpu)
        ):
            return dict(_REPORT)
        reason = (
            f"cannot enable mode {mode}: {_REPORT.get('mode')}/{_REPORT.get('line') or '-'} is "
            "already enabled in this process"
        )
        if strict:
            raise ActivationError(reason)
        return {"active": False, "mode": mode, "reason": reason, "package_version": __version__}
    refusal, pin = None, None
    try:  # Reject a missing or outdated opt_core.
        from ._core_gate import gate
        from ._core_gate import CoreGateRefused

        try:
            pin = gate(__file__, tag=_report.TAG)
        except CoreGateRefused as e:
            refusal = e.line.split("NOT ACTIVE: reason=", 1)[1].strip() if "NOT ACTIVE: reason=" in e.line else e.reason
        refusal = refusal or modes.core_refusal()
    except ImportError as e:  # pragma: no cover
        refusal = f"core_pin_unreadable: {e}"
    if refusal:
        rep = {"active": False, "mode": mode, "reason": refusal, "package_version": __version__}
        _log(rep)
        if strict:
            raise ActivationError(rep["reason"])
        return rep
    base = {
        "mode": mode,
        "package_version": __version__,
        "openfold3_version": modes.openfold3_version(),
        "torch": modes.torch_version(),
        "triton": modes.triton_version(),
        "gpu": gpu_probe(environ),
        "trigger": trigger,
        "dry_run": dry_run,
        "home": home,
        "compile": modes.COMPILE_STATE,
        "target_gpu": environ.get(ENV_TARGET_GPU),
        "det": environ.get("OF3_DETERMINISTIC"),
    }
    notes: List[str] = []
    if mode == "off":
        if modes.levers_off_ignored(environ):
            notes.append(modes.levers_off_ignored(environ))
        rep = dict(
            base,
            active=False,
            line=None,
            line_spelling="off",
            levers=[],
            levers_requested=[],
            levers_applied=[],
            levers_unavailable=[],
            levers_pending=[],
            partial=False,
            arm_complete=None,
            carrier=None,
            hooks=[],
            env={},
            reason="mode off: running the original OpenFold3 code",
            notes=notes,
        )
        if not dry_run:
            _REPORT = rep
        _log(rep)
        return dict(rep)
    try:
        res = modes.resolve(mode, home, environ=environ, n_tokens=n_tokens, n_gpu=n_gpu)
        on_turing = base["gpu"].get("supported") is False
        if on_turing:
            from . import turing

            supported = turing.without_unsupported(res, environ, base["gpu"]["cc"])
            res = modes.resolve(mode, home, environ=supported, n_tokens=n_tokens, n_gpu=n_gpu)
    except ValueError as e:
        rep = dict(base, active=False, reason=str(e))
        _log(rep)
        if strict:
            raise ActivationError(str(e))
        return rep
    base["n_gpu"] = modes.rank_world(environ) if (mode == "big" and res.line in modes.TP_LINES) else 1
    base.update(
        line=res.line,
        line_spelling=modes.describe_line(res),
        tier=res.tier,
        hooks=list(res.hooks),
        hooks_spelling=">".join(modes.hook_spellings(res)),
        hook_dirs=list(res.hook_dirs),
        entry_hook=res.entry_hook,
        env=dict(res.exports),
        unset=list(res.unsets),
        levers=list(res.levers),
        levers_requested=list(res.levers),
        levers_applied=[],
        levers_unavailable=[],
        levers_pending=list(res.levers),
        levers_off=list(res.levers_off),
        partial=False,
        arm_complete=None,
        applied="at import",
        carrier=carrier_dir(res, home),
        lever_tiers={n: LEVERS[n].tier for n in res.levers if n in LEVERS},
        source=res.source,
        size_gate=res.size_gate,
        gate_reason=res.gate_reason,
        of3o_gate=res.of3o_gate,
        of3o_reason=res.of3o_reason,
        of3o_min_tokens=res.of3o_min_tokens,
        reach_gate=res.reach_gate,
        reach_reason=res.reach_reason,
        reach_min_tokens=res.reach_min_tokens,
        reach_off=list(res.reach_off),
        conf_gate=res.conf_gate,
        conf_reason=res.conf_reason,
        graphs_cap=modes.graphs_cap(
            environ,
            modes.line_graphs_cap(modes.LINES[(res.mode, res.line)])
            if (res.mode, res.line) in modes.LINES
            else modes.GRAPHS_MAX_TOKENS,
        )
        if not res.conflicts
        else None,
        n_tokens=res.n_tokens,
        precision=res.precision,
    )
    notes += res.notes
    tg = environ.get(ENV_TARGET_GPU)
    g = base["gpu"]
    if tg and g.get("name"):
        from opt_core import gates as _gates

        if not _gates.gpu_name_check(g, tg, fold_case=True).ok:
            notes.append(f"{ENV_TARGET_GPU}={tg} but this GPU is {g['name']}")
    problems: List[str] = []
    base["core"] = pin
    v = version_gate(home)
    if v:
        problems.append(v)
    problems += res.conflicts
    late = late_activation_gate()
    if late and not dry_run:
        problems.append(late)
    elif late:
        notes.append(late)
    routes = core_routes(res.levers)
    cells = core_cell_levers(res.levers)
    cell_exports = {
        k: os.path.join(home, rel)
        for names in cells.values()
        for name in names
        for k, rel in CORE_KERNEL_EXPORTS.get(name, {}).items()
    }
    if cells:
        cell_exports.update(core_carried_exports())
    # Don't overwrite variables that the caller already set.
    cell_exports = {k: v for k, v in cell_exports.items() if k not in environ}
    res.exports.update(cell_exports)
    gate_env = dict(environ)
    gate_env.update(cell_exports)
    gated = {}
    for lever, names in list((l, (n,)) for l, (n, a) in routes.items()) + list(cells.items()):
        for name in names:
            g = gated.get(name) or core_route_gate(name, gate_env)
            gated[name] = g
            base.setdefault("gates", {})[g.name] = {
                "ok": g.ok,
                "reason": g.reason,
                **{k: g.details.get(k) for k in ("resolved", "core_copy", "routed")},
            }
            if not g.ok:
                problems.append(f"optimization {lever}: {g.reason}")
    if cells:
        try:
            import importlib

            importlib.import_module("opt_core.attn.pair_fused")
        except Exception as e:  # noqa: BLE001
            problems.append(
                f"optimizations {', '.join(sorted(cells))}: failed to import opt_core.attn.pair_fused ({e!r})"
            )
    base["core_routes"] = sorted(set(routes) | set(cells))
    if problems:
        rep = dict(base, active=False, reason="; ".join(problems), notes=notes)
        _log(rep)
        if strict:
            raise ActivationError(rep["reason"])
        return rep
    if dry_run:
        rep = dict(base, active=False, reason=_report.DRY_RUN_OK, notes=notes)
        _log(rep)
        return rep
    # Export settings before anything initializes CUDA.
    for k in res.unsets:
        os.environ.pop(k, None)
    os.environ.update(res.exports)
    _set_allocator_late(res.exports)
    os.environ[ENV_MODE] = mode
    _hooks.put_on_sys_path(res.hook_dirs)
    # Register before the hooks' exit handlers, since atexit runs in LIFO order.
    _report.register_exit_tally(status, instances)
    for lever, (name, alias) in routes.items():
        apply_core_route(name, alias)
    try:
        run = _hooks.run(res.entry_hook, res.hooks[0])
    except Exception as e:
        rep = dict(base, active=False, apply_failed=True, reason=f"hook {res.entry_hook} failed: {e!r}", notes=notes)
        _REPORT = rep
        _log(rep)
        raise ActivationError(rep["reason"]) from e
    inst = _hooks.installed(home)
    miss = _hooks.missing(res, home)
    if miss:
        rep = dict(
            base,
            active=False,
            apply_failed=True,
            hooks_installed=inst,
            reason=(
                f"hook(s) of {', '.join(miss)} not installed after "
                f"{os.path.basename(os.path.dirname(res.entry_hook))}/sitecustomize.py ran"
            ),
            notes=notes,
        )
        _REPORT = rep
        _log(rep)
        raise ActivationError(rep["reason"])
    if mode != "exact":
        from opt_core import cueq_float32

        cueq_float32.install(_report.TAG, "openfold3.core.model.primitives.attention:_cueq_triangle_attn")
    from opt_core import of3_alignments, of3_defaults

    of3_alignments.install(_report.TAG, mend=mode != "exact")
    of3_defaults.install(_report.TAG, mend=mode != "exact")
    if mode != "exact" or on_turing:  # On older GPUs, OpenFold3's own kernels may fail every query.
        from opt_core import of3_failed

        of3_failed.install(_report.TAG)
    if f"{__package__}.cli" not in sys.modules:
        from opt_core import of3_outputs

        of3_outputs.warn_on_resume(_report.TAG)
        import atexit

        # Called for its warnings, which the kit's own commands print themselves.
        atexit.register(lambda: instances() and only_lost_speed(base))
    counter = register_instance_counter()
    from . import templ_devices

    templ_devices.install(_report.TAG)
    from . import own_answers, own_folders

    own_answers.install(_report.TAG)
    own_folders.install(_report.TAG)
    from . import dotted_names

    dotted_names.install(_report.TAG)
    from . import paired_msas

    paired_msas.install(_report.TAG, mend=mode != "exact")
    if mode == "fast":                                            # the fast mode's precision on every route: pl_trainer_args.precision = bf16-mixed where upstream's Trainer reads it
        from . import precision as _precision                    #  (silent under the CLI's composed bf16 yaml; named when a config said otherwise)
        _precision.install()
    elif mode == "big" and restart.HANDED.get("short_of_memory"):
        from . import precision as _precision

        _precision.install_default()
    elif mode == "exact":  # The chunk size tuner can crash when upstream's optional kernels are disabled.
        from opt_core.of3_trunk import tuner_guard

        tuner_guard.arm(_report.TAG)
    from . import templ_guard

    templ_guard.install()
    from . import ccd_stereo

    ccd_stereo.install(_report.TAG, mend=mode != "exact")
    if mode != "exact":
        from . import own_templates

        own_templates.install(_report.TAG)
    for _cell in modes.ACTIVATION_CELLS:  # These optimizations are installed here instead of by a hook.
        try:
            import importlib

            _m = importlib.import_module(f"openfold3_opt.cells.{_cell}")
            _m.install(environ)
        except ValueError as _e:
            sys.stderr.write(
                f"{_report.TAG} optimization {_cell} not installed: {_e}. Falling back to the original code.\n"
            )
            notes = list(notes) + [f"optimization {_cell} not installed: {_e}"]
    if on_turing:
        turing.install(_report.TAG, exact=mode == "exact")
    restart.install()  # Must follow own_templates.install, whose patch of prepare_data it replaces.
    from .registry import declare_arch

    declare_arch()
    rep = dict(
        base,
        active=True,
        hooks_installed=inst,
        hook_run=run,
        instance_counter=counter,
        templ_guard=True,
        notes=notes,
        sys_path_head=sys.path[: len(res.hook_dirs)],
    )
    _REPORT = rep
    _log(rep)
    _REPORT["logged"] = True
    return dict(_REPORT)
