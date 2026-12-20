"""Import hooks that rebind the bundled multi-GPU Protenix modules to opt_core and kit code."""

import os
import sys

ENV, WORD = "PROTENIX_OPT_TP_ROUTE", "rowpair"
CORE_PKG = "opt_core.mem.rowpair"
TAG = "protenix-opt"

# Map each bundled module to (opt_core module, names to rebind).
ROUTES = {
    "ptx_tp.dist": (
        "opt_core.mem.rowpair.dist",
        (
            "init_from_env", "is_dist", "barrier", "Layout", "zmeta", "all_gather_rows", "gather_rows_to_rank0",
            "alltoall_window", "transpose_shards", "ring_blocks", "allreduce_checksum", "broadcast_obj",
            "world", "allreduce_", "zlen", "checksum", "zclone", "zalloc_like", "zblocks",
            "gather_cat_to_rank0", "transpose_blocks",
        ),
    ),
    "ptx_tp.blockreduce": (
        "opt_core.mem.rowpair.confidence",
        (
            "tm_bin_centers", "tm_d0", "tm_bin_weight", "expected_value_rows", "Context", "ChainIndex",
            "RowBlockReducer", "gpde_from_full", "max_row_chunk", "gather_cat_to_rank0",
        ),
    ),
    "ptx_tp.bcast": (
        "opt_core.mem.rowpair.bcast",
        ("comm_device", "broadcast_tensordict", "tensordict_checksum", "assert_replicated"),
    ),
    "ptx_tp.contract": (
        "opt_core.mem.rowpair.trimul",
        (
            "gemm_a_layout", "gemm_b_layout", "max_rows_per_launch", "default_rows_a", "default_rows_b",
            "ContractStats", "rowshard_outer_contract", "colshard_inner_contract",
        ),
    ),
}
ELSEWHERE = {("ptx_tp.blockreduce", "gather_cat_to_rank0"): "opt_core.mem.rowpair.dist"}
CARRIED = {
    (
        "ptx_tp.contract",
        "rowsplit_attention",
    ): "the opt_core equivalent, rowpair.triatt.triatt_starting, has a different signature"
}
BIND_PKG = "protenix_opt.tp_bind"
# Map each bundled module to (kit module, names to rebind).
BIND = {
    "ptx_tp.trunk": (
        "protenix_opt.tp_bind.trunk",
        (
            "get_pairformer_output_tp",
            "zinit_rows",
            "zinit_rows_block",
            "recycle_rows",
            "relp_rows",
            "relp_block",
            "contact_probs_rows",
        ),
    ),
    "ptx_tp.template": ("protenix_opt.tp_bind.template", ("tp_template_embedder", "template_embedder_is_active")),
    "ptx_tp.diffusion": ("protenix_opt.tp_bind.diffusion", ("tp_prepare_cache", "tp_sample_diffusion", "report")),
    "ptx_tp.pairformer": ("protenix_opt.tp_bind.pairstack", ("tp_pairformer_block", "tp_pairformer_stack")),
    "ptx_tp.msa": ("protenix_opt.tp_bind.pairstack", ("tp_pair_stack_block",)),
}
BOUND = tuple(m.split(".", 1)[1] for m in BIND)
BIND_LINE = "TP-BIND"
ROUTED = tuple(m.split(".", 1)[1] for m in ROUTES)
LAUNCH_SITE = ("ptx_tp.launch_core", "torchrun_cmd", "protenix_opt.tp_bind.launch")
LINE = "TP-ROUTE"

_announced = set()
_patches = []
_bind_patches = []


def bridge_env(environ=None):
    """Copy torchrun's rank variables into unset ROWPAIR_* variables, in place.

    ROWPAIR_STORE defaults to a path under the temporary directory.
    """
    env = os.environ if environ is None else environ
    if "WORLD_SIZE" not in env:
        return {}
    pairs = (
        ("ROWPAIR_RANK", "RANK"),
        ("ROWPAIR_WORLD", "WORLD_SIZE"),
        ("ROWPAIR_LOCAL_RANK", "LOCAL_RANK"),
        ("ROWPAIR_ADDR", "MASTER_ADDR"),
        ("ROWPAIR_PORT", "MASTER_PORT"),
    )
    set_ = {}
    for dst, src in pairs:
        if dst not in env and src in env:
            env[dst] = set_[dst] = env[src]
    if not env.get("ROWPAIR_STORE", "").strip():
        run = (
            env.get("TORCHELASTIC_RUN_ID") or f"{env.get('MASTER_ADDR', '127.0.0.1')}_{env.get('MASTER_PORT', '29500')}"
        )
        run = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in run)
        d = os.path.join(store_parent(env), run)
        os.makedirs(d, mode=0o700, exist_ok=True)
        env["ROWPAIR_STORE"] = set_["ROWPAIR_STORE"] = os.path.join(d, "c10d_store")
    return set_


class StoreDirRefused(RuntimeError):
    """Raised when the file-store directory for the ranks is not private to this user.

    There is no per-process fallback, since all ranks must use the same directory.
    """


def store_parent(environ=None) -> str:
    """Return this user's private parent directory for the ranks' file stores."""
    import stat
    import tempfile

    env = os.environ if environ is None else environ
    tmp = env.get("TMPDIR") or tempfile.gettempdir()
    d = os.path.join(tmp, "protenix_opt_rowpair-uid%d" % os.geteuid())
    if not os.path.lexists(d):
        try:
            os.mkdir(d, 0o700)
        except FileExistsError:  # Another rank created it first.
            pass
    st = os.lstat(d)
    why = None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        why = "is a symbolic link or not a directory"
    elif st.st_uid != os.geteuid():
        why = f"belongs to uid {st.st_uid}, not to this process (uid {os.geteuid()})"
    elif st.st_mode & 0o022:
        why = f"is writable by group or other (mode {stat.S_IMODE(st.st_mode):04o})"
    if why is not None:
        raise StoreDirRefused(
            f"[protenix-opt] rank file store: ERROR: cannot use {d} because it {why}. Remove it, or set "
            "ROWPAIR_STORE to a path you own."
        )
    return d


def _core_object(carried, name, table=None):
    import importlib

    table = ROUTES if table is None else table
    return getattr(importlib.import_module(ELSEWHERE.get((carried, name), table[carried][0])), name)


def _factory(carried, table=None, line=LINE):
    """Return an import hook that rebinds all listed names of a bundled module."""
    table = ROUTES if table is None else table
    core_module, names = table[carried]

    def make(_original, _m=carried):
        mod = sys.modules[_m]
        for n in names[1:]:
            setattr(mod, n, _core_object(_m, n, table))
        obj = _core_object(_m, names[0], table)
        if _m not in _announced:
            _announced.add(_m)
            core = sys.modules.get(core_module)
            sys.stderr.write(
                f"[{TAG}] {line} {_m} -> {core_module} names={len(names)} core={getattr(core, '__file__', '?')}\n"
            )
            sys.stderr.flush()
        return obj

    return make


def install(environ=None):
    """Install the import hooks that rebind the bundled modules. Idempotent."""
    global _patches
    if _patches:
        return _patches
    bridge_env(environ)
    from . import _core  # noqa: F401  # Side-effect import that makes the pinned opt_core importable.
    from opt_core.autoload import patch_attr_at_import

    env = os.environ if environ is None else environ
    if (env.get("ROWPAIR_RANK_THREADS") or "").strip():
        from opt_core.mem.rowpair.dist import apply_rank_threads

        apply_rank_threads(
            env.get("ROWPAIR_RANK_THREADS"), local_world=int(env.get("PTX_TP") or env.get("LOCAL_WORLD_SIZE") or 1)
        )
    out = []
    for carried, (core_module, names) in ROUTES.items():
        out.append(patch_attr_at_import(carried, names[0], _factory(carried), tag=TAG, name=f"tp_route:{carried}"))
    out.append(patch_attr_at_import(LAUNCH_SITE[0], LAUNCH_SITE[1], _launch_factory, tag=TAG, name="tp_route:launch"))
    from .tp_bind import census as _census

    out.extend(_census.install())
    from .tp_bind import layout_guard as _lg

    out.append(patch_attr_at_import(_lg.SITE[0], _lg.SITE[1], _lg.guard_factory, tag=TAG, name="tp_route:layout_guard"))
    for carried, (bind_module, names) in BIND.items():
        _bind_patches.append(
            patch_attr_at_import(
                carried, names[0], _factory(carried, BIND, BIND_LINE), tag=TAG, name=f"tp_bind:{carried}"
            )
        )
    _patches = out
    return out


def _launch_factory(_original):
    """Return the kit's torchrun command builder, which uses a file-based rendezvous."""
    import importlib

    mod = importlib.import_module(LAUNCH_SITE[2])
    if LAUNCH_SITE[0] not in _announced:
        _announced.add(LAUNCH_SITE[0])
        sys.stderr.write(
            f"[{TAG}] TP-ROUTE-LAUNCH {LAUNCH_SITE[0]}.{LAUNCH_SITE[1]} -> {LAUNCH_SITE[2]} ({mod.NAME})\n"
        )
        sys.stderr.flush()
    return getattr(mod, LAUNCH_SITE[1])


def selected(environ=None):
    env = os.environ if environ is None else environ
    return (env.get(ENV) or "").strip() == WORD


def route_lines(text):
    import re

    return [m.group(1) for m in re.finditer(rf"\[{TAG}\] {LINE} (ptx_tp\.\w+) -> ", text)]


def bind_lines(text):
    import re

    return [m.group(1) for m in re.finditer(rf"\[{TAG}\] {BIND_LINE} (ptx_tp\.\w+) -> ", text)]
