"""Memory optimizations for Chai-1's `big` mode, which builds on `fast`.

The trunk drops trailing all-masked MSA rows and runs pair-weighted averaging on row blocks. On
large inputs, the triangle ops and outer-product mean also run on row blocks. The denoiser step runs
without CUDA graphs.
"""

from __future__ import annotations

import os
import sys
import weakref
from typing import Optional

PREFIX = "CHAI1"
TAG = "chai1-opt"
BASE = "fast"
LINE_NAME = "lean"
LINE = ("msa_rows", "msa_chunk", "trunk_chunk", "opm_chunk", "nograph")
MSA_CHUNK_ROWS = 1024
MSA_CHUNK_MIN_N = 0  # Minimum token count for `msa_chunk`. 0 means every size.
SURFACE = (
    'apply_line', 'graphed_override', '_resolve_memclass', '_device_total_gib', '_gate_hoist2', '_slice_msa_rows',
    '_check_msa_chunk', '_install_nograph', '_gate_nograph', '_check_nograph', '_check_opm_chunk', '_check_trunk_chunk',
    'GATE_TABLE', 'config_gates',
)
NOGRAPH_MIN_N = 0  # Minimum crop size for disabling CUDA graphs. 0 means every size.
GATE_LINE_NAME = "gate"  # Name prefix for size-gated configurations, as in `gate2048`.
TRUNK_CHUNK_ROWS = 256
TRUNK_CHUNK_MIN_N = 1536
OPM_CHUNK_ROWS = 256
OPM_CHUNK_MIN_N = 1536
# Per-GPU size thresholds at which `big` starts chunking the trunk and stops using `hoist2` (0 = never stops).
GATE_TABLE = {
    "h100": {"trunk_chunk": 2048, "opm_chunk": 2048, "hoist2_max_n": 0},
    "a100": {"trunk_chunk": 1536, "opm_chunk": 1536, "hoist2_max_n": 1536},
}
DEFAULT_GATES = "a100"  # Default row for unknown or unset target GPUs.
MEMCLASS_ROW = {"80g": "h100", "40g": "a100"}
MEMCLASS_MIN_GIB = 60  # Devices with at least this much memory use the h100 row.
GATE_WORDS = {
    f"{PREFIX}_BIG_MSA_CHUNK_MIN_N": "msa_chunk",
    f"{PREFIX}_BIG_NOGRAPH_MIN_N": "nograph",
    f"{PREFIX}_BIG_TRUNK_CHUNK_MIN_N": "trunk_chunk",
    f"{PREFIX}_BIG_OPM_CHUNK_MIN_N": "opm_chunk",
    f"{PREFIX}_BIG_HOIST2_MAX_N": "hoist2",
}


def config_gates(environ=None):
    """Return (name, GATE_TABLE row) for MODEL_OPT_TARGET_GPU, defaulting to DEFAULT_GATES."""
    environ = os.environ if environ is None else environ
    t = str(environ.get("MODEL_OPT_TARGET_GPU") or "").strip().lower()
    name = t if t in GATE_TABLE else DEFAULT_GATES
    return name, dict(GATE_TABLE[name])


def gate_words(environ) -> dict:
    """Return the size thresholds set in `environ`, keyed by optimization.

    Raises ValueError for any other CHAI1_BIG_* variable.
    """
    head = f"{PREFIX}_BIG_"
    unknown = sorted(k for k in environ if str(k).startswith(head) and k not in GATE_WORDS)
    if unknown:
        raise ValueError(
            f"{', '.join(unknown)}: not a supported variable. The only {head}* variables are {', '.join(GATE_WORDS)}, "
            "which set size thresholds. Memory optimizations cannot be turned on or off."
        )
    return {GATE_WORDS[k]: str(environ[k]).strip() for k in GATE_WORDS if k in environ}


ITEM_ANCHOR = "token_pair_trunk_initial_repr"  # Trunk argument that is a new object for each fold.
GRAPH_SITE = "hoisted_denoiser_step"  # Name of the denoiser step in the CUDA-graph policy.
NOT_PRESENT = "reason=producer_missing:opt_core.mem"  # Reason reported when opt_core.mem is unavailable.

_STATE = {
    "record": None,
    "ctx": None,
    "line": None,
    "levers": {},
    "installers": [],
    "graphed": {"value": None},
    "unit": None,
    "n_units": 0,
    "anchor": None,
    "marked": set(),
    "site_skipped": set(),
    "registered": False,
    "adopted": False,
    "chunk_entries": 0,
    "line_name": LINE_NAME,
    "min_n": {},
    "gated": False,
    "unit_n": None,
    "gate_census": None,
    "dw": None,
    "graphed_rule": None,
    "forced_nograph": False,
    "memclass": None,
    "memclass_gib": None,
    "memclass_row": None,
    "min_n_override": {},
    "explicit_gates": set(),
    "is_line": False,
    "hoist2_in_row": False,
}


def reset_for_tests() -> None:
    _STATE.update(
        record=None,
        ctx=None,
        line=None,
        levers={},
        installers=[],
        graphed={"value": None},
        unit=None,
        n_units=0,
        anchor=None,
        marked=set(),
        site_skipped=set(),
        adopted=False,
        chunk_entries=0,
        line_name=LINE_NAME,
        min_n={},
        gated=False,
        unit_n=None,
        gate_census=None,
        dw=None,
        graphed_rule=None,
        forced_nograph=False,
    )
    _STATE.update(
        memclass=None,
        memclass_gib=None,
        memclass_row=None,
        min_n_override={},
        explicit_gates=set(),
        is_line=False,
        hoist2_in_row=False,
    )


def mem():
    """Import opt_core.mem, raising ImportError if it is unavailable."""
    from . import _core

    _core.ensure_importable()
    try:
        from opt_core import mem as _mem
        from opt_core.mem import compose, record, registry  # noqa: F401

        _mem.Ctx, _mem.apply, _mem.compose_big  # noqa: B018
    except (ImportError, AttributeError) as e:
        raise ImportError(f"{NOT_PRESENT} ({e})") from None
    return _mem


def refusal() -> Optional[str]:
    """Return why the mode can't run on this install, or None."""
    try:
        mem()
    except ImportError as e:
        return str(e)
    return None


def graphed_override() -> Optional[bool]:
    """Return False if `nograph` disables CUDA graphs for all inputs, else None."""
    g = _STATE["graphed"]
    return g.get("value") if isinstance(g, dict) else None


def record():
    return _STATE["record"]


def active() -> bool:
    r = _STATE["record"]
    return r is not None and not r.refused


def mode_field() -> Optional[str]:
    """Return the configuration name and optimizations as `name:a,b`, or None if not applied."""
    r = _STATE["record"]
    if r is None:
        return None
    return f"{_STATE['line_name']}:" + (",".join(r.levers) or "none")


def _register() -> None:
    """Register this module's optimizations with opt_core.mem, once per process."""
    if _STATE["registered"]:
        return
    M = mem()
    R = M.registry
    Applied, refuse, register, RefusalError = R.Applied, R.refuse, R.register, R.RefusalError

    def _hooks(ctx, lever):
        return ctx.require(lever, "installers")

    def _needs(lever, *keys):
        def applies(ctx):
            ctx.require(lever, *keys)
            return None

        return applies

    @register(
        "msa_rows",
        family="chunk",
        exact="measured",
        exact_reason=(
            "dropping the fully masked MSA rows changes the accumulation order, so results may differ, "
            "especially with deep MSAs"
        ),
        applies=_needs("msa_rows", "installers"),
        preconditions=("hooks.installers",),
        description="the trunk's MSA module, run without the MSA padding rows",
    )
    def msa_rows(ctx) -> Applied:
        h = _hooks(ctx, "msa_rows")
        h["installers"].append(("msa_rows", _install_msa_rows))
        return Applied(
            lever="msa_rows",
            settings={"anchor": ITEM_ANCHOR},
            sites=("EagerTrunkWrapper.forward: msa_input_feats/msa_mask sliced to S_eff before move_to_device",),
        )

    @register(
        "msa_chunk",
        family="chunk",
        exact="measured",
        exact_reason="pair-weighted averaging is independent for each MSA row, but identical output is not guaranteed",
        applies=_needs("msa_chunk", "installers"),
        preconditions=("hooks.installers", "chunk.chunk_rows"),
        settings=("rows", "min_n"),
        description="MSA pair-weighted averaging, computed in row chunks when the crop size is at least min_n",
    )
    def msa_chunk(ctx) -> Applied:
        h = _hooks(ctx, "msa_chunk")
        rows = ctx.setting("msa_chunk", "rows", MSA_CHUNK_ROWS, cast=int)
        if rows < 1:
            raise RefusalError(refuse("msa_chunk", "setting.rows", f"rows must be >= 1, got {rows}"))
        min_n = ctx.setting("msa_chunk", "min_n", MSA_CHUNK_MIN_N, cast=int)
        _STATE["min_n"]["msa_chunk"] = min_n
        try:
            from opt_core.mem import chunk as C

            C.chunk_rows
        except (ImportError, AttributeError) as e:
            raise RefusalError(
                refuse("msa_chunk", "chunk.chunk_rows", f"opt_core.mem.chunk.chunk_rows not importable: {e}")
            )
        h["installers"].append(("msa_chunk", lambda parts, S, rec: _install_msa_chunk(parts, S, rec, rows, min_n)))
        return Applied(
            lever="msa_chunk",
            settings={"rows": rows, "min_n": min_n, "via": "opt_core.mem.chunk.chunk_rows(site=msa_rows)"},
            sites=("chai1_eager.trunk.MSAPairWeightedAveraging.forward (instances patched to use chunk_rows)",),
        )

    @register(
        "trunk_chunk",
        family="chunk",
        exact="measured",
        exact_reason="chunked triangle attention uses a different kernel than fast mode, so results may differ",
        applies=_needs("trunk_chunk", "installers"),
        preconditions=("hooks.installers", "chunk.triangle_multiplication_chunked"),
        settings=("rows", "min_n"),
        description=(
            "triangle multiplication and triangle attention in the pair and template stacks, computed in row chunks"
        ),
    )
    def trunk_chunk(ctx) -> Applied:
        h = _hooks(ctx, "trunk_chunk")
        rows = ctx.setting("trunk_chunk", "rows", TRUNK_CHUNK_ROWS, cast=int)
        min_n = ctx.setting("trunk_chunk", "min_n", TRUNK_CHUNK_MIN_N, cast=int)
        _STATE["min_n"]["trunk_chunk"] = min_n
        if rows < 1:
            raise RefusalError(refuse("trunk_chunk", "setting.rows", f"rows must be >= 1, got {rows}"))
        try:
            from opt_core.mem import chunk as C

            C.triangle_multiplication_chunked, C.TriMulParts
        except (ImportError, AttributeError) as e:
            raise RefusalError(refuse("trunk_chunk", "chunk.triangle_multiplication_chunked", f"not importable: {e}"))
        h["installers"].append(("trunk_chunk", lambda parts, S, rec: _install_trunk_chunk(parts, S, rec, rows, min_n)))
        return Applied(
            lever="trunk_chunk",
            settings={
                "rows": rows,
                "min_n": min_n,
                "via": (
                    "opt_core.mem.chunk.triangle_multiplication_chunked(mode=rows) x2 + triangle_attention_chunked x2"
                ),
            },
            sites=(
                (
                    "chai1_eager.trunk.CFG['trimul_impl'] / CFG['triattn_impl'] through EagerTrunkWrapper.cfg_fn "
                    "(fast mode kernels are used below min_n)"
                ),
            ),
        )

    @register(
        "opm_chunk",
        family="chunk",
        exact="measured",
        exact_reason="computing the outer product mean in row chunks may change the results",
        applies=_needs("opm_chunk", "installers"),
        preconditions=("hooks.installers", "chunk.chunk_rows"),
        settings=("rows", "min_n"),
        description="the MSA module's outer product mean, computed in row chunks to save memory",
    )
    def opm_chunk(ctx) -> Applied:
        h = _hooks(ctx, "opm_chunk")
        rows = ctx.setting("opm_chunk", "rows", OPM_CHUNK_ROWS, cast=int)
        min_n = ctx.setting("opm_chunk", "min_n", OPM_CHUNK_MIN_N, cast=int)
        _STATE["min_n"]["opm_chunk"] = min_n
        if rows < 1:
            raise RefusalError(refuse("opm_chunk", "setting.rows", f"rows must be >= 1, got {rows}"))
        try:
            from opt_core.mem import chunk as C

            C.chunk_rows
        except (ImportError, AttributeError) as e:
            raise RefusalError(
                refuse("opm_chunk", "chunk.chunk_rows", f"opt_core.mem.chunk.chunk_rows not importable: {e}")
            )
        h["installers"].append(("opm_chunk", lambda parts, S, rec: _install_opm_chunk(parts, S, rec, rows, min_n)))
        return Applied(
            lever="opm_chunk",
            settings={"rows": rows, "min_n": min_n, "via": "opt_core.mem.chunk.chunk_rows(site=outer_product_mean)"},
            sites=("chai1_eager.trunk.OuterProductMean instances patched (BigOPM) to use chunk_rows over pair rows",),
        )

    @register(
        "nograph",
        family="allocator",
        exact="bitwise",
        exact_reason="the eager step runs the same kernels in the same order as a CUDA graph replay",
        applies=_needs("nograph", "graphed", "installers"),
        preconditions=("hooks.graphed", "ckpt.graph_capture"),
        settings=("min_n",),
        description="the denoiser step, run without CUDA graphs to save memory when the crop size is at least min_n",
    )
    def nograph(ctx) -> Applied:
        h = ctx.require("nograph", "graphed", "installers")
        try:
            from opt_core.mem import ckpt

            pol = ckpt.GraphPolicy(policy="off")
        except (ImportError, AttributeError) as e:
            raise RefusalError(refuse("nograph", "ckpt.graph_capture", f"opt_core.mem.ckpt.GraphPolicy not found: {e}"))
        min_n = ctx.setting("nograph", "min_n", NOGRAPH_MIN_N, cast=int)
        _STATE["min_n"]["nograph"] = min_n
        if bool(pol.admit(GRAPH_SITE, 0)) is not False:
            raise RefusalError(
                refuse(
                    "nograph",
                    "ckpt.graph_capture",
                    "expected the graph policy to disable CUDA graph capture, got "
                    f"graphed={pol.admit(GRAPH_SITE, 0)!r}",
                )
            )
        h["graphed"]["policy"] = pol
        if min_n <= 0:
            h["graphed"]["value"] = False
        h["installers"].append(("nograph", lambda parts, S, rec: _install_nograph(parts, S, rec, min_n)))

        def undo():
            h["graphed"]["value"] = None

        return Applied(
            lever="nograph",
            settings={
                "graphed": (False if min_n <= 0 else f"False for inputs with N >= {min_n}"),
                "min_n": min_n,
                "via": "opt_core.mem.ckpt.GraphPolicy",
                "policy": pol.describe(),
            },
            sites=(
                "chai1_opt.stack.apply_eager: graphed"
                if min_n <= 0
                else "HoistedDiffusionWrapper.graphed (per input, at the trunk call)",
                "HoistedDiffusionWrapper.forward (records usage)",
            ),
            undo=undo,
        )

    _STATE["registered"] = True


def apply_line(
    rep: Optional[dict] = None,
    *,
    out_dir: Optional[str] = None,
    environ=None,
    strict: bool = True,
    mode: str = "big",
    allow_partial: bool = False,
    opt_out: Optional[str] = None,
):
    """Apply the mode's memory optimizations through opt_core.mem and return the record.

    Raises opt_core.mem.Refused under `strict` if an optimization is rejected, and ValueError for a
    mode without memory optimizations or an unknown CHAI1_BIG_* variable.
    """
    from . import modes

    M = mem()
    _register()
    if _STATE["record"] is not None:
        return _STATE["record"]
    km = modes.KIT_MODES.get(mode)
    if km is None or not (km.memory or km.memory_gated or getattr(km, "memory_free", ())):
        raise ValueError(f"mode {mode} has no memory optimizations")
    environ = environ if environ is not None else os.environ
    gates = gate_words(environ)
    _STATE.update(
        explicit_gates=set(gates),
        is_line=bool(km.memory),
        hoist2_in_row=bool(km.memory) and "hoist2" in tuple(km.dstep),
        memclass=None,
        min_n_override={},
    )
    cfg_name, cfg = config_gates(environ)
    hoist2_max_n = gates.pop("hoist2", cfg["hoist2_max_n"])
    if km.memory:
        table, levers, line_name, base = _line(M, modes), LINE, LINE_NAME, BASE
        settings = {
            "msa_chunk": {"rows": MSA_CHUNK_ROWS},
            "trunk_chunk": {"min_n": cfg["trunk_chunk"]},
            "opm_chunk": {"min_n": cfg["opm_chunk"]},
        }
        graphs = False
    elif km.memory_gated or getattr(km, "memory_free", ()):
        gate = int(km.memory_gate)
        free = tuple(getattr(km, "memory_free", ()))
        table = levers = free + tuple(km.memory_gated)
        line_name, base = f"{GATE_LINE_NAME}{gate}", mode
        hoist2_max_n = gates.pop("hoist2", 0) if "hoist2" in gates else 0
        settings = {lv: {"min_n": gate} for lv in km.memory_gated}
        if "msa_chunk" in settings:
            settings["msa_chunk"]["rows"] = MSA_CHUNK_ROWS
        graphs = True
    for lever, value in gates.items():
        settings.setdefault(lever, {})["min_n"] = value
    graphed = {"value": None}
    installers: list = []
    hooks = {lv: {"installers": installers, "graphed": graphed} for lv in levers}
    ctx = M.Ctx(
        prefix=PREFIX,
        tag=TAG,
        framework="torch",
        hooks=hooks,
        settings=settings,
        environ=environ,
        graphs=graphs,
        opt_out=opt_out or M.OPT_OUT,
        extra={"line": line_name, "base": base, "kit_mode": _kit_mode_fields(modes, mode), "out_dir": out_dir},
    )
    try:
        hoist2_max_n = int(hoist2_max_n)
    except (TypeError, ValueError):
        raise ValueError(
            f"{PREFIX}_BIG_HOIST2_MAX_N must be an integer pair size, got {hoist2_max_n!r} (0 "
            "means hoist2 is always used)"
        ) from None
    _STATE.update(
        config=cfg_name,
        hoist2_max_n=hoist2_max_n if (km.memory and "hoist2" in tuple(km.dstep)) else 0,
        hoist2_item=None,
        hoist2_down=0,
    )
    _STATE.update(
        ctx=ctx,
        line=table,
        installers=installers,
        graphed=graphed,
        line_name=line_name,
        gated=bool(km.memory_gated) and not km.memory,
        gate_census=(
            {"units": 0, "applied": {lv: 0 for lv in levers}, "stood_down": {lv: 0 for lv in levers}}
            if km.memory_gated and not km.memory
            else None
        ),
    )
    try:
        rec = (
            M.apply(table, ctx, strict=strict, allow_partial=bool(allow_partial))
            if km.memory
            else M.apply(table, ctx, base=base, strict=strict, allow_partial=bool(allow_partial))
        )
    except M.Refused as e:
        _STATE["record"] = e.record
        _fill(rep, e.record)
        raise
    for lv in getattr(km, "memory_free", ()) if not km.memory else ():
        _STATE["min_n"].setdefault(lv, 0)
    _STATE["record"] = rec
    _fill(rep, rec)
    return rec


def dry_run_fields(mode: str) -> dict:
    from . import modes

    km = modes.KIT_MODES[mode]
    if km.memory:
        name, cfg = config_gates()
        return {"line": LINE_NAME, "levers": list(LINE), "gates": {"config": name, **cfg}}
    return {
        "line": f"{GATE_LINE_NAME}{int(km.memory_gate)}",
        "levers": list(getattr(km, "memory_free", ())) + list(km.memory_gated),
        "gates": {lv: int(km.memory_gate) for lv in km.memory_gated},
    }


def _line(M, modes):
    from opt_core import modes as core_modes

    table = core_modes.ModeTable(tuple(m for m in modes.MODES if m != "big"), modes.DEFAULT_MODE)
    _, line = M.compose_big(table, base=BASE, levers=LINE)
    return line


def _kit_mode_fields(modes, mode: str = "big") -> dict:
    km = modes.KIT_MODES[mode]
    return {"name": km.name, "levels": list(km.levels), "eager": km.eager, "dstep": list(km.dstep), "stack": km.stack}


def _fill(rep: Optional[dict], rec) -> None:
    if rep is None:
        return
    rep["big"] = {
        "line": _STATE["line_name"],
        "levers": list(rec.levers),
        "refused": [str(r) for r in rec.refused],
        "exact": rec.exact,
        "exact_per_lever": dict(rec.exact_per_lever),
        "off_by_flag": list(rec.off_by_flag),
        "on_by_flag": list(rec.on_by_flag),
        "allocator": dict(rec.allocator_settings),
    }
    if _STATE["gated"]:
        rep["big"]["gates"] = {lv: _STATE["min_n"].get(lv) for lv in rec.levers if lv in _STATE["min_n"]}
    else:
        rep["big"]["gates"] = {
            "config": _STATE.get("config"),
            "trunk_chunk": _STATE["min_n"].get("trunk_chunk"),
            "opm_chunk": _STATE["min_n"].get("opm_chunk"),
            "hoist2_max_n": _STATE.get("hoist2_max_n", 0),
            "memclass": _STATE.get("memclass") or "prior",
        }


CHUNK_SITE_LEVERS = ("msa_chunk", "opm_chunk", "trunk_chunk")


def _skip_word(reason: str) -> str:
    r = str(reason or "")
    if r.startswith("extent "):
        return "narrowed_extent"
    if r.startswith("gated:") or "< min_n" in r:
        return "below_gate"
    return "named"


def chunk_census_fields() -> list:
    """Return log fields with how many folds used each applied chunking optimization, or why it was skipped."""
    rec = _STATE.get("record")
    if rec is None:
        return []
    applied = tuple(getattr(rec, "levers", ()) or ())
    units = getattr(rec, "units", {}) or {}
    n_items = int(_STATE.get("n_units") or 0)
    out = []
    for lv in CHUNK_SITE_LEVERS:
        if lv not in applied:
            continue
        served = sum(1 for u in units.values() if lv in (getattr(u, "ran", ()) or ()))
        reasons = [getattr(u, "skipped", {}).get(lv) for u in units.values() if lv in (getattr(u, "skipped", {}) or {})]
        if served or not reasons:
            out.append(f"{lv}={served}/{n_items}")
        else:
            out.append(f"{lv}=skipped:{_skip_word(reasons[-1])}")
    return out


def fill_exit(rep: Optional[dict]) -> None:
    cz = gate_census()
    if rep is not None and cz is not None and isinstance(rep.get("big"), dict):
        rep["big"]["gate_census"] = cz


def fill(rep: Optional[dict]) -> None:
    if _STATE["record"] is not None:
        _fill(rep, _STATE["record"])


def not_active_line() -> str:
    r = _STATE["record"]
    return r.not_active_line(TAG) if r is not None else f"[{TAG}] NOT ACTIVE: big mode was not applied"


def _device_total_gib():
    """Return the current GPU's memory in GiB, or None if CUDA is unavailable or uninitialized."""
    try:
        import torch
    except ImportError:
        return None
    cuda = getattr(torch, "cuda", None)
    ok = cuda is not None and all(
        hasattr(cuda, n) for n in ("is_available", "is_initialized", "get_device_properties", "current_device")
    )
    if not ok or not (cuda.is_available() and cuda.is_initialized()):
        return None
    return cuda.get_device_properties(cuda.current_device()).total_memory / float(1 << 30)


def _resolve_memclass() -> None:
    """Choose default size thresholds for `big` based on total GPU memory."""
    if _STATE.get("memclass") is not None or not _STATE.get("is_line"):
        return
    gib = _device_total_gib()
    if gib is None:
        _STATE["memclass"] = "prior"
        return
    cls = "80g" if gib >= MEMCLASS_MIN_GIB else "40g"
    row = MEMCLASS_ROW[cls]
    tbl = GATE_TABLE[row]
    explicit = _STATE.get("explicit_gates") or set()
    ov = {lv: int(tbl[lv]) for lv in ("trunk_chunk", "opm_chunk") if lv not in explicit}
    _STATE["min_n_override"] = ov
    for lv, v in ov.items():
        if lv in _STATE["min_n"]:
            _STATE["min_n"][lv] = v
    if "hoist2" not in explicit and _STATE.get("hoist2_in_row"):
        _STATE["hoist2_max_n"] = int(tbl["hoist2_max_n"])
    _STATE.update(memclass=cls, memclass_gib=round(gib, 1), memclass_row=row)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(
            "\n"
            f"[{TAG}] MEMORY memclass={cls} device_gib={gib:.1f} gates={row} (config prior {_STATE.get('config')}) "
            f"trunk_chunk>={_STATE['min_n'].get('trunk_chunk')} opm_chunk>={_STATE['min_n'].get('opm_chunk')} "
            f"hoist2_max_n={_STATE.get('hoist2_max_n', 0)} explicit={','.join(sorted(explicit)) or 'none'}\n"
        )
    sys.stderr.flush()


def on_adopted(parts: dict, S) -> dict:
    """Patch the trunk and denoiser with the optimizations selected by `apply_line`."""
    rec = _STATE["record"]
    if rec is None:
        return {}
    _resolve_memclass()
    done = {}
    for name, fn in list(_STATE["installers"]):
        done[name] = fn(parts, S, rec)
    if int(_STATE.get("hoist2_max_n") or 0) > 0:  # Fall back from `hoist2` on large inputs.
        _reclass(parts, "trunk", _trunk_class)
        mx = int(_STATE["hoist2_max_n"])
        _STATE["levers"].setdefault("trunk", []).append(
            ("hoist2", lambda tw, kw, rec, _mx=mx: _gate_hoist2(tw, kw, rec, _mx))
        )
        done["hoist2"] = f"diffusion:hoist2 disabled for inputs with N >= {mx} ({_STATE.get('config')} config)"
    _STATE["adopted"] = True
    return done


def _gate_hoist2(tw, kw: dict, rec, max_n: int) -> dict:
    """Disable the denoiser's `hoist2` optimization for inputs with crop size >= `max_n`."""
    anchor, seen = kw.get(ITEM_ANCHOR), _STATE.get("hoist2_item")
    if anchor is None or (seen is not None and seen() is anchor):
        return kw
    _STATE["hoist2_item"] = weakref.ref(anchor) if _weakrefable(anchor) else None
    n = _pair_extent(anchor)
    on = n is not None and n >= max_n
    from . import stack as _stack

    used = _stack.dstep_stand_down("hoist2", on)
    if used is None:
        rec.note(f"hoist2 size check skipped: no hoist2 denoiser installed (pair_extent={n})")
        return kw
    if on:
        _STATE["hoist2_down"] = int(_STATE.get("hoist2_down") or 0) + 1
    sys.stderr.write(
        "\n"
        f"[{TAG}] MEMORY unit={_STATE.get('unit')} pair_extent={n if n is not None else 'unknown'} "
        f"{'standing_down=hoist2' if on else 'applied=hoist2'} denoiser_hoister={used} "
        f"({_STATE.get('memclass_row') or _STATE.get('config')}: hoist2_max_n={max_n})\n"
    )
    sys.stderr.flush()
    return kw


def _mark_once(rec, lever: str, detail: Optional[str] = None) -> None:
    """Record that an optimization ran in the current fold, unless already recorded or no fold is open."""
    if _STATE["unit"] is None:
        return
    key = (_STATE["unit"], lever)
    if key in _STATE["marked"]:
        return
    _STATE["marked"].add(key)
    rec.mark(lever, detail=detail)


def _site_skip(rec, lever: str, n: int, min_n: int, site: str) -> None:
    """Record that a layer ran unchunked because its token count is below `min_n`."""
    if rec is None or _STATE["unit"] is None:
        return
    key = (_STATE["unit"], lever)
    if key in _STATE["marked"] or key in _STATE["site_skipped"]:
        return
    _STATE["site_skipped"].add(key)
    rec.skip(lever, f"extent {n} < min_n {min_n} at {site}, because the trunk input was narrowed below the crop size")


def _unit_touch(rec, anchor) -> bool:
    """Start recording a new fold if `anchor` is a new object."""
    prev = _STATE["anchor"]
    if prev is not None and anchor is not None and prev() is anchor:
        return False
    unit_end()
    k = _STATE["n_units"]
    name = f"item{k}"
    rec.unit_begin(name)
    _STATE.update(
        unit=name, n_units=k + 1, anchor=(weakref.ref(anchor) if anchor is not None and _weakrefable(anchor) else None)
    )
    return True


def _pair_extent(anchor) -> Optional[int]:
    """Return the crop size N of a [B, N, N, c] pair tensor."""
    shp = getattr(anchor, "shape", None)
    return int(shp[-3]) if shp is not None and len(shp) >= 3 else None


def _unit_gate(rec, anchor) -> None:
    """Record the fold's crop size and, in `exact` and `fast`, count which optimizations apply."""
    _STATE["unit_n"] = _pair_extent(anchor)
    cz = _STATE.get("gate_census")
    if not _STATE.get("gated") or cz is None or rec is None:
        return
    n = _STATE["unit_n"]
    applied, down = [], []
    for lv in rec.levers:
        m = int(_STATE["min_n"].get(lv) or 0)
        (applied if (n is not None and n >= m) else down).append(lv)
    cz["units"] += 1
    for lv in applied:
        cz["applied"][lv] += 1
    for lv in down:
        cz["stood_down"][lv] += 1
    gates = " ".join(f"{lv}>={_STATE['min_n'].get(lv)}" for lv in rec.levers)
    from . import alloc as _alloc

    pol = "expandable_segments" if _alloc.applied() else "none"
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        # Start a new line because upstream's tqdm bar occupies the current one.
        sys.stderr.write(
            "\n"
            f"[{TAG}] MEMORY unit={_STATE['unit']} pair_extent={n if n is not None else 'unknown'} "
            f"applied={','.join(applied) or 'none'} standing_down={','.join(down) or 'none'} "
            f"alloc={pol} (min_n {gates})\n"
        )
    sys.stderr.flush()


def gate_census() -> Optional[dict]:
    cz = _STATE.get("gate_census")
    if cz is None:
        return None
    return {
        "units": cz["units"],
        "applied": dict(cz["applied"]),
        "stood_down": dict(cz["stood_down"]),
        "min_n": dict(_STATE["min_n"]),
    }


def gate_line() -> Optional[str]:
    cz = gate_census()
    if cz is None:
        return None
    levers = list(cz["applied"])
    per = " ".join(f"{lv}={cz['applied'][lv]}/{cz['units']}" for lv in levers)
    gates = " ".join(f"{lv}>={cz['min_n'].get(lv)}" for lv in levers)
    return f"[{TAG}] MEMORY-GATE units={cz['units']} applied {per or 'none'} (min_n {gates})"


def _weakrefable(x) -> bool:
    try:
        weakref.ref(x)
        return True
    except TypeError:
        return False


def unit_end() -> None:
    rec = _STATE["record"]
    if rec is not None and _STATE["unit"] is not None:
        _gated_standdowns(rec, _STATE["unit"])
        rec.unit_end(_STATE["unit"])
        _STATE["unit"] = None


def _gated_standdowns(rec, unit: str) -> None:
    """Mark unused optimizations as skipped if the input is below their size threshold."""
    n = _STATE.get("unit_n")
    if n is None:
        return
    u = (getattr(rec, "units", None) or {}).get(unit)
    seen = set()
    if u is not None:
        seen = (
            set(getattr(u, "ran", ()) or ())
            | set(getattr(u, "fallback", {}) or {})
            | set(getattr(u, "skipped", {}) or {})
        )
    for lv, m in (_STATE.get("min_n") or {}).items():
        m = int(m or 0)
        if m > 0 and n < m and lv not in seen and (_STATE["unit"], lv) not in _STATE["marked"]:
            rec.skip(lv, f"gated: pair extent {n} < min_n {m}, optimization not used for this input", unit=unit)
            _STATE["marked"].add((unit, lv))


def _trunk_class(base):
    """Subclass the trunk wrapper to track folds and apply per-call optimizations."""

    class BigTrunk(base):
        def forward(self, crop_size, *, return_on_cpu=False, move_to_device=None, **kw):
            rec = _STATE["record"]
            if _unit_touch(rec, kw.get(ITEM_ANCHOR)):
                _unit_gate(rec, kw.get(ITEM_ANCHOR))
            for name, fn in _STATE["levers"].get("trunk", []):
                kw = fn(self, kw, rec)
            return base.forward(self, crop_size, return_on_cpu=return_on_cpu, move_to_device=move_to_device, **kw)

    BigTrunk.__name__ = BigTrunk.__qualname__ = "BigTrunk"
    return BigTrunk


def _denoiser_class(base):
    class BigDenoiser(base):
        def forward(self, crop_size, *, return_on_cpu=False, move_to_device=None, **kw):
            rec = _STATE["record"]
            for name, fn in _STATE["levers"].get("denoiser", []):
                fn(self, rec)
            return base.forward(self, crop_size, return_on_cpu=return_on_cpu, move_to_device=move_to_device, **kw)

    BigDenoiser.__name__ = BigDenoiser.__qualname__ = "BigDenoiser"
    return BigDenoiser


def _reclass(parts: dict, which: str, maker) -> object:
    obj = parts.get(which)
    if obj is None:
        raise KeyError(f"installed modules contain no {which!r} (keys: {sorted(parts)})")
    if type(obj).__name__ not in ("BigTrunk", "BigDenoiser"):
        obj.__class__ = maker(type(obj))
    return obj


def _install_msa_rows(parts, S, rec):
    _reclass(parts, "trunk", _trunk_class)
    _STATE["levers"].setdefault("trunk", []).append(("msa_rows", _slice_msa_rows))
    return "trunk:msa_rows"


def _slice_msa_rows(tw, kw: dict, rec) -> dict:
    feats, mask = kw.get("msa_input_feats"), kw.get("msa_mask")
    if (
        feats is None
        or mask is None
        or getattr(feats, "ndim", 0) != 4
        or getattr(mask, "ndim", 0) != 3
        or tuple(feats.shape[:3]) != tuple(mask.shape)
    ):
        rec.fallback(
            "msa_rows",
            f"unexpected MSA shapes: feats={getattr(feats, 'shape', None)} mask={getattr(mask, 'shape', None)}, so "
            "the trunk ran on all MSA rows",
        )
        return kw
    S = int(mask.shape[1])
    rows = mask.any(-1).any(0)  # [S]: rows unmasked in any batch element.
    idx = rows.nonzero()
    s_eff = int(idx.max().item()) + 1 if idx.numel() else 1
    if s_eff >= S:
        rec.skip("msa_rows", f"no all-masked rows to drop (S={S}, S_eff={s_eff})")
        return kw
    kw = dict(kw)
    kw["msa_input_feats"] = feats[:, :s_eff]
    kw["msa_mask"] = mask[:, :s_eff]
    _mark_once(rec, "msa_rows", detail=f"S={S}->{s_eff}")
    return kw


def _pwa_modules(tw):
    trunk = getattr(tw, "trunk", None)
    msa = getattr(trunk, "msa_module", None)
    if msa is None:
        return None
    return list(getattr(msa, "msa_pair_weighted_averaging", []))


def _pwa_class(base, rows: int, min_n: int = 0):
    """Subclass pair-weighted averaging to run on blocks of `rows` MSA rows."""

    class BigPWA(base):
        def forward(self, msa, z, pair_mask, msa_mask):
            if min_n > 0 and int(msa.shape[-2]) < min_n:
                _site_skip(_STATE["record"], "msa_chunk", int(msa.shape[-2]), min_n, "pair_weighted_averaging")
                try:
                    return base.forward(self, msa, z, pair_mask, msa_mask)
                except sys.modules["torch"].cuda.OutOfMemoryError:
                    # trunk_n can trim a crop that needs chunks to just below min_n.
                    if (_STATE["unit_n"] or 0) < min_n:
                        raise
            from opt_core.mem import chunk as C

            rec = _STATE["record"]

            def block(blk, i0, i1):
                return base.forward(self, blk, z, pair_mask, msa_mask[:, i0:i1])

            def emit(lever, site, exact, reason, **entry):
                _STATE["chunk_entries"] += 1
                _mark_once(
                    rec,
                    "msa_chunk",
                    detail=(
                        f"rows={rows} S={entry.get('rows')} n_chunks={entry.get('n_chunks')} (core chunk_rows, {exact})"
                    ),
                )

            return C.chunk_rows(
                block,
                msa,
                1,
                self.rows_at_once(rows),
                exact="bitwise",
                record=emit,
                with_offsets=True,
                lever="msa_chunk",
                site="msa_rows",
                reason=(
                    "the pair-weighted average is row-local along S: the weights come from the pair "
                    "and are shared by every row"
                ),
            )

    BigPWA.__name__ = BigPWA.__qualname__ = "BigPWA"
    return BigPWA


def _install_msa_chunk(parts, S, rec, rows: int, min_n: int = 0):
    # Lower `min_n` to just above the largest crop estimated to fit this GPU unchunked.
    if (gib := _device_total_gib()) and "msa_chunk" not in _STATE["explicit_gates"]:
        # `5 + crop / 30` is the estimated memory use in GiB.
        fits = [crop for crop in (256, 384, 512, 768, 1024, 1536, 2048) if 5 + crop / 30 < gib]
        min_n = _STATE["min_n"]["msa_chunk"] = min(min_n, max(fits, default=0) + 1)
    tw = _reclass(parts, "trunk", _trunk_class)
    mods = _pwa_modules(tw)
    if not mods:
        raise LookupError("msa_chunk: the installed trunk has no msa_module.msa_pair_weighted_averaging")
    for m in mods:
        if type(m).__name__ != "BigPWA":
            m.__class__ = _pwa_class(type(m), rows, min_n)
    _STATE["levers"].setdefault("trunk", []).append(
        ("msa_chunk", lambda tw, kw, rec: _check_msa_chunk(tw, kw, rec, rows, min_n))
    )
    return (
        f"trunk.msa_module.msa_pair_weighted_averaging: {len(mods)} modules on "
        f"opt_core.mem.chunk.chunk_rows(rows={rows}, min_n={min_n})"
    )


def _check_msa_chunk(tw, kw: dict, rec, rows: int, min_n: int = 0) -> dict:
    mods = _pwa_modules(tw) or []
    bad = [type(m).__name__ for m in mods if type(m).__name__ != "BigPWA"]
    if bad or not mods:
        rec.fallback(
            "msa_chunk",
            f"chunked version not installed on {','.join(bad) or 'any module'}, so the original MSA module code ran",
        )
        return kw
    n = _pair_extent(kw.get(ITEM_ANCHOR))
    if min_n > 0 and n is not None and n < min_n:
        rec.skip("msa_chunk", f"pair extent {n} < min_n {min_n}, so the original pair-weighted averaging runs")
    return kw


def _install_nograph(parts, S, rec, min_n: int = 0):
    """Install the `nograph` check and, if `min_n` > 0, disable CUDA graphs for large inputs."""
    dw = _reclass(parts, "diffusion", _denoiser_class)
    if min_n > 0:
        _reclass(parts, "trunk", _trunk_class)
        _STATE.update(dw=dw, graphed_rule=bool(getattr(dw, "graphed", False)), forced_nograph=False)
        _STATE["levers"].setdefault("trunk", []).append(
            ("nograph", lambda tw, kw, rec: _gate_nograph(tw, kw, rec, min_n))
        )
    _STATE["levers"].setdefault("denoiser", []).append(("nograph", lambda d, rec: _check_nograph(d, rec, min_n)))
    return "diffusion:nograph" if min_n <= 0 else f"diffusion:nograph for inputs with N >= {min_n}"


def _gate_nograph(tw, kw: dict, rec, min_n: int) -> dict:
    """Set the denoiser's `graphed` flag based on the input's crop size."""
    dw = _STATE.get("dw")
    if dw is None:
        rec.fallback("nograph", "no installed denoiser wrapper found, so the CUDA graph setting is unchanged")
        return kw
    n = _pair_extent(kw.get(ITEM_ANCHOR))
    if n is not None and n >= min_n:
        if getattr(dw, "graphed", None):
            dw.graphed = False
            _STATE["forced_nograph"] = True
        return kw
    if _STATE.get("forced_nograph"):
        dw.graphed = bool(_STATE.get("graphed_rule"))
        _STATE["forced_nograph"] = False
    if _STATE["unit"] is not None and (_STATE["unit"], "nograph") not in _STATE["marked"]:
        _STATE["marked"].add((_STATE["unit"], "nograph"))
        rec.skip(
            "nograph",
            f"pair extent {n} < min_n {min_n}, so the denoiser step keeps its default CUDA graph setting "
            f"(graphed={bool(getattr(dw, 'graphed', None))})",
        )
    return kw


def _check_nograph(dw, rec, min_n: int = 0) -> None:
    if min_n > 0 and (_STATE.get("unit_n") is None or _STATE["unit_n"] < min_n):
        return
    if getattr(dw, "graphed", None):
        rec.fallback("nograph", "the denoiser wrapper has graphed=True: the step ran from a CUDA graph")
        return
    _mark_once(rec, "nograph", detail="graphed=False")


def _install_trunk_chunk(parts, S, rec, rows: int, min_n: int):
    """Wrap `cfg_fn` to chunk the triangle ops on inputs with at least `min_n` tokens.

    Setting TR.CFG once is not enough, because `cfg_fn` resets it before each trunk call.
    """
    min_n = int(_STATE.get("min_n_override", {}).get("trunk_chunk", min_n))
    tw = _reclass(parts, "trunk", _trunk_class)
    TR = getattr(S, "trunk_module", None)
    if TR is None:
        import importlib

        TR = importlib.import_module("chai1_eager.trunk")
    if not isinstance(getattr(TR, "CFG", None), dict) or "trimul_impl" not in TR.CFG or "triattn_impl" not in TR.CFG:
        raise LookupError("trunk_chunk: the eager trunk module is missing CFG['trimul_impl'] or CFG['triattn_impl']")
    if not hasattr(tw, "cfg_fn"):
        raise LookupError("trunk_chunk: the installed trunk wrapper has no cfg_fn")
    inner = tw.cfg_fn
    state = {"prev": None}

    def impl(mod, z, mask):
        if z.shape[-3] < min_n:
            _site_skip(rec, "trunk_chunk", int(z.shape[-3]), min_n, "triangle_multiplication")
            prev = state["prev"]
            return prev(mod, z, mask) if prev is not None else NotImplemented
        return _trimul_chunked(mod, z, mask, rows, _STATE["record"])

    impl.__name__ = "trimul_chunked"

    def impl_attn(mod, zn, mask):
        if zn.shape[-3] < min_n:
            _site_skip(rec, "trunk_chunk", int(zn.shape[-3]), min_n, "triangle_attention")
            prev = state["prev_attn"]
            return prev(mod, zn, mask) if prev is not None else NotImplemented
        return _triattn_chunked(mod, zn, mask, rows, _STATE["record"])

    impl_attn.__name__ = "triattn_chunked"

    def cfg_fn():
        if inner:
            inner()
        cur = TR.CFG.get("trimul_impl")
        if cur is not impl:
            state["prev"] = cur
        TR.CFG["trimul_impl"] = impl
        cur = TR.CFG.get("triattn_impl")
        if cur is not impl_attn:
            state["prev_attn"] = cur
        TR.CFG["triattn_impl"] = impl_attn

    cfg_fn.big_trunk_chunk = impl
    cfg_fn.big_trunk_chunk_attn = impl_attn
    tw.cfg_fn = cfg_fn
    _STATE["levers"].setdefault("trunk", []).append(
        ("trunk_chunk", lambda tw_, kw, rec_: _check_trunk_chunk(tw_, kw, rec_, cfg_fn, min_n))
    )
    return (
        "EagerTrunkWrapper.cfg_fn wrapped to set CFG[trimul_impl]=trimul_chunked, CFG[triattn_impl]=triattn_chunked "
        f"(rows={rows}, min_n={min_n})"
    )


def _install_opm_chunk(parts, S, rec, rows: int, min_n: int):
    """Switch OuterProductMean modules to the row-chunked subclass."""
    min_n = int(_STATE.get("min_n_override", {}).get("opm_chunk", min_n))
    tw = _reclass(parts, "trunk", _trunk_class)
    mods = _opm_modules(tw)
    if not mods:
        raise LookupError("opm_chunk: the installed trunk has no msa_module.outer_product_mean")
    for m in mods:
        if type(m).__name__ != "BigOPM":
            m.__class__ = _opm_class(type(m), rows, min_n)
    _STATE["levers"].setdefault("trunk", []).append(
        ("opm_chunk", lambda tw_, kw, rec_: _check_opm_chunk(tw_, kw, rec_, min_n))
    )
    return (
        f"trunk.msa_module.outer_product_mean: {len(mods)} modules on "
        f"opt_core.mem.chunk.chunk_rows(rows={rows}, min_n={min_n})"
    )


def _check_opm_chunk(tw, kw: dict, rec, min_n: int) -> dict:
    mods = _opm_modules(tw) or []
    bad = [type(m).__name__ for m in mods if type(m).__name__ != "BigOPM"]
    if bad or not mods:
        rec.fallback("opm_chunk", f"chunked version not installed on outer_product_mean modules: {bad or 'none found'}")
        return kw
    z = kw.get(ITEM_ANCHOR)
    n = int(z.shape[-3]) if z is not None and len(getattr(z, "shape", ())) >= 3 else None
    if n is not None and n < min_n:
        rec.skip("opm_chunk", f"pair extent {n} < min_n {min_n}, so the original forward runs")
    return kw


def _check_trunk_chunk(tw, kw: dict, rec, cfg_fn, min_n: int) -> dict:
    if getattr(tw, "cfg_fn", None) is not cfg_fn:
        rec.fallback(
            "trunk_chunk", f"expected the chunked cfg_fn on the trunk wrapper, got {getattr(tw, 'cfg_fn', None)!r}"
        )
        return kw
    z = kw.get(ITEM_ANCHOR)
    n = int(z.shape[-3]) if z is not None and len(getattr(z, "shape", ())) >= 3 else None
    if n is not None and n < min_n:
        rec.skip("trunk_chunk", f"pair extent {n} < min_n {min_n}, so the fast-mode kernel runs")
    return kw


def _trimul_chunked(mod, z, mask, rows: int, rec):
    """Run chai's merged TriangleMultiplication on blocks of output rows.

    As in upstream, the merged projections are full-width GEMMs sliced afterwards.
    """
    import torch
    import torch.nn.functional as F
    from opt_core.mem import chunk as C
    from chai1_eager.trunk import BF, F32, bfw

    Cc, D = mod.c, mod.d
    Wp, Wg, Wo = bfw(mod.merged_linear_p.weight), bfw(mod.merged_linear_g.weight), bfw(mod.linear_z_out.weight)
    lnw, lnb = mod.layernorm_z_in.weight, mod.layernorm_z_in.bias

    def ln_in(xr):
        return F.layer_norm(xr.to(F32), (Cc,), lnw, lnb)

    def gated(x_ln):
        xb = x_ln.to(BF)
        pj = F.linear(xb, Wp)
        g = torch.sigmoid(F.linear(xb, Wg))
        return torch.mul(pj, g[..., :-Cc]), g

    def operand(slot):
        def f(x_ln, m):
            ab, _ = gated(x_ln)
            t = ab[..., slot * D : (slot + 1) * D]
            return t if m is None else t.masked_fill(torch.bitwise_not(m.unsqueeze(-1)), 0)

        return f

    def emit(lever, site, exact, reason, **entry):
        _STATE["chunk_entries"] += 1
        _mark_once(
            rec,
            "trunk_chunk",
            detail=(
                f"rows={rows} N={entry.get('rows')} n_chunks={entry.get('n_chunks')} (core "
                f"triangle_multiplication_chunked, {exact})"
            ),
        )

    bT_cache = {}

    def channel_major(b):
        """Return b as [B, D, N, N], cached per operand object.

        Key on the object, not data_ptr, so a reused allocation cannot return a stale copy.
        """
        e = bT_cache.get(id(b))
        if e is None or e[0] is not b:
            bT_cache.clear()
            e = bT_cache[id(b)] = (b, b.permute(0, 3, 1, 2).contiguous())
        return e[1]

    def product_out(a, b):  # x1[i,j,d] = sum_k a[i,k,d] b[j,k,d]
        aT = a.permute(0, 3, 1, 2)
        return torch.matmul(aT, channel_major(b).transpose(-1, -2)).permute(0, 2, 3, 1)

    def product_in(a, b):  # x2[i,j,d] = sum_k a[k,i,d] b[k,j,d]
        aT = a.permute(0, 3, 2, 1)
        return torch.matmul(aT, channel_major(b)).permute(0, 2, 3, 1)

    out_parts = C.TriMulParts(
        layer_norm_in=ln_in,
        operand_a=operand(0),
        operand_b=operand(1),
        product=product_out,
        finish=lambda p1, x_ln_rows: F.layer_norm(p1.to(F32, memory_format=torch.contiguous_format), (D,)),
        outgoing=True,
    )
    ln1 = C.triangle_multiplication_chunked(
        z, mask, out_parts, chunk=rows, mode="rows", record=emit, arrange=False, lever="trunk_chunk"
    )
    bT_cache.clear()
    cursor = {"i": 0}

    def finish_in(p2, x_ln_rows):
        r = p2.shape[-3]
        i0 = cursor["i"]
        cursor["i"] = i0 + r
        x = torch.add(ln1.narrow(-3, i0, r), F.layer_norm(p2.to(F32, memory_format=torch.contiguous_format), (D,)))
        _, g = gated(x_ln_rows)
        y = F.linear(x.to(BF), Wo)
        return torch.mul(y, g[..., -Cc:])

    in_parts = C.TriMulParts(
        layer_norm_in=ln_in,
        operand_a=operand(2),
        operand_b=operand(3),
        product=product_in,
        finish=finish_in,
        outgoing=False,
    )
    y = C.triangle_multiplication_chunked(
        z, mask.transpose(-1, -2), in_parts, chunk=rows, mode="rows", record=emit, arrange=False, lever="trunk_chunk"
    )
    if cursor["i"] != z.shape[-3]:
        raise RuntimeError(f"trunk_chunk: the incoming pass consumed {cursor['i']} rows of {z.shape[-3]}")
    del ln1
    return y


def _opm_class(base, rows: int, min_n: int):
    """Subclass OuterProductMean to compute blocks of pair rows at a time."""

    class BigOPM(base):
        def forward(self, msa, msa_mask):
            import torch
            import torch.nn.functional as F
            from opt_core.mem import chunk as C
            from chai1_eager.trunk import BF, F32, bfw

            B, S, N = msa.shape[0], msa.shape[1], msa.shape[2]
            if N < min_n:
                _site_skip(_STATE["record"], "opm_chunk", int(N), min_n, "outer_product_mean")
                return base.forward(self, msa, msa_mask)
            rec = _STATE["record"]
            wa, wb = self._weights_bf16()
            CH = self.CH
            bm_cache = {}

            def slice_xb(s0):
                ch, mk = msa[:, s0 : s0 + CH], msa_mask[:, s0 : s0 + CH]
                x = F.layer_norm(ch.to(F32), (self.c_m,))
                x.masked_fill_(torch.bitwise_not(mk.reshape(B, mk.shape[1], N, 1)), 0)
                return x.to(BF)

            def bm_full(s0):
                t = bm_cache.get(s0)
                if t is None:
                    t = bm_cache[s0] = torch.einsum("abc,defc->abdef", wb, slice_xb(s0))
                return t

            def block(blk, i0, i1):
                msa_rows = blk.transpose(1, 2)
                acc = None
                for s0 in range(0, S, CH):
                    ch, mk = msa_rows[:, s0 : s0 + CH], msa_mask[:, s0 : s0 + CH, i0:i1]
                    x = F.layer_norm(ch.to(F32), (self.c_m,))
                    x.masked_fill_(torch.bitwise_not(mk.reshape(B, mk.shape[1], i1 - i0, 1)), 0)
                    xb = x.to(BF)
                    del x
                    A = torch.einsum("abc,defc->abdef", wa, xb)
                    del xb
                    op = torch.einsum("abcde,afcdg->cegabf", A, bm_full(s0))
                    del A
                    op = op.reshape(B, i1 - i0, N, -1)
                    acc = torch.add(op, 0) if acc is None else torch.add(acc, op)
                    del op
                x = F.layer_norm(acc.to(F32), (acc.shape[-1],), self.ln_out.weight, self.ln_out.bias, 0.1)
                return F.linear(x.to(BF), bfw(self.linear_out.weight), bfw(self.linear_out.bias))

            def emit(lever, site, exact, reason, **entry):
                _STATE["chunk_entries"] += 1
                _mark_once(
                    rec,
                    "opm_chunk",
                    detail=(
                        f"rows={rows} N={entry.get('rows')} n_chunks={entry.get('n_chunks')} (core chunk_rows "
                        f"site=outer_product_mean, {exact})"
                    ),
                )

            # A transposed view puts pair rows at dim 1, so blocks assemble into [B, N, N, c_z].
            y = C.chunk_rows(
                block,
                msa.transpose(1, 2),
                1,
                rows,
                exact="bitwise",
                record=emit,
                with_offsets=True,
                lever="opm_chunk",
                site="outer_product_mean",
                reason=(
                    "the outer-product mean is row-local along the pair's i axis: each (i, j) entry is an "
                    "independent sum over depth"
                ),
            )
            bm_cache.clear()
            return y

    BigOPM.__name__ = BigOPM.__qualname__ = "BigOPM"
    return BigOPM


def _opm_modules(tw):
    trunk = getattr(tw, "trunk", None)
    msa = getattr(trunk, "msa_module", None) if trunk is not None else None
    if msa is None:
        return None
    return list(getattr(msa, "outer_product_mean", []))


def _triattn_chunked(mod, zn, mask, rows: int, rec):
    """Run chai's TriangleAttention on blocks of query rows, stopping before `linear_out`.

    `zn` is the bf16 pair representation after the input LayerNorm. The SDPA call and the ending
    direction's transposed view repeat upstream's code.
    """
    import torch
    import torch.nn.functional as F
    from opt_core.mem import chunk as C
    from chai1_eager.trunk import BF, bfw

    B, N = mask.shape[0], mask.shape[1]
    H, dh = mod.H, mod.dh

    def sdpa(q, k, v, bias, B, H):
        # The full bias [B*H, 1, N, N] broadcasts over the block's rows.
        return F.scaled_dot_product_attention(q, k, v, bias)

    Wb = bfw(mod.pair2b.weight)
    not_mask = torch.bitwise_not(mask.reshape(B, 1, 1, 1, N, N))

    def emit(lever, site, exact, reason, **entry):
        _STATE["chunk_entries"] += 1
        _mark_once(
            rec,
            "trunk_chunk",
            detail=(
                f"rows={rows} N={entry.get('rows')} n_chunks={entry.get('n_chunks')} (core "
                f"triangle_attention_chunked {site}, {exact})"
            ),
        )

    def bias_rows(x_ln_rows):
        return F.linear(x_ln_rows.to(BF), Wb)

    outs = []
    for d, W in enumerate((mod.pair2qkvg1.weight, mod.pair2qkvg2.weight)):
        Wd = bfw(W)
        x_d = zn if d == 0 else zn.transpose(1, 2)

        def attention(x_ln_rows, bias_full, mask_rows, d=d, Wd=Wd):
            # Upstream computes the bias for both directions from the untransposed pair.
            b = bias_full if d == 0 else bias_full.transpose(1, 2)
            b = b.reshape(B, N, N, 2, H).permute(0, 3, 4, 1, 2).reshape(B, 2, H, 1, N, N)
            b = b.masked_fill(not_mask, -10000)
            b = b.reshape(B, 2, H, N, N).permute(1, 0, 2, 3, 4).reshape(2, B * H, 1, N, N)[d]
            R = x_ln_rows.shape[-3]
            x = F.linear(x_ln_rows.to(BF), Wd).view(B, R, N, H, 4, dh)
            q, k, v, g = (x[:, :, :, :, i, :].permute(0, 3, 1, 2, 4).reshape(B * H, R, N, dh) for i in range(4))
            o = sdpa(q, k, v, b, B, H)
            o = torch.mul(o, torch.sigmoid(g))
            return o.reshape(B, H, R, N, dh).permute(0, 2, 3, 1, 4).reshape(B, R, N, H * dh)

        parts = C.TriAttnParts(layer_norm=lambda xr: xr, bias=bias_rows, attention=attention)
        y = C.triangle_attention_chunked(
            x_d,
            mask if d == 0 else mask.transpose(1, 2),
            parts,
            chunk=rows,
            starting=True,
            record=emit,
            lever="trunk_chunk",
        )
        # Upstream leaves the ending direction's output in transposed orientation, so it is not transposed back.
        outs.append(y)
    out = torch.cat(outs, -1)
    del outs
    return out


def ran_while_disabled() -> bool:
    """Return whether a memory optimization ran although it was off, which can change results."""
    rec = _STATE["record"]
    return rec is not None and any(unit["unexpected"] for unit in rec.census()["units"].values())


def exit_gate(rc: int, allow_partial: bool = False) -> dict:
    """Check that the optimizations ran as expected and return a dict with the exit code."""
    rec = _STATE["record"]
    if rec is None:
        return {"exit_code": rc, "partial": [], "skipped": "big mode not enabled in this process"}
    unit_end()
    v = rec.exit_gate(rc, expect_units=True, allow_partial=bool(allow_partial))
    gl = gate_line()
    if gl:
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            sys.stderr.write(gl + "\n")
        sys.stderr.flush()
        v["gate_census"] = gate_census()
    if v["allow_partial"] and not rc:
        from opt_core import lost

        lost.go_on(f"[{TAG}]", "big" if _STATE["is_line"] else rec.base, v["reasons"])
    line = rec.exit_line(TAG, v)
    if line and (not v["allow_partial"] or os.environ.get("MODEL_OPT_VERBOSE") == "1"):
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
    return v


def manifest_block() -> Optional[dict]:
    rec = _STATE["record"]
    if rec is None:
        return None
    blk = rec.manifest_block()
    cz = gate_census()
    return dict(blk, line_name=_STATE["line_name"], gate_census=cz) if cz is not None else blk
