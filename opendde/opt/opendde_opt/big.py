"""Memory optimizations that let `big` mode fold larger inputs.

A size gate is the input size below which an optimization is turned off.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Callable, Optional

from . import modes

TAG = "opendde-opt"
PREFIX = "OPENDDE"
WORDS = PREFIX + "_BIG_"  # Environment variables with this prefix are rejected.
NO_HOIST_GATE = "MODEL_OPT_BIG_NO_DIT_HOIST_MIN_TOKENS"
NO_HOIST_GATE_DEFAULT = "2565"  # Residue token count at which `dit_hoist` is disabled on 80 GB GPUs.
OFFLOAD_GATE = "MODEL_OPT_BIG_OFFLOAD_MIN_TOKENS"
OFFLOAD_GATE_DEFAULT = "1400"  # Residue tokens at which pair offload starts on 80 GB GPUs.
# Per optimization: (environment variable, default minimum residue tokens).
SIZE_GATES = {
    "pair_offload": (OFFLOAD_GATE, OFFLOAD_GATE_DEFAULT),
    "no_dit_hoist": (NO_HOIST_GATE, NO_HOIST_GATE_DEFAULT),
}
SMALL_CARD_MIB = 64 * 1024  # GPUs with less total memory use SMALL_CARD_GATES.
SMALL_CARD_GATES = {
    "pair_offload": "1160",  # Size gate defaults for 40 GB GPUs.
    "no_dit_hoist": "1856",
}
_CARD = {"probed": False, "memory_mib": None}  # Device 0 memory in MiB, probed once per process.
# When a size gate turns off pair_offload, it also turns off sample_chunk.
GATE_FOLLOWERS = {"pair_offload": ("sample_chunk",)}
BELOW_GATE = "below_gate"  # Reason reported when the input is too small for an optimization.
UNIT_MODULE = "opendde.model.opendde"
UNIT_SITE = "OpenDDE.run_sample_diffusion_stage"
ALLOCATOR_WRITER = (
    "opendde_opt.alloc.apply (opt_core.mem.torch_alloc): sets the mode's fixed PYTORCH_CUDA_ALLOC_CONF "
    "before the first CUDA call"
)
STRATEGY = {"pair_offload": "F7.pair_offload", "no_dit_hoist": "F7.hoist_off", "sample_chunk": "F7.chunked_eval"}

LINES = tuple(n for n, ln in modes.LINES.items() if modes.OFFLOAD in ln.path_order)

_LOCK = threading.Lock()
_ST_EMPTY = {
    "record": None,
    "line": None,
    "levers": (),
    "settings": {},
    "plan": None,
    "patch": None,
    "predictions": 0,
    "allocator_absent": 0,
    "allocator_conf": None,
}
_ST = {k: (dict(v) if isinstance(v, dict) else v) for k, v in _ST_EMPTY.items()}


def _reset() -> None:
    """Clear this process's state and restore the patched method."""
    with _LOCK:
        patch = _ST.get("patch")
        _ST.clear()
        _ST.update({k: (dict(v) if isinstance(v, dict) else v) for k, v in _ST_EMPTY.items()})
    if patch is not None:
        patch.disarm()
        patch.restore()


class BigRefusal(modes.OpenModeError):
    """Raised when the `big` mode rejects a setting or cannot be applied."""


def _registry():
    """Return opt_core.mem with this model's memory optimizations registered."""
    try:
        import opt_core
        from opt_core import mem
    except ImportError as e:
        raise BigRefusal(
            f"core_missing:opt_core.mem not found. Big mode requires opt_core >= 0.4.0 ({e}). No "
            "optimizations were applied."
        ) from None
    if not all(hasattr(mem, n) for n in ("register", "selection", "apply", "Ctx", "LEVERS")):
        raise BigRefusal(
            f"core_missing: opt_core {getattr(opt_core, '__version__', '?')} at {os.path.dirname(opt_core.__file__)} "
            "has no memory optimization registry (opt_core.mem.register / selection / apply). Big mode requires "
            "opt_core >= 0.4.0. No optimizations were applied."
        )
    if "sample_chunk" not in mem.LEVERS:
        _register(mem)
    return mem


def _exports(ctx, lever: str) -> dict:
    return ctx.require(lever, "exports")["exports"]


def _register(mem) -> None:
    R = mem.register

    def _unit_present(unit_key: str, lever: str):
        def applies(ctx):
            tree = ctx.require(lever, "tree")["tree"]
            shim = os.path.join(modes.kit_dir(tree, unit_key), modes.SHIM)
            if not os.path.isfile(shim):
                return mem.refuse(lever, f"the {unit_key} optimization in the checkout", f"{shim} not found")
            return None

        return applies

    def _no_precondition(ctx):
        return None

    @R(
        "pair_offload",
        family="offload",
        exact="band",
        strategy=STRATEGY["pair_offload"],
        exact_reason="results match the original code within tolerance, not bitwise",
        applies=_unit_present(modes.OFFLOAD, "pair_offload"),
        description=(
            "keeps the trunk, structure and confidence pair tensors in pinned host memory and processes "
            "them on the GPU in blocks"
        ),
        preconditions=(f"the {modes.OFFLOAD} optimization in the checkout", "the mode exports the offload settings"),
        settings=("rows", "cc", "memfrac", "pin"),
    )
    def pair_offload(ctx):
        ex = _exports(ctx, "pair_offload")
        # Allow `all` or a subset, as MODEL_OPT_LEVERS_OFF may disable stages.
        want = {
            **modes._OFFLOAD_EXPORTS,
            "ODDE_OFFLOAD": ex.get("ODDE_OFFLOAD")
            if {*str(ex.get("ODDE_OFFLOAD")).split(",")} <= {"all", *modes._OFFLOAD_STAGE_ROWS}
            else modes._OFFLOAD_EXPORTS["ODDE_OFFLOAD"],
            **{
                k: ex.get(k)
                for k in ("ODDE_OFFLOAD_ROWS", "ODDE_OFFLOAD_CC", "ODDE_OFFLOAD_MEMFRAC", "ODDE_OFFLOAD_PIN")
            },
        }
        # Skip the `*_DIFFZ` and `*_FREE_TEMPL` variables, which MODEL_OPT_LEVERS_OFF may turn off.
        wrong = {
            k: ex.get(k)
            for k, v in want.items()
            if (ex.get(k) != v or v is None) and not k.endswith(("_DIFFZ", "_FREE_TEMPL"))
        }
        if wrong:
            raise mem.RefusalError(
                mem.refuse(
                    "pair_offload",
                    "the mode exports the offload settings",
                    f"the resolved mode does not export the offload settings: {wrong}",
                )
            )
        if ex.get("ODDE_OFFLOAD_PIN") not in ("0", "1"):
            raise mem.RefusalError(
                mem.refuse(
                    "pair_offload",
                    "the mode exports the offload settings",
                    "ODDE_OFFLOAD_PIN must be 0 (pageable host buffers) or 1 (pinned), got "
                    f"{ex.get('ODDE_OFFLOAD_PIN')!r}",
                )
            )
        return mem.Applied(
            lever="pair_offload",
            settings={
                k: ex[k]
                for k in (
                    "ODDE_OFFLOAD",
                    "ODDE_OFFLOAD_ROWS",
                    "ODDE_OFFLOAD_CC",
                    "ODDE_OFFLOAD_MEMFRAC",
                    "ODDE_OFFLOAD_PIN",
                )
            },
            sites=("odde_offload.install (the offload shim, when the runner is constructed)",),
        )

    @R(
        "no_dit_hoist",
        family="setting",
        exact="bitwise",
        strategy=STRATEGY["no_dit_hoist"],
        exact_reason=(
            "the hoist is exact (dit_hoist + dit_align reproduce the original results), and disabling it runs the "
            "original operation at each step"
        ),
        applies=_no_precondition,
        description=(
            "disables the DITFAST hoist (ODDE_ADDON_LEVERS not exported), so the 24 fp32 pair biases are recomputed "
            "at each step as in the original code instead of kept in GPU memory"
        ),
        preconditions=("the mode does not export ODDE_ADDON_LEVERS",),
        settings=(),
    )
    def no_dit_hoist(ctx):
        ex = _exports(ctx, "no_dit_hoist")
        if "ODDE_ADDON_LEVERS" in ex:
            raise mem.RefusalError(
                mem.refuse(
                    "no_dit_hoist",
                    "the mode does not export ODDE_ADDON_LEVERS",
                    f"the resolved mode exports ODDE_ADDON_LEVERS={ex['ODDE_ADDON_LEVERS']!r}",
                )
            )
        return mem.Applied(
            lever="no_dit_hoist",
            settings={},
            sites=("ODDE_ADDON_LEVERS (not set: the DITFAST addon does not install the hoist)",),
        )

    @R(
        "sample_chunk",
        family="chunk",
        exact="band",
        strategy=STRATEGY["sample_chunk"],
        exact_reason=(
            "sampling in chunks draws the noise in a different order than one 5-sample batch, so results "
            "are not bitwise identical"
        ),
        applies=_no_precondition,
        description=(
            "runs the diffusion samples one chunk at a time by setting "
            f"configs.infer_setting.sample_diffusion_chunk_size to `samples` for each {UNIT_SITE} call"
        ),
        preconditions=(),
        settings=("samples",),
    )
    def sample_chunk(ctx):
        n = ctx.setting("sample_chunk", "samples", 1, cast=int)
        if n < 1:
            raise mem.RefusalError(
                mem.refuse("sample_chunk", "samples", f"settings.sample_chunk.samples must be an integer >= 1, got {n}")
            )
        _ST["settings"]["sample_chunk"] = n
        return mem.Applied(lever="sample_chunk", settings={"samples": n}, sites=(f"{UNIT_MODULE}.{UNIT_SITE}",))


def refuse_words(environ) -> None:
    """Raise BigRefusal if any OPENDDE_BIG_* environment variable is set."""
    stray = sorted(k for k in (environ or {}) if str(k).startswith(WORDS))
    if stray:
        raise BigRefusal(
            f"{', '.join(stray)}: big mode does not support {WORDS}* variables. Unset them. Size thresholds are "
            f"set with {OFFLOAD_GATE} (pair_offload) and {NO_HOIST_GATE} (no_dit_hoist)"
        )


def gated_off(name: str) -> dict:
    """Return {optimization: gate decision} for each optimization disabled by a size gate."""
    pol = _ST["plan"]
    if not pol or name not in modes.BIG_MEM_LEVERS:
        return {}
    on_line = modes.BIG_MEM_LEVERS[name]
    out = {}
    for lever, p in (pol.get("policies") or {}).items():
        if lever in on_line and not p["on"]:
            out[lever] = p
            for f in GATE_FOLLOWERS.get(lever, ()):
                if f in on_line:
                    out.setdefault(f, p)
    return out


def switches(name: str) -> dict:
    off = gated_off(name)
    return {lever: False for lever in modes.BIG_MEM_LEVERS.get(name, ()) if lever in off}


def _selection(name: str, sw: Optional[dict] = None) -> "object":
    mem = _registry()
    sel = mem.selection(modes.BIG_MEM_LEVERS[name], switches=sw or None, allow_partial=False)
    if sel.refusals:
        raise BigRefusal("; ".join(str(r) for r in sel.refusals))
    return sel


def compose(name: str, environ: Optional[dict] = None) -> modes.Line:
    """Return the named `Line`, minus any optimizations disabled by a size gate."""
    if name not in modes.BIG_LINES:
        raise ValueError(f"{name!r} is not a big mode configuration, expected one of: {', '.join(modes.BIG_LINES)}")
    env = os.environ if environ is None else environ
    refuse_words(env)
    _registry()
    for lever in modes.BIG_MEM_LEVERS[name]:  # Validate the size gate environment variables.
        if lever in SIZE_GATES:
            size_gate_policy(lever, None, env)
    sw = switches(name)
    if not sw:
        return modes.LINES[name]
    sel = _selection(name, sw)
    note = (
        f"{name} based on {modes.BIG_BASE_MODE} ({modes.BIG_BASE}) with its flags: levers={list(sel.levers)} "
        f"off_by_flag={list(sel.off_by_flag)} on_by_flag={list(sel.on_by_flag)}"
    )
    return modes.big_line(name, tuple(sel.levers), {}, note=note)


def count_tokens(jobs: list) -> dict:
    """Count polymer residues per query item. Ligands and ions are not counted."""
    out = {}
    for j in jobs or []:
        n, lig = 0, 0
        for s in j.get("sequences") or []:
            for key in ("proteinChain", "dnaSequence", "rnaSequence"):
                c = s.get(key)
                if c:
                    n += len(c.get("sequence") or "") * int(c.get("count", 1))
            if "ligand" in s or "ion" in s:
                lig += 1
        out[j.get("name")] = {"residue_tokens": n, "ligands_uncounted": lig}
    return out


def card_memory_mib() -> Optional[int]:
    """Return device 0's total memory in MiB from nvidia-smi, or None if unknown."""
    if not _CARD["probed"]:
        _CARD["probed"] = True
        try:
            from . import stack as _stack  # Late import because stack imports this module.

            v = _stack.gpu_info().get("memory_mib")
            _CARD["memory_mib"] = int(v) if v else None
        except Exception:  # noqa: BLE001  # Unknown memory selects the 80 GB defaults.
            _CARD["memory_mib"] = None
    return _CARD["memory_mib"]


FIXED_GIB = 4.7  # GiB for weights, features and CUDA.
# Per optimization, GiB that 1,000 residues add without it, scaling quadratically with size.
GIB_AT_1000 = {"pair_offload": 19.9, "no_dit_hoist": 9.9}


def gate_default(lever: str) -> str:
    """Return the default size gate for `lever` on this GPU."""
    _var, default = SIZE_GATES[lever]
    mib = card_memory_mib()
    if mib is not None and 0 < mib < SMALL_CARD_MIB:
        fits = (max(0, mib / 1024 - FIXED_GIB) / GIB_AT_1000[lever]) ** 0.5 * 1000
        return str(min(int(SMALL_CARD_GATES[lever]), int(fits)))
    return default


def size_gate_policy(lever: str, tokens: Optional[dict], environ: Optional[dict] = None) -> dict:
    """Decide whether to enable an optimization based on the largest item's size.

    It is enabled if the size is unknown.
    """
    var, _default = SIZE_GATES[lever]
    env = os.environ if environ is None else environ
    raw = (env.get(var) or gate_default(lever)).strip()
    if not raw.isdigit():
        raise BigRefusal(
            f"{var} must be a non-negative integer (in residue tokens, or 0 to enable the optimization at "
            f"every size), got {raw!r}"
        )
    gate = int(raw)
    mx = None if tokens is None else max((t["residue_tokens"] for t in tokens.values()), default=0)
    if mx is None:
        return {
            "gate_var": var,
            "gate": gate,
            "max_tokens": None,
            "on": True,
            "source": "policy",
            "reason": "input size unknown before activation, optimization enabled to save memory",
        }
    on = mx >= gate
    return {
        "gate_var": var,
        "gate": gate,
        "max_tokens": mx,
        "on": on,
        "source": "policy",
        "reason": (
            f"largest input has {mx} residue tokens ({'>=' if on else '<'} threshold {gate}), "
            f"optimization {'on' if on else 'off'}"
        ),
    }


def plan(res: modes.Resolution, query_path: Optional[str], environ: Optional[dict] = None) -> dict:
    """Record the size gate decisions for a `big` mode from the query's token counts."""
    if res.line is None or res.line.name not in modes.BIG_LINES:
        return {}
    env = os.environ if environ is None else environ
    tokens = None
    if query_path:
        from . import inputs as _inputs

        tokens = count_tokens(_inputs.load_query(query_path))
    name = res.line.name
    pol = {
        "line": name,
        "tokens": tokens,
        "policies": {
            lever: size_gate_policy(lever, tokens, env) for lever in modes.BIG_MEM_LEVERS[name] if lever in SIZE_GATES
        },
    }
    p = pol["policies"].get("pair_offload")
    if (
        p
        and not p["on"]
        and not env.get(p["gate_var"])
        and 0 < (card_memory_mib() or 0) < 36 * 1024
        and p["max_tokens"] > 0.8 * p["gate"]
    ):
        print(
            f"[{TAG}] WARNING: {p['max_tokens']} residues nearly fill this GPU, and ligands or nucleic acids need "
            f"more. If it runs out of memory, set {p['gate_var']}={p['max_tokens']}",
            file=sys.stderr,
            flush=True,
        )
    _ST["plan"] = pol
    return pol


def policies() -> dict:
    return dict(((_ST["plan"] or {}).get("policies")) or {})


def gated_off_reason(row: str, rep: Optional[dict] = None) -> Optional[str]:
    """Return `below_gate:<tokens>/<gate>` if optimization `row` was gated off, else None."""
    line = (_ST["plan"] or {}).get("line")
    if not line or (rep is not None and not _is_line(rep, line)):
        return None
    for lever, p in gated_off(line).items():
        if row in modes.BIG_KIT_ROWS.get(lever, ()):
            return f"{BELOW_GATE}:{p['max_tokens']}/{p['gate']}"
    return None


def _make_unit_wrapper(stock):
    """Wrap run_sample_diffusion_stage so that each call counts as one prediction."""

    def run_sample_diffusion_stage(self, **kw):
        return _prediction(self, stock, kw)

    run_sample_diffusion_stage._big_stock = stock
    return run_sample_diffusion_stage


def _mark_sample_chunk(rec, unit, kw, model):
    """Set the diffusion chunk size for this call and return a restore function, or None."""
    n_sample = kw.get("N_sample")
    chunk = _ST["settings"].get("sample_chunk", 1)
    cfg = getattr(getattr(model, "configs", None), "infer_setting", None)
    if n_sample is None or cfg is None or not hasattr(cfg, "sample_diffusion_chunk_size"):
        rec.fallback(
            "sample_chunk",
            "N_sample or configs.infer_setting.sample_diffusion_chunk_size not found at the stage call, the "
            "original chunk size was used",
            unit,
        )
        return None
    if int(n_sample) <= chunk:
        rec.skip("sample_chunk", f"N_sample={n_sample} <= samples={chunk}: one chunk either way", unit)
        return None
    # This layer reads the atoms' coordinates. Chunking can round them to TF32 where upstream
    # doesn't, and bond lengths need more precision.
    layer = model.diffusion_module.atom_attention_encoder.linear_no_bias_r
    stock_chunk, stock_precision = cfg.sample_diffusion_chunk_size, getattr(layer, "precision", None)
    cfg.sample_diffusion_chunk_size, layer.precision = chunk, float  # `float` selects float64.
    rec.mark("sample_chunk", unit, f"N_sample={n_sample} in chunks of {chunk} (original: {stock_chunk})")

    def restore():
        cfg.sample_diffusion_chunk_size, layer.precision = stock_chunk, stock_precision

    return restore


def _mark_pair_offload(rec, unit, kw):
    m = sys.modules.get("odde_offload")
    if m is not None and getattr(m, "_INSTALLED", False):
        stages = "+".join(sorted((getattr(m, "CFG", None) or {}).get("stages") or [])) or "?"
        rec.mark("pair_offload", unit, f"stages={stages} (installed, see the offload counters for events)")
    else:
        rec.fallback("pair_offload", "the offload optimization is not installed in this process", unit)


def _mark_no_dit_hoist(rec, unit, kw):
    v = os.environ.get("ODDE_ADDON_LEVERS")
    m = sys.modules.get("odde_addon")
    active = (
        sorted(x for x in (getattr(m, "_ACTIVE", None) or ()) if str(x).startswith("dit_")) if m is not None else []
    )
    if v:
        rec.fallback(
            "no_dit_hoist", f"ODDE_ADDON_LEVERS={v!r} is set in the model process (the hoist is enabled)", unit
        )
    elif active:
        rec.fallback("no_dit_hoist", f"the DITFAST addon reports active optimizations {active}", unit)
    else:
        rec.mark("no_dit_hoist", unit, "ODDE_ADDON_LEVERS not set, no DITFAST optimization active")


_MARKERS = {"pair_offload": _mark_pair_offload, "no_dit_hoist": _mark_no_dit_hoist}


def _prediction(model, stock, kw):
    """Run one prediction's diffusion stage, recording each memory optimization's state."""
    rec = _ST["record"]
    if rec is None:
        return stock(model, **kw)
    with _LOCK:
        _ST["predictions"] += 1
        unit = f"pred-{_ST['predictions']}"
    rec.unit_begin(unit)
    restore = None
    try:
        for lever in _ST["levers"]:
            if lever == "sample_chunk":
                restore = _mark_sample_chunk(rec, unit, kw, model)
            else:
                _MARKERS[lever](rec, unit, kw)
        # Count predictions that ran without expandable segments.
        if modes.EXPANDABLE not in (os.environ.get(modes.ALLOCATOR) or ""):
            with _LOCK:
                _ST["allocator_absent"] += 1
        return stock(model, **kw)
    finally:
        if restore is not None:
            restore()
        rec.unit_end(unit)


def _apply_mem(res: modes.Resolution):
    """Apply the memory optimizations and wrap the diffusion stage for per-prediction records."""
    mem = _registry()
    name = res.line.name
    refuse_words(os.environ)
    sw = switches(name)
    # Also drop optimizations MODEL_OPT_LEVERS_OFF disables.
    sw = {
        **sw,
        **{m: False for m in modes.BIG_MEM_LEVERS[name] if m not in sw and not modes._mem_lever_on(res.line, m)},
    }
    hooks = {lever: {"tree": res.tree, "exports": dict(res.exports), "line": name} for lever in modes.BIG_KIT_ROWS}
    ctx = mem.Ctx(
        PREFIX,
        TAG,
        framework="torch",
        hooks=hooks,
        environ=os.environ,
        graphs=False,
        extra={"kit_line": name, "kit_drop": list(modes.BIG_DROP), "n_gpu": 1, "allocator_writer": ALLOCATOR_WRITER},
    )
    try:
        rec = mem.apply(
            list(modes.BIG_MEM_LEVERS[name]),
            ctx,
            base=modes.BIG_BASE_MODE,
            strict=True,
            modules=(),
            switches=sw or None,
            allow_partial=False,
        )
    except mem.Refused as e:
        raise BigRefusal(e.record.not_active_line(TAG)) from None
    from opt_core import autoload

    try:
        patch = autoload.patch_attr_at_import(UNIT_MODULE, UNIT_SITE, _make_unit_wrapper, tag=TAG, name="big_unit")
    except autoload.PatchError as e:
        raise BigRefusal(f"failed to install the per-prediction counter: {e}") from None
    if patch.state not in ("armed", "installed"):
        raise BigRefusal(
            f"failed to install the per-prediction counter at {UNIT_MODULE}.{UNIT_SITE}: patch state "
            f"{patch.state!r} ({patch.error})"
        )
    _ST["patch"] = patch
    with _LOCK:
        _ST.update(
            {
                "record": rec,
                "line": name,
                "levers": tuple(rec.levers),
                "allocator_conf": res.exports.get(modes.ALLOCATOR),
            }
        )
    return rec


def apply(res: modes.Resolution, jobs=None) -> Optional[dict]:
    """Configure the allocator, then apply the memory optimizations of a `big` mode."""
    from . import alloc

    facts = alloc.apply(res, jobs=jobs)
    if res.line is not None and res.line.name in modes.BIG_LINES:
        _apply_mem(res)
    return facts


def applied() -> Optional[dict]:
    rec = _ST["record"]
    if rec is None:
        return None
    return {
        "line": _ST["line"],
        "levers": list(rec.levers),
        "exact": rec.exact,
        "active_line": rec.active_line(TAG),
        "off_by_flag": list(rec.off_by_flag),
        "on_by_flag": list(rec.on_by_flag),
        **_policy_block(),
        "allocator": {"writer": ALLOCATOR_WRITER, "conf": _ST["allocator_conf"]},
    }


def _policy_block() -> dict:
    """Return the size gate decisions for the report, or {} without a plan."""
    pol = _ST["plan"]
    if not pol:
        return {}
    return {
        **{f"{lever}_policy": p for lever, p in (pol.get("policies") or {}).items()},
        "size_gate_tokens": pol.get("tokens"),
        "gated_off": ",".join(switches(pol.get("line"))) or None,
    }


def refresh(rep: dict) -> dict:
    """Add the `big` mode's records and fallbacks to the activation report."""
    rec = _ST["record"]
    if rec is None or not _same_line(rep):
        if _ST["plan"] is not None and rec is None:
            rep.setdefault("big", {}).update(_policy_block())
        return rep
    census = rec.census()
    block = rec.manifest_block()
    block.update(
        {
            "census": census,
            "predictions": _ST["predictions"],
            "kit_line": _ST["line"],
            "mode_line": rec.mode_line(),
            "exact_per_lever": dict(rec.exact_per_lever),
            **_policy_block(),
            "n_gpu": 1,
            "allocator_check": {
                "writer": ALLOCATOR_WRITER,
                "conf": _ST["allocator_conf"],
                "absent_at_predictions": _ST["allocator_absent"],
            },
            "unit_site": _ST["patch"].record() if _ST["patch"] is not None else None,
        }
    )
    rep["big"] = block
    per = census.get("per_lever") or {}
    applied, inert = set(rep.get("levers_applied") or []), set(rep.get("levers_inert") or [])
    for m in ("no_dit_hoist", "sample_chunk"):
        if m not in rec.levers:
            continue
        rows, c = set(modes.BIG_KIT_ROWS[m]), per.get(m) or {}
        applied -= rows
        if not _ST["predictions"] or c.get("fallback") or c.get("absent"):
            continue
        if c.get("ran"):
            applied |= rows
        else:
            inert |= rows
    rep["levers_applied"] = sorted(applied)
    if inert:
        rep["levers_inert"] = sorted(inert)
    for lever, p in policies().items():
        rep.setdefault("notes", []).append(f"big: {lever} {('on' if p['on'] else 'off')} ({p['reason']})")
    for lever, p in gated_off(_ST["line"]).items():
        if lever not in policies():
            rep.setdefault("notes", []).append(
                f"big: {lever} off because {', '.join(g for g, fs in GATE_FOLLOWERS.items() if lever in fs)} is below "
                f"its size threshold ({p['reason']})"
            )
    fell = set(rep.get("levers_fallback") or [])
    new = set()
    if _ST["allocator_absent"]:
        new.add(
            f"allocator: {modes.ALLOCATOR} did not contain {modes.EXPANDABLE} for {_ST['allocator_absent']} predictions"
        )
    new |= {f"{lever}: {reason} ({', '.join(units)})" for (lever, reason), units in _partial_by_lever(census).items()}
    new |= {f"{n}: could not be applied" for n in rec.refused_names}
    if _ST["predictions"] == 0 and rec.levers:
        new |= {f"{lever}: no prediction ran in this process" for lever in rec.levers}
    if new:
        rep["levers_fallback"] = sorted(fell | new)
        named = {ev.split(":", 1)[0].strip() for ev in new}
        rows = set().union(*(set(modes.BIG_KIT_ROWS.get(nm, (nm,))) for nm in named))
        rep["levers_applied"] = sorted(set(rep.get("levers_applied") or []) - rows)
        rep["partial"] = True
    return rep


def _is_line(rep: dict, name: Optional[str]) -> bool:
    line = str(rep.get("line") or "")
    return bool(name) and (rep.get("line_name") == name or line == name or line.startswith(name + "("))


def _same_line(rep: dict) -> bool:
    return _is_line(rep, _ST["line"])


def _partial_by_lever(census: dict) -> dict:
    out: dict = {}
    for unit, row in (census.get("units") or {}).items():
        fb = row.get("fallback") or {}
        for lever in fb:
            out.setdefault((lever, str(fb[lever]) if isinstance(fb, dict) else "fell back"), []).append(unit)
        for lever in row.get("absent") or ():
            out.setdefault((lever, "left no mark at the prediction (its site never ran)"), []).append(unit)
    return out


def lever_evidence(name: str) -> Optional[dict]:
    rec = _ST["record"]
    if rec is None:
        return None
    mem_lever = next((m for m, rows in modes.BIG_KIT_ROWS.items() if name in rows and m in rec.levers), None)
    if mem_lever is None:
        return None
    c = (rec.census().get("per_lever") or {}).get(mem_lever) or {}
    out = {
        "units": _ST["predictions"],
        "ran": c.get("ran", 0),
        "skipped": c.get("skipped", 0),
        "fallback": c.get("fallback", 0) + c.get("absent", 0),
        "exact": dict(rec.exact_per_lever).get(mem_lever),
        "strategy": STRATEGY[mem_lever],
    }
    if mem_lever == "sample_chunk":
        out["samples"] = _ST["settings"].get("sample_chunk")
    return out


def offload_runtime_fallbacks(planned) -> list:
    """List odde_offload's runtime fallbacks, such as `offload:<reason> x<n>`."""
    m = sys.modules.get("odde_offload")
    if m is None or not getattr(m, "_INSTALLED", False):
        return []
    st = getattr(m, "STATS", {}) or {}
    # Ignore the "struct stage not offloaded" fallback, which occurs only when the user disables a stage.
    out = [
        f"offload:{reason} x{n}"
        for reason, n in sorted((st.get("fallbacks") or {}).items())
        if n and not reason.startswith("struct stage not offloaded")
    ]
    if (
        "diffz" in planned
        and bool((getattr(m, "CFG", {}) or {}).get("diffz"))
        and "diffz_images" in st
        and not int(st["diffz_images"])
        and st.get("stages")
    ):
        out.append("offload:diffz was never used (no LayerNorm image of pair_z was built)")
    return out


def offload_uninstalled(planned) -> list:
    """List planned offload optimizations that odde_offload did not install."""
    m = sys.modules.get("odde_offload")
    if m is None or not getattr(m, "_INSTALLED", False):
        return list(planned)
    cfg = getattr(m, "CFG", {}) or {}
    stages = set(cfg.get("stages", ()))
    tr = sys.modules.get("odde_offload_trunk")
    trunk_ok = bool(getattr(tr, "_TRUNK_INSTALLED", False)) if tr is not None else False
    bl = getattr(m, "_BIGLN", {}) or {}
    have = {
        "pair_offload_struct": "struct" in stages,
        "pair_offload_trunk": "trunk" in stages and trunk_ok,
        "pair_offload_conf": "conf" in stages and trunk_ok,
        "diffz": bool(cfg.get("diffz")),
        "bigln_guard": bool(bl.get("installed")),
        "free_templ": bool(cfg.get("free_templ")) and "struct" in stages,
    }
    return [x for x in planned if not have.get(x, False)]


def kit_stats() -> dict | None:
    """Return odde_offload's statistics, or None if it is not loaded."""
    m = sys.modules.get("odde_offload")
    if m is None:
        return None
    try:
        st = dict(getattr(m, "STATS", {}) or {})
        bl = dict(getattr(m, "_BIGLN", {}) or {})
        tr = sys.modules.get("odde_offload_trunk")
        recs = list(st.get("stages") or [])
        return {
            "installed": bool(getattr(m, "_INSTALLED", False)),
            "stages_cfg": "+".join(sorted(getattr(m, "CFG", {}).get("stages", ()))),
            "pinned": "on" if getattr(m, "CFG", {}).get("pin", True) else "off",
            "trunk_installed": bool(getattr(tr, "_TRUNK_INSTALLED", False)) if tr is not None else None,
            "h2d_gib": round(st.get("h2d_bytes", 0) / 2**30, 2),
            "d2h_gib": round(st.get("d2h_bytes", 0) / 2**30, 2),
            "strided_gib": round(st.get("strided_bytes", 0) / 2**30, 2),
            "n_stage_records": len(recs),
            "peak_reserved_gib": max((r.get("peak_reserved_gib") or 0 for r in recs), default=0),
            "host_hwm_gib": max((r.get("host_hwm_gib") or 0 for r in recs), default=0),
            "stages": recs,
            "bigln": f"{'on' if bl.get('installed') else 'off'}/limit={bl.get('limit')}/hits={bl.get('hits')}",
            "fallbacks": dict(st.get("fallbacks") or {}),
            "diffz_images": int(st.get("diffz_images") or 0),
        }
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def report(planned) -> dict:
    return {
        "uninstalled": offload_uninstalled(planned),
        "runtime_fallbacks": offload_runtime_fallbacks(planned),
        "kit_stats": kit_stats(),
    }
