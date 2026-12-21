"""Install a mode's per-step optimizations in the current process.

Call `install()` after importing mosaic and before any model is loaded or traced.
"""

from __future__ import annotations

import importlib
import os
import sys
from typing import Dict, List, Optional, Tuple

from opt_core import report as _core_report

from . import modes, report
from .registry import INSTALL, LEVERS, LEVERS_FLAG

TAG = "mosaic-opt"
PLUS = "plus"
DESCRIBE_KEYS = ("impl", "origin")
RESERVED_KEYS = ("name", "state", "tag", "reason")
ENV_LEVERS_OFF = "MODEL_OPT_LEVERS_OFF"
_EMPTY = {
    "mode": None,
    "label": None,
    "levers": [],
    "lines": [],
    "effective": {},
    "env_required": {},
    "specs": {},
    "levers_off": [],
}
_GAVE_WAY: set = set()
_LOST: set = set()
_STATE: dict = dict(_EMPTY)


class LeverError(RuntimeError):
    """Raised when installing or checking an optimization fails."""


def parse_ids(text: Optional[str]) -> List[Tuple[str, Optional[str]]]:
    """Parse `ID[=SPEC],...` into [(id, spec or None)] pairs."""
    out: List[Tuple[str, Optional[str]]] = []
    for word in (w.strip() for w in (text or "").split(",")):
        if not word:
            continue
        lid, eq, spec = word.partition("=")
        if lid not in LEVERS:
            raise LeverError(
                f"lever_unknown: {lid!r} in {LEVERS_FLAG} is not a known optimization (choose from {', '.join(LEVERS)})"
            )
        if LEVERS[lid].route != "install":
            raise LeverError(
                f"lever_not_per_step: {lid} can't be set with {LEVERS_FLAG}. Choose from "
                f"{', '.join(INSTALL) or 'none'}."
            )
        if any(l == lid for l, _ in out):
            raise LeverError(f"lever_repeated: {lid} appears twice in {text!r}")
        out.append((lid, spec if eq else None))
    return out


def levers_off(environ: Optional[dict] = None) -> Tuple[str, ...]:
    """Return the ids named in MODEL_OPT_LEVERS_OFF, in registry order."""
    env = os.environ if environ is None else environ
    text = (env.get(ENV_LEVERS_OFF) or "").replace("+", ",")
    ids = [t.strip() for t in text.split(",") if t.strip()]
    unknown = [i for i in ids if i not in LEVERS]
    if unknown:
        raise LeverError(
            f"levers_off_unknown: {ENV_LEVERS_OFF}={env.get(ENV_LEVERS_OFF)!r} contains an unknown optimization: "
            f"{','.join(unknown)} (choose from {', '.join(LEVERS)})"
        )
    return tuple(l for l in LEVERS if l in ids)


def check_needs(wanted: List[str], off: List[str]) -> None:
    """Raise if an optimization's dependencies are not also requested."""
    for lid in wanted:
        missing = [n for n in LEVERS[lid].needs if n not in wanted]
        if missing:
            why = f"switched off by {ENV_LEVERS_OFF}" if any(m in off for m in missing) else "not in this request"
            raise LeverError(
                f"lever_needs: {lid} needs {','.join(missing)}, which is {why}. Switch {lid} off "
                f"too ({ENV_LEVERS_OFF}={','.join(sorted(set(off) | {lid} | set(missing)))}) or "
                f"turn {','.join(missing)} on."
            )


def plan(mode: Optional[str], **settings) -> dict:
    """Resolve a mode's optimizations, settings and label without installing anything."""
    word = (mode or "").strip().lower()
    if word not in modes.MODES:
        raise LeverError(modes.unknown_mode_message(mode if mode is not None else ""))
    settings = dict(settings)
    pairs = parse_ids(settings.pop(PLUS, None))
    own = list(modes.install_levers_of(word))
    extra = [lid for lid, _ in pairs if lid not in own]
    if word == "off" and pairs:
        raise LeverError(
            "mode 'off' has no optimizations, so it can't take "
            f"{PLUS}={','.join(l for l, _ in pairs)}. Use another mode."
        )
    switched_off = levers_off()
    off = [lid for lid in own + extra if lid in switched_off or lid in _GAVE_WAY]
    wanted = [lid for lid in own + extra if lid not in off]
    check_needs(wanted, off)
    pinned = modes.specs_of(word)
    specs: Dict[str, Optional[str]] = {lid: pinned.get(lid) for lid in wanted}
    asked: Dict[str, Optional[str]] = {}
    for lid, spec in pairs:
        if spec is not None:
            specs[lid] = asked[lid] = spec
    for k, v in settings.items():
        if k not in LEVERS:
            raise LeverError(
                f"lever_setting_unknown: {k}={v!r} is not a valid setting (use {PLUS}=ID[=SPEC],... or ID=SPEC, where "
                f"ID is one of {', '.join(LEVERS)})"
            )
        if k not in specs:
            why = (
                f"switched off by {ENV_LEVERS_OFF}"
                if k in off
                else f"a lever this request does not install ({', '.join(wanted) or 'no per-step lever'})"
            )
            raise LeverError(f"lever_setting_unused: {k}={v!r} for {why}")
        specs[k] = asked[k] = None if v is None else str(v)
    marks = [
        l + (f"={asked[l]}" if asked.get(l) is not None else "")
        for l in wanted
        if l in extra or (asked.get(l) is not None and asked[l] != pinned.get(l))
    ]
    return {
        "mode": word,
        "label": word + "".join("+" + m for m in marks) + "".join("-" + l for l in off),
        "levers": wanted,
        "specs": specs,
        "levers_off": off,
    }


KIT_PREFIX = "mosaic.fast."


def _module(lid: str):
    """Return the optimization's module.

    Kit modules load through `recipe.kit_module` so that every caller shares one module object.
    """
    lv = LEVERS[lid]
    if not lv.module:
        raise LeverError(f"lever_no_module: {lid} is not available in this version")
    try:
        if lv.module.startswith(KIT_PREFIX):
            from . import recipe as _recipe

            mod, rec = _recipe.module().kit_module(lv.module[len(KIT_PREFIX) :])
            # Require the module to be imported through the installed `mosaic` package.
            if rec["source"] != KIT_PREFIX.rstrip("."):
                raise LeverError(
                    f"lever_module_not_installed: {lid}: {lv.module} is missing from the installed mosaic. "
                    "Run `bash run.sh install`."
                )
            return mod
        return importlib.import_module(lv.module)
    except LeverError:
        raise
    except Exception as e:  # noqa: BLE001
        raise LeverError(f"lever_import_failed: {lid} ({lv.module}): {type(e).__name__}: {e}") from e


def _env_of(lid: str, mod) -> Dict[str, str]:
    env = getattr(mod, "ENV_REQUIRED", None)
    if not isinstance(env, dict):
        raise LeverError(
            f"lever_env_undeclared: {lid} ({LEVERS[lid].module}) has no module-level ENV_REQUIRED dict "
            "({} when it needs none)"
        )
    return {str(k): str(v) for k, v in env.items()}


def env_required(mode: Optional[str], **settings) -> Dict[str, str]:
    """Return the environment variables that the requested optimizations need at startup."""
    p = plan(mode, **settings)
    out: Dict[str, str] = {}
    owner: Dict[str, str] = {}
    for lid in p["levers"]:
        for k, v in _env_of(lid, _module(lid)).items():
            if k in out and out[k] != v:
                raise LeverError(f"lever_env_conflict: {k} = {out[k]!r} ({owner[k]}) vs {v!r} ({lid})")
            out[k], owner[k] = v, lid
    return out


SCALARS = (str, int, float, bool, type(None))


def _token_ok(v) -> bool:
    if not isinstance(v, SCALARS):
        return False
    t = str(v)
    return bool(t) and not any(c.isspace() for c in t)


def _describe(lid: str, mod) -> dict:
    """Return an optimization's validated describe() output."""
    try:
        facts = mod.describe()
    except Exception as e:  # noqa: BLE001
        raise LeverError(f"lever_describe_failed: {lid}: {type(e).__name__}: {e}") from e
    if not isinstance(facts, dict):
        raise LeverError(f"lever_describe_incomplete: {lid}: describe() returned {type(facts).__name__}, not a dict")
    facts = dict(facts)
    defaults = {"impl": LEVERS[lid].module, "origin": LEVERS[lid].origin}
    missing = [k for k in DESCRIBE_KEYS if k not in facts and not defaults[k]]
    if missing:
        raise LeverError(
            f"lever_describe_incomplete: {lid}: neither describe() nor the registry gives {', '.join(missing)}"
        )
    for k in DESCRIBE_KEYS:
        facts.setdefault(k, defaults[k])
    reserved = [k for k in RESERVED_KEYS if k in facts]
    if reserved:
        raise LeverError(f"lever_evidence_invalid: {lid}: describe() returned reserved keys: {', '.join(reserved)}")
    origins = tuple(getattr(_core_report, "LEVER_ORIGINS", ("core", "kit")))
    if facts["origin"] not in origins:
        raise LeverError(f"lever_evidence_invalid: {lid}: origin={facts['origin']!r} is not one of {origins}")
    bad = [k for k, v in facts.items() if not _token_ok(k) or not _token_ok(v)]
    if bad:
        raise LeverError(
            f"lever_evidence_invalid: {lid}: describe() keys and values must be non-empty scalars without spaces: "
            f"{', '.join(f'{k}={facts[k]!r}' for k in bad)}"
        )
    return dict(facts)


def off_line(lid: str, reason: str) -> str:
    lv = LEVERS[lid]
    return _core_report.lever_line(
        TAG,
        lid,
        "off",
        reason="joltz_changed" if lid in _GAVE_WAY else reason,
        impl=lv.module or lv.kit_file,
        origin=lv.origin,
    )


def on_line(lid: str, facts: dict) -> str:
    facts = dict(facts)
    impl, origin = facts.pop("impl"), facts.pop("origin")
    strategy = facts.pop("strategy", None)
    return _core_report.lever_line(
        TAG, lid, "on", impl=impl, origin=origin, strategy=strategy, **{k: _token(v) for k, v in facts.items()}
    )


def _token(v) -> str:
    s = "none" if v is None else str(v)
    return "_".join(s.split()) or "''"


def preconditions() -> Optional[str]:
    """Return an error message if a Boltz2 model already exists, else None."""
    from . import stack as _stack

    chk = _stack.register_instance_counter()
    if chk["n"]:
        return (
            f"lever_after_model: {chk['n']} Boltz2 instance(s) already exist in this process. Enable the mode "
            "before you build the model."
        )
    return None


def install(mode: Optional[str], **settings) -> dict:
    """Install the optimizations for `mode`, once per process, and return `installed()`.

    Variables from `env_required` must already be exported, since the JAX backend reads them at
    initialization.
    """
    if _STATE["mode"] is not None:
        raise LeverError(
            f"lever_already_installed: this process already runs {_STATE['label']}. Restart it to change modes."
        )
    p = plan(mode, **settings)
    late = preconditions()
    if late:
        raise LeverError(late)
    need = env_required(mode, **settings)
    wrong = [f"{k}={v!r} (found {os.environ.get(k)!r})" for k, v in need.items() if os.environ.get(k) != v]
    if wrong:
        raise LeverError("lever_env_required: export before the interpreter starts: " + "; ".join(wrong))
    allow_read_only_cache()
    lines: List[str] = []
    effective: dict = {}
    done: List[str] = []
    try:
        for lid in p["levers"]:
            if lid == "F8" and "K1" in _LOST:
                lines.append(_lose(lid, "its kernels are built in the same way as K1's"))
                continue
            mod = _module(lid)
            try:
                mod.install()
                done.append(lid)
                mod.configure(p["specs"][lid])
            except LeverError:
                raise
            except Exception as e:  # noqa: BLE001
                if _is_oom(e) and "Shared memory" not in str(e):
                    raise
                if getattr(e, "reason", None) != "provider_refused" or "backend_not_gpu" in str(e):
                    raise LeverError(f"lever_refused: {lid}: {type(e).__name__}: {e}") from e
                mod.uninstall()
                lines.append(_lose(lid, f"its kernels failed their start-up test ({getattr(e, 'detail', e)})"))
                continue
            effective[lid] = _describe(lid, mod)
            lines.append(report.log(on_line(lid, effective[lid])))
            if "probe_failed" in str(effective[lid].get("aside")) or str(effective[lid].get("ta_path")).startswith(
                "aside"
            ):
                report.warn_slower(lid, "has a kernel that failed its start-up test on this GPU")
        for lid in INSTALL:
            if lid not in p["levers"]:
                reason = f"levers_off:{ENV_LEVERS_OFF}" if lid in p["levers_off"] else f"mode:{p['label']}"
                lines.append(report.log(off_line(lid, reason)))
    except Exception as e:  # On failure, roll back the optimizations installed so far.
        failed = _rollback(done)
        if _is_oom(e) and not failed:
            raise
        if isinstance(e, LeverError) and not failed:
            raise
        words = str(e) if isinstance(e, LeverError) else f"lever_evidence_invalid: {type(e).__name__}: {e}"
        if failed:
            words += "; rollback_incomplete: " + "; ".join(failed)
        raise LeverError(words) from e
    _STATE.update(
        {
            "mode": p["mode"],
            "label": p["label"],
            "levers": list(effective),
            "lines": lines,
            "effective": effective,
            "env_required": need,
            "specs": dict(p["specs"]),
            "levers_off": list(p["levers_off"]),
        }
    )
    return installed()


def _lose(lid: str, why: str) -> str:
    """Warn that an optimization is off for this run and return its log line."""
    _LOST.add(lid)
    report.warn_slower(lid, f"is off, because {why}")
    return report.log(off_line(lid, "lost"))


def _rollback(done: List[str]) -> List[str]:
    failed: List[str] = []
    for lid in reversed(done):
        try:
            _module(lid).uninstall()
        except Exception as ex:  # noqa: BLE001
            failed.append(f"{lid}: {type(ex).__name__}: {ex}")
    return failed


def _is_oom(e: BaseException) -> bool:
    from opt_core.oom import is_oom

    return bool(is_oom(e))


def give_way(change: str, ids: str, mode: Optional[str] = None) -> None:
    """Disable the optimizations in `ids`, with a warning that they would ignore `change`.

    Pass `mode` if called before `install()`.
    """
    ids = [lid for lid in (plan(mode) if mode else _STATE)["levers"] if lid in ids.split()]
    if not ids or os.environ.get("MODEL_OPT_LEVERS_KEEP") == "1":
        return
    _GAVE_WAY.update(ids)
    if not mode:
        for lid in reversed(ids):
            _module(lid).configure("stock")
            _STATE["levers"].remove(lid)
        sys.modules["jax"].clear_caches()
    print(
        f"[mosaic-opt] WARNING: {change}, which the speed-ups {', '.join(ids)} would ignore. They are off "
        "until you restart, so the run is slower and may need more memory. MODEL_OPT_LEVERS_KEEP=1 keeps "
        "them on, ignoring your change.",
        file=sys.stderr,
        flush=True,
    )


def installed() -> dict:
    """Return a copy of this process's optimization state."""
    return {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in _STATE.items()}


def effective_now() -> dict:
    return {lid: _describe(lid, _module(lid)) for lid in _STATE["levers"]}


def manifest_record() -> dict:
    now = effective_now()
    out = {lid: {"state": "lost"} for lid in _LOST | _GAVE_WAY}
    for lid in _STATE["levers"]:
        requested = _STATE["specs"].get(lid)
        out[lid] = dict(now[lid], state="on", requested=requested, spec=now[lid].get("spec", requested))
    return out


def allow_read_only_cache() -> None:
    """Let XLA use a read-only compilation cache.

    Without this, XLA fails when it cannot write autotuning results to the cache directory.
    """
    if not os.path.isdir(cache := os.environ.get("JAX_COMPILATION_CACHE_DIR", "")) or os.access(cache, os.W_OK):
        return
    from jax._src import compiler

    stock = compiler.get_compile_options

    def get_compile_options(*args, **kwargs):
        debug = (options := stock(*args, **kwargs)).executable_build_options.debug_options
        debug.xla_gpu_experimental_autotune_cache_mode = type(debug.xla_gpu_experimental_autotune_cache_mode).READ
        return options

    compiler.get_compile_options = get_compile_options


def finalize(tag: str = "") -> dict:
    """Print counters and run final checks for optimizations that define them."""
    for lid in _STATE["levers"]:
        mod = _module(lid)
        if hasattr(mod, "emit_line"):
            mod.emit_line(tag)
        if hasattr(mod, "gate"):
            try:
                mod.gate()
            except Exception as e:  # noqa: BLE001
                if (
                    getattr(e, "reason", None) == "nothing_served"
                    or "_not_in_force" in str(e)
                    or "_not_engaged" in str(e)
                ):
                    report.warn_slower(lid, f"was never used ({e})")
                elif getattr(e, "reason", None) == "unserved_calls" or "unexpected fallback" in str(e):
                    report.warn_slower(lid, f"can't run some of the model's layers ({e})")
                else:
                    raise LeverError(f"lever_gate: {lid}: {type(e).__name__}: {e}") from e
    return manifest_record()


def uninstall() -> list:
    """Uninstall all installed optimizations in reverse order and return their ids."""
    removed = []
    for lid in reversed(list(_STATE["levers"])):
        _module(lid).uninstall()
        removed.append(lid)
    reset_for_tests()
    return removed


def __getattr__(name):
    if name == "MODES":
        return modes.MODES
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def reset_for_tests() -> None:
    _LOST.clear()
    _STATE.clear()
    _STATE.update(
        {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in _EMPTY.items()}
    )
