"""Resolve a mode, check it against this machine, and apply it once per process.

Applying a mode installs its optimizations, exports its environment variables, puts the kit's
directories first on sys.path, and runs the kit's shim (sitecustomize.py). Activation is rejected
once a shim is active or an InferenceRunner exists.
"""

from __future__ import annotations

from opt_core.oom import is_oom
import functools
import importlib.util
import json
import os
import sys
import threading
from typing import Optional

from opt_core import gates as _gates
from opt_core import home as _home
from opt_core import instances as _instances

from . import ENV_MODE, ActivationError, __version__, modes, registry
from . import settings as _settings
from . import alloc as _alloc
from . import bondmask as _bondmask
from . import chunklift as _chunklift
from . import frozen as _frozen
from . import lnstream as _lnstream
from . import lncore as _lncore
from . import lnguard as _lnguard
from . import tmpldedup as _tmpldedup
from . import keeppool as _keeppool
from . import stepgraph as _stepgraph
from . import precision as _precision
from . import schedhost as _schedhost
from . import zprephoist as _zprephoist
from . import structoksync as _structoksync
from . import writer_overlap as _writer_overlap
from . import prefetch as _itemcensus
from . import ablate as _ablate
from . import stockknob as _stockknob
from . import tp as _tp
from . import big as _big
from . import smalln as _smalln
from . import report as _report

ENV_TREE = "MODEL_OPT"  # Overrides the location of the opendde/ directory.
ROUTE = "cli"
_LOCK = threading.RLock()
_REPORT: Optional[dict] = None
_PREDICTED = False  # True once refresh() has been told that a prediction ran.
_ACTIVATING = False
_APPLIED: dict = {}


def tree_root() -> str:
    """Return the opendde/ directory: $MODEL_OPT, else this checkout."""
    return _home.tree_home(__file__, env_tree=ENV_TREE, levels=2)


def pyproject() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml")


def pins(tree: str | None = None) -> dict:
    with open(os.path.join(tree or tree_root(), "stock", "PINS.json")) as fh:
        return json.load(fh)


def kit_present(res: modes.Resolution) -> list[str]:
    missing = []
    for d in res.sys_path:
        if not os.path.isdir(d):
            missing.append(d)
    if res.shim and not os.path.isfile(res.shim):
        missing.append(res.shim)
    return missing


def opendde_version() -> str | None:
    return _gates.dist_version("opendde")


def gpu_info() -> dict:
    """Return GPU name, memory and compute capability without importing torch."""
    info = {"name": None, "sm": None, "memory_mib": None, "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        import subprocess

        # Older drivers lack the compute_cap field.
        for fields in ("name,memory.total,compute_cap", "name,memory.total"):
            out = subprocess.run(
                ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if out.returncode == 0 and out.stdout.strip():
                cols = [x.strip() for x in _gates.row_of_cuda_0(out.stdout.strip().splitlines()).split(",")]
                info["name"], info["memory_mib"] = cols[0], int(float(cols[1]))
                if len(cols) > 2 and cols[2].replace(".", "").isdigit():
                    info["sm"] = cols[2].replace(".", "")
                break
    except Exception:  # noqa: BLE001
        pass
    t = sys.modules.get("torch")
    if t is not None:
        try:
            # Querying the device initializes CUDA, which locks the allocator settings.
            if (not info["sm"] or t.cuda.is_initialized()) and t.cuda.is_available():
                cc = t.cuda.get_device_capability(0)
                info["sm"] = f"{cc[0]}{cc[1]}"
                info["name"] = info["name"] or t.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            pass
    return info


def _core_pin_gate() -> str | None:
    """Return why opt_core does not meet the pinned minimum version, or None."""
    import io
    from ._core_gate import CoreGateRefused, gate

    try:
        gate(pyproject(), "opendde-opt", stream=io.StringIO())
    except CoreGateRefused as e:
        return e.line.split("NOT ACTIVE: ", 1)[-1].strip()
    return None


def _version_gate(tree: str) -> str | None:
    want = pins(tree)["upstream"]["version"]
    have = opendde_version()
    if have is None:
        return f"opendde is not installed, expected version {want} (stock/PINS.json)"
    if have != want:
        return f"opendde {have} is installed, but this checkout requires version {want} (stock/PINS.json)"
    return None


STACK_PACKAGES = (
    "torch",
    "cuequivariance",
    "cuequivariance-torch",
    "cuequivariance-ops-cu12",
    "cuequivariance-ops-torch-cu12",
)
STACK_NOTE = ("NOTE {sm}: the installed torch or cuEquivariance versions differ from stock/PINS.json and are untested")


def stack_pins(tree: str) -> dict:
    p = pins(tree)["pins"]
    want = {"torch": p["torch"]}
    want.update({k: v for k, v in (p.get("gpu_extra") or {}).items() if k in STACK_PACKAGES})
    return want


def stack_mismatch(tree: str) -> str | None:
    """Describe the first torch or cuEquivariance package not at its pinned version, if any.

    A mismatch is reported but does not block activation.
    """
    import importlib.metadata as md

    for pkg, want in stack_pins(tree).items():
        try:
            got = md.version(pkg)
        except md.PackageNotFoundError:
            got = None
        if got is None or got.split("+", 1)[0] != str(want):
            return f"stack_mismatch:{pkg}={got or 'absent'}!={want}"
    return None


def stack_versions(tree: str) -> dict:
    out = {pkg: _gates.dist_version(pkg) for pkg in stack_pins(tree)}
    out["opendde"] = opendde_version()
    return out


def stack_line(tree: str) -> str:
    """Return a one-line summary of installed versus pinned versions."""
    have = stack_versions(tree)
    fields = " ".join(f"{k}={v or 'absent'}" for k, v in have.items())
    mm = stack_mismatch(tree)
    return (
        f"STACK OK {fields} (pins: stock/PINS.json)"
        if mm is None
        else f"STACK MISMATCH {mm} {fields} (pins: stock/PINS.json)"
    )


# If the mode exports one of these variables, an existing value takes precedence.
CALLER_WINS = (
    "ODDE_TP_STRUCT_PAIR_DTYPE", "ROWPAIR_PARK_ZINIT", "ROWPAIR_PARK_ZRES", "ODDE_TP_STRUCT_TRIMUL_RB",
    "ROWPAIR_NCCL_TIMEOUT_S", "ODDE_TRIATTN", "ODDE_TRIATTN_CONF", "ODDE_TRIMUL", "ODDE_TRANSITION",
)


def pending_rebase_reason(res: modes.Resolution, tree: str | None = None, version: str | None = None) -> str | None:
    """Return why the resolved mode is untested or on hold for this opendde version, or None."""
    from . import registry

    if res.line is None:
        return None
    v = version if version is not None else (opendde_version() or pins(tree or tree_root())["upstream"]["version"])
    unc = registry.untested(res.levers, v)
    if unc:
        return (
            f"pending_rebase mode={res.mode or '-'} line={res.line.name} pin=opendde-{v} "
            f"levers_untested={','.join(unc)}"
        )
    hold = registry.LINES_ON_HOLD.get(res.line.name) if v == registry.PIN else None
    if hold:
        return f"pending_rebase mode={res.mode or '-'} line={res.line.name} pin=opendde-{v} line_on_hold={hold}"
    return None


def shim_active() -> str | None:
    """Describe the kit shim already active in this process, if any."""
    m = sys.modules.get("odde_served_levers")
    if m is not None:
        st = getattr(m, "STATE", {})
        if st.get("wrapped") or st.get("active") or st.get("installs"):
            return (
                f"odde_served_levers v{st.get('version')} (wrapped={st.get('wrapped')}, "
                f"installs={len(st.get('installs') or [])})"
            )
        if any(
            type(f).__name__ == "_Hook" and getattr(f, "__module__", "") == "odde_served_levers" for f in sys.meta_path
        ):
            return "odde_served_levers (import hook enabled on sys.meta_path)"
    m = sys.modules.get("odde_arm_t")
    if m is not None and getattr(m, "COUNTS", {}).get("installed"):
        return f"odde_arm_t arm {m.COUNTS.get('arm')} installed"
    m = sys.modules.get("odde_addon")
    if m is not None and getattr(m, "_ACTIVE", {}):
        return f"odde_addon optimizations {sorted(m._ACTIVE)} installed"
    m = sys.modules.get("fpf_engines")
    if m is not None and getattr(m, "_ORIG", {}):
        return f"fpf_engines ops enabled {sorted(op for _e, op in m._ORIG)}"
    return None


def runner_instances() -> int:
    ri = sys.modules.get("runner.inference")
    if ri is None or getattr(ri, "InferenceRunner", None) is None:
        return 0
    return _instances.instance_check("runner.inference", "InferenceRunner")["n"]


def late_activation_reason(res: modes.Resolution) -> str | None:
    sa = shim_active()
    if sa:
        return f"activation refused: the kit is already active in this process ({sa})"
    n = runner_instances()
    if n:
        return (
            f"activation refused: {n} InferenceRunner instance(s) already exist. Enable the kit before "
            "calling get_default_runner"
        )
    return None


def _base(mode_or_line: str) -> dict:
    # If torch is loaded, initialize CUDA before the mode unsets PYTORCH_CUDA_ALLOC_CONF, so the
    # user's setting still applies. Not done for `big`, which sets its own allocator config.
    if "torch" in sys.modules and not mode_or_line.lower().startswith("big"):
        try:
            if sys.modules["torch"].cuda.is_available():
                sys.modules["torch"].cuda.init()
        except Exception:  # noqa: BLE001
            pass
    is_mode = modes.is_mode_name(mode_or_line)
    return {
        "active": False,
        "mode": mode_or_line.lower() if is_mode else None,
        "line_name": None if is_mode else mode_or_line,
        "route": ROUTE,
        "opendde_version": opendde_version(),
        "package_version": __version__,
        "gpu": gpu_info(),
        "levers_applied": [],
        "levers_planned": [],
        "levers_fallback": [],
        "partial": False,
        "notes": [],
        "levers_refused_on_pin": dict(registry.REFUSED_ON_PIN),
    }


def _apply(res: modes.Resolution, jobs=None) -> dict:
    """Install the mode's optimizations, environment, paths and shim, and return what was done."""
    done = {"exports": {}, "unset": [], "sys_path": [], "shim": res.shim}
    if res.line is not None and res.line.allocator:
        done["alloc"] = _big.apply(res, jobs=jobs)  # Runs first to fail early if the allocator cannot be configured.
    if res.line is not None and "drop_bond_mask" in res.line.levers:
        _bondmask.install()
    if res.line is not None and "chunk_lift" in res.line.levers:
        _chunklift.install()
    if res.line is not None and "lnstream" in res.line.levers:
        _lnstream.install()
    if res.line is not None and "ln_core" in res.line.levers:
        _lncore.install(res.exports)
    if res.line is not None and "tmpl_dedup" in res.line.levers:
        _tmpldedup.install()
    if res.line is not None and "keep_pool" in res.line.levers:
        _keeppool.install()
    if res.line is not None and "structok_sync" in res.line.levers:
        _structoksync.install()
    if res.line is not None and "zprep_hoist" in res.line.levers:
        _zprephoist.install()
    if res.line is not None and "sched_host" in res.line.levers:
        _schedhost.install()
    if res.line is not None and "prefetch" in res.line.levers:
        _itemcensus.install_prefetch()
    if res.line is not None and "json_oneshot" in res.line.levers:
        _writer_overlap.install_json()
    if res.line is not None and "writer_overlap" in res.line.levers:
        _writer_overlap.install()
    if res.line is not None:
        _itemcensus.install()
    if res.line is not None and "stepgraph" in res.line.levers:
        _stepgraph.install()
    if res.line is not None:
        from . import retry

        _lnguard.install()
        retry.install()
    if res.line is not None and res.line.tier != "exact":  # Fixes that change upstream's results.
        from opt_core import like_ions

        like_ions.install("opendde", "opendde-opt")
        from opt_core import clashes

        clashes.install("opendde-opt", "opendde.metrics.clash:Clash.get_chain_pair_violations")
        from . import detscatter, endoxygen

        endoxygen.install()
        if res.line.name not in modes.BIG_LINES:
            detscatter.install()
    # User code can change the model, but the kit's own CLI can't.
    if res.line is not None and f"{__package__}.cli" not in sys.modules:
        from . import ownprogram

        ownprogram.install()
    if res.line is not None and _precision.LEVER in res.line.levers:
        _precision.install()
    if res.line is not None and _tp.LEVER in res.line.levers:
        _tp.install()
    # A mode name inherited from a parent kit process is overridden, not kept.
    inherited = ("exact", "fast", "big") if "ODDE_SERVED_LEVERS" in os.environ else ()
    for k in res.unset:
        if k in os.environ:
            os.environ.pop(k)
            done["unset"].append(k)
    for k, v in res.exports.items():
        had = os.environ.get(k)
        if k in CALLER_WINS and had not in (None, v, *inherited):
            done.setdefault("kept", {})[k] = had
            print(
                f"[opendde-opt] NOTE keeping {k}={had!r} from the environment instead of the mode's default {v!r} "
                f"(configuration {res.line.name})",
                file=sys.stderr,
                flush=True,
            )
            done["exports"][k] = had
            continue
        # The mode's ODDE_OFFLOAD overrides any value already set, with a note.
        if k == "ODDE_OFFLOAD" and had is not None and had != v:
            done.setdefault("overridden", {})[k] = had
            print(
                f"[opendde-opt] NOTE overriding {k}={had!r} from the environment with {v!r} (configuration "
                f"{res.line.name} sets its own offload stages"
                f"{'; with n_gpu>1 the trunk and confidence pair representations are sharded across GPUs, not offloaded' if res.line.name == modes.BIG_TP_LINE else ''})",
                file=sys.stderr,
                flush=True,
            )
        os.environ[k] = v
        done["exports"][k] = v
    if res.line is not None and not res.line.allocator and "alloc_auto" in res.line.levers:
        # Must run after the `res.unset` loop, which clears the allocator variable.
        done["alloc"] = _big.apply(res, jobs=jobs)
        if (done["alloc"] or {}).get("decision") == "export":
            done["exports"][modes.ALLOCATOR] = os.environ.get(modes.ALLOCATOR, "")
    for d in reversed(res.sys_path):
        if d in sys.path:
            sys.path.remove(d)
        sys.path.insert(0, d)
    done["sys_path"] = list(res.sys_path)
    spec = importlib.util.spec_from_file_location(
        f"sitecustomize_opendde_opt_{os.path.basename(res.line.hook or res.line.name)}", res.shim
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if res.line.fpf:  # Enable the kernels selected by $FPF_ENGINE, $FPF_OPS and $FPF_IMPL.
        import fpf_engines  # Importable now that the kit's directories are on sys.path.

        done["fpf"] = fpf_engines.enable_from_env()
    return done


def _armed(res: modes.Resolution) -> tuple[bool, str]:
    """Return whether the shim installed its hook, and why."""
    if res.line.hook == modes.HOOK:
        m = sys.modules.get("odde_served_levers")
        if m is None:
            return False, "odde_served_levers was not imported by the shim"
        st = getattr(m, "STATE", {})
        if st.get("wrapped"):
            why = f"get_default_runner wrapped (v{st.get('version')})"
        elif any(getattr(f, "__module__", "") == "odde_served_levers" for f in sys.meta_path):
            why = (
                f"import hook enabled on sys.meta_path (v{st.get('version')}), runner.batch_inference will be "
                "wrapped when it is imported"
            )
        else:
            return False, "the shim ran but did not wrap runner.batch_inference or install an import hook"
        if res.line.fpf:
            fe = sys.modules.get("fpf_engines")
            ops = sorted(op for _e, op in getattr(fe, "_ORIG", {})) if fe is not None else []
            want = sorted(x for x in os.environ.get("FPF_OPS", "").split(",") if x)
            if ops != want:
                return False, f"fpf_engines enabled {ops}, expected {want}"
            why += f"; fpf_engines {res.line.fpf} ops {ops}"
        return True, why
    return True, "no hook"


def _finish(rep: dict, strict: bool) -> dict:
    global _REPORT, _PREDICTED
    _REPORT = rep
    _PREDICTED = False
    _report.log_activation(rep)
    rep["logged"] = True
    if not rep.get("dry_run") and (rep.get("mode") == "off" or not rep.get("active")):
        _report.emit_lever_lines(rep)
    if strict and not rep.get("active") and not rep.get("dry_run"):
        raise ActivationError(rep.get("reason", "not active"))
    return dict(rep)


@functools.cache
def note_ignored_variables() -> None:
    """Warn once about OPENDDE_OPT* variables other than OPENDDE_OPT, which may be typos."""
    if names := sorted(name for name in os.environ if name.startswith("OPENDDE_OPT") and name != "OPENDDE_OPT"):
        print(
            f"{_report.PREFIX} NOTE the kit ignores {', '.join(names)}. The variable that "
            "chooses a mode is OPENDDE_OPT.",
            file=sys.stderr,
            flush=True,
        )


def activate(
    mode_or_line: str,
    strict: bool = False,
    trigger: Optional[str] = None,
    dry_run: bool = False,
    tree: str | None = None,
    overrides: dict | None = None,
    jobs=None,
    n_gpu: int = 1,
) -> dict:
    """Apply the named mode or configuration once per process and return a report.

    Args:
        strict: Raise ActivationError if the kit is not active afterward, except in a dry run.
        dry_run: Resolve and check the mode without applying it.
        overrides: Environment variables to export after the mode's own.
    """
    global _ACTIVATING
    key = (mode_or_line or "").strip()
    if not key:
        raise ValueError("a mode or configuration name is required")
    note_ignored_variables()
    tree = os.path.abspath(tree or tree_root())
    with _LOCK:
        base = _base(key)
        base["tree"] = tree
        base["n_gpu"] = int(n_gpu or 1)
        if trigger:
            base["trigger"] = trigger
        if dry_run:
            base["dry_run"] = True
        try:
            res = modes.resolve(key, tree, os.environ)
        except modes.OpenModeError as e:
            base["reason"] = str(e)
            return _finish(base, strict)
        except (ValueError, KeyError) as e:
            base["reason"] = str(e)
            return _finish(base, strict)
        base["line"] = modes.describe_line(res)
        base["small_input_floor"] = _smalln.planned()
        base["levers_gated_off"] = {
            **_smalln.gated_off(res.line),
            **_chunklift.gated_off(res.line),
            **_stepgraph.gated_off(res.line),
            **_ablate.gated_off(res.line),
            **_stockknob.gated_off(res.line),
        }
        base["stock_knobs"] = _stockknob.word()
        base["chunk_lift_ceiling"] = _chunklift.planned()
        base["stepgraph_gate"] = _stepgraph.planned()
        base["ablated"] = list(_ablate.dropped())
        base["notes"].extend(res.notes)
        base["notes"].extend(_settings.stock_env_notes())
        lw = _settings.upstream_layernorm_word()
        if lw and not os.environ.get("LAYERNORM_TYPE"):
            base["notes"].append(
                f"NOTE the OpenDDE LayerNorm is already {lw!r} in this process because the model was imported before "
                "the kit was enabled, and it will stay so. To use the default LAYERNORM_TYPE=fast_layernorm, export "
                f"it before starting the OpenDDE command with {ENV_MODE} set"
            )
        need = _settings.stock_env()
        if need and not dry_run:
            os.environ.update(need)
        base["stock_env"] = {
            k: os.environ.get(k, v) if not dry_run else (os.environ.get(k) or v) for k, v in _settings.STOCK_ENV.items()
        }
        if res.line is None:
            sa = shim_active()
            if sa:
                base["reason"] = (
                    f"mode off refused: a kit shim is already active in this process ({sa}), so the "
                    "original OpenDDE code cannot run"
                )
                return _finish(base, strict)
            sm = stack_mismatch(tree)
            if sm:
                base["stack_mismatch"] = sm
                base["notes"].append(STACK_NOTE.format(sm=sm))
            base["active"] = False
            base["reason"] = "mode off: stock opendde (no switch exported, no kit directory on the path)"
            return _finish(base, strict)
        if not dry_run:
            _frozen.check_msa_paths()
            _frozen.keep_existing_files()
            from . import phase, userfiles

            phase.on_runner_module(userfiles.keep)
        if _REPORT is not None and not dry_run and (_REPORT.get("active") or _REPORT.get("apply_failed")):
            if _REPORT.get("line") == base["line"]:
                return dict(_REPORT)
            r = dict(_REPORT)
            r["reason"] = (
                f"already enabled as {_REPORT.get('mode') or _REPORT.get('line_name')}. Restart the "
                "process to change the mode"
            )
            if strict:
                raise ActivationError(r["reason"])
            return r
        if _ACTIVATING:
            return {"active": False, "mode": base["mode"], "reason": "activation in progress (re-entrant call ignored)"}
        cg = _core_pin_gate()
        if cg:
            base["reason"] = cg
            return _finish(base, strict)
        missing = kit_present(res)
        if missing:
            base["reason"] = f"kit files not found under {tree}/opt: {missing[:3]}{'…' if len(missing) > 3 else ''}"
            return _finish(base, strict)
        vg = _version_gate(tree)
        if vg:
            base["reason"] = vg
            return _finish(base, strict)
        # Torch or cuEquivariance versions other than the pinned ones are noted, not rejected.
        sm = stack_mismatch(tree)
        if sm:
            base["stack_mismatch"] = sm
            base["notes"].append(STACK_NOTE.format(sm=sm))
        pr = pending_rebase_reason(res, tree)  # Reject modes that are untested or on hold for this opendde version.
        if pr:
            base["reason"] = pr
            base["levers_untested"] = (
                pr.rsplit("levers_untested=", 1)[-1].split(",") if "levers_untested=" in pr else []
            )
            return _finish(base, strict)
        late = late_activation_reason(res)
        if late:
            base["reason"] = late
            return _finish(base, strict)
        base["levers_planned"] = list(res.levers)
        base["exports"], base["unset"], base["pythonpath"] = (
            {**res.exports, **(overrides or {})},
            list(res.unset),
            res.pythonpath(),
        )
        base["overrides"] = dict(overrides or {})
        base["tier"], base["hook"] = res.line.tier, res.line.hook
        if dry_run:
            base["reason"] = "dry run: resolved and checked, nothing applied"
            return _finish(base, strict)
        _ACTIVATING = True
        try:
            _disarm_autoload()
            done = _apply(res, jobs=jobs)
            for k, v in (overrides or {}).items():
                os.environ[k] = v
                done["exports"][k] = v
            done["overrides"] = dict(overrides or {})
            _APPLIED.update(done)
            base["applied"] = done
            ok, why = _armed(res)
            base["notes"].append(why)
            if not ok:
                base["apply_failed"] = True
                base["reason"] = f"the kit shim {res.shim} failed to install its import hook: {why}"
                return _finish(base, strict)
            base["active"] = True
            base["levers_applied"] = list(res.levers)
            _report.register_exit_tally()
            return _finish(base, strict)
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            base["apply_failed"] = True
            base["reason"] = f"the kit shim raised: {e!r}"
            return _finish(base, strict)
        finally:
            _ACTIVATING = False


def _disarm_autoload() -> None:
    from . import _autoload

    _autoload.disarm()


def status() -> dict:
    if _REPORT is None:
        return {"active": False, "reason": "opendde_opt.enable() has not been called in this process"}
    return dict(_REPORT)


ARM_LEVERS = {"z": "arm_z", "u": "arm_u"}  # Maps odde_arm_t's `arm` values to optimization names.
HOOK_RECORD_LEVERS = {  # Maps keys in the hook's install records to optimization names.
    "kit.cueq_cache": "cueq_tuned_cache",
    "accel_v2.dit_attn(TIER-2)": "dit_attn_bf16",
    "accel_v2.dit_attn": "dit_attn_bf16",  # The hook's STATE["errors"] uses this key for the same optimization.
}


def levers_from_hook_records(records, addon_levers, planned) -> tuple[set, set]:
    """Return (installed, fallback) optimizations read from the hook's install records.

    An odde_arm_t record with no `arm` counts as a fallback, because that module skips installation
    on CPUs and pre-sm80 GPUs without raising.
    """
    planned_arm = next((x for x in planned if x.startswith("arm_")), None)
    installed, fallback = set(), set()
    for lv in records:
        d = lv.get("ditfast")
        if isinstance(d, dict):
            (fallback if "error" in d else installed).update(addon_levers)
        a = lv.get("odde_arm_t")
        if isinstance(a, dict):
            arm = str(a.get("arm") or a.get("already_installed") or "").lower()
            if "error" in a or not arm:
                fallback.add(planned_arm or "arm_z")
            else:
                installed.add(ARM_LEVERS.get(arm, f"arm_{arm}"))
        for key, name in HOOK_RECORD_LEVERS.items():
            v = lv.get(key)
            if isinstance(v, dict) and "error" in v:
                fallback.add(name)
            elif v:
                installed.add(name)
    return installed, fallback


def refresh(predicted: bool = False, facts: dict | None = None) -> dict:
    """Update the activation report from the kit's install records and counters.

    If `predicted` is true, an optimization with a zero call count is reported as a fallback, or as
    inert if it was not expected to run.
    """
    global _REPORT, _PREDICTED
    if predicted:
        _PREDICTED = True
    predicted = predicted or _PREDICTED
    if _REPORT is None or not _REPORT.get("active"):
        return status()
    rep = dict(_REPORT)
    m = sys.modules.get("odde_served_levers")
    if m is not None:
        st = getattr(m, "STATE", {})
        recs = [rec.get("levers") or {} for rec in st.get("installs") or []]
        addon = [x for x in os.environ.get("ODDE_ADDON_LEVERS", "").split(",") if x]
        planned = rep.get("levers_planned") or []
        installed, fell = levers_from_hook_records(recs, addon, planned)
        for k in st.get("errors") or {}:  # An install that raised left no record, only an entry in STATE["errors"].
            if k == "ditfast":
                fell.update(addon)
            elif k == "odde_arm_t":
                fell.add(next((x for x in planned if x.startswith("arm_")), "arm_z"))
            else:
                fell.add(HOOK_RECORD_LEVERS.get(k, k))
        if st.get("installs"):
            rep["levers_applied"] = sorted(installed | {"served_levers_hook"})
        rep["levers_fallback"] = sorted(fell)
        rep["partial"] = bool(fell)
        rep["kit_state"] = {k: v for k, v in st.items() if k != "installs"}
        rep["kit_installs"] = st.get("installs")
    planned_now = rep.get("levers_planned") or []
    if "arm_u23" in planned_now:
        a = sys.modules.get("odde_arm_t")
        c = getattr(a, "COUNTS", None) if a is not None else None
        applied = set(rep.get("levers_applied") or []) - {"arm_u23"}
        if (
            isinstance(c, dict)
            and str(c.get("arm") or "").lower() == "u"
            and (c.get("u2_trimul") or c.get("u3"))
            and "arm_u" in applied
        ):
            applied.add("arm_u23")
        elif "arm_u" in applied:
            why = (
                "no odde_arm_t COUNTS"
                if not isinstance(c, dict)
                else f"u2_trimul={c.get('u2_trimul')} u3={c.get('u3')}"
            )
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | {f"arm_u23:{why}"})
            rep["partial"] = True
        rep["levers_applied"] = sorted(applied)
    for tri in ("triattn_core", "triattn_exact"):
        if tri not in planned_now:
            continue
        a = sys.modules.get("odde_arm_t")
        b = sys.modules.get("odde_triattn_bind")
        c = getattr(a, "COUNTS", None) if a is not None else None
        applied = set(rep.get("levers_applied") or []) - {tri}
        arm_on = bool({"arm_u", "arm_z"} & applied)
        mode = str((c or {}).get("att_mode") or "") if isinstance(c, dict) else ""
        if arm_on and b is not None and getattr(b, "COUNTS", {}).get("active") and mode.startswith("core_"):
            applied.add(tri)
        elif arm_on:
            why = (
                "odde_triattn_bind not imported"
                if b is None
                else "ODDE_TRIATTN not set"
                if not getattr(b, "COUNTS", {}).get("active")
                else f"att_mode={mode or 'none'}"
            )
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | {f"{tri}:{why}"})
            rep["partial"] = True
        rep["levers_applied"] = sorted(applied)
    if "triattn_conf" in planned_now:
        b = sys.modules.get("odde_triattn_bind")
        applied = set(rep.get("levers_applied") or [])
        parent_on = bool({"triattn_core", "triattn_exact"} & applied)
        if parent_on and b is not None and getattr(b, "CONF", None) is None:
            applied.add("triattn_conf")
        else:
            applied.discard("triattn_conf")
            if parent_on:
                rep["levers_fallback"] = sorted(
                    set(rep.get("levers_fallback") or []) | {"triattn_conf:ODDE_TRIATTN_CONF=stock in the environment"}
                )
                rep["partial"] = True
        rep["levers_applied"] = sorted(applied)
    if "fpf_trimul_exact" in planned_now:
        e = sys.modules.get("fpf_engines")
        ops = sorted(op for _eng, op in (getattr(e, "_ORIG", None) or {})) if e is not None else []
        applied = set(rep.get("levers_applied") or []) - {"fpf_trimul_exact"}
        if any(op.startswith("trimul") for op in ops):
            applied.add("fpf_trimul_exact")
        else:
            why = "fpf_engines not imported" if e is None else f"no trimul op enabled (ops={','.join(ops) or 'none'})"
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | {f"fpf_trimul_exact:{why}"})
            rep["partial"] = True
        rep["levers_applied"] = sorted(applied)
    for tri, host_lever in (("trimul_core", "arm_u23"), ("trimul_exact", "fpf_trimul_exact")):
        if tri not in planned_now:
            continue
        b = sys.modules.get("odde_trimul_bind")
        applied = set(rep.get("levers_applied") or []) - {tri}
        host_on = host_lever in applied
        live = b is not None and bool(getattr(b, "COUNTS", {}).get("active"))
        if tri == "trimul_core":
            a = sys.modules.get("odde_arm_t")
            c = getattr(a, "COUNTS", None) if a is not None else None
            routed = isinstance(c, dict) and c.get("trimul_bind") == getattr(b, "WORD", None) and live
        else:
            routed = live and "odde_trimul_bind:" in os.environ.get("FPF_IMPL", "")
        if host_on and routed:
            applied.add(tri)
        elif host_on:
            why = (
                "odde_trimul_bind not imported"
                if b is None
                else "ODDE_TRIMUL not set"
                if not live
                else (
                    "trimul_bind not enabled in odde_arm_t"
                    if tri == "trimul_core"
                    else "FPF_IMPL does not include odde_trimul_bind"
                )
            )
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | {f"{tri}:{why}"})
            rep["partial"] = True
        rep["levers_applied"] = sorted(applied)
    for trn, host_lever in (("transition_core", "arm_u"), ("transition_exact", "arm_z")):
        if trn not in planned_now:
            continue
        b = sys.modules.get("odde_transition_bind")
        applied = set(rep.get("levers_applied") or []) - {trn}
        host_on = host_lever in applied
        live = b is not None and bool(getattr(b, "COUNTS", {}).get("active"))
        a = sys.modules.get("odde_arm_t")
        c = getattr(a, "COUNTS", None) if a is not None else None
        ft = (c or {}).get("fpf_transition") if isinstance(c, dict) else None
        # odde_arm_t does not set `transition_bind` until it patches a model.
        pending = (
            isinstance(c, dict) and "transition_bind" not in c and "fpf_transition_import" not in c.get("errors", {})
        )
        routed = (
            live
            and isinstance(c, dict)
            and (
                pending
                or (
                    c.get("transition_bind") == getattr(b, "WORD", None)
                    and isinstance(ft, dict)
                    and int(ft.get("applied_modules") or 0) > 0
                )
            )
        )
        if host_on and routed:
            applied.add(trn)
        elif host_on:
            failure = (c or {}).get("errors", {}).get("transition_bind_import")
            why = (
                "odde_transition_bind not imported" + f" ({failure})" * bool(failure)
                if b is None
                else "ODDE_TRANSITION not set"
                if not live
                else "adapter not applied (fpf_transition_odde: "
                + str((c or {}).get("errors", {}).get("fpf_transition_import", "no pair_transition module found"))[:80]
                + ")"
            )
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | {f"{trn}:{why}"})
            rep["partial"] = True
        rep["levers_applied"] = sorted(applied)
    xl_planned = [x for x in (rep.get("levers_planned") or []) if x.startswith("xl_")]
    if xl_planned:
        m = sys.modules.get("odde_xl")
        installed = set(getattr(m, "_INSTALLED", ()) or ()) if m is not None else set()
        xl_fell = {x for x in xl_planned if x[len("xl_") :] not in installed}
        rep["levers_applied"] = sorted(
            (set(rep.get("levers_applied") or []) - set(xl_planned)) | (set(xl_planned) - xl_fell)
        )
        if xl_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | xl_fell)
            rep["partial"] = True
    sp_planned = [x for x in (rep.get("levers_planned") or []) if x in modes.SAMPLER_LEVERS]
    hm = sys.modules.get("odde_served_levers")
    hook_ran = hm is not None and bool(getattr(hm, "STATE", {}).get("installs"))
    if sp_planned and hook_ran:
        sm = sys.modules.get("odde_sampler")
        sp_inst = set((getattr(sm, "REPORT", {}) or {}).get("installed") or ()) if sm is not None else set()
        # Optimizations that odde_sampler skipped with a reason are inert, not fallbacks.
        sp_aside = dict((getattr(sm, "REPORT", {}) or {}).get("aside") or {}) if sm is not None else {}
        sp_aside = {x: w for x, w in sp_aside.items() if x in sp_planned and x not in sp_inst}
        sp_fell = {x for x in sp_planned if x not in sp_inst and x not in sp_aside}
        rep["levers_applied"] = sorted(
            (set(rep.get("levers_applied") or []) - set(sp_planned)) | (set(sp_planned) - sp_fell - set(sp_aside))
        )
        if sp_aside:
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | set(sp_aside))
            rep.setdefault("levers_inert_reasons", {}).update({x: f"aside:{w}" for x, w in sp_aside.items()})
        if sp_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | sp_fell)
            rep["partial"] = True
    off_planned = [x for x in (rep.get("levers_planned") or []) if x in modes._OFFLOAD_LEVERS]
    if off_planned:
        off_rep = _big.report(off_planned)
        off_fell = set(off_rep["uninstalled"])
        rep["levers_applied"] = sorted(
            (set(rep.get("levers_applied") or []) - set(off_planned)) | (set(off_planned) - off_fell)
        )
        off_fell |= set(off_rep["runtime_fallbacks"])
        if off_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | off_fell)
            rep["partial"] = True
    if "drop_bond_mask" in (rep.get("levers_planned") or []):
        bm_fell = _bondmask.fallbacks(rep["levers_planned"])
        applied = set(rep.get("levers_applied") or []) - {"drop_bond_mask"}
        if _bondmask.STATS["installed"] and not bm_fell:
            applied.add("drop_bond_mask")
        elif not bm_fell:
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {"drop_bond_mask"})
            rep.setdefault("levers_inert_reasons", {})["drop_bond_mask"] = (
                "the featurizer was not imported in this process, so the optimization was not used"
            )
        rep["levers_applied"] = sorted(applied)
        if bm_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(bm_fell))
            rep["partial"] = True
    if "stepgraph" in (rep.get("levers_planned") or []):
        sg_fell = _stepgraph.fallbacks(rep["levers_planned"])
        sg_aside = _stepgraph.aside_reason()
        applied = set(rep.get("levers_applied") or []) - {"stepgraph"}
        if (_stepgraph.STATS["installed"] or _stepgraph.STATS["armed"]) and not sg_fell:
            if sg_aside is None:
                applied.add("stepgraph")
            else:
                rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {"stepgraph"})
                rep.setdefault("levers_inert_reasons", {})["stepgraph"] = sg_aside
        rep["levers_applied"] = sorted(applied)
        if sg_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(sg_fell))
            rep["partial"] = True
    if "ln_core" in (rep.get("levers_planned") or []):
        lc_fell = _lncore.fallbacks(rep["levers_planned"])
        lc_aside = _lncore.aside_word()
        applied = set(rep.get("levers_applied") or []) - {"ln_core"}
        if (_lncore.STATS["installed"] or _lncore.STATS["armed"]) and _lncore.STATS["word"] is not None and not lc_fell:
            if lc_aside is None:
                applied.add("ln_core")
            else:
                rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {"ln_core"})
                rep.setdefault("levers_inert_reasons", {})["ln_core"] = lc_aside
        elif not lc_fell:
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {"ln_core"})
            rep.setdefault("levers_inert_reasons", {})["ln_core"] = (
                "ODDE_LN is not set in this process, so the wrapper was not installed"
                if _lncore.STATS["word"] is None
                else (
                    "the OpenDDE layer_norm module was not imported in this process, so no "
                    "LayerNorm call used the wrapper"
                )
            )
        rep["levers_applied"] = sorted(applied)
        if lc_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(lc_fell))
            rep["partial"] = True
    if "structok_sync" in (rep.get("levers_planned") or []):
        ss_fell = _structoksync.fallbacks(rep["levers_planned"])
        applied = set(rep.get("levers_applied") or []) - {"structok_sync"}
        # The `installed` flag can be stale, so a recorded call also counts.
        if (_structoksync.STATS["installed"] or _structoksync.STATS["calls"]) and not ss_fell:
            applied.add("structok_sync")
        elif not ss_fell:
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {"structok_sync"})
            rep.setdefault("levers_inert_reasons", {})["structok_sync"] = (
                "the structural_tokens module was not imported in this process, so the optimization was not used"
            )
        rep["levers_applied"] = sorted(applied)
        if ss_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(ss_fell))
            rep["partial"] = True
    if "zprep_hoist" in (rep.get("levers_planned") or []):
        zp_fell = _zprephoist.fallbacks(rep["levers_planned"])
        applied = set(rep.get("levers_applied") or []) - {"zprep_hoist"}
        if (_zprephoist.STATS["installed"] or _zprephoist.STATS["calls"]) and not zp_fell:
            applied.add("zprep_hoist")
        elif not zp_fell:
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {"zprep_hoist"})
            rep.setdefault("levers_inert_reasons", {})["zprep_hoist"] = (
                "the diffusion module was not imported in this process, so the optimization was not used"
            )
        rep["levers_applied"] = sorted(applied)
        if zp_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(zp_fell))
            rep["partial"] = True
    if "sched_host" in (rep.get("levers_planned") or []):
        sh_fell = _schedhost.fallbacks(rep["levers_planned"])
        applied = set(rep.get("levers_applied") or []) - {"sched_host"}
        if any(_schedhost.STATS[key] for key in ("installed", "host_cmp", "rot_copies")) and not sh_fell:
            applied.add("sched_host")
        elif not sh_fell:
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {"sched_host"})
            rep.setdefault("levers_inert_reasons", {})["sched_host"] = (
                "the generator module was not imported in this process, so the optimization was not used"
            )
        rep["levers_applied"] = sorted(applied)
        if sh_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(sh_fell))
            rep["partial"] = True
    if _precision.LEVER in (rep.get("levers_planned") or []):
        pw_fell = _precision.fallbacks(rep["levers_planned"])
        applied = set(rep.get("levers_applied") or []) - {_precision.LEVER}
        if (_precision.STATS["installed"] or _precision.STATS["armed"]) and not pw_fell:
            if _precision.STATS["installed"]:
                applied.add(_precision.LEVER)
            else:
                rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {_precision.LEVER})
                rep.setdefault("levers_inert_reasons", {})[_precision.LEVER] = (
                    "runner.inference was not imported in this process, so the precision policy was not applied"
                )
        rep["levers_applied"] = sorted(applied)
        if pw_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(pw_fell))
            rep["partial"] = True
    if "lnstream" in (rep.get("levers_planned") or []):
        ls_fell = _lnstream.fallbacks(rep["levers_planned"])
        applied = set(rep.get("levers_applied") or []) - {"lnstream"}
        if _lnstream.STATS["installed"] and not ls_fell:
            applied.add("lnstream")
        elif not ls_fell:
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {"lnstream"})
            rep.setdefault("levers_inert_reasons", {})["lnstream"] = (
                "the OpenDDE layer_norm module was not imported in this process, so no LayerNorm call used the loader"
            )
        rep["levers_applied"] = sorted(applied)
        if ls_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(ls_fell))
            rep["partial"] = True
    if "tmpl_dedup" in (rep.get("levers_planned") or []):
        td_fell = _tmpldedup.fallbacks(rep["levers_planned"])
        applied = set(rep.get("levers_applied") or []) - {"tmpl_dedup"}
        if _tmpldedup.kit_stats()["installed"] and not td_fell and "tmpl_dedup" not in (rep.get("levers_inert") or []):
            applied.add("tmpl_dedup")
        elif not td_fell and "tmpl_dedup" not in (rep.get("levers_inert") or []):
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {"tmpl_dedup"})
            rep.setdefault("levers_inert_reasons", {})["tmpl_dedup"] = (
                "the OpenDDE pairformer module was not imported in this process, so TemplateEmbedder was never called"
            )
        rep["levers_applied"] = sorted(applied)
        if td_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(td_fell))
            rep["partial"] = True
    if "prefetch" in (rep.get("levers_planned") or []):
        pf_fell = _itemcensus.fallbacks_prefetch(rep["levers_planned"])
        applied = set(rep.get("levers_applied") or []) - {"prefetch"}
        pst = _itemcensus.PSTATS
        if pst["installed"] and not pf_fell and not (pst["calls"] and not pst["engaged"]):
            applied.add("prefetch")
        elif not pf_fell:
            why = (
                "runner.inference was not imported in this process, so no data loader was built"
                if not pst["installed"]
                else "aside:" + ",".join(k if v == 1 else f"{k}x{v}" for k, v in sorted(pst["aside"].items()))
            )
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {"prefetch"})
            rep.setdefault("levers_inert_reasons", {})["prefetch"] = why
        rep["levers_applied"] = sorted(applied)
        if pf_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(pf_fell))
            rep["partial"] = True
    if "json_oneshot" in (rep.get("levers_planned") or []):
        jo_fell = _writer_overlap.fallbacks_json(rep["levers_planned"])
        applied = set(rep.get("levers_applied") or []) - {"json_oneshot"}
        if _writer_overlap.JSTATS["installed"] and not jo_fell:
            applied.add("json_oneshot")
        elif not jo_fell:
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {"json_oneshot"})
            rep.setdefault("levers_inert_reasons", {})["json_oneshot"] = (
                "runner.dumper was not imported in this process, so no output file was written through it"
            )
        rep["levers_applied"] = sorted(applied)
        if jo_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(jo_fell))
            rep["partial"] = True
    if "writer_overlap" in (rep.get("levers_planned") or []):
        wo_fell = _writer_overlap.fallbacks(rep["levers_planned"])
        applied = set(rep.get("levers_applied") or []) - {"writer_overlap"}
        if _writer_overlap.STATS["installed"] and not wo_fell:
            applied.add("writer_overlap")
        elif not wo_fell:
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {"writer_overlap"})
            rep.setdefault("levers_inert_reasons", {})["writer_overlap"] = (
                "runner.dumper was not imported in this process, so no output file was written through it"
            )
        rep["levers_applied"] = sorted(applied)
        if wo_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(wo_fell))
            rep["partial"] = True
    if "keep_pool" in (rep.get("levers_planned") or []):
        kp_fell = _keeppool.fallbacks(rep["levers_planned"])
        applied = set(rep.get("levers_applied") or []) - {"keep_pool"}
        if _keeppool.STATS["installed"] and not kp_fell:
            applied.add("keep_pool")
        rep["levers_applied"] = sorted(applied)
        if kp_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(kp_fell))
            rep["partial"] = True
    if "chunk_lift" in (rep.get("levers_planned") or []):
        cl_fell = _chunklift.fallbacks(rep["levers_planned"])
        applied = set(rep.get("levers_applied") or []) - {"chunk_lift"}
        if _chunklift.STATS["installed"] and not cl_fell:
            applied.add("chunk_lift")
        elif not cl_fell:
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {"chunk_lift"})
            rep.setdefault("levers_inert_reasons", {})["chunk_lift"] = (
                "the model module was not imported in this process, so the optimization was not used"
            )
        rep["levers_applied"] = sorted(applied)
        if cl_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(cl_fell))
            rep["partial"] = True
    rep = _big.refresh(rep)
    if "torch" in sys.modules and "numerics" not in rep:  # Record numerics settings, such as matmul precision and TF32.
        try:
            from opt_core.precision import policy as _policy

            rep["numerics"] = {
                k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
                for k, v in _policy.numerics_signature()
            }
        except Exception as e:  # noqa: BLE001
            rep["numerics"] = {"error": repr(e)}
    if "alloc_auto" in (rep.get("levers_planned") or []):
        al_fell = _alloc.fallbacks(rep["levers_planned"])
        applied = set(rep.get("levers_applied") or []) - {"alloc_auto"}
        d = _alloc.STATE["decision"] or {}
        if d.get("decision") == "export" and not al_fell:
            applied.add("alloc_auto")
        elif d.get("decision") == "default":
            rep["levers_declared_off"] = sorted(set(rep.get("levers_declared_off") or []) | {"alloc_auto"})
            rep.setdefault("declared_off_reasons", {})["alloc_auto"] = f"default allocator: {d.get('reason')}"
            note = f"alloc_auto: using the default allocator ({d.get('reason')})"
            if note not in (rep.get("notes") or []):
                rep.setdefault("notes", []).append(note)
        elif not d and not al_fell:
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {"alloc_auto"})
            rep.setdefault("levers_inert_reasons", {})["alloc_auto"] = "no allocator decision was taken in this process"
        rep["levers_applied"] = sorted(applied)
        if al_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(al_fell))
            rep["partial"] = True
    # Row sharding counts as applied only if n_gpu > 1 and a pair stack was sharded.
    if _tp.LEVER in (rep.get("levers_planned") or []):
        tp_fell = _tp.fallbacks(rep["levers_planned"])
        # Triangle attention that fell back to PyTorch is still sharded and correct.
        slower = [x for x in tp_fell if x.startswith("tp_triatt ")]
        tp_fell = [x for x in tp_fell if x not in slower]
        applied = set(rep.get("levers_applied") or []) - {_tp.LEVER} - set(modes.TP_KERNEL_LEVERS)
        if _tp.STATS["n_gpu"] > 1 and _tp.STATS["calls"] and not tp_fell:
            applied.add(_tp.LEVER)
            from . import tp_kernels as _tpk

            applied.update(x for x in modes.TP_KERNEL_LEVERS if x in rep["levers_planned"] and _tpk.TRIATT["kernel"])
        else:
            rep["levers_inert"] = (
                sorted(set(rep.get("levers_inert") or []) | {_tp.LEVER}) if not tp_fell else rep.get("levers_inert")
            )
        if slower:
            applied.discard("tp_triatt")
            rep["levers_fallback"] = sorted(
                {*(rep.get("levers_fallback") or []), *("tp_triatt:" + x.partition(": ")[2] for x in slower)}
            )
            rep["partial"] = True
        rep["levers_applied"] = sorted(applied)
        for n in _tp.notes(rep["levers_planned"]):
            if n not in rep["notes"]:
                rep["notes"].append(n)
        if tp_fell:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | {_tp.LEVER})
            rep["partial"] = True
            rep["notes"].extend(x for x in tp_fell if x not in rep["notes"])
    from . import ran as _ran

    facts = dict(facts or rep.get("facts") or {})
    facts.setdefault("n_gpu", _tp.STATS["n_gpu"] if _tp.STATS.get("n_gpu") else 1)
    facts["levers"] = list(rep.get("levers_planned") or [])
    rep["facts"] = facts  # Settings and input sizes that determine which optimizations are expected to run.
    live = [
        x
        for x in (rep.get("levers_applied") or [])
        if x not in (rep.get("levers_inert") or [])
        and x not in (rep.get("levers_declared_off") or [])
        and not any(f == x or f.startswith(x + ":") for f in (rep.get("levers_fallback") or []))
    ]
    rep["lever_counts"] = _ran.census(sorted(set((rep.get("levers_planned") or []) + live)))
    rep["levers_uncounted"] = _ran.uncounted(live)
    inert_bd = _ran.inert_by_design(sorted(set((rep.get("levers_planned") or []) + live)), facts)
    if predicted:
        bucketed = (
            set(rep.get("levers_applied") or [])
            | set(rep.get("levers_inert") or [])
            | set(rep.get("levers_declared_off") or [])
            | {
                lv
                for lv in (rep.get("levers_planned") or [])
                if any(
                    f == lv or f.startswith(lv + ":") or f == f"lever_never_ran:{lv}"
                    for f in (rep.get("levers_fallback") or [])
                )
            }
        )
        # An optimization is inert if it did not run and was not expected to.
        idle = {lv for lv in live if lv in inert_bd and (rep["lever_counts"].get(lv) or 0) == 0}
        idle |= {lv for lv in (rep.get("levers_planned") or []) if lv in inert_bd and lv not in bucketed}
        # On later calls, the checks above can put an inert optimization back in `levers_applied`.
        idle |= {
            lv for lv in (rep.get("levers_applied") or []) if lv in inert_bd and lv in (rep.get("levers_inert") or [])
        }
        if idle:
            rep["levers_applied"] = sorted(set(rep.get("levers_applied") or []) - idle)
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | idle)
            rep.setdefault("levers_inert_reasons", {}).update({lv: inert_bd[lv] for lv in idle})
        nr = _ran.never_ran(live, facts)  # Report optimizations that were expected to run but never did as fallbacks.
        if nr:
            dead = {x.split(":", 1)[1] for x in nr}
            rep["levers_applied"] = sorted(set(rep.get("levers_applied") or []) - dead)
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) - dead)
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | set(nr))
            rep["partial"] = True
    rep["kit_stats"] = _report.kit_stats()
    fe = (rep["kit_stats"] or {}).get("fpf_engines") or {}
    fpf_fell = {
        op: st["fallbacks"] for op, st in (fe.get("stats") or {}).items() if st.get("calls") and not st.get("kernel")
    }
    if fpf_fell:
        lever = next((x for x in (rep.get("levers_planned") or []) if x.startswith("fpf_trimul_")), "fpf_trimul")
        rep["fpf_fallbacks"] = fpf_fell
        if lever in inert_bd:  # Falling back is expected for this run, so mark the optimization inert.
            rep["levers_applied"] = sorted(set(rep.get("levers_applied") or []) - {lever})
            rep["levers_inert"] = sorted(set(rep.get("levers_inert") or []) | {lever})
            rep.setdefault("levers_inert_reasons", {})[lever] = inert_bd[lever]
        else:
            rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | {lever})
            rep["partial"] = True
    if predicted:  # Use the counters to classify any remaining planned optimizations.
        for lv, b in _ran.partition(rep).items():
            if b:  # Already classified.
                continue
            n = rep["lever_counts"].get(lv)
            if n is not None and n > 0:
                rep["levers_applied"] = sorted(set(rep.get("levers_applied") or []) | {lv})
            elif n == 0:
                rep["levers_fallback"] = sorted(set(rep.get("levers_fallback") or []) | {f"lever_never_ran:{lv}"})
                rep["partial"] = True
            else:
                rep["levers_applied"] = sorted(set(rep.get("levers_applied") or []) | {lv})
                rep.setdefault("levers_uncounted", {})[lv] = (
                    (rep.get("levers_uncounted") or {}).get(lv)
                    or "no install record and no readable counter in this process ("
                    f"{'its module is not loaded' if lv in _ran.COUNTERS else 'no counter for this optimization'})"
                )
        rep["lever_buckets"] = _ran.partition(rep)
    # TriMul errors caught by odde_arm_t count as fallbacks.
    arm_t = (_report.kit_stats().get("arm_t") if "odde_arm_t" in sys.modules else None)
    for lv, why in _report.trimul_aside_items(arm_t).items():
        rep.setdefault("levers_asides", {})[lv] = why
    for item in _report.trimul_fallback_items(arm_t):
        kept = [f for f in (rep.get("levers_fallback") or []) if ":trimul_stock(" not in f]
        rep["levers_fallback"] = sorted(set(kept) | {item})
        rep["partial"] = True
    _REPORT = rep
    return dict(rep)


def applied() -> dict:
    return dict(_APPLIED)
