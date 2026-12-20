"""Run, check or warm up ESM cookbook binder design with the ef2inv optimization kit.

Usage:
    python -m ef2inv_opt design --mode off|exact|fast|big --target-name NAME --seed S --out DIR
    python -m ef2inv_opt check [--mode M] [--json]
    python -m ef2inv_opt warm --mode M --target-name NAME --binder-len L --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import warnings
from typing import List

from . import (
    attention as AT,
    det as D,
    fastkit as FK,
    launch as L,
    manifest as M,
    modes as MD,
    outputs as O,
    patches as PT,
    settings as S,
    report as R,
    hardware as HW,
    upstream_fix as UF,
)


UPSTREAM_FIX_FLAG = "--upstream-fix"  # Must match upstream_fix.FLAG.
UPSTREAM_FIX_HELP = (
    "comma-separated fixes from upstream_issues/ to apply, or 'none' (default: EF2INV-0003 in fast and big, "
    "and none in exact and off)"
)


def core_gate() -> dict:
    """Check that the installed opt_core meets the minimum version in pyproject.toml.

    Exits with code 3 if it does not.
    """
    from ._core_gate import gate

    return gate(__file__, tag="ef2inv_opt")


def _model_opt() -> str:
    from opt_core.home import tree_home

    return tree_home(__file__)


def _cookbook_stock() -> str:
    p = os.environ.get("EF2INV_COOKBOOK_STOCK")
    if p:
        return p
    try:
        import esm

        return os.path.abspath(
            os.path.join(os.path.dirname(esm.__file__), "..", "cookbook", "tutorials", "binder_design.py")
        )
    except Exception:
        return ""


def _pins(model_opt: str) -> dict:
    return json.load(open(os.path.join(model_opt, "stock", "PINS.json")))


def require_fast_env() -> bool:
    """Return whether to warn when the expected fast kernels are not in use."""
    return os.environ.get(AT.REQUIRE_VAR, "0").strip() == "1"


def _mode_from(args_mode):
    env_mode = os.environ.get(MD.ENV_MODE)
    if args_mode and env_mode and args_mode != env_mode:
        print(f"ef2inv-opt: --mode {args_mode} disagrees with {MD.ENV_MODE}={env_mode}", file=sys.stderr)
        raise SystemExit(2)
    return MD.resolve(args_mode)


def jit_cache_report(environ, key, problems: list) -> dict:
    """Report JIT cache settings and note inconsistencies."""
    st = MD.jit_cache_state(environ)
    rep = {
        "key": key,
        "switch": st["switch"],
        "shared_root": st["shared_root"],
        "form": st["form"],
        "dirs": st["dirs"],
        "notes": [],
    }
    if st["switch"] is not None:
        try:
            named = MD.jit_cache_form(st["switch"])
            if st["form"] != "unset" and named != st["form"]:
                rep["notes"].append(
                    f"{MD.JIT_CACHE_VAR}={st['switch']}, but the cache directories are {st['form']} ({st['dirs']})"
                )
        except ValueError as e:
            problems.append(str(e))
    if st["form"] == "shared":
        for var, d in st["dirs"].items():
            if key and f"/{key}/" not in d.rstrip("/") + "/":
                rep["notes"].append(f"{var}={d} does not contain this environment's cache key ({key})")
    return rep


class _Unset:
    def __repr__(self):
        return "UNSET"


UNSET = _Unset()  # Default for --chunk-size and --kernel-backend, since None is a valid value.


def effective_switches(mode, chunk_size=UNSET, kernel_backend=UNSET):
    """Return the chunk size and kernel backend for a run, and the user's overrides.

    In mode `exact`, the defaults are chunk size None and the cuequivariance backend, and a flag
    with another value applies to every model. With another backend, that mode skips the
    cuEquivariance tile table optimization and logs a note.

    Returns:
        (effective, user), where `user` holds only flags that differ from the mode's value.
    """
    eff = {"chunk_size": mode.chunk_size, "kernel_backend": mode.kernel_backend}
    given = {k: v for k, v in (("chunk_size", chunk_size), ("kernel_backend", kernel_backend)) if v is not UNSET}
    for key, val in given.items():
        eff[key] = val
    user = S.user_switches(mode, **given)  # In mode `off`, flags are not counted as overrides.
    return eff, user


def switch_notes(mode, user: dict) -> List[str]:
    """Return NOTE lines for user overrides of chunk size and kernel backend."""
    lines = []
    if "kernel_backend" in user:
        lines.append(R.note_line(*S.kernel_backend_note(user["kernel_backend"])))
    if mode.name == "exact":
        lines += [R.note_line(*S.exact_switch_note(k, user[k])) for k in ("chunk_size", "kernel_backend") if k in user]
    return lines


def hardware_facts(pins: dict, probe=None) -> dict:
    """Compare the GPU with the expected one and log a note if it differs."""
    hw = HW.gate(pins, probe)
    line = HW.note(hw)
    if line:
        R.log(line)
        hw["note"] = line
    return hw


# Cache of weight file checksums.
WEIGHTS_CACHE = os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
    "ef2inv_opt",
    "weights_sha256.json",
)


def _check_facts(
    mode, model_opt, pins=None, cb=None, require_gpu=False, weights=True, cache=None, jit_environ=None, alias=None
) -> dict:
    """Return a report on version pins, the cookbook, GPU and libraries for a mode."""
    rep = {
        "mode": mode.name,
        "alias": alias,
        "kit_switch": mode.kit_switch,
        "levers": mode.levers,
        "numerics_class": mode.numerics_class,
        "model_opt": model_opt,
        "kit_switch_var": MD.KIT_SWITCH,
    }
    rep["opt_core"] = dict(CORE_FACTS) if CORE_FACTS else core_gate()
    cp = subprocess.run(
        [sys.executable, L.isolation_flag(), os.path.join(model_opt, "stock", "check_pins.py"), "--json"]
        + ([] if weights else ["--no-weights"])
        + (["--weights-cache", cache] if (weights and cache) else []),
        capture_output=True,
        text=True,
    )
    try:
        rep["pins"] = json.loads(cp.stdout)
    except Exception:
        rep["pins"] = {"ok": False, "stdout": cp.stdout[-500:], "stderr": cp.stderr[-500:]}
    rep["esm"] = (
        (
            f"{rep['pins'].get('facts', {}).get('esm_version', '?')}@"
            f"{(pins or {}).get('upstream', {}).get('commit', '?')[:8]}"
        )
        if isinstance(rep["pins"], dict)
        else "?"
    )
    cb = cb if cb is not None else _cookbook_stock()
    rep["cookbook_stock"] = {"path": cb, "present": bool(cb and os.path.isfile(cb))}
    kp = MD.kit_paths(model_opt)
    rep["kit_presence"] = MD.kit_presence(model_opt)
    try:
        import torch

        rep["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        rep["torch"] = torch.__version__
        rep["stack"] = {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": sys.version.split()[0],
            "jit_cache_key": MD.jit_cache_key() if torch.cuda.is_available() else None,
        }
    except Exception as e:
        rep["device"] = None
        rep["torch"] = "?"
        rep["stack"] = {"error": str(e)[:200]}
    rep["attention"] = AT.read()
    warnings.simplefilter("ignore", ResourceWarning)  # Restore Python's default, which an imported library changes.
    rep["attention"]["require_fast_env"] = require_fast_env()
    rep["upstream_fixes"] = sorted(UF.available(model_opt))
    problems = []
    rep["attention"]["fast_env_report_only"] = []
    if rep["attention"]["require_fast_env"]:
        sentences = AT.require_problems(rep["attention"], rope_pin=None)
        line = AT.guard_ruling(sentences, mode.name)
        if line:
            rep["attention"]["fast_env_report_only"] = sentences
            rep["attention"]["fast_env_line"] = line
    if not rep["pins"].get("ok"):
        problems.append("pins")
    if not rep["cookbook_stock"]["present"]:
        problems.append('the original script, binder_design.py, was not found')
    if mode.is_kit and not rep["kit_presence"]["root_present"]:
        problems.append(f"design kit not found: {rep['kit_presence']['root']}")
    elif mode.is_kit and not rep["kit_presence"]["entry_present"]:
        problems.append(f"design kit incomplete: {rep['kit_presence']['entry']} missing")
    if require_gpu and not rep["device"]:
        problems.append("no CUDA device")
    key = (rep.get("stack") or {}).get("jit_cache_key")
    rep["jit_cache"] = jit_cache_report(os.environ if jit_environ is None else jit_environ, key, problems)
    rep["jit_cache"]["judged"] = "process" if jit_environ is None else "arm"
    if require_gpu:
        rep["hardware"] = hardware_facts(pins or {})
    pfacts = rep["pins"].get("facts") or {}
    rep["weights"] = {
        "hf_home": pfacts.get("hf_home"),
        "checked": ("sha256 per file" + (" (digest memo)" if cache else "")) if weights else "presence and size",
        "gate": 'other revisions and changed files are reported as NOT PINNED and still run. Missing files are refused',
        "snapshots": {
            repo: {
                "snapshot_commit": w.get("snapshot_commit"),
                "status": (pfacts.get("weights") or {}).get(repo),
                "word": ((pfacts.get("weights_census") or {}).get(repo) or {}).get("word"),
                "sha256": ((pfacts.get("weights_census") or {}).get(repo) or {}).get("sha256"),
            }
            for repo, w in ((pins or {}).get("weights") or {}).items()
        },
        "lines": list(pfacts.get("weights_lines") or []),
    }
    rep["stack_lines"] = list(pfacts.get("stack_lines") or [])
    rep["weights"]["word"] = (
        "unpinned"
        if any(v["word"] == "unpinned" for v in rep["weights"]["snapshots"].values())
        else "missing"
        if any(v["word"] in ("missing", None) for v in rep["weights"]["snapshots"].values())
        else "pinned"
    )
    rep["ok"] = not problems
    rep["problems"] = problems
    return rep


def cmd_check(a) -> int:
    model_opt = _model_opt()
    try:
        mode = _mode_from(a.mode)
    except ValueError as e:
        print(f"REFUSED {e}")
        return 3
    # Copy the environment before importing torch, which may set TORCHINDUCTOR_CACHE_DIR.
    rep = _check_facts(
        mode, model_opt, _pins(model_opt), require_gpu=False, jit_environ=dict(os.environ), alias=MD.alias_word(a.mode)
    )
    rep["jit_cache"]["judged"] = "process"
    if rep["device"] and (more := AT.gpu_problems()):
        rep["problems"] += more
        rep["ok"] = False
    if a.json:
        print(json.dumps(rep, indent=1))
    else:
        for line in rep["stack_lines"] + rep["weights"]["lines"]:
            if "NOT PINNED" in line:
                print(line)
        for note in rep["jit_cache"].get("notes", []):
            print(R.note_line(f"JIT cache {note}", 'using the directories as given'))
        if rep["attention"].get("fast_env_line"):
            print(rep["attention"]["fast_env_line"])
        print(
            ("ACTIVE " if rep["ok"] else "REFUSED ")
            + f"{mode.name}{R.alias_token(rep.get('alias'))} switch={mode.kit_switch} class={mode.numerics_class!r} "
            f"device={rep['device']} cache={rep['jit_cache']['form']} weights={rep['weights']['word']} "
            f"flash_attn={rep['attention'].get('flash_attn_version') or 'none'} "
            f"transformer_engine={rep['attention'].get('transformer_engine_version') or 'none'} "
            f"{AT.words(rep['attention'])} require_fast_env={int(rep['attention']['require_fast_env'])} "
            f"problems={rep['problems']}"
        )
    return 0 if rep["ok"] else 3


NO_COMPILE_HELP = (
    "has no effect, since the kit adds no torch.compile calls and the original script's stay on in every mode"
)
NO_COMPILE_FLAG = "--no-compile"


def compile_optout(a, word: str):
    """Handle --no-compile, which is accepted but changes nothing.

    This kit adds no torch.compile, and the flag does not disable upstream's.
    """
    names = [w.strip() for w in (word or "").split(",") if w.strip()]
    asked = bool(getattr(a, "no_compile", False)) or FK.COMPILE_LEVER in names
    if asked:
        R.log(
            R.note_line(
                f"{NO_COMPILE_FLAG} ({FK.LEVERS_OFF_VAR}={FK.COMPILE_LEVER}): compile={FK.compile_word(True)}",
                "this has no effect, since the kit adds no torch.compile calls and the original "
                "script's stay on in every mode",
            )
        )
    return asked, ",".join(n for n in names if n != FK.COMPILE_LEVER)


def launch_context(a, det: int):
    """Run the checks and build the environment for a design subprocess.

    Returns `(ctx, rc)`. A nonzero rc means the error was already logged.
    """
    base, jit_notes = L.launch_base()  # Must run first: importing torch may set TORCHINDUCTOR_CACHE_DIR in os.environ.
    model_opt = _model_opt()
    try:
        mode = _mode_from(a.mode)
    except ValueError as e:
        R.log(R.not_active_line(f"REFUSED {e}"))
        return None, 3
    for what, consequence in jit_notes:
        R.log(R.note_line(what, consequence))
    ablated: List[str] = []
    no_compile, word = compile_optout(a, base.get(FK.LEVERS_OFF_VAR) or "")
    if FK.LEVERS_OFF_VAR in base and word != (base.get(FK.LEVERS_OFF_VAR) or "").strip():
        base[FK.LEVERS_OFF_VAR] = word  # Remove `compile`, since this kit adds no torch.compile to disable.
        if not word:
            del base[FK.LEVERS_OFF_VAR]
    if word and not mode.is_kit:
        R.log(R.note_line(f'{FK.LEVERS_OFF_VAR}={word} is ignored', "--mode off doesn't use these optimizations"))
    elif word:
        try:
            res = FK.resolve_levers_off(word, mode)
        except FK.LeversOffError as e:
            R.log(R.not_active_line(f"REFUSED {e}"))
            return None, 3
        ablated = res["off"]
        R.log(
            R.note_line(
                f"{FK.LEVERS_OFF_VAR}={word}: turned off {','.join(ablated)}"
                + (f" ({', '.join(f'{k} needs {v}' for k, v in res['chained'].items())})" if res["chained"] else ""),
                f'this is not a standard --mode {mode.name} run',
            )
        )
    pins = _pins(model_opt)
    cb = _cookbook_stock()
    if not (cb and os.path.isfile(cb)):
        R.log(
            R.not_active_line(
                f"the original script, binder_design.py, was not found ({cb!r}). Install esm (see README.md), or set "
                "EF2INV_COOKBOOK_STOCK to the script's path"
            )
        )
        return None, 3
    try:
        cache = L.det_cache(base, det)  # With --det >= 1, default to a private JIT cache.
    except ValueError as e:
        R.log(R.not_active_line(str(e)))
        return None, 3
    env = L.arm_env(mode, pins["stock_environment"]["must_be_absent_prefixes"], base=base, det=det)
    facts = _check_facts(
        mode,
        model_opt,
        pins,
        cb,
        require_gpu=True,
        weights=True,
        cache=WEIGHTS_CACHE,
        jit_environ=L.arm_jit_view(base, env),
        alias=MD.alias_word(a.mode),
    )
    if facts["problems"]:
        R.log(R.not_active_line("; ".join(facts["problems"])))
        return None, 3
    for line in facts.get("stack_lines", []) + (facts.get("weights") or {}).get("lines", []):
        if "NOT PINNED" in line:
            R.log(line)  # A NOT PINNED line is only a warning and does not stop the run.
    for note in (facts.get("jit_cache") or {}).get("notes", []):
        R.log(R.note_line(f"JIT cache {note}", 'using the directories as given'))
    facts["cache"] = R.cache_word(cache["form"], cache["explicit"])
    facts["ablated"] = ablated
    facts["compile"] = FK.compile_word(no_compile)
    if det >= 1 and cache["form"] != "per-box":
        R.log(
            f"DEVIATION --det {det} is using a {cache['form']} compile cache because {MD.JIT_CACHE_VAR} is set. "
            "Kernel choices made on other machines can affect this run"
        )
    jc = facts.get("jit_cache") or {}
    R.log(
        f"JIT det={det} cache={facts['cache']} judged={jc.get('judged')} form={jc.get('form')} key={jc.get('key')} "
        + " ".join(f"{v}={env.get(v) or 'unset'}" for v in MD.JIT_DIR_VARS)
        + f" base="
        + ",".join(f"{v}={base.get(v) or 'unset'}" for v in MD.JIT_DIR_VARS)
        + L.env_words(env, det)
    )
    switches, user = effective_switches(mode, getattr(a, "chunk_size", UNSET), getattr(a, "kernel_backend", UNSET))
    return {
        "model_opt": model_opt,
        "mode": mode,
        "pins": pins,
        "cookbook_stock": cb,
        "facts": facts,
        "cache": cache,
        "switches": switches,
        "user_overrides": user,
        "env": env,
        "base": base,
        "jit_notes": jit_notes,
    }, 0


def stock_knobs(a) -> dict:
    """Return the cookbook's pass-through design options as keyword arguments."""
    return {
        "batch_size": getattr(a, "batch_size", 1) if getattr(a, "batch_size", None) is not None else 1,
        "is_antibody": getattr(a, "is_antibody", None),
        "epitope_contact_distance": getattr(a, "epitope_contact_distance", 12.0)
        if getattr(a, "epitope_contact_distance", None) is not None
        else 12.0,
        "binder_sequence": getattr(a, "binder_sequence", None),
        "use_scaling_critics": int(getattr(a, "use_scaling_critics", 0) or 0),
    }


def target_len_word(a):
    """Return the target length for the RUN log line, or `built-in` if no sequence is given."""
    seq = getattr(a, "target_sequence", None)
    return len(seq) if seq else "built-in"


def resolve_upstream_fix(a, model_opt: str, verb: str) -> List[str]:
    """Resolve --upstream-fix IDs, raising ValueError for unknown or rejected ones."""
    word = getattr(a, "upstream_fix", None)
    if not UF.parse(word):
        return []
    ids = UF.requested(word, {})
    return [fid for fid, _ in UF.resolve(ids, model_opt, run={"verb": verb, "mode": getattr(a, "mode", None)})] or [
        UF.NONE
    ]


def design_as_off(a, mode, cause: str) -> int:
    """Warn and fall back to mode `off`, keeping the upstream fixes `mode` would apply."""
    memory = ", may need more GPU memory," if mode.name == "big" else ""
    warning = (
        f"WARNING: using the original code (--mode off) instead of {mode.name} mode. Cause: {cause.rstrip('.')}. This "
        f"run is slower{memory} and may give a different design."
    )
    fixes = UF.parse(getattr(a, "upstream_fix", None)) or UF.DEFAULT_ON.get(mode.kit_switch, ())
    if kept := [fix for fix in fixes if fix.lower() != UF.NONE]:
        warning += f" It keeps --upstream-fix {','.join(kept)}."
    R.log(warning)
    os.environ.pop(MD.ENV_MODE, None)
    args = {**vars(a), "mode": "off", "upstream_fix": ",".join(fixes), "warning": warning}
    # Keep the `exact` chunk size and kernel backend unless `cause` mentions cuEquivariance or Triton.
    if mode.name == "exact" and not any(library in cause.lower() for library in ("cueq", "triton")):
        switches = effective_switches(mode, args.get("chunk_size", UNSET), args.get("kernel_backend", UNSET))[0]
        if {**args, **switches} != args:
            args.update(switches, without_switches=argparse.Namespace(**args))
    return cmd_design(argparse.Namespace(**args))


def cmd_design(a) -> int:
    knobs = stock_knobs(a)
    mode = _mode_from(a.mode)
    if problem := S.batch_size_problem(mode, knobs["batch_size"]):
        return design_as_off(a, mode, problem)
    try:
        S.for_run(a.binder_len, binder_name=getattr(a, "binder_name", None), **knobs)
    except ValueError as e:
        print(f"REFUSED {e}", file=sys.stderr)
        return 3
    try:
        fix_ids = resolve_upstream_fix(a, _model_opt(), "design")
    except (UF.UnknownUpstreamFix, UF.UpstreamFixRefused) as e:
        print(f"run.sh design: {e}", file=sys.stderr)
        return 2
    ctx, rc = launch_context(a, a.det)
    if rc:
        return rc
    model_opt, mode, pins, cb, facts, switches, user = (
        ctx[k] for k in ("model_opt", "mode", "pins", "cookbook_stock", "facts", "switches", "user_overrides")
    )
    os.makedirs(a.out, exist_ok=True)
    if problem := O.claim(a.out):
        print(f"run.sh design: {problem}", file=sys.stderr)
        return 2
    if os.path.exists(os.path.join(a.out, "design.fasta")):
        R.log(f"NOTE moved the previous design in {a.out} to {O.set_aside(a.out)}")
    R.log(R.active_line(mode, facts))
    R.log(
        R.run_line(
            mode.name,
            a.target_name,
            target_len_word(a),
            S.binder_word(a.binder_len, getattr(a, "binder_name", None), knobs["binder_sequence"]),
            None,
            a.seed,
            S.SHIPPED_CONSTANTS["STEPS"],
        )
    )
    for line in switch_notes(mode, user):
        R.log(line)
    argv = L.argv_for(
        mode,
        model_opt,
        cookbook_stock=cb,
        target_name=a.target_name,
        target_sequence=getattr(a, "target_sequence", None),
        binder_len=a.binder_len,
        seed=a.seed,
        out=os.path.abspath(a.out),
        target_hotspot_ids=getattr(a, "target_hotspot_ids", None),
        det=a.det,
        binder_name=getattr(a, "binder_name", None),
        chunk_size=switches["chunk_size"],
        kernel_backend=switches["kernel_backend"],
        require_fast_env=int(require_fast_env()),
        upstream_fix=fix_ids,
        **knobs,
    )
    env = ctx["env"]
    lp = os.path.join(a.out, "run.log")
    if os.path.exists(lp):
        os.remove(lp)
    res = L.run(argv, env, os.path.join(a.out, "launch.log"))
    if res["exit_code"] and os.path.isfile(path := os.path.join(a.out, "launch.log")):
        with open(path, errors="replace") as f:
            log = f.read().rpartition("[ef2inv-opt launch]")[2]
        if mode.is_kit and res["exit_code"] == S.CANNOT_START:
            return design_as_off(a, mode, log.rpartition("NOT ACTIVE: ")[2].partition("\n")[0])
        crashed = -res["exit_code"] in (signal.SIGABRT, signal.SIGSEGV)
        if mode.is_kit and crashed and not os.path.exists(os.path.join(a.out, "design.fasta")):
            return design_as_off(a, mode, f"the design crashed ({signal.strsignal(-res['exit_code'])})")
        if hasattr(a, "without_switches") and ("OUT OF MEMORY" in log or "NOT ACTIVE: " in log):
            R.log("WARNING: that failed with exact mode's chunk size and kernel backend too. Trying the defaults.")
            return cmd_design(a.without_switches)
    if warning := getattr(a, "warning", None):
        res["warning"] = warning
        R.log(warning)
    stack_key = (facts.get("stack") or {}).get("jit_cache_key")
    man = M.write(
        a.out,
        mode,
        model_opt,
        pins,
        cb,
        res,
        stack_key,
        allow_partial=a.allow_partial,
        facts=facts,
        switches=switches,
        user_overrides=user,
    )
    rc = res["exit_code"]
    if rc == 0 and man["missing_outputs"]:
        rc = 1
    if rc == 3 and a.allow_partial and not man["missing_outputs"]:
        print(f"[ef2inv-opt] --allow-partial is ignoring these problems: {man['refusals']}", file=sys.stderr)
        rc = 0
    R.log(R.exit_line(rc, mode, man["evidence"], a.out, facts["cache"]))
    return rc


def cmd_warm(a) -> int:
    model_opt = _model_opt()
    try:
        mode = _mode_from(a.mode)
    except ValueError as e:
        print(f"REFUSED {e}", file=sys.stderr)
        return 3
    pins = _pins(model_opt)
    cb = _cookbook_stock()
    try:
        fix_ids = resolve_upstream_fix(a, model_opt, "warm")
    except (UF.UnknownUpstreamFix, UF.UpstreamFixRefused) as e:
        print(f"run.sh warm: {e}", file=sys.stderr)
        return 2
    hardware_facts(pins)
    os.makedirs(a.out, exist_ok=True)
    switches, user = effective_switches(mode, getattr(a, "chunk_size", UNSET), getattr(a, "kernel_backend", UNSET))
    for line in switch_notes(mode, user):
        R.log(line)
    argv = L.argv_for(
        mode,
        model_opt,
        cookbook_stock=cb,
        target_name=a.target_name,
        target_sequence=getattr(a, "target_sequence", None),
        binder_len=a.binder_len,
        seed=0,
        out=os.path.abspath(a.out),
        chunk_size=switches["chunk_size"],
        kernel_backend=switches["kernel_backend"],
        require_fast_env=int(require_fast_env()),
        upstream_fix=fix_ids,
    ) + ["--warm-only"]
    _asked, word = compile_optout(a, os.environ.get(FK.LEVERS_OFF_VAR) or "")
    env = L.arm_env(mode, pins["stock_environment"]["must_be_absent_prefixes"])
    if FK.LEVERS_OFF_VAR in env:
        env[FK.LEVERS_OFF_VAR] = word
        if not word:
            del env[FK.LEVERS_OFF_VAR]
    res = L.run(argv, env, os.path.join(a.out, "launch.log"))
    wr = os.path.join(a.out, "warm_result.json")
    w = json.load(open(wr)) if os.path.isfile(wr) else {}
    w["exit_code"] = res["exit_code"]
    json.dump(w, open(wr, "w"), indent=1)
    print(
        f"WARM {'PASS' if res['exit_code'] == 0 else 'FAIL'} mode={mode.name} import_s={w.get('import_s')} "
        f"load_s={w.get('load_s')} first_folds_s={w.get('first_folds_s')} "
        f"first_steps_s={w.get('first_steps_s')} exit={res['exit_code']}"
    )
    return res["exit_code"]


CORE_FACTS: dict = {}


def main(argv=None) -> int:
    CORE_FACTS.update(core_gate())  # Check the opt_core pin before anything else runs.
    ap = argparse.ArgumentParser(prog="ef2inv-opt", description="Optimized ESMFold2 binder design.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("design")
    d.add_argument("--mode")
    d.add_argument(
        "--target-name",
        required=True,
        help='a preset target (e.g. pd-l1), or a name for the target given with --target-sequence',
    )
    d.add_argument(
        "--target-sequence",
        default=None,
        help="the target's amino acid sequence. Required unless --target-name is a preset, in which case leave it out",
    )
    d.add_argument(
        "--binder-len", type=int, default=None, help='binder length in residues (default: set by --binder-name)'
    )
    d.add_argument(
        "--binder-name",
        default=None,
        help=(
            f'a preset binder, whose length depends on the seed (default: {S.STOCK_BINDER_NAME}, with 60-200 residues)'
        ),
    )
    d.add_argument("--seed", type=int, required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--target-hotspot-ids", nargs="+", default=None, action="extend", metavar="ID", help='target residues to bind, each as its letter and position, e.g. --target-hotspot-ids Y39 M98 (default: none)')
    d.add_argument("--det", type=int, default=0)
    d.add_argument("--allow-partial", action="store_true")
    d.add_argument(
        "--chunk-size",
        default=UNSET,
        type=S.as_argparse_type(S.parse_chunk_size),
        help=(
            "chunk size for every ESMFold2 model: a positive integer, or 'none' for no chunking "
            "(default: set by the mode)"
        ),
    )
    d.add_argument("--batch-size", type=int, default=1, help='number of trajectories to run (default: 1; more than 1 runs as --mode off). design.fasta and design.pdb contain the first, and critics.json and trajectory.jsonl contain all of them')
    d.add_argument(
        "--is-antibody",
        type=int,
        default=None,
        choices=(0, 1),
        help='whether the binder is an antibody (default: taken from the preset, or detected from --binder-sequence)',
    )
    d.add_argument(
        "--epitope-contact-distance",
        type=float,
        default=12.0,
        help='distance in angstroms within which the binder should contact each hotspot (default: 12.0)',
    )
    d.add_argument("--binder-sequence", default=None, help='starting binder sequence, with # at each position to design. If --binder-len is also given, the lengths must match')
    d.add_argument("--use-scaling-critics", type=int, default=0, choices=(0, 1), help="1 also scores the design with the 15 scaling critics, as the original script does by default. Their weights aren't downloaded by install, so add them to HF_HOME first (default: 0)")
    d.add_argument(
        "--kernel-backend",
        default=UNSET,
        type=S.as_argparse_type(S.parse_kernel_backend),
        help='kernel backend for every ESMFold2 model: fused, cuequivariance or None (default: set by the mode)',
    )
    d.add_argument(UPSTREAM_FIX_FLAG, dest="upstream_fix", default=None, metavar="ID[,ID...]", help=UPSTREAM_FIX_HELP)
    d.add_argument(NO_COMPILE_FLAG, dest="no_compile", action="store_true", help=NO_COMPILE_HELP)
    d.set_defaults(fn=cmd_design)
    c = sub.add_parser("check")
    c.add_argument("--mode")
    c.add_argument("--json", action="store_true")
    c.set_defaults(fn=cmd_check)
    w = sub.add_parser("warm")
    w.add_argument("--mode")
    w.add_argument(
        "--target-name",
        required=True,
        help='a preset target (e.g. pd-l1), or a name for the target given with --target-sequence',
    )
    w.add_argument(
        "--target-sequence",
        default=None,
        help="the target's amino acid sequence. Required unless --target-name is a preset, in which case leave it out",
    )
    w.add_argument("--binder-len", type=int, required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--chunk-size", default=UNSET, type=S.as_argparse_type(S.parse_chunk_size))
    w.add_argument("--kernel-backend", default=UNSET, type=S.as_argparse_type(S.parse_kernel_backend))
    w.add_argument(UPSTREAM_FIX_FLAG, dest="upstream_fix", default=None, metavar="ID[,ID...]", help=UPSTREAM_FIX_HELP)
    w.add_argument(NO_COMPILE_FLAG, dest="no_compile", action="store_true", help=NO_COMPILE_HELP)
    w.set_defaults(fn=cmd_warm)
    a = ap.parse_args(argv)
    R.QUIET = a.fn is not cmd_check and os.environ.get("MODEL_OPT_VERBOSE") != "1"
    try:
        return a.fn(a)
    finally:
        R.QUIET = False


if __name__ == "__main__":
    sys.exit(main())
