"""Warm up one input shape by fetching weights and filling compilation caches.

In `exact` mode, an upstream design run saves the features and autotune results, then a second run
fills the compilation cache. In `fast` and `big` modes, one short design run fills the
compilation cache.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Callable, Optional

from . import det, driver, inputs, outputs, report, settings, stack
from .modes import resolve

FETCH_RELPATH = os.path.join("tools", "fetch_public_inputs.py")
TAG_A, TAG_B = "warm_A_stock", "warm_B_populate"
TAG_T = "warm_T_{mode}"
WARM_T_STEPS = (3, 3)  # Compiled executables don't depend on step counts, so a short design fills the cache.


class AlreadyWarm(ValueError):
    """Raised by an `exact` warm-up when the shape already has a features file or cache entries.

    Remove the shape's directory to warm it again.
    """


def shape_state(root: str, shape: inputs.Shape) -> dict:
    """Return the state of the shape's features file and cache directory."""
    feats, p1 = inputs.features_path(root, shape), inputs.p1_dir(root, shape)
    entries = sorted(os.listdir(p1)) if os.path.isdir(p1) else []
    return {
        "features": feats,
        "features_present": os.path.isfile(feats),
        "p1_dir": p1,
        "p1_entries": len(entries),
        "autotune_present": stack.p1_state(p1)["autotune_present"],
    }


def stage_weights(shape_dir: str, env: dict, log: Callable[[str], None], timeout: Optional[float]) -> dict:
    """Download the model weights if they are missing."""
    kit = stack.kit_home()
    cmd = [
        sys.executable,
        os.path.join(kit, FETCH_RELPATH),
        "--out",
        os.path.join(shape_dir, "inputs_public"),
        "--weights",
    ]
    lines = []
    from .driver import run_logged

    t0 = time.perf_counter()
    rc, killed = run_logged(
        cmd, lambda s: (lines.append(s), log(s)), timeout=timeout, cwd=os.path.join(kit, "tools"), env=env
    )
    prov = next((l for l in lines if l.startswith("provenance:")), None)
    return {
        "step": "weights",
        "command": cmd,
        "exit_code": rc,
        "timed_out": killed,
        "wall_s": round(time.perf_counter() - t0, 1),
        "provenance": prov,
        "sha256_ok": any("sha256_ok" in l and "true" in l.lower() for l in lines),
    }


def warm(
    mode: str,
    shape: inputs.Shape,
    *,
    seed: int = 0,
    out_dir: Optional[str] = None,
    timeout: Optional[float] = None,
    det_level: int = det.DEFAULT_LEVEL,
    log: Optional[Callable[[str], None]] = None,
    allow_partial: bool = False,
) -> dict:
    """Warm a shape for `mode` and return a result dict.

    An `exact` warm-up must apply all of its optimizations to pass, unless `allow_partial` is set.
    """
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    if mode in stack.MODES and mode != "off" and stack.mode_needs(mode).get("p1_form") == "transparent":
        return warm_transparent(mode, shape, seed=seed, out_dir=out_dir, timeout=timeout, det_level=det_level, log=log)
    if mode not in stack.MODES or not stack.mode_needs(mode)["populate"]:
        raise ValueError(f"warm supports modes exact, fast and big, but not {mode!r}")
    root = stack.cache_root()
    if not root:
        raise stack.ActivationError(f"{stack.ENV_CACHE_ROOT} is not set. Set it to a private directory for the cache.")
    kit = stack.kit_home()
    sdir = inputs.shape_dir(root, shape)
    feats, p1 = inputs.features_path(root, shape), inputs.p1_dir(root, shape)
    st0 = shape_state(root, shape)
    if st0["features_present"] or st0["p1_entries"]:
        raise AlreadyWarm(
            f"the cache for {shape.key} in {root} already has {'saved features' if st0['features_present'] else ''}"
            f"{' and ' if st0['features_present'] and st0['p1_entries'] else ''}"
            f"{str(st0['p1_entries']) + ' compilation cache entries' if st0['p1_entries'] else ''}. "
            f"To redo the warm-up, remove {sdir} first."
        )
    os.makedirs(sdir, exist_ok=True)
    os.makedirs(p1, exist_ok=True)
    out_dir = stack.absolute(out_dir or os.path.join(sdir, "warm"))
    os.makedirs(out_dir, exist_ok=True)
    eff = settings.effective(kit)
    t0 = time.perf_counter()
    steps = []
    res_a = resolve("off")
    argv_a, env_a, notes_a = driver.compose(
        res_a,
        seed=seed,
        out_dir=out_dir,
        tag=TAG_A,
        shape_flags=shape.flags(),
        settings_flags=settings.flags(eff),
        det_level=det_level,
        features_out=feats,
    )
    w = stage_weights(sdir, env_a, log, timeout)
    steps.append(w)
    if w["exit_code"] != 0:
        return {
            "status": "FAIL",
            "reason": f"could not prepare the weights and example inputs (rc={w['exit_code']})",
            "steps": steps,
            "wall_s": round(time.perf_counter() - t0, 1),
            "out_dir": out_dir,
        }
    # Step 1: run upstream once to save the features.
    log(
        report.activation_line(
            dict(
                active=True,
                mode="off",
                route="driver",
                row=res_a.row,
                row_line=res_a.row,
                levers_applied=[],
                levers_unavailable=[],
                p1={},
                upstream=stack.upstream_versions(),
                gpu=stack.gpu_identity(),
            )
        )
    )
    pcc = stack.p1_lever()
    # Keep autotune results out of the cache directory until this run succeeds.
    env_a["XLA_FLAGS"] = pcc.autotune_flag("dump", pcc.autotune_file_of(sdir))
    rc, killed = driver.launch(
        argv_a, env_a, cwd=notes_a["cwd"], timeout=timeout, on_line=lambda s: log(report.relay(s))
    )
    steps.append(
        {"step": "stock featurize (arm A)", "tag": TAG_A, "command": argv_a, "exit_code": rc, "timed_out": killed}
    )
    fs = inputs.features_state(feats)
    if rc != 0 or killed or not fs["present"]:
        return {
            "status": "FAIL",
            "reason": (
                f"the first warm-up design, which saves the features, failed (rc={rc}, timed_out={killed}, features "
                f"present={fs['present']})"
            ),
            "steps": steps,
            "features": fs,
            "wall_s": round(time.perf_counter() - t0, 1),
            "out_dir": out_dir,
        }
    # Step 2: move the autotune results into the cache directory and fill the compilation cache.
    os.replace(pcc.autotune_file_of(sdir), pcc.autotune_file_of(p1))
    # Resolve as `design` does, so that `design` finds these compiled programs.
    res_b = resolve(mode, cache_dir=p1, features=feats, features_sha=fs["sha256"])
    argv_b, env_b, notes_b = driver.compose(
        res_b,
        seed=seed,
        out_dir=out_dir,
        tag=TAG_B,
        shape_flags=shape.flags(),
        settings_flags=settings.flags(eff),
        det_level=det_level,
    )
    log(
        report.activation_line(
            dict(
                active=True,
                mode=mode,
                route="driver",
                row=res_b.row,
                row_line=res_b.row,
                levers_applied=list(res_b.levers),
                levers_unavailable=[],
                p1={"cache_dir": p1, "autotune": "load"},
                upstream=stack.upstream_versions(),
                gpu=stack.gpu_identity(),
            )
        )
    )
    rc, killed = driver.launch(
        argv_b, env_b, cwd=notes_b["cwd"], timeout=timeout, on_line=lambda s: log(report.relay(s))
    )
    steps.append(
        {
            "step": "populate (row B)",
            "tag": TAG_B,
            "command": argv_b,
            "env_exported": notes_b["row_env"],
            "exit_code": rc,
            "timed_out": killed,
        }
    )
    st = stack.p1_state(p1)
    results_b = outputs.read_results(out_dir, TAG_B)
    shown = outputs.classify(results_b)
    ran = rc == 0 and not killed and st["autotune_present"] and results_b is not None
    missing = [k for k in res_b.levers if not shown.get(k)] if ran else []
    act = {
        "active": True,
        "mode": mode,
        "route": "driver",
        "row": res_b.row,
        "levers_applied": list(res_b.levers),
        "levers_fallback": missing,
        "partial": bool(missing),
    }
    code = report.exit_for(rc, not ran, act, allow_partial, what=f"see {outputs.results_path(out_dir, TAG_B)}")
    res = {
        "status": {report.EXIT_OK: "PASS", report.EXIT_NOT_ACTIVE: "NOT ACTIVE"}.get(code, "FAIL"),
        "exit": code,
        "mode": mode,
        "shape": shape.record(),
        "steps": steps,
        "features": fs,
        "p1": st,
        "levers_shown_by_driver": shown,
        "partial": missing,
        "allow_partial": bool(allow_partial),
        "wall_s": round(time.perf_counter() - t0, 1),
        "out_dir": out_dir,
        "shape_dir": sdir,
    }
    if not ran:
        res["reason"] = (
            f"the second warm-up design, which fills the cache, failed (rc={rc}, timed_out={killed}, autotune "
            f"present={st['autotune_present']}, results present={results_b is not None})"
        )
    return res


def warm_transparent(
    mode: str,
    shape: inputs.Shape,
    *,
    seed: int = 0,
    out_dir: Optional[str] = None,
    timeout: Optional[float] = None,
    det_level: int = det.DEFAULT_LEVEL,
    log: Optional[Callable[[str], None]] = None,
) -> dict:
    """Fill the compilation cache for `fast` or `big` with one short design.

    An existing cache is reused and extended.
    """
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    root = stack.cache_root()
    if not root:
        raise stack.ActivationError(
            f"{stack.ENV_CACHE_ROOT} unset. warm needs it for its cache; set it, or give --config."
        )
    kit = stack.kit_home()
    sdir = inputs.shape_dir(root, shape)
    p1 = inputs.p1_dir(root, shape, mode)
    why = stack.transparent_dir_unusable(p1)
    if why:
        raise stack.ActivationError(why)
    out_dir = stack.absolute(out_dir or os.path.join(sdir, f"warm_{mode}"))
    os.makedirs(out_dir, exist_ok=True)
    tag = TAG_T.format(mode=mode)
    eff = settings.effective(kit, steps1=WARM_T_STEPS[0], steps2=WARM_T_STEPS[1])
    t0 = time.perf_counter()
    before = stack.p1_state(p1, "transparent")
    res_t = resolve(mode, cache_dir=p1)
    argv, env, notes = driver.compose(
        res_t,
        seed=seed,
        out_dir=out_dir,
        tag=tag,
        shape_flags=shape.flags(),
        settings_flags=settings.flags(eff),
        det_level=det_level,
    )
    w = stage_weights(sdir, env, log, timeout)
    steps = [w]
    if w["exit_code"] != 0:
        return {
            "status": "FAIL",
            "exit": report.EXIT_FAIL,
            "mode": mode,
            "shape": shape.record(),
            "reason": f"could not prepare the weights and example inputs (rc={w['exit_code']})",
            "steps": steps,
            "p1": before,
            "wall_s": round(time.perf_counter() - t0, 1),
            "out_dir": out_dir,
            "shape_dir": sdir,
        }
    log(
        report.activation_line(
            dict(
                active=True,
                mode=mode,
                route="driver",
                row=res_t.row,
                row_line=res_t.row + f"[{','.join(res_t.levers)}]",
                levers_applied=list(res_t.levers),
                levers_unavailable=[],
                p1=before,
                upstream=stack.upstream_versions(),
                gpu=stack.gpu_identity(),
                notes=[f"a short {mode} design, to fill {p1}"],
            )
        )
    )
    rc, killed = driver.launch(argv, env, cwd=notes["cwd"], timeout=timeout, on_line=lambda s: log(report.relay(s)))
    steps.append(
        {
            "step": f"warm-up design (row {res_t.row})",
            "tag": tag,
            "command": argv,
            "env_exported": notes["row_env"],
            "exit_code": rc,
            "timed_out": killed,
        }
    )
    after = stack.p1_state(p1, "transparent")
    results_t = outputs.read_results(out_dir, tag)
    ran = rc == 0 and not killed and results_t is not None and after["n_cache_entries"] > 0
    res = {
        "status": "PASS" if ran else "FAIL",
        "exit": report.EXIT_OK if ran else report.EXIT_FAIL,
        "mode": mode,
        "shape": shape.record(),
        "steps": steps,
        "features": None,
        "p1": dict(after, entries_before=before["n_cache_entries"]),
        "levers_shown_by_driver": outputs.classify(results_t) if results_t else {},
        "partial": [],
        "allow_partial": False,
        "wall_s": round(time.perf_counter() - t0, 1),
        "out_dir": out_dir,
        "shape_dir": sdir,
    }
    if not ran:
        res["reason"] = (
            f"warm-up design failed (rc={rc}, timed_out={killed}, results present={results_t is not None}, cache "
            f"entries={after['n_cache_entries']})"
        )
    return res


def summary_line(res: dict) -> str:
    st, fs = res.get("p1") or {}, res.get("features") or {}
    feats = (
        ("present" if fs.get("present") else "absent")
        if res.get("features") is not None or st.get("form") != "transparent"
        else "n/a"
    )
    auto = "off" if st.get("form") == "transparent" else ("present" if st.get("autotune_present") else "absent")
    return (
        f"{report.PREFIX} WARM {res.get('status')} mode={res.get('mode')} shape={(res.get('shape') or {}).get('key')} "
        f"features={feats} autotune={auto} cache_entries={st.get('n_cache_entries')}"
        + (f" entries_before={st['entries_before']}" if "entries_before" in st else "")
        + f" wall={res.get('wall_s')}s"
        + report.partial_field(
            {
                "partial": bool(res.get("partial")),
                "levers_fallback": res.get("partial"),
                "allow_partial": res.get("allow_partial"),
            }
        )
        + f" out={res.get('out_dir')}"
        + (f" reason={res['reason']}" if res.get("reason") else "")
    )
