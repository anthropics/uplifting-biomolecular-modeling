"""Run upstream's `complexa generate` with optimizations and check that they activated.

Fail unless the autoload hook is installed in upstream's interpreter, since the run would otherwise
be unoptimized.
"""

from __future__ import annotations

import glob
import json
import os
import time
from typing import Optional, Sequence

from . import levers as _levers, modes, report as _report, settings as _settings, stack, stock_design as _sd

RECORDS_DIR = "kit_records"


def read_records(records_dir: str, mode: str, lever_set: Sequence[str]) -> dict:
    """Summarize the activation records written by the generation processes."""
    recs = []
    for p in sorted(glob.glob(os.path.join(glob.escape(records_dir), "kit_*.json"))):
        try:
            with open(p, encoding="utf-8") as fh:
                recs.append(json.load(fh))
        except (OSError, ValueError):
            recs.append({"path": p, "unreadable": True, "final": False})
    final = [r for r in recs if r.get("final")]
    # Ignore jobs with no designs to make, as can happen with `gen_njobs`.
    working = [r for r in final if r.get("predict_steps")] or final
    on, gated, skipped, gates = [], [], [], {}
    for n in lever_set:
        entries = [((r.get("levers") or {}).get(n) or {}) for r in working]
        if final and all(e.get("state") == "on" for e in entries):
            on.append(n)
        elif (
            final
            and (g := _levers.gate_of(n, entries[0].get("counters") or {}))
            and all(
                e.get("state") == "on" or (e.get("state") == "skipped" and e.get("reason") == g.reason) for e in entries
            )
        ):
            gated.append(n)
            gates[n] = {
                "reason": g.reason,
                g.counter: sum(int((e.get("counters") or {}).get(g.counter) or 0) for e in entries),
            }
        else:
            skipped.append(n)
    wrong_mode = [r.get("pid") for r in final if r.get("mode") != mode]
    if not final:
        partial = ["no_activation_record"]
    else:
        partial = (
            list(skipped)
            + (["record_of_another_mode"] if wrong_mode else [])
            + (["record_not_final"] if len(final) != len(recs) else [])
        )
    state = "absent" if not final else ("partial" if partial else ("gated" if gated else "complete"))
    peak = max((r.get("peak_alloc_gib") or 0.0 for r in final), default=None)
    return {
        "processes": len(recs),
        "final": len(final),
        "mode": mode,
        "state": state,
        "levers_on": on,
        "levers_gated": gated,
        "levers_skipped": skipped if final else list(lever_set),
        "gates": gates,
        "wrong_mode_pids": wrong_mode,
        "predict_steps": sum(int(r.get("predict_steps") or 0) for r in final),
        "forwards": sum(int(r.get("forwards") or 0) for r in final),
        "rewards_failed": sum(int(r.get("rewards_failed") or 0) for r in final),
        "peak_alloc_gib": peak,
        "records": [
            os.path.relpath(p, os.path.dirname(records_dir))
            for p in sorted(glob.glob(os.path.join(glob.escape(records_dir), "kit_*.json")))
        ],
        "why_unused": {n: e["why"] for r in final for n, e in (r.get("levers") or {}).items() if "why" in e},
        "partial": partial,
    }


def run(*, mode: str, out_dir: str, input_path: Optional[str] = None, overrides: Sequence[str] = ()) -> dict:
    """Run one generation in `mode` and return the run record."""
    t0 = time.time()
    route = modes.route_of(mode)
    lever_set = modes.levers_of(mode)
    values = _settings.values_of(overrides)
    item, entry = _sd._inputs.load_entry(input_path) if input_path is not None else (None, None)
    out_dir = _sd._inputs.absolute(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    w = stack.weights_gate()
    _report.emit(w["line"])
    if not w["pinned"]:
        _report.emit(_report.bad_weights(w, mode))
        return {"exit_code": _report.EXIT_NOT_ACTIVE, "reason": "weights"}
    cs = stack.console_script()
    cfg_path = stack.pipeline_config()
    config = _settings.composed(cfg_path, item, overrides)
    records_dir = os.path.join(out_dir, RECORDS_DIR)
    try:
        os.mkdir(records_dir)
    except FileExistsError:  # Another run, possibly still active, owns this directory.
        os.mkdir(records_dir := f"{records_dir}_{time.time_ns()}")
    exported = {modes.ENV_MODE: mode, modes.ENV_RECORD: records_dir}
    env, removed = _sd.clean_env(export=exported, keep_kit_paths=True, cwd=out_dir)
    probe = stack.hook_probe(env, python=cs.get("interpreter"), cwd=out_dir)
    here = os.path.realpath(stack.package_dir())
    if probe.get("finder_armed") and probe.get("package") and os.path.realpath(probe["package"]) != here:
        _report.emit(
            _report.refused(
                f"{probe.get('python')} imports complexa_opt from {probe['package']} instead of {here}. Run 'bash "
                "run.sh install' from this copy of the kit",
                mode,
            )
        )
        return {"exit_code": _report.EXIT_NOT_ACTIVE, "reason": "hook_stale", "probe": probe}
    if not (probe.get("autoload_loaded") and probe.get("finder_armed")):
        why = (
            f"the kit's startup hook ({stack.PTH_FILE}) isn't active in {probe.get('python')}. Run 'bash run.sh "
            "install' in the environment that has the 'complexa' command"
            f"{'. Python reported: ' + probe['stderr'] if probe.get('stderr') else ''}"
        )
        _report.emit(_report.refused(why, mode))
        return {"exit_code": _report.EXIT_NOT_ACTIVE, "reason": "hook_missing", "probe": probe}
    _report.emit_status(_report.hook_line(probe, mode))
    _report.emit_status(_report.env_kit_line(removed, exported, probe.get("present")))
    _sd.note_ignored(removed)
    argv = _sd.compose(
        console_script=cs["path"],
        config_path=cfg_path,
        weights_dir=w["dir"],
        item=item,
        entry=entry,
        overrides=overrides,
        config=config,
        cwd=out_dir,
    )
    eff_item, eff_run, root, before = _sd.prelaunch(out_dir, item, overrides, values, config)
    inv = _sd._launch(route, item, eff_run, argv, env, out_dir, os.path.join(out_dir, _sd.DESIGN_LOG))
    summary = read_records(records_dir, mode, lever_set)
    _report.emit_status(_report.kit_record_line(summary))
    # Optimizations skipped for an expected reason are reported but don't fail the run.
    for n in summary["levers_gated"]:
        g = _levers.gate_of(n, summary["gates"][n])
        _report.emit(f"{_report.PREFIX} NOTE the {n} optimization wasn't used: {g.words}.")
    for n in lever_set:
        if n in summary["why_unused"] or (
            n in summary["levers_skipped"] and inv["rc"] == 0 and _sd.wrappers_ran(summary)
        ):
            _report.emit(_report.unused_warning(n, summary["why_unused"].get(n), partly=n in summary["levers_on"]))
    active = summary["state"] in ("complete", "gated")
    rep = {
        "active": active,
        "mode": mode,
        "route": route,
        "package_version": stack.__version__,
        "levers": list(lever_set),
        "levers_on": summary["levers_on"],
        "gated": [f"{n}:{summary['gates'][n]['reason']}" for n in summary["levers_gated"]],
        "partial": summary["partial"],
        "reason": (None if active else f"activation {summary['state']}"),
    }
    return _sd.finish(
        mode=mode,
        route=route,
        rep=rep,
        t0=t0,
        out_dir=out_dir,
        argv=argv,
        inv=inv,
        values=values,
        item=item,
        eff_item=eff_item,
        eff_run=eff_run,
        root=root,
        before=before,
        entry=entry,
        input_path=input_path,
        overrides=overrides,
        w=w,
        cs=cs,
        cfg_path=cfg_path,
        config=config,
        env_block={"path": None, "ok": True, "removed": removed, "exported": exported, "hook": probe},
        kit_record=summary,
    )
