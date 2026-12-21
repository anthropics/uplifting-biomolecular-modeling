"""Run the Chai-1 worker script in-process with the chosen optimization mode.

Usage:
    python -m chai1_opt.driver --mode exact|fast|big --uids SPEC,... --seeds 0,1 --out_dir DIR --tag TAG --msa_dir DIR

Fold settings are written into the kit's `RUN_KW`, since the worker has no flags for them.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from . import __version__
from . import (
    _servers,
    alloc,
    big,
    det,
    hoist,
    letters,
    modes,
    ngpu,
    outputs,
    pairtrack,
    pitfalls,
    registry,
    report,
    room,
    settings,
    stack,
)

T0 = time.time()


def parse(argv):
    ap = argparse.ArgumentParser(prog="python -m chai1_opt.driver", description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", required=True, choices=list(modes.KIT_MODE_NAMES))
    settings.add_fold_arguments(ap)
    ap.add_argument("--uids", required=True, help="Comma-separated input specs to run.")
    ap.add_argument("--seed", "--seeds", dest="seeds", default="none", help="Seed, or comma-separated seeds, to run for each input (none means unseeded). Outputs are written per seed.")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--msa_dir", "--msa-directory", dest="msa_dir", required=True)
    ap.add_argument("--no-compile", action="store_true", help="Disable the compiled denoiser step. Same as MODEL_OPT_LEVERS_OFF=compiled.")
    ap.add_argument("--allow-partial", action="store_true", help="Rarely needed, since a run that loses optimizations usually warns and continues.")
    ap.add_argument("--asked-mode", choices=("fast", "big"), help="The mode that exact runs in place of. Its fixes for bugs in the original code still apply.")
    ap.add_argument("--or-off", action="store_true", help="If the optimizations don't start, tell pred to run the original code.")
    ap.add_argument("--det", type=int, default=det.DEFAULT_LEVEL, choices=list(det.LEVELS))
    ap.add_argument("--optin", default=None, help=f"Comma-separated list of the mode's implied optimizations, from {','.join(modes.OPTIN_LEVERS)}.")
    ap.add_argument("--n_gpu", default=None, help="Number of GPUs per prediction. Default: 1.")
    a = ap.parse_args(argv)
    a.asked_mode = a.asked_mode or a.mode
    return a


def driver_argv(a, driver_path: str) -> list:
    """Build the argv for chai_worker.py."""
    return [
        driver_path, a.uids, a.seeds, a.out_dir, "--tag", a.tag, "--levels", modes.driver_levels(a.mode),
        "--msa_dir", a.msa_dir,
    ]


def apply_settings(cp, st: dict) -> dict:
    """Write the fold settings into `chai_proto.RUN_KW` for the worker, and return them."""
    run_kw = settings.to_driver_run_kw(st)
    cp.RUN_KW.clear()
    cp.RUN_KW.update(run_kw)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(report.settings_line(report.PREFIX, cp.RUN_KW) + "\n")
    sys.stderr.flush()
    return run_kw


def _not_started(a, rep: dict) -> int:
    """Report that the optimizations failed to start and return an exit code."""
    if not a.or_off:
        report.print_activation(rep)
        return 3
    from opt_core import lost

    lost.as_off(report.PREFIX, a.asked_mode, rep["reason"], loses_fixes=False)
    return report.EXIT_USE_OFF


def run(a) -> int:
    if getattr(a, "no_compile", False):
        modes.no_compile_to_env()
    modes.apply_levers_off()
    km = modes.kit_mode(a.mode)
    optin = modes.with_implied(a.mode, modes.parse_optin(a.optin))
    why = modes.refusal(a.mode) or modes.optin_refusal(a.mode, optin) or ngpu.refusal(a.n_gpu, a.mode)
    if why:
        report.print_activation({"mode": a.mode, "reason": why})
        return 3
    n_gpu = ngpu.resolve(a.n_gpu, a.mode)
    st = settings.from_args(a)
    dpath = stack.driver_path()
    kit_pkg = stack.kit_pkg_dir()
    if kit_pkg not in sys.path:
        sys.path.insert(0, kit_pkg)
    os.environ["KIT"] = kit_pkg  # The worker reads the kit directory from `KIT`.
    from opt_core.oom import is_oom

    if km.memory or km.memory_gated:  # Apply memory optimizations before the worker imports torch.
        try:
            big.apply_line(
                None,
                out_dir=os.path.join(os.path.abspath(a.out_dir), a.tag),
                mode=a.mode,
                allow_partial=bool(a.allow_partial),
            )
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise  # noqa: E701
            return _not_started(a, {"mode": a.mode, "reason": f"failed to enable memory optimizations: {e}"})
    import chai_proto as cp

    assert os.path.samefile(cp.__file__, os.path.join(kit_pkg, "chai_proto.py")), cp.__file__
    for k, v in det.env_for_driver(a.det).items():
        os.environ[k] = v
    run_kw = apply_settings(cp, st)
    outputs.install_extra_samples_hook(cp)
    rep = stack.base_report(a.mode, trigger="driver", dry_run=False, det=a.det, optin=optin, n_gpu=n_gpu)
    if "alloc" in optin:  # Set the allocator policy before torch is imported.
        try:
            rep["optin_applied"] = alloc.export()
        except alloc.LeverUnavailable as e:
            rep.update(active=False, reason=str(e))
            return _not_started(a, rep)
    rep.update(route="driver", run_kw=dict(run_kw), out_dir=os.path.abspath(a.out_dir), tag=a.tag)
    if km.memory or km.memory_gated:
        big.fill(rep)
    g = {"__name__": "__main__", "__file__": dpath, "__builtins__": __builtins__}
    g["SEED_FIRST"] = a.asked_mode != "exact"
    worker_ns = g  # `env_report` below shadows `g`, so keep the worker's globals under another name.
    report.register_exit_tally(g, route="driver")
    loop_levers = [n for n in km.levels if n not in registry.ATTR_PROBES]

    orig_env_report = cp.env_report

    def env_report(*args, **kw):  # Called by the worker once its optimizations and deterministic setup are in place.
        r = orig_env_report(*args, **kw)
        try:
            import chai_lab.chai1 as chai1_mod
            import importlib

            esm_mod = importlib.import_module(stack.ESM_MODULE)
            g = stack.gpu_info(use_torch=True)
            import torch
            from . import jit as _jit

            rep["jit"] = _jit.apply(torch=torch)  # Must run before anything is compiled.
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                sys.stderr.write(f"{report.PREFIX} NOTE {_jit.note(rep['jit'])}\n")
            # Apply the mode's TF32 setting before CUDA graph capture.
            rep["optin_applied"] = dict(
                rep.get("optin_applied") or {}, **stack.apply_optin_pre(optin, torch, export_alloc=False)
            )
            stack.install_msa_form(chai1_mod, a.asked_mode)
            from . import forward_timer

            forward_timer.install(chai1_mod, report.PREFIX)
            rep["esm_memo_scope"] = stack.esm_memo_scope()
            stack.install_esm_memo_scope(chai1_mod, worker_ns, rep["esm_memo_scope"])
            rep["msa_form_rule"] = "--msa_dir is used in fast and big modes only if the input contains a protein"
            if km.eager:
                stack.apply_eager(km.eager, dstep=km.dstep, pairtrack=km.pairtrack, mode=km.name)
                rep["hoist"] = dict(hoist.STATE)
            from . import precision

            rep["numerics"] = precision.numerics(torch)
            c = stack.classify(chai1_mod, esm_mod)
            names = km.lever_names + optin
            rep.update(
                levers_applied=[n for n in names if n in c["applied"] or n in loop_levers],
                levers_off=[n for n in c["off"] if n in names],
                partial=bool(set(names) - set(c["applied"]) - set(loop_levers)),
                gpu=g,
                torch_version=stack.torch_version(),
                active=True,
                kit_env=r,
            )
            rep["stack_key"] = stack.stack_key(cc=(rep["gpu"] or {}).get("cc"))
            missing = [n for n in ((km.eager,) if km.eager else ()) + km.dstep + km.pairtrack if n not in c["applied"]]
            if missing:
                rep.update(
                    active=False, reason=f"optimizations {','.join(missing)} were not enabled after installation"
                )
            missing = [n for n in optin if n not in c["applied"]]
            if missing and rep.get("active"):
                rep.update(
                    active=False, reason=f"opt-in optimizations {','.join(missing)} were not applied by precision.apply"
                )
            why_partial = stack.partial_reason(rep, a.allow_partial)
            if why_partial and rep.get("active"):
                rep.update(active=False, reason=why_partial)
        except (alloc.LeverUnavailable, stack.ActivationError) as e:
            rep.update(active=False, reason=str(e))
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise  # noqa: E701
            rep.update(active=False, reason=f"activation in the driver failed: {e!r}")
        stack._STATE["report"] = rep
        stack.warm_imports(rep)
        if not rep.get("active"):
            sys.exit(_not_started(a, rep))  # Do not fold if activation failed.
        report.print_activation(rep)
        _servers.gate()
        pitfalls.watch(chai1_mod)
        letters.mend(a.asked_mode)
        fold = chai1_mod.run_folding_on_context
        chai1_mod.run_folding_on_context = room.with_room(
            fold, room.as_stock(fold, chai1_mod, worker_ns["_orig_load_exported"]), esm_mod
        )
        report.print_ready("driver", T0)
        return r

    cp.env_report = env_report

    sys.argv = driver_argv(a, dpath)
    os.makedirs(a.out_dir, exist_ok=True)
    src = open(dpath, "r", encoding="utf-8").read()
    code = compile(src, dpath, "exec")
    rc = 1  # Stays 1 if the worker raises.
    try:
        exec(code, g)  # noqa: S102
        rc = 0
    except SystemExit as e:
        rc = int(e.code or 0) if isinstance(e.code, int) or e.code is None else 1
    finally:
        # The checks below assume that the trunk and denoiser both ran, and that the worker finished.
        whole = g["WHOLE"] = run_kw["num_diffn_timesteps"] > 1 and run_kw["num_trunk_recycles"] > 0 and rc in (0, 2)
        hs = (stack.eager_stats() or {}).get("hoist") if whole and km.eager else None
        n_items, n_ok = report.items_folded(g), report.items_ok(g)
        why = hoist.verdict(hs, n_items, n_ok)
        in_doubt = why or pairtrack.miscomputed() or big.ran_while_disabled()  # A retry would hide these failures.
        # Only a new process frees the kit's weights. Don't start one if it would repeat a request to a server.
        only_memory = rc == 2 and room.STILL_SHORT and room.STILL_SHORT * run_kw["num_trunk_samples"] == n_items - n_ok
        if only_memory:  # pred retries the seeds with no files, so check that no other run has written any.
            folders = [g["out_root"] / a.tag / one["key"] / f"seed_{s}" for one in g["summary"] for s in g["seeds"]]
            only_memory = sum(not any(folder.glob("*")) for folder in folders) == room.STILL_SHORT
        if only_memory and not (run_kw["use_msa_server"] or run_kw["template_hits_path"] or in_doubt):
            report.warn("some predictions still ran out of GPU memory, retrying the original code in a new process")
            rc = report.EXIT_SHORT
        elif failed := [one["key"] for one in g.get("summary", ()) if one["n_ok"] < one["n"]]:
            names = ", ".join(failed[:5]) + (f" and {len(failed) - 5} more" if failed[5:] else "")
            sys.stderr.write(
                f"{report.PREFIX} ERROR: predictions failed for {names}. To see why, search the "
                "standard output for SEED FAIL.\n"
            )
        if why:
            sys.stderr.write(f"{report.PREFIX} HOIST MISMATCH {why}\n")
            rc = rc or 1
        unreached = hoist.unreached(hs, n_items, n_ok)
        if unreached and not room.RETRIED:
            sys.stderr.write(
                f"{report.PREFIX} HOIST NOTE hoist_precomputes={hs.get('n_precompute')}/{n_items}: {unreached} "
                f"prediction call(s) failed before the denoiser hoist ran ({n_ok} completed)\n"
            )
        why_pt = pairtrack.verdict()
        if pairtrack.miscomputed():
            sys.stderr.write(f"{report.PREFIX} ERROR: pairtrack optimization check failed: {why_pt}\n")
            rc = rc or 1
        elif n_ok:
            stack.warn_of_losses(a.mode)
        # A failed attempt leaves optimizations unused, so don't warn about that after a retry.
        if (km.memory or km.memory_gated) and whole and (not room.RETRIED or big.ran_while_disabled()):
            v = big.exit_gate(rc, allow_partial=a.allow_partial or not big.ran_while_disabled())
            rc = int(v.get("exit_code", rc))
            big.fill_exit(stack._STATE.get("report") or rep)
    return rc


def main(argv=None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    try:  # Print Python stacks on fatal signals in native code.
        import faulthandler

        faulthandler.is_enabled() or faulthandler.enable(file=sys.stderr, all_threads=True)
    except Exception:  # noqa: BLE001
        pass
    from . import _core

    try:
        _core.entry_gate()
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 3
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
