#!/usr/bin/env python
# Run the steps of one configured BoltzGen job directory with the kit's optimizations.
#
# Usage:
#     python src/xa_run.py <run_dir> <seed> [step1,step2,...]
#
# Requires fast_inference/src on PYTHONPATH so its sitecustomize.py patches RNG seeding at startup.
import os, sys, subprocess

GPU_STEPS = ("design", "inverse_folding", "folding", "design_folding", "affinity")


def _main():
    here = os.path.dirname(os.path.realpath(__file__))
    os.environ.setdefault("BG_GRAPH", "graph"); os.environ.setdefault("XA_FAST_INIT", "1"); os.environ.setdefault("XA_HOIST", "1")
    if len(sys.argv) < 3:
        sys.exit("usage: xa_run.py <run_dir> <seed> [comma-separated steps]")
    run_dir, seed = sys.argv[1], sys.argv[2]
    import yaml

    with open(os.path.join(run_dir, "steps.yaml")) as file:
        steps = [s["name"] for s in yaml.safe_load(file)["steps"]]
    want = sys.argv[3].split(",") if len(sys.argv) > 3 else steps
    gpu = [s for s in steps if s in want and s in GPU_STEPS]
    cpu = [s for s in steps if s in want and s not in GPU_STEPS]
    # Locate bg_inproc.py by path, since importing it runs the pipeline.
    own = os.path.join(os.path.dirname(os.path.dirname(here)), "fast_inference", "src", "bg_inproc.py")
    found = [
        c
        for c in (os.path.join(p, "bg_inproc.py") for p in sys.path if os.path.realpath(p) != here)
        if os.path.exists(c)
    ]
    kit_inproc = own if os.path.isfile(own) else (found[0] if found else None)
    if kit_inproc == own and found and os.path.realpath(found[0]) != os.path.realpath(own):
        print(
            f"[xa_run] bg_inproc.py: NOT RUN: {found[0]} (first on sys.path, not part of this checkout). Running "
            f"{own} instead. Remove that file or that PYTHONPATH entry to hide this message.",
            file=sys.stderr,
            flush=True,
        )
    if kit_inproc is None:
        sys.exit("xa_run.py: bg_inproc.py was not found in ../../fast_inference/src or on PYTHONPATH")
    if gpu:
        if os.environ.get("XA_FAST_INIT", "1") == "1":
            import xa_fastinit  # noqa: F401
        if os.environ.get("XA_HOIST", "1") == "1":
            import xa_hoist  # noqa: F401
        import atexit

        def _stats():
            for m in ("xa_fastinit", "xa_hoist"):
                if m in sys.modules:
                    print(
                        f"[xa_run] {m} stats:",
                        {k: v for k, v in sys.modules[m].STATS.items() if k not in ("loads",)},
                        file=sys.stderr,
                        flush=True,
                    )

        atexit.register(_stats)
        # Don't exec bg_inproc.py as __main__, since spawned workers re-import __main__ and the
        # script has no main guard.
        saved = sys.argv[:]
        sys.argv = [kit_inproc, run_dir, seed, ",".join(gpu)]
        try:
            with open(kit_inproc) as file:
                code = compile(file.read(), kit_inproc, "exec")
            exec(code, {"__name__": "bg_inproc_exec", "__file__": kit_inproc})
        finally:
            sys.argv = saved
        try:
            import torch, gc

            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass
    if cpu:
        import boltzgen

        main_py = os.path.join(os.path.dirname(boltzgen.__file__), "resources", "main.py")
        with open(os.path.join(run_dir, "steps.yaml")) as file:
            cfgs = {s["name"]: s["config_file"] for s in yaml.safe_load(file)["steps"]}
        # CPU steps run upstream code without the kit's hooks.
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        for i, name in enumerate(cpu):
            env["BOLTZGEN_PIPELINE_STEP"] = name  # Set the step name, as upstream's run command does.
            rc = subprocess.call([sys.executable, main_py, os.path.join(run_dir, cfgs[name])], env=env)
            print(f"[xa_run] step {name} (subprocess, original code) rc={rc}", file=sys.stderr, flush=True)
            if rc != 0:
                sys.exit(rc)


if __name__ == "__main__":
    _main()
