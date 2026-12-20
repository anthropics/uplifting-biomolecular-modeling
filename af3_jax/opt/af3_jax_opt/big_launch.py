#!/usr/bin/env python
"""Run an AlphaFold 3 script in mode `big`, which saves GPU memory.

With more than one GPU, also shard the pair stack by rows. Runs in AlphaFold 3's Python environment
and does not import af3_jax_opt.
"""

import atexit
import os
import sys

PREFIX = "[af3-jax-opt]"
TAG = "af3-jax-opt"
INSTALL = {"big": "fast_disengaged"}
ENV_N_GPU = "AF3_JAX_N_GPU"  # Must match stack.ENV_N_GPU.
USAGE = (
    "usage: big_launch.py <core dir> <pallas patches dir> <fpf launcher.py> --line big --base <mode> [--off "
    "<optimization,...>] <script.py> [flags...]"
)
OFF_ARG = "--off"  # Must match modes.OFF_ARG.
NO_OPT_OUT = "there is no option that"
_STATE = {"record": None, "exited": False}


def _at_exit() -> None:
    if _STATE["exited"]:
        return
    _STATE["exited"] = True
    rec = _STATE["record"]
    if rec is None:
        return
    import big_levers

    for n in big_levers.exit_notes():
        rec.note(n)
    v = rec.exit_gate(0, expect_units=False)
    sys.stdout.flush()
    print(
        f"{PREFIX} BIG census units={v['census'].get('n_units')} applied={','.join(rec.levers) or 'none'} "
        f"refused={','.join(rec.refused_names) or 'none'} "
        f"traced={','.join(f'{k}={n}' for k, n in big_levers.TRACED.items())} "
        f"verdict={'partial' if v['partial'] else 'ok'} n_gpu={rec.extra.get('n_gpu', 1)}"
        + (f" sharding={rec.extra['sharding']}" if rec.extra.get("sharding") else ""),
        flush=True,
    )
    for lever, reason in v["reasons"].items():
        print(f"{PREFIX} WARNING: big mode only partly applied: {lever}: {reason}", flush=True)


def install_fast(script: str, fpf_launcher: str) -> None:
    """Install the FlashPairformer launcher's optimizations that the environment enables."""
    import fpf_launch

    fpf_launch.install_template_guard()
    fpf_launch._install_tree_levers()
    sys.path.insert(0, os.path.dirname(script))
    sys.path.insert(0, os.path.dirname(os.path.abspath(fpf_launcher)))
    import af3_flashpairformer  # noqa: F401

    fpf_launch._install_tree_levers(late=True)
    atexit.register(fpf_launch._report)
    fpf_launch.refuse_held()


def install_base(line: str, levers_dir: str, fpf_launcher: str, script: str) -> None:
    """Install the FlashPairformer setup, then the Pallas optimizations of mode `exact`."""
    import levers_launch

    kind = INSTALL.get(line)
    if kind == "fast_disengaged":
        if (
            os.environ.get("AF3_FLASHPAIRFORMER", "off").lower() not in ("off", "triatt")
            or os.environ.get("AF3_DIFFUSION_HOIST", "0") != "0"
        ):
            raise SystemExit(
                f"{PREFIX} BIG FAILED: AF3_FLASHPAIRFORMER must be off or triatt, and AF3_DIFFUSION_HOIST must be 0. "
                f"They are {os.environ.get('AF3_FLASHPAIRFORMER')!r} and {os.environ.get('AF3_DIFFUSION_HOIST')!r}"
            )
        install_fast(script, fpf_launcher)
        levers_launch.install(levers_dir, script)
    else:
        raise SystemExit(f"{PREFIX} BIG FAILED: unknown --line {line!r} (valid names: {' | '.join(INSTALL)})")


def parse_argv(argv):
    if len(argv) < 9 or argv[4] != "--line" or argv[6] != "--base":
        raise SystemExit(USAGE)
    if argv[5] not in INSTALL:
        raise SystemExit(f"{PREFIX} BIG FAILED: unknown --line {argv[5]!r} (valid names: {'|'.join(INSTALL)})")
    i, off = 8, ()
    if i < len(argv) and argv[i] == OFF_ARG:
        if i + 1 >= len(argv):
            raise SystemExit(USAGE)
        off = tuple(x for x in argv[i + 1].split(",") if x)
        i += 2
    if i >= len(argv) or not argv[i].endswith(".py"):
        raise SystemExit(USAGE)
    core_dir, levers_dir, fpf_launcher = (os.path.abspath(x) for x in argv[1:4])
    return core_dir, levers_dir, fpf_launcher, argv[5], argv[7], off, os.path.abspath(argv[i]), list(argv[i + 1 :])


def lever_switches(off, registry) -> dict:
    """Map each optimization named by `--off` to False, rejecting unknown names."""
    known = set(registry.names())
    unknown = [x for x in off if x not in known]
    if unknown:
        raise SystemExit(
            f"{PREFIX} BIG FAILED: unknown optimization in --off: {','.join(unknown)} (valid names: "
            f"{','.join(sorted(known))})"
        )
    return {name: False for name in off}


def n_gpu_requested(environ=None) -> int:
    environ = os.environ if environ is None else environ
    raw = environ.get(ENV_N_GPU, "1")
    try:
        n = int(str(raw).strip())
        if n < 1:
            raise ValueError
    except ValueError:
        raise SystemExit(f"{PREFIX} BIG FAILED: {ENV_N_GPU}={raw!r} must be a whole number, 1 or more")
    return n


def main(argv):
    core_dir, levers_dir, fpf_launcher, line, base, off, script, flags = parse_argv(argv)
    for p in (os.path.join(core_dir, "opt_core", "mem", "registry.py"), fpf_launcher, script):
        if not os.path.isfile(p):
            sys.exit(f"{PREFIX} BIG FAILED: no such file {p}")
    n_gpu = n_gpu_requested()
    xla_flags = os.environ.get("XLA_FLAGS", "").strip()
    if n_gpu > 1 and xla_flags[:1] in ("", "-"):  # XLA_FLAGS can also name a file.
        # Without a time limit, the other GPUs wait forever for one that failed.
        os.environ["XLA_FLAGS"] = f"--xla_gpu_nccl_termination_timeout_seconds=600 {xla_flags}"
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(script))
    sys.path.insert(0, here)
    sys.path.insert(0, core_dir)
    import fpf_launch

    fpf_launch.install_cache_key()
    install_base(line, levers_dir, fpf_launcher, script)
    from opt_core import mem
    from opt_core.mem import registry
    from opt_core.mem.jax_mem import xla_env_record
    import big_levers
    import levers_launch

    ctx = registry.Ctx(
        prefix="AF3_JAX",
        tag=TAG,
        framework="jax",
        hooks=big_levers.HOOKS,
        settings=big_levels_settings(big_levers),
        environ=os.environ,
        graphs=False,
        opt_out=NO_OPT_OUT,
        extra={
            "line": line,
            "base": base,
            "script": os.path.basename(script),
            "script_sha256": levers_launch.sha256(script),
            "xla_env": xla_env_record(os.environ),
            "levers_module_sha256": levers_launch.sha256(big_levers.__file__),
        },
    )
    rec = mem.apply(
        big_levers.LINE_LEVERS[line],
        ctx,
        base=base,
        strict=False,
        switches=lever_switches(off, registry),
        allow_partial=False,
    )
    _STATE.update(record=rec)
    atexit.register(_at_exit)
    tp = {"n_gpu": n_gpu}
    rowpair = None
    if n_gpu > 1:
        import fpf_launch

        rowpair = fpf_launch.load_inprocess("rowpair")
        # Install row sharding last so that it wraps the already patched classes. big_levers
        # transcribes upstream's pair conditioning.
        rowpair.install(n_gpu, cond_module=big_levers)
        # Have each device form template pair features for its own row block.
        sys.modules["af3_jax_opt.inprocess.templates"].set_form("row_born")
        tp["sharding"] = "rowpair"
    rec.extra.update(tp)
    print(rec.active_line(TAG, line=line, **tp), flush=True)
    if rowpair is not None:
        rowpair.run_script(script, flags, n_gpu, cond_module=big_levers)
        return
    import runpy

    sys.argv = [script] + flags
    runpy.run_path(script, run_name="__main__")


def big_levels_settings(mod):
    return {k: dict(v) for k, v in mod.SETTINGS.items()}


if __name__ == "__main__":
    main(sys.argv)
