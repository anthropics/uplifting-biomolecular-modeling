"""Startup hook that enables the kit when OPENFOLD3_OB0_OPT names a mode.

A .pth file runs this module in every Python process, so avoid heavy imports here.
"""

import os
import sys

# Python before 3.11 ignores PYTHONSAFEPATH, so remove the working directory from sys.path once it is added.
if (
    sys.version_info < (3, 11)
    and os.environ.get("PYTHONSAFEPATH")
    and sys.argv[0] in ("-m", "-c")
    and not sys.flags.isolated
    and os.getcwd() not in sys.path
):
    sys.setprofile(lambda *_, added=("", os.getcwd()): sys.path[0] in added and (sys.setprofile(None), sys.path.pop(0)))

# Keep the working directory off sys.path for `python -m` of this package or its `weights` module. Python adds it
# to sys.path after this hook runs, so a one-time profile callback removes it. Other modules follow their caller.
try:
    _module = sys.argv[0] == "-m" and sys.orig_argv[-len(sys.argv)].removeprefix("-m").removesuffix(".weights")
except (AttributeError, LookupError, TypeError):  # A script changed its arguments before it loaded this hook.
    _module = False
if _module == __package__:
    os.environ["PYTHONSAFEPATH"] = "1"  # For child processes.
    if not getattr(sys.flags, "safe_path", sys.flags.isolated) and os.getcwd() not in sys.path:
        sys.setprofile(lambda *_, cwd=os.getcwd(): sys.path[0] == cwd and (sys.setprofile(None), sys.path.pop(0)))
        if os.path.isfile("openfold3/__init__.py"):
            sys.stderr.write(
                "[openfold3_ob0-opt] WARNING: this run uses the installed openfold3, which may not be ./openfold3. "
                "To use that copy, rerun with '.' in PYTHONPATH\n"
            )

ENV = "OPENFOLD3_OB0_OPT"
DECLARED = (
    "OPENFOLD3_OB0_OPT",
    "OPENFOLD3_OB0_OPT_N_GPU",
    "OPENFOLD3_OB0_OPT_HOME",
    "OPENFOLD3_OB0_OPT_GRAPHS_MAX_TOKENS",
    "OPENFOLD3_OB0_OPT_GRAPHS_KEEP",
    "OPENFOLD3_OB0_OPT_REACH_GATE",
    "OPENFOLD3_OB0_OPT_CONFHEAD",
    "OPENFOLD3_OB0_OPT_CONFHEAD_CHAIN",
    "OPENFOLD3_OB0_OPT_PAIR",
    "OPENFOLD3_OB0_OPT_PAIR_IMPL",
    "OPENFOLD3_OB0_OPT_PAIR_CORE",
    "OPENFOLD3_OB0_OPT_PAIR_LN",
    "OPENFOLD3_OB0_OPT_PAIR_STRICT",
    "OPENFOLD3_OB0_OPT_PAIR_CHAIN",
    "OPENFOLD3_OB0_OPT_ROLLOUT",
    "OPENFOLD3_OB0_OPT_ROLLOUT_MIN_TOKENS",
    "OPENFOLD3_OB0_OPT_DIT",
    "OPENFOLD3_OB0_OPT_DIT_MIN_TOKENS",
    "OPENFOLD3_OB0_OPT_DIT_CORE",
    "OPENFOLD3_OB0_OPT_APB_TIER",
    "OPENFOLD3_OB0_OPT_APB_WORD",
    "OPENFOLD3_OB0_OPT_RESOLVED",
    "OPENFOLD3_OB0_OPT_DIT_GLUE",
    "OPENFOLD3_OB0_OPT_DIT_GLUE_MIN_TOKENS",
    "OPENFOLD3_OB0_OPT_DIT_GLUE_CORE",
    "OPENFOLD3_OB0_OPT_DIT_GLUE_ROWS",
    "OPENFOLD3_OB0_OPT_TOKEN_AGG",
    "OPENFOLD3_OB0_OPT_APB_TRUNK",
    "OPENFOLD3_OB0_OPT_APB_TRUNK_MIN_TOKENS",
    "OPENFOLD3_OB0_OPT_APB_TRUNK_HIGH_PRECISION",
    "OPENFOLD3_OB0_OPT_APB_TRUNK_SCOPE",
    "OPENFOLD3_OB0_OPT_APB_TRUNK_PRODUCER",
    "OPENFOLD3_OB0_OPT_TEMPL_EMBED",
    "OPENFOLD3_OB0_OPT_ATOM_WINDOW",
    "OPENFOLD3_OB0_OPT_ATOM_WINDOW_PRECISION",
    "OPENFOLD3_OB0_OPT_ATOM_WINDOW_INV",
    "OPENFOLD3_OB0_OPT_ATOM_HOIST",
    "OPENFOLD3_OB0_OPT_ATOM_HOIST_MAX_GB",
    "OPENFOLD3_OB0_OPT_ATOM_HOIST_INV",
    "OPENFOLD3_OB0_OPT_CONF_DTYPE",
    "OPENFOLD3_OB0_OPT_CONF_DTYPE_SOURCE",
    "OPENFOLD3_OB0_OPT_Z_DTYPE",
    "OPENFOLD3_OB0_OPT_Z_DTYPE_SOURCE",
    "OPENFOLD3_OB0_OPT_CASTCACHE",
    "OPENFOLD3_OB0_OPT_EXACTLN",
    "OPENFOLD3_OB0_OPT_EXACTLN_WORD",
    "OPENFOLD3_OB0_OPT_LN_PROVIDER",
    "OPENFOLD3_OB0_OPT_LN_TIER",
    "OPENFOLD3_OB0_OPT_LN_WORD",
    "OPENFOLD3_OB0_OPT_APB_HOIST",
    "OPENFOLD3_OB0_OPT_TRUNK_GRAPH",
    "OPENFOLD3_OB0_OPT_TRIATT_EXACT",
    "OPENFOLD3_OB0_OPT_TRIMUL_PROVIDER",
    "OPENFOLD3_OB0_OPT_TRIMUL_WORD",
    "OPENFOLD3_OB0_OPT_TRIMUL_TIER",
    "OPENFOLD3_OB0_OPT_TRIMUL_EXACT",
    "OPENFOLD3_OB0_OPT_TRIMUL_EXACT_FORM",
    "OPENFOLD3_OB0_OPT_TRANSITION_EXACT",
    "OPENFOLD3_OB0_OPT_TRANSITION_EXACT_MIN_N",
    "OPENFOLD3_OB0_OPT_TRUNK_GRAPH_NMAX",
    "OPENFOLD3_OB0_OPT_POST_RELEASE",
    "OPENFOLD3_OB0_OPT_POST_RELEASE_NTOK",
    "OPENFOLD3_OB0_OPT_POST_RELEASE_MIN_FREE_GB",
    "OPENFOLD3_OB0_OPT_TUNER_GUARD",
    "OPENFOLD3_OB0_OPT_FASTJSON",
    "OPENFOLD3_OB0_OPT_FASTJSON_ROUTE",
    "OPENFOLD3_OB0_OPT_WRITER_OVERLAP",
    "OPENFOLD3_OB0_OPT_WRITER_OVERLAP_ROUTE",
    "OPENFOLD3_OB0_OPT_HOSTFEAT",
    "OPENFOLD3_OB0_OPT_HOSTFEAT_PARTS",
    "OPENFOLD3_OB0_OPT_CKPT_MMAP",
    "OPENFOLD3_OB0_OPT_POSTFWD_MEM",
    "OPENFOLD3_OB0_OPT_POSTFWD_MEM_MIB",
    "OPENFOLD3_OB0_OPT_LOADER_WORKERS",
    "OPENFOLD3_OB0_OPT_LOADER_WORKERS_CAP",
    "OPENFOLD3_OB0_OPT_RECORDS",
)  # Recognized OPENFOLD3_OB0_OPT* variables.
TRIGGERS = ("openfold3",)
MODES = ("exact", "fast", "big", "off")  # Must match modes.MODES. Copied here so startup does not import `modes`.
LINE_PARAMS = {"OPENFOLD3_OB0_OPT_N_GPU": "big/tp"}
RESOLVED = "OPENFOLD3_OB0_OPT_RESOLVED"  # Must match modes.ENV_RESOLVED.
# Mirrors modes.REQUIRED_PRODUCERS, as file paths under opt_core.
REQUIRED_PRODUCER_FILES = (("opt_core.mem.ngpu", ("mem", "ngpu.py")), ("opt_core.arch", ("arch.py",)))


def core_refusal():
    """Check opt_core's version, then return an error message if it lacks a required module."""
    from ._core_gate import gate as _gate

    _gate(__file__, tag=TAG)
    try:
        import opt_core as _core
    except ImportError as e:
        return (
            f"core_missing:{getattr(e, 'name', None) or 'opt_core'} ({e}). Install the core next to the package: pip "
            "install -e <kit>/../common/opt_core -e <kit>/opt"
        )
    root = os.path.dirname(os.path.abspath(getattr(_core, "__file__", "") or ""))
    missing = [m for m, rel in REQUIRED_PRODUCER_FILES if not os.path.isfile(os.path.join(root, *rel))]
    if missing:
        return (
            f"producer_missing:{','.join(missing)} (the opt_core installed at {root} is missing "
            f"{', '.join(missing)}). This package requires opt_core >= 0.4.0: pip install -e <kit>/../common/opt_core"
        )
    return None


TAG = "openfold3_ob0-opt"
EXIT_NOT_ACTIVE = 3


def spec():
    from opt_core.autoload import AutoloadSpec

    return AutoloadSpec(
        env=ENV,
        package=__package__,
        tag=TAG,
        triggers=TRIGGERS,
        modes=MODES,
        exit_not_active=EXIT_NOT_ACTIVE,
        on_unknown="exit",
        fold_mode=True,
    )


def install(environ=None):
    """Install the import hook if a mode needs it, and exit on invalid settings."""
    environ = os.environ if environ is None else environ
    mode = (environ.get(ENV) or "").strip().lower()
    if (environ.get(RESOLVED) or "").strip():  # Worker processes inherit the parent's already-validated settings.
        return _core_finder(environ, mode)
    undeclared = sorted(k for k in environ if k.startswith(ENV) and k not in DECLARED)
    if undeclared:  # Reject mistyped variables rather than ignore them.
        sys.stderr.write(
            f"[{TAG}] NOT ACTIVE: unknown variable(s) {','.join(undeclared)} (supported: {', '.join(DECLARED)})\n"
        )
        sys.exit(EXIT_NOT_ACTIVE)
    if not mode:
        return None
    if mode not in ("", "off") and any(
        a.endswith(("run_openfold", "run_openfold.py")) and b == "train"
        for a, b in zip(sys.orig_argv, sys.orig_argv[1:])
    ):
        sys.stderr.write(
            f"[{TAG}] NOTE the kit supports prediction only, so `run_openfold train` runs the original OpenFold3.\n"
        )
        del environ[ENV]  # Disable the optimizations in child processes too.
        return None
    if mode == "off":
        foreign = [
            k
            for k in LINE_PARAMS
            if (environ.get(k) or "").strip()
            and not (k == "OPENFOLD3_OB0_OPT_N_GPU" and (environ.get(k) or "").strip() == "1")
        ]
        if foreign:  # Reject a multi-GPU request that upstream would run on one GPU.
            sys.stderr.write(
                f"[{TAG}] NOT ACTIVE: {', '.join(f'{k}={environ.get(k)}' for k in foreign)} applies only to the "
                f"{', '.join(LINE_PARAMS[k] for k in foreign)} configuration, but {ENV}={mode!r}. Set {ENV}=big or "
                "unset OPENFOLD3_OB0_OPT_N_GPU.\n"
            )
            sys.exit(EXIT_NOT_ACTIVE)
        return None
    return _core_finder(environ, mode)


def _core_finder(environ, mode):
    try:
        from opt_core.autoload import install as core_install

        sp = spec()
    except ImportError as e:
        sys.stderr.write(
            f"[{TAG}] NOT ACTIVE: reason=core_missing:{getattr(e, 'name', None) or e} ({ENV}={mode!r}). The shared "
            "library opt_core is required: pip install -e ../common/opt_core (see README.md)\n"
        )
        sys.exit(EXIT_NOT_ACTIVE)
    refusal = core_refusal()
    if refusal:
        sys.stderr.write(f"[{TAG}] NOT ACTIVE: reason={refusal}; {ENV}={mode!r}\n")
        sys.exit(EXIT_NOT_ACTIVE)
    return core_install(sp, environ)


try:  # Restrict OpenFold3's server access, whatever the mode.
    from opt_core import of3_servers

    of3_servers.gate(
        TAG,
        *(
            os.path.join(x, "runner.yml")
            for x in (
                os.environ.get("OPENFOLD_CACHE"),
                os.path.expanduser("~/.openfold3"),
                os.environ.get("OPENFOLD3_OB0_CKPT") and (os.path.dirname(os.environ["OPENFOLD3_OB0_CKPT"]) or "."),
            )
            if x
        ),
    )
except (ImportError, OSError):
    # An unreadable runner.yml keeps the MSA server blocked.
    # A missing opt_core is ignored here and reported later only if a mode needs it.
    pass
try:
    FINDER = install()
except SystemExit as _e:  # Exit directly, since site.py would turn SystemExit into a traceback.
    sys.stderr.flush()
    os._exit(int(_e.code or 0))
