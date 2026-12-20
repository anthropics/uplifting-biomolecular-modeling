"""Apply optimizations to the upstream `protenix pred` process from environment variables.

An import hook patches protenix.model.modules.pairformer right after it loads, before any model is built.
"""

import os, sys, contextlib

# Register the scatter import hook first, since later code can import protenix.
if os.environ.get("PTX_DET", "0") == "1":

    class _DetScatter:
        """Replace upstream's scatter with the deterministic one in detref/."""

        def find_spec(self, name, path=None, target=None):
            if name in ("protenix.utils.scatter_utils", "protenix.utils.det_segment_reduce"):
                from importlib.util import spec_from_file_location

                return spec_from_file_location(
                    name,
                    os.path.join(os.path.dirname(os.path.abspath(__file__)), "detref", name.rpartition(".")[2] + ".py"),
                )

    sys.meta_path.insert(0, _DetScatter())
if os.environ.get("PTX_LEVER_REPORT"):  # Create the report directory as private (0700) before anything appends to it.
    try:
        _rep_dir = os.path.dirname(os.path.abspath(os.environ["PTX_LEVER_REPORT"]))
        if not os.path.lexists(_rep_dir):
            os.makedirs(os.path.dirname(_rep_dir), exist_ok=True)
            os.mkdir(_rep_dir, 0o700)
    except OSError:
        pass
_KEYS = (
    "PTX_LAZY_INIT", "PTX_MK_PF", "PTX_T_TRIMUL", "PTX_GLUE_V2", "PTX_E_PAD8", "PTX_BLK_LN", "PTX_T1_TRANS",
    "PTX_T2_NOCOPY", "PTX_ZT", "PTX_OG", "PTX_NOMASK", "PTX_BLK", "FPF_OPS",
    "PTX_PWA_ZCACHE", "PTX_DEADSKIP", "PTX_V02_MSABLK", "PTX_V02_TMPL", "PTX_V02_CONF", "PTX_V02_GRAPH",
    "PTX_BLK_GRAPH", "PTX_V02_CENSUS",
)

# Skip random weight init during model construction, since a strict checkpoint load overwrites every parameter.
if os.environ.get("PTX_LAZY_INIT", "0") in ("1", "recheck"):
    try:
        import ptx_lazy_init as _pli

        _m = _pli.install()
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"[sitecustomize] PTX_LAZY_INIT={os.environ.get('PTX_LAZY_INIT')} -> ptx_lazy_init.install() = {_m}",
                file=sys.stderr,
                flush=True,
            )
    except Exception as _e:
        print(
            "[sitecustomize] PTX_LAZY_INIT requested but ptx_lazy_init is unavailable, falling back to the original "
            f"model initialization: {_e!r}",
            file=sys.stderr,
            flush=True,
        )

if any(os.environ.get(k) for k in _KEYS):
    import importlib, importlib.abc, importlib.util, atexit, json

    class _Hook(importlib.abc.MetaPathFinder):
        _done = False

        def find_spec(self, fullname, path, target=None):
            if fullname != "protenix.model.modules.pairformer" or _Hook._done:
                return None
            _Hook._done = True
            real = None
            for f in sys.meta_path:
                if f is self:
                    continue
                try:
                    real = f.find_spec(fullname, path, target)
                except Exception:
                    continue
                if real:
                    break
            if real is None or real.loader is None:
                sys.stderr.write(
                    "[sitecustomize] WARNING: Protenix pairformer module not found. Trunk "
                    "optimizations were not applied.\n"
                )
                return None
            _orig_exec = real.loader.exec_module

            def exec_module(module, _orig=_orig_exec):
                _orig(module)
                _Hook._done = True
                with contextlib.redirect_stdout(sys.stderr):  # Keep optimization messages off stdout.
                    _exec_module_body(module)

            def _exec_module_body(module):
                if module.__name__ != "protenix.model.modules.pairformer":
                    return
                here = os.path.dirname(os.path.abspath(__file__))
                if here not in sys.path:
                    sys.path.insert(0, here)
                # Hide ResourceWarnings that a Protenix dependency enables, unless warning options are set.
                if not sys.warnoptions:
                    import warnings

                    warnings.simplefilter("ignore", ResourceWarning)
                    warnings.filterwarnings("ignore", r"torch\.get_autocast_gpu_dtype", DeprecationWarning)
                import ptx_trunk2_levers as LEV

                rep = LEV.apply_from_env()
                try:
                    import ptx_fpf_v02 as V02

                    rep02 = V02.apply_from_env()
                    rep['applied'] = list(rep.get('applied', [])) + ['v02:' + str(a) for a in rep02.get('applied', [])]
                    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                        sys.stderr.write(f"[sitecustomize] ptx_fpf_v02 optimizations: {rep02.get('applied')}\n")
                except Exception as e:
                    sys.stderr.write(f"[sitecustomize] FAILED to apply the ptx_fpf_v02 optimizations: {e!r}\n")
                    raise
                sys.stderr.write(f"[sitecustomize] trunk-II levers applied: {rep.get('applied')}\n")
                if os.environ.get("FPF_OPS"):
                    try:
                        import fpf as _FPF

                        frep = _FPF.enable_from_env()
                        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                            sys.stderr.write(f"[sitecustomize] FPF ops enabled: {frep}\n")
                        LEV._STATS["fpf"] = frep
                        LEV._STATS["fpf_calls"] = _FPF.STATS
                    except Exception as e:
                        sys.stderr.write(f"[sitecustomize] FAILED to enable FPF ops: {e!r}\n")
                        raise

                def _dump():
                    p = os.environ.get("PTX_LEVER_REPORT")
                    if p:
                        try:
                            r = LEV.report()
                            r["pid"] = os.getpid()
                            try:
                                import ptx_fpf_v02 as _V

                                r["v02"] = _V.report()
                            except Exception as _e:
                                r["v02_err"] = repr(_e)
                            with open(p, "a") as fh:
                                fh.write(json.dumps(r, default=str) + "\n")
                        except Exception as e:
                            sys.stderr.write(f"[sitecustomize] report failed: {e}\n")

                atexit.register(_dump)

            real.loader.exec_module = exec_module
            _Hook._done = False  # Reset, since importlib.util.find_spec() can request a spec without importing.
            return real

    sys.meta_path.insert(0, _Hook())

# Redirect stdout to stderr for the rest of this file.
_fpf_redirect = contextlib.redirect_stdout(sys.stderr)
_fpf_redirect.__enter__()
if os.environ.get("PTX_TEMPL_DEDUPE", "0") in ("1", "recheck"):
    try:
        import ptx_addon_levers  # noqa: F401
    except Exception as e:
        print(f"[sitecustomize] ptx_addon_levers not installed: {e!r}", file=sys.stderr)

if os.environ.get("PTX_DET", "0") == "1":  # Deterministic mode also needs CUBLAS_WORKSPACE_CONFIG=:4096:8.
    try:
        import torch

        torch.use_deterministic_algorithms(True, warn_only=True)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                "[sitecustomize] PTX_DET=1: torch.use_deterministic_algorithms(True, warn_only=True); "
                "CUBLAS_WORKSPACE_CONFIG=" + str(os.environ.get("CUBLAS_WORKSPACE_CONFIG")),
                file=sys.stderr,
            )
    except Exception as e:
        print(f"[sitecustomize] PTX_DET failed: {e!r}", file=sys.stderr)
# If pairformer was already imported, the hook never fires, so patch it now.
if (
    any(os.environ.get(k) for k in _KEYS)
    and "protenix.model.modules.pairformer" in sys.modules
    and not getattr(sys.modules.get("ptx_trunk2_levers"), "_STATS", {}).get("applied")
):
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        import ptx_trunk2_levers as LEV, atexit as _ax, json as _js

        rep = LEV.apply_from_env()
        try:
            import ptx_fpf_v02 as V02

            rep02 = V02.apply_from_env()
            rep['applied'] = list(rep.get('applied', [])) + ['v02:' + str(a) for a in rep02.get('applied', [])]
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                sys.stderr.write(f"[sitecustomize] ptx_fpf_v02 optimizations: {rep02.get('applied')}\n")
        except Exception as e:
            sys.stderr.write(f"[sitecustomize] FAILED to apply the ptx_fpf_v02 optimizations: {e!r}\n")
            raise
        sys.stderr.write(f"[sitecustomize] trunk-II levers applied (direct): {rep.get('applied')}\n")

        def _dump2():
            p = os.environ.get("PTX_LEVER_REPORT")
            if p:
                r = LEV.report()
                r["pid"] = os.getpid()
                try:
                    import ptx_fpf_v02 as _V

                    r["v02"] = _V.report()
                except Exception as _e:
                    r["v02_err"] = repr(_e)
                open(p, "a").write(_js.dumps(r, default=str) + "\n")

        _ax.register(_dump2)
    except Exception as e:
        sys.stderr.write(f"[sitecustomize] FAILED to apply the trunk optimizations: {e!r}\n")
        raise

# Optional diffusion sampler optimizations, installed after InferenceRunner.init_model.
if os.environ.get("PTX_SAMPLER_GRAPH", "0") not in ("", "0") or os.environ.get("PTX_SAMPLER_HOIST", "0") not in (
    "",
    "0",
):
    try:
        import fpf_clisampler as _fcs

        _hooked = _fcs.install_hook()
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            sys.stderr.write(f"[sitecustomize] fpf_clisampler: {_hooked}\n")
    except Exception as _e:
        sys.stderr.write(
            "[sitecustomize] PTX_SAMPLER_GRAPH requested but fpf_clisampler is unavailable, falling back to the "
            f"original sampler: {_e!r}\n"
        )
try:
    _fpf_redirect.__exit__(None, None, None)
except Exception:
    pass
