"""Install the CUDA-graphed diffusion sampler in the Protenix CLI.

Wraps InferenceRunner.init_model so the optimizations apply to the constructed model. Enabled by
PTX_SAMPLER_GRAPH=1. PTX_SAMPLER_HOIST=1 also hoists step-invariant work out of the diffusion steps.
"""

from __future__ import annotations
import os, sys, json, atexit, time, contextlib

ST = {
    "requested": False,
    "installed": False,
    "why": None,
    "graph": False,
    "hoist": False,
    "pool": None,
    "max_tokens": 0,
    "pool_gb": 0.0,
    "install_s": None,
    "infopt_graphs": None,
    "dit_hoist": None,
    "det": os.environ.get("PTX_DET", "0") == "1",
}
_H = {"loop": None, "hoist": None, "model": None}

_GRAPH = os.environ.get("PTX_SAMPLER_GRAPH", "0") not in ("", "0")
_HOIST = os.environ.get("PTX_SAMPLER_HOIST", "0") not in ("", "0")
_POOL = os.environ.get("PTX_SAMPLER_GRAPH_POOL", "private")
_MAXTOK = int(os.environ.get("PTX_SAMPLER_GRAPH_MAXTOK", "0") or 0)
_POOL_GB = float(os.environ.get("PTX_SAMPLER_GRAPH_POOL_GB", "0") or 0)


def _say(msg):
    print(f"[fpf_clisampler] {msg}", file=sys.stderr, flush=True)


def report() -> dict:
    d = dict(ST)
    try:
        lp = _H["loop"]
        if lp is not None and hasattr(lp, "summary"):
            s = lp.summary()
            d["sampler"] = {k: v for k, v in (s.items() if isinstance(s, dict) else []) if k != "events"}
            if hasattr(lp, "prep"):
                from infopt_graphs.protenix import sampler_prep as _sp

                d["prep"] = lp.prep.describe()
                d["reach"] = lp.prep.describe_reach()
                d["prep_poison"] = _sp.poison_status()
                d["prep_stats"] = _sp.report()
            if isinstance(s, dict) and s.get("events"):
                d["sampler_events_head"] = [str(e)[:200] for e in s["events"][:6]]
    except Exception as e:
        d["sampler_summary_err"] = repr(e)[:200]
    try:
        h = _H["hoist"]
        if h is not None:
            d["hoist_stats"] = {k: getattr(h, k) for k in ("installed", "n_token_blocks", "mode") if hasattr(h, k)}
            for k in ("stats", "STATS"):
                v = getattr(h, k, None)
                if isinstance(v, dict):
                    d["hoist_stats"].update({kk: vv for kk, vv in v.items() if isinstance(vv, (int, float, str, bool))})
    except Exception as e:
        d["hoist_summary_err"] = repr(e)[:200]
    try:
        from . import policy as _policy

        d["policy"] = _policy.summary()
    except Exception as e:
        d["policy_err"] = repr(e)[:200]
    return d


def _install_on_model(model) -> str:
    t0 = time.perf_counter()
    ST["requested"] = True
    ST["graph"] = _GRAPH
    ST["hoist"] = _HOIST
    ST["pool"] = _POOL
    ST["max_tokens"] = _MAXTOK
    ST["pool_gb"] = _POOL_GB
    if not _GRAPH:
        ST["why"] = "PTX_SAMPLER_GRAPH not set" + (" (PTX_SAMPLER_HOIST needs it)" if _HOIST else "")
        return "off(" + ST["why"] + ")"
    try:
        import torch

        if not torch.cuda.is_available():
            ST["why"] = "no cuda"
            return "off(no cuda)"
    except Exception as e:
        ST["why"] = f"torch: {e!r}"
        return "off(torch)"
    # Fast LayerNorm must be patched to launch on the capture stream, or graph replay skips it.
    if os.environ.get("LAYERNORM_TYPE", "") == "fast_layernorm":
        try:
            import protenix.model.layer_norm.layer_norm as LN

            ok_ln = bool(getattr(LN, "_infopt_stream_patched", False))
        except Exception as e:
            ok_ln = False
            ST["why"] = f"LN import: {e!r}"
        if not ok_ln:
            try:  # Try to apply the fast LayerNorm stream patch here.
                from fpf_stackgraph.stackgraph import ensure_stream_ln

                ok_ln = bool(ensure_stream_ln()) and bool(
                    getattr(LN, "_infopt_stream_patched", False) or os.environ.get("LAYERNORM_TYPE") != "fast_layernorm"
                )
            except Exception as e:
                ST["why"] = f"ensure_stream_ln: {e!r}"[:200]
        if not ok_ln:
            ST["why"] = (
                ST["why"] or ""
            ) + " | stream-correct fast-LN not installed in this process -> refusing sampler graphs"
            return "off(" + ST["why"].strip(" |") + ")"
    try:
        import infopt_graphs
        from infopt_graphs.protenix import install as _gi

        ST["infopt_graphs"] = (
            f"{getattr(infopt_graphs, '__version__', '?')}@{os.path.dirname(getattr(infopt_graphs, '__file__', '?'))}"
        )
    except Exception as e:
        ST["why"] = f"infopt_graphs not importable (put the kit's src dir on PYTHONPATH): {e!r}"[:300]
        return "off(" + ST["why"] + ")"
    try:
        handles = _gi(
            model,
            sampler=True,
            trunk=False,
            pool=_POOL,
            max_pool_bytes=int(_POOL_GB * 1e9),
            max_tokens=_MAXTOK,
            fastln_stream_fix=False,
        )
    except TypeError:
        handles = _gi(model, sampler=True, trunk=False, pool=_POOL, fastln_stream_fix=False)
    loop = handles.get("sampler") if isinstance(handles, dict) else None
    if loop is None:
        ST["why"] = (
            "infopt_graphs.install returned no sampler handle "
            f"({list(handles) if isinstance(handles, dict) else handles})"
        )
        return "off(" + ST["why"] + ")"
    _H["loop"] = loop
    _H["model"] = model
    hoist_s = "off"
    if _HOIST:
        try:
            import dit_hoist

            ST["dit_hoist"] = os.path.abspath(getattr(dit_hoist, "__file__", "?"))
            _H["hoist"] = dit_hoist.install(model, sampler=loop)
            hoist_s = f"on(n_token_blocks={getattr(_H['hoist'], 'n_token_blocks', '?')})"
        except Exception as e:
            ST["why"] = f"dit_hoist install failed, using CUDA graphs without it: {e!r}"[:300]
            _say("WARNING: " + ST["why"])
            hoist_s = "FAILED"
    try:  # Install the sampler's memory policy, which does nothing unless configured.
        from . import policy as _policy

        pol_s = _policy.install(loop, _H["hoist"])
    except Exception as e:
        pol_s = f"policy:FAILED({e!r})"[:200]
        ST["why"] = (ST["why"] or "") + " | " + pol_s
    ST["policy"] = pol_s
    ST["installed"] = True
    ST["install_s"] = round(time.perf_counter() - t0, 2)
    prep_s = (loop.prep.describe() + "; reach=" + loop.prep.describe_reach()) if hasattr(loop, "prep") else "n/a"
    ST["prep"] = prep_s
    return (
        f"on(sampler graph: infopt_graphs {ST['infopt_graphs']}; pool={_POOL}; max_tokens={_MAXTOK or 'all'}; "
        f"pool_gb={_POOL_GB or 'count'}; hoist={hoist_s}; prep={prep_s}; {pol_s}; "
        f"det={'ALLOWED(test-only)' if ST['det'] else 'n/a'}; {ST['install_s']} s)"
    )


def _wrap_runner_class(RI):
    if getattr(RI.InferenceRunner, "_fpf_clisampler", False):
        return
    orig = RI.InferenceRunner.init_model

    def init_model(self, *a, **k):
        r = orig(self, *a, **k)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                msg = _install_on_model(self.model)
        except Exception as e:  # Fall back to the upstream sampler.
            ST["why"] = f"install error: {e!r}"[:300]
            msg = "off(" + ST["why"] + ")"
        if not msg.startswith("on(") or "FAILED" in msg or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _say("SAMPLER:" + msg)
        return r

    RI.InferenceRunner.init_model = init_model
    RI.InferenceRunner._fpf_clisampler = True


def install_hook() -> str:
    """Hook runner.inference so the sampler optimizations install when the model is built."""
    if "runner.inference" in sys.modules:
        _wrap_runner_class(sys.modules["runner.inference"])
        return "hook(direct)"
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        _done = False

        def find_spec(self, fullname, path, target=None):
            if fullname != "runner.inference" or _Finder._done:
                return None
            _Finder._done = True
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
                _say("WARNING: runner.inference spec not found, skipping sampler optimizations")
                return None
            _oexec = real.loader.exec_module

            def _exec(module, _orig=_oexec):
                _orig(module)
                _Finder._done = True
                if module.__name__ == "runner.inference":
                    try:
                        _wrap_runner_class(module)
                    except Exception as e:
                        _say(f"WARNING: could not wrap InferenceRunner.init_model: {e!r}")

            real.loader.exec_module = _exec
            _Finder._done = False  # Reset, since importlib.util.find_spec() can request a spec without importing.
            return real

    sys.meta_path.insert(0, _Finder())
    return "hook(meta_path)"


def _atexit():
    try:
        if ST["requested"] or _GRAPH or _HOIST:
            r = report()
            s = r.get("sampler") or {}
            pol = r.get("policy") or {}
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _say(
                    f"SUMMARY installed={ST['installed']} graph={ST['graph']} hoist={ST['hoist']} det={ST['det']} "
                    f"why={ST['why']} policy={pol.get('words', '-')} "
                    f"admit={','.join(f'{k}:{v}' for k, v in (pol.get('verdicts') or {}).items()) or '-'} "
                    f"releases={pol.get('releases', 0)} misses={pol.get('admit_misses', 0)} "
                    f"sampler={json.dumps(s, default=str)[:600]} "
                    f"hoist_stats={json.dumps(r.get('hoist_stats'), default=str)[:300]}"
                )
            p = os.environ.get("PTX_LEVER_REPORT", "")
            if p:
                with open(p, "a") as fh:
                    fh.write(json.dumps({"clisampler": r, "pid": os.getpid()}, default=str) + "\n")
    except Exception:
        pass


atexit.register(_atexit)
