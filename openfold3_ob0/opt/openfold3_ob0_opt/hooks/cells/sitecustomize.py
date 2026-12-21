# Import hook that installs the optimizations after the OpenFold3 model module executes.
#
# OPENFOLD3_OB0_OPT_PAIR_CHAIN names another hook directory whose sitecustomize.py runs after this one.
import importlib.abc
import os
import sys

_TARGET = "openfold3.projects.of3_all_atom.model"
_ON = any(
    bool((os.environ.get(k) or "").strip())
    for k in (
        "OPENFOLD3_OB0_OPT_PAIR",
        "OPENFOLD3_OB0_OPT_DIT",
        "OPENFOLD3_OB0_OPT_ROLLOUT",
        "OPENFOLD3_OB0_OPT_DIT_GLUE",
        "OPENFOLD3_OB0_OPT_TOKEN_AGG",
        "OPENFOLD3_OB0_OPT_ATOM_HOIST",
        "OPENFOLD3_OB0_OPT_ATOM_WINDOW",
        "OPENFOLD3_OB0_OPT_APB_TRUNK",
        "OPENFOLD3_OB0_OPT_CASTCACHE",
        "OPENFOLD3_OB0_OPT_EXACTLN",
        "OPENFOLD3_OB0_OPT_LN_PROVIDER",
        "OPENFOLD3_OB0_OPT_APB_HOIST",
        "OPENFOLD3_OB0_OPT_TRUNK_GRAPH",
        "OPENFOLD3_OB0_OPT_POST_RELEASE",
        "OPENFOLD3_OB0_OPT_TUNER_GUARD",
        "OPENFOLD3_OB0_OPT_TEMPL_EMBED",
        "OPENFOLD3_OB0_OPT_POSTFWD_MEM",
        "OPENFOLD3_OB0_OPT_LOADER_WORKERS",
        "OPENFOLD3_OB0_OPT_TRIATT_EXACT",
        "OPENFOLD3_OB0_OPT_TRIMUL_EXACT",
        "OPENFOLD3_OB0_OPT_TRIMUL_EXACT_FORM",
        "OPENFOLD3_OB0_OPT_TRANSITION_EXACT",
    )
)


class _PostImportFinder(importlib.abc.MetaPathFinder):
    _target = _TARGET  # Read by openfold3_ob0_opt.hooks.installed().

    def __init__(self):
        self._done = False
        self._busy = False

    def find_spec(self, name, path=None, target=None):
        if name != _TARGET or self._done or self._busy:
            return None
        self._busy = True
        try:
            spec = None
            for finder in sys.meta_path:  # Get the spec from the other finders, then wrap its loader.
                if finder is self:
                    continue
                try:
                    spec = finder.find_spec(name, path, target)
                except Exception:
                    spec = None
                if spec is not None:
                    break
        finally:
            self._busy = False
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module, _orig=orig_exec):
            _orig(module)
            self._done = True
            from openfold3_ob0_opt.cells import (
                apb_hoist,
                apb_trunk,
                atom_hoist,
                atom_window,
                castcache,
                dit_attn,
                dit_glue,
                exactln,
                ln_provider,
                loader_workers,
                pairfused,
                post_release,
                postfwd_mem,
                rollout,
                templ_embed,
                token_agg,
                transition_exact,
                triatt_exact,
                trimul_exact,
                trunk_graph,
                tuner_guard,
            )

            pairfused.install()
            apb_trunk.install()
            templ_embed.install()
            rollout.install()
            dit_attn.install()
            dit_glue.install()
            token_agg.install()
            atom_window.install()
            atom_hoist.install()
            castcache.install()
            exactln.install()
            ln_provider.install()
            apb_hoist.install()
            trunk_graph.install()
            post_release.install()
            tuner_guard.install()
            postfwd_mem.install()
            loader_workers.install()
            triatt_exact.install()
            trimul_exact.install()
            transition_exact.install()

        spec.loader.exec_module = exec_module
        return spec


if _ON:
    sys.meta_path.insert(0, _PostImportFinder())

_chain = os.environ.get("OPENFOLD3_OB0_OPT_PAIR_CHAIN", "")
if _chain:
    _hook = os.path.join(_chain, "sitecustomize.py")
    if not os.path.isfile(_hook):
        raise RuntimeError(
            f"[openfold3_ob0-opt/pairfused] OPENFOLD3_OB0_OPT_PAIR_CHAIN={_chain!r}: sitecustomize.py "
            "not found in this directory"
        )
    if _chain not in sys.path:
        sys.path.insert(1, _chain)
    with open(_hook) as _file:
        _source = _file.read()
    exec(compile(_source, _hook, "exec"), {"__name__": "openfold3_ob0_opt_hook_trunk_kernels", "__file__": _hook})
