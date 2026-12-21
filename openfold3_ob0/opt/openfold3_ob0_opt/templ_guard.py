"""Log how upstream OpenFold3 handles the templates declared for each query.

Upstream template functions are wrapped at import to log templates that are parsed, dropped or
unused, per chain and per template. The wrappers change no outputs.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Dict, Optional, Tuple

from .report import TAG, TEMPL_POLICY

STRUCT_MODULE = "openfold3.core.data.primitives.structure.template"
# The pipeline module holds its own references to align_template_to_query and sample_templates.
PIPELINE_MODULE = "openfold3.core.data.pipelines.sample_processing.template"
PREPROC_MODULE = "openfold3.core.data.pipelines.preprocessing.template"
POLICY: Tuple[str, str] = tuple(TEMPL_POLICY)
_SOURCE_WORDS = POLICY[1].replace("_", " ")
NOT_CONSUMED = f"templates parsed but not used for prediction (as in {_SOURCE_WORDS})"
CONSUMED_NATIVELY = f"templates parsed and used for prediction (as in {_SOURCE_WORDS})"
ALL_DUMMY = "TEMPLATE SLOTS ALL DUMMY"

CENSUS = {
    "installed": False,
    "declared": 0,
    "alive": 0,
    "input_dropped": 0,
    "ignored": 0,
    "sampled": 0,
    "real": 0,
    "dropped": 0,
    "all_dummy": 0,
    "events": [],
}
DECLARED: Dict[Tuple[str, int], dict] = {}  # Declared template inputs, keyed by (query name, chain index).
_LOCK = threading.Lock()
_CHAIN = threading.local()


_CONSUMED_BY = None


def consumed_by(fix_id: str) -> None:
    """Record that upstream fix `fix_id`, applied with `--upstream-fix`, makes inference use templates."""
    global _CONSUMED_BY
    _CONSUMED_BY = str(fix_id)


def policy() -> Tuple[str, str]:
    """Return the template policy and the upstream version or fix it comes from."""
    return ("consume", _CONSUMED_BY) if _CONSUMED_BY else POLICY


def declared_words() -> str:
    if _CONSUMED_BY:
        return f"templates parsed and used for prediction with --upstream-fix {_CONSUMED_BY}"
    return CONSUMED_NATIVELY if POLICY[0] == "consume" else NOT_CONSUMED


def _log(msg: str) -> None:
    sys.stderr.write(f"[{TAG}] {msg}\n")
    sys.stderr.flush()


def _chain_id(atom_array) -> str:
    try:
        ids = atom_array.chain_id
        return str(ids[0]) if len(ids) else "?"
    except Exception:  # noqa: BLE001
        return "?"


def drop_reason(template_cache_entry, atom_array_query_chain, atom_array_template_chain) -> str:
    """Return why upstream dropped a template for a query chain."""
    import numpy as np

    idx_map = np.asarray(template_cache_entry.idx_map)
    n_rows = int(idx_map.shape[0]) if idx_map.ndim == 2 else 0
    try:
        tmpl_res = np.unique(np.asarray(atom_array_template_chain.res_id).astype(int))
        unresolved = int((~np.isin(idx_map[:, 1].astype(int), tmpl_res)).sum()) if n_rows else 0
    except Exception:  # noqa: BLE001
        unresolved = -1
    if unresolved:
        return f"unresolved_aligned_residues={unresolved}/{n_rows}"
    try:
        n_tok = int(np.isin(np.unique(np.asarray(atom_array_query_chain.res_id)), idx_map[:, 0]).sum()) if n_rows else 0
    except Exception:  # noqa: BLE001
        n_tok = -1
    return f"residue_token_shape_mismatch={len(tmpl_res) if unresolved == 0 else '?'}/{n_tok}"


def wrap_map(orig):
    """Wrap map_token_pos_to_template_residues to log templates it silently drops."""

    def map_token_pos_to_template_residues(
        template_slices, template_cache_entry, atom_array_query_chain, atom_array_template_chain
    ):
        before = len(template_slices)
        out = orig(template_slices, template_cache_entry, atom_array_query_chain, atom_array_template_chain)
        if len(template_slices) == before:
            reason = drop_reason(template_cache_entry, atom_array_query_chain, atom_array_template_chain)
            tmpl = (
                getattr(template_cache_entry, "template_pdb_chain_id", None)
                or f"index{getattr(template_cache_entry, 'index', '?')}"
            )
            ev = {"chain": _chain_id(atom_array_query_chain), "template": str(tmpl), "reason": reason}
            with _LOCK:
                CENSUS["dropped"] += 1
                CENSUS["events"].append(ev)
            drops = getattr(_CHAIN, "drops", None)
            if drops is not None:
                drops.append(ev)
            _log(f"TEMPLATE DROPPED chain={ev['chain']} template={ev['template']} reason={reason}")
        return out

    map_token_pos_to_template_residues.__wrapped__ = orig
    map_token_pos_to_template_residues._of3opt_guard = True
    return map_token_pos_to_template_residues


def wrap_align(orig):
    """Wrap align_template_to_query to log how many sampled templates each chain keeps."""

    def align_template_to_query(*args, **kwargs):
        sampled = kwargs.get("sampled_template_data", args[0] if args else None) or {}
        query_chain = kwargs.get("atom_array_query_chain", args[5] if len(args) > 5 else None)
        n = len(sampled)
        prev = getattr(_CHAIN, "drops", None)
        _CHAIN.drops = []
        try:
            slices = orig(*args, **kwargs)
            drops = _CHAIN.drops
        finally:
            _CHAIN.drops = prev
        k = len(slices) if slices is not None else 0
        if n:
            chain = _chain_id(query_chain) if query_chain is not None else "?"
            with _LOCK:
                CENSUS["sampled"] += n
                CENSUS["real"] += k
            rows = getattr(_CHAIN, "chains", None)
            if rows is not None:
                rows.append({"chain": chain, "real": k, "sampled": n, "dropped": drops})
            _log(f"TEMPLATES chain={chain} real={k}/{n} dropped={len(drops)}")
        return slices

    align_template_to_query.__wrapped__ = orig
    align_template_to_query._of3opt_guard = True
    return align_template_to_query


# Must match the positional parameters of upstream sample_templates.
SAMPLE_PARAMS = (
    "assembly_data", "template_cache_directory", "n_templates", "take_top_k", "chain_id",
    "template_structure_array_directory", "template_file_format", "use_roda_monomer_format",
)


def _templated_chain(chain_data) -> bool:
    return (
        bool(chain_data)
        and chain_data.get("cache_entry_file_path") is not None
        and bool(chain_data.get("template_ids"))
    )


def wrap_sample(orig):
    """Wrap sample_templates to log templates ignored because no cache directory is set."""

    def sample_templates(*args, **kwargs):
        out = orig(*args, **kwargs)
        bound = dict(zip(SAMPLE_PARAMS, args))
        bound.update(kwargs)
        cid = bound.get("chain_id")
        chain_data = (bound.get("assembly_data") or {}).get(cid, {}) if cid is not None else {}
        if _templated_chain(chain_data) and bound.get("template_cache_directory") is None:
            with _LOCK:
                CENSUS["ignored"] += 1
            _log(
                f"TEMPLATES chain={cid} ids={len(chain_data['template_ids'])} sampled={len(out or {})}: {NOT_CONSUMED}"
            )
        return out

    sample_templates.__wrapped__ = orig
    sample_templates._of3opt_guard = True
    return sample_templates


def _chain_label(chain) -> str:
    ids = getattr(chain, "chain_ids", None)
    return "/".join(str(i) for i in ids) if ids else "?"


def wrap_parse(orig):
    """Wrap query parsing to record chains that declare templates."""

    def _parse_inference_query_set(self):
        with _LOCK:
            for key in [key for key in DECLARED if key[0] in self.input_set.queries]:
                del DECLARED[key]  # A script may reuse a query's name for different chains.
        declared = {}
        for qn, q in self.input_set.queries.items():
            for idx, ch in enumerate(q.chains):
                aln, cifs = getattr(ch, "template_alignment_file_path", None), getattr(ch, "template_cif_paths", None)
                if getattr(ch, "molecule_type", None) in self.moltypes and (aln is not None or cifs):
                    declared[(str(qn), idx)] = {
                        "chain": _chain_label(ch),
                        "aln": str(aln) if aln is not None else None,
                        "cif": [str(c) for c in (cifs or [])],
                        "ids": list(getattr(ch, "template_entry_chain_ids", None) or []),
                        "seq": getattr(ch, "sequence", None),
                    }
        if declared:
            with _LOCK:
                DECLARED.update(declared)
                CENSUS["declared"] += len(declared)
            _log(
                f"TEMPLATES PARSED queries={len({qn for qn, _ in declared})} chains={len(declared)}: {declared_words()}"
            )
        return orig(self)

    _parse_inference_query_set.__wrapped__ = orig
    _parse_inference_query_set._of3opt_guard = True
    return _parse_inference_query_set


def cache_entry_name(mod, ch, d: dict) -> Optional[str]:
    """Return the name upstream uses for the chain's template cache file."""
    try:
        build = getattr(mod, "build_template_cache_key", None)
        if build is not None:
            key = build(
                sequence=d.get("seq"),
                aln_path=d.get("aln"),
                cif_paths=d.get("cif") or None,
                cif_chain_ids=getattr(ch, "template_cif_chain_ids", None),
            )
        else:
            key = mod.get_sequence_hash(d["seq"]) if d.get("seq") is not None else None
    except Exception:  # noqa: BLE001
        return None
    return f"{key}.npz" if key else None


def absent_entry_reason(pre, ch, d: dict) -> str:
    """Return why a chain with declared templates has no template cache entry."""
    mod = sys.modules.get(PREPROC_MODULE)
    cache_dir = getattr(pre, "cache_directory", None)
    name = cache_entry_name(mod, ch, d) if mod is not None else None
    if name is None or cache_dir is None:
        return "preprocess_failed"
    other = getattr(mod, "get_sequence_hash", None)
    if getattr(mod, "build_template_cache_key", None) is not None and other is not None and d.get("seq") is not None:
        try:
            old = os.path.join(str(cache_dir), f"{other(d['seq'])}.npz")
            if os.path.isfile(old):
                return f"of3_keyed_cache_entry:{os.path.basename(old)}"
        except Exception:  # noqa: BLE001
            pass
    return f"cache_key_miss:{name}"


def wrap_update(orig):
    """Wrap _update_inference_query_set to log chains whose declared templates were dropped."""

    def _update_inference_query_set(self):
        orig(self)
        with _LOCK:
            declared = {k: v for k, v in DECLARED.items() if k[0] in {str(q) for q in self.input_set.queries}}
        if not declared:
            return
        alive = 0
        for (qn, idx), d in sorted(declared.items()):
            q = self.input_set.queries.get(qn) if hasattr(self.input_set.queries, "get") else self.input_set.queries[qn]
            ch = q.chains[idx]
            if getattr(ch, "template_alignment_file_path", None) is None:
                reason = absent_entry_reason(self, ch, d)
            elif not getattr(ch, "template_entry_chain_ids", None):
                reason = "no_ids_in_cache"
            else:
                alive += 1
                continue
            with _LOCK:
                CENSUS["input_dropped"] += 1
                CENSUS["events"].append({"chain": d["chain"], "template": "-", "reason": reason, "query": qn})
            _log(f"TEMPLATE INPUT DROPPED query={qn} chain={d['chain']} reason={reason}")
        with _LOCK:
            CENSUS["alive"] += alive

    _update_inference_query_set.__wrapped__ = orig
    _update_inference_query_set._of3opt_guard = True
    return _update_inference_query_set


def wrap_process(orig):
    """Wrap process_template_structures_of3 to log queries with templates sampled but none kept."""

    def process_template_structures_of3(*args, **kwargs):
        prev = getattr(_CHAIN, "chains", None)
        _CHAIN.chains = []
        try:
            out = orig(*args, **kwargs)
            rows = _CHAIN.chains
        finally:
            _CHAIN.chains = prev
        sampled = sum(r["sampled"] for r in rows)
        real = sum(r["real"] for r in rows)
        if sampled and not real:
            with _LOCK:
                CENSUS["all_dummy"] += 1
            census = " ".join(f"{r['chain']}:{r['real']}/{r['sampled']}" for r in rows)
            drops = "; ".join(f"{d['chain']}/{d['template']}:{d['reason']}" for r in rows for d in r["dropped"])
            _log(f"{ALL_DUMMY} ({census}; dropped: {drops or 'none recorded'})")
        return out

    process_template_structures_of3.__wrapped__ = orig
    process_template_structures_of3._of3opt_guard = True
    return process_template_structures_of3


def patch_struct_module(mod) -> None:
    if not getattr(mod.map_token_pos_to_template_residues, "_of3opt_guard", False):
        mod.map_token_pos_to_template_residues = wrap_map(mod.map_token_pos_to_template_residues)
    if not getattr(mod.align_template_to_query, "_of3opt_guard", False):
        mod.align_template_to_query = wrap_align(mod.align_template_to_query)
    if not getattr(mod.sample_templates, "_of3opt_guard", False):
        mod.sample_templates = wrap_sample(mod.sample_templates)


def _rebind_global(mod, struct, name, wrap) -> None:
    cur = getattr(mod, name)
    if getattr(cur, "_of3opt_guard", False):
        return
    theirs = getattr(struct, name, None) if struct is not None else None
    setattr(mod, name, theirs if theirs is not None and getattr(theirs, "_of3opt_guard", False) else wrap(cur))


def patch_pipeline_module(mod) -> None:
    struct = sys.modules.get(STRUCT_MODULE)
    _rebind_global(mod, struct, "align_template_to_query", wrap_align)
    _rebind_global(mod, struct, "sample_templates", wrap_sample)
    if not getattr(mod.process_template_structures_of3, "_of3opt_guard", False):
        mod.process_template_structures_of3 = wrap_process(mod.process_template_structures_of3)


def patch_preproc_module(mod) -> None:
    TP = mod.TemplatePreprocessor
    if not getattr(TP._parse_inference_query_set, "_of3opt_guard", False):
        TP._parse_inference_query_set = wrap_parse(TP._parse_inference_query_set)
    if not getattr(TP._update_inference_query_set, "_of3opt_guard", False):
        TP._update_inference_query_set = wrap_update(TP._update_inference_query_set)


_PATCHERS = {
    STRUCT_MODULE: patch_struct_module,
    PIPELINE_MODULE: patch_pipeline_module,
    PREPROC_MODULE: patch_preproc_module,
}


class _TemplGuardFinder:
    """Import hook that patches the upstream template modules after they load."""

    asking = False  # Guards against recursion while delegating to other finders.

    def find_spec(self, fullname, path=None, target=None):
        patch = _PATCHERS.get(fullname)
        if patch is None or self.asking:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self or type(finder).__name__ == type(self).__name__:
                continue
            try:
                self.asking = True
                spec = finder.find_spec(fullname, path, target)
            except Exception:  # noqa: BLE001
                spec = None
            finally:
                self.asking = False
            if spec is not None:
                break
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig, _patch=patch):
            _orig(module)
            _patch(module)

        spec.loader.exec_module = exec_module
        return spec


FINDER = _TemplGuardFinder()


def install() -> dict:
    """Patch loaded template modules and install the import hook. Idempotent."""
    with _LOCK:
        for name, patch in _PATCHERS.items():
            mod = sys.modules.get(name)
            if mod is not None:
                patch(mod)
        sys.meta_path[:] = [f for f in sys.meta_path if f is FINDER or type(f).__name__ != type(FINDER).__name__]
        if FINDER not in sys.meta_path:
            sys.meta_path.insert(0, FINDER)
        CENSUS["installed"] = True
    return CENSUS


def uninstall() -> None:
    with _LOCK:
        try:
            sys.meta_path.remove(FINDER)
        except ValueError:
            pass
        CENSUS["installed"] = False


def counters() -> dict:
    """Return this process's template counters.

    DataLoader workers keep their own counts.
    """
    pol, src = policy()
    return {
        "templ_guard": "on" if CENSUS["installed"] else "off",
        "templ_policy": f"{pol}({src})",
        "templ_parsed": CENSUS["declared"],
        "templ_alive": CENSUS["alive"],
        "templ_input_dropped": CENSUS["input_dropped"],
        "templ_ignored": CENSUS["ignored"],
        "templ_sampled": CENSUS["sampled"],
        "templ_real": CENSUS["real"],
        "templ_dropped": CENSUS["dropped"],
        "templ_all_dummy": CENSUS["all_dummy"],
    }
