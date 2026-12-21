"""Check that fallback exception handlers in opt_core let out-of-memory errors propagate.

Each broad handler must check `if is_oom(e): raise` first, check it after cleanup if listed in
CLEANUP_THEN_RERAISE, or be listed in NOT_REROUTES as not a fallback. Development scripts
are exempt.
"""

import ast
import os
from collections import Counter

import opt_core

PKG = os.path.dirname(opt_core.__file__)
DEV = ("selftest", "microbench", "/tests/", "_selftest")

# `_capture_body` ends the failed capture and frees its pool before re-raising OOM.
CLEANUP_THEN_RERAISE = {("capture/graphs.py", "_capture_body"): 1}

NOT_REROUTES = {
    "of3_scripts.py": ["call"],  # Cleans up after a failure, then re-raises.
    "kernels/triattn_xla/_batching.py": ["custom_vmap_available"],
    "kernels/triattn_xla/_vjp.py": ["bwd_import_error"],
    "kernels/triattn_xla/_launch.py": ["_load", "_load", "_load", "_load"],
    "kernels/trimul_xla/__init__.py": ["_cublas_selfcheck"],
    "attn/apb_core.py": ['kernel'],
    "kernels/apb/l3a/fab_batched.py": ['<module>'],
    "kernels/apb/fpf_apb/apb_triton.py": ['<module>'],
    "kernels/apb/fpf_apb/install.py": ['install_atom_attn', 'install_dit_attn', 'install_pf_attn'],
    "kernels/apb/ef2/ef2_pairbias_attn.py": ['<module>'],
    "kernels/ln/ef2/ef2_fused_ln.py": ['<module>'],
    "kernels/ln/exactln/cubind.py": ['_e', '_e', '_nvrtc_candidates'],
    "attn/pair_fused.py": ['_carried', '_carried', '_impl_string', '_stack', 'describe', 'pack_triattn_weights'],
    "attn/sdpa_bias.py": ['available_backends'],
    "attn/shared_bias_attn.py": ['ledger', 'triton2_dot_shim', 'triton_major', 'triton_major'],
    "autoload.py": ['_apply', '_before_body', '_fire', '_fire', '_real_spec', 'install'],
    "capture/graphs.py": [
        '_capture_and_answer', '_capture_body', '_capture_body', '_capture_body', '_capture_body', '_capture_body',
        '_capture_body', '_release', '_release', '_torch', 'allocator_health_probe', 'end_dangling_capture',
        'end_dangling_capture', 'numerics_mode', 'release_failed_capture_pool', 'release_failed_capture_pool',
        'release_failed_capture_pool', 'reset', 'reset', 'reset_generator_capture_state',
        'reset_generator_capture_state', 'reset_generator_capture_state', 'rng_health_probe',
    ],
    "capture/hoist.py": ['capturing'],
    "of3_sampler/rollout_memo.py": ['_capturing', '_enter_rollout', 'active', 'arm_boundary', 'drop_all', 'refuse_all'],
    "capture/xla_cache.py": ['_jax', '_ser', 'enable_persistent_cache', 'stack_identity', 'stack_identity'],
    "of3_sampler/apb_trunk.py": ['census_line'],
    "of3_sampler/dit_glue.py": ['census_line'],
    "of3_sampler/dit_rows.py": ['resolve_apb_core', "resolve_apb_core", "_stack_word"],
    "diffusion_loop/rng.py": ['_is_default_generator', '_position'],
    "gates.py": ['core_pin_check', 'dist_version', 'nvidia_smi_probe', 'run_gates'],
    "host/coldstart.py": ['fast_exit'],
    "host/memo.py": ['_disk_read', '_disk_write', '_disk_write'],
    "host/outputs.py": [
        '__del__', '__init__', '__init__', '_exit_guard', '_guard', '_rebuild', '_run', '_serve', '_serve', '_serve',
        '_serve_loop', '_wait', '_worker_main', '_worker_main', 'snapshot', 'submit', 'submit', 'submit',
    ],
    "host/workers.py": ['__init__', '_fill', '_take', 'close'],
    "host_cache/bg_writer.py": ['__del__', '_drain', '_guard', 'submit', 'submit'],
    "host_cache/resident.py": ['run_items', 'run_items'],
    "instances.py": ['find_spec'],
    "jax_arch.py": ['jax_device_memory'],
    "jax_design/pcc.py": ['backend_initialized', 'in_force'],
    "kernels/flash_triattn.py": ['<module>', '<module>', '_launch_generic'],
    "kernels/flash_triattn_serve.py": [
        '_compute_dtype_name',
        'kernel_impl',
        'kernel_module',
        'probe',
        'probe',
        'probe',
    ],
    "kernels/fpf_glue_v2/__init__.py": ['_dump', '_triton_mm', 'install', 'resolve_cells'],
    "kernels/fpf_glue_v2/kernels.py": ['<module>', '<module>', '_range_supports'],
    "kernels/fpf_mkpf/__init__.py": ['_eligible_triatt_shape', '_triton_mm', 'install'],
    "kernels/fpf_mkpf/_engine_adapter.py": ['_rebind_levers_prologue'],
    "kernels/fpf_mkpf/kernels.py": ['<module>', '<module>', '<module>', '_range_supports'],
    "kernels/fpf_pallas_serve.py": ['compute_capability', 'jax_line', 'probe', 'probe', 'probe'],
    "kernels/fpf_transition/transition.py": ['<module>', '<module>', '<module>', '_weights'],
    "kernels/transition/__init__.py": [
        '_try_stack', 'carried_module', '_liger_silu_mul', '_census', '_cc_memo', '_note_stepped_aside',
        '_note_substituted', '_note_refused_in_capture',
    ],
    "kernels/transition/esm/ef2_autograd_kernels.py": ['<module>', '<module>', '<module>', '<module>'],
    "kernels/transition/esm/ef2_pair_v2.py": ['_t15_bind_resolve'],
    "kernels/transition/flash_sm90a/__init__.py": ['install'],
    "kernels/fpf_triatt_epi/epilogue.py": ['<module>', '<module>', '<module>'],
    "kernels/fpf_triatt_k2b/flash_triattn_k2.py": ['<module>', '<module>', '_launch_generic', '_pf_load_device_table'],
    "kernels/fpf_triatt_k2b/triatt_k2b.py": [
        '<module>',
        '<module>',
        '_launch_generic',
        '_pf_load_device_table',
        '_triton_ge',
    ],
    "kernels/fpf_triatt_pro/triatt.py": ['<module>', '<module>'],
    "kernels/fpf_trimul_v4/cells.py": ['triton_mm'],
    "kernels/fpf_trimul_v4/trimul.py": ['_report'],
    "kernels/lnl_fused.py": ['_cc_key', '_tile_table', 'autotune_report'],
    "kernels/pallas_attn/af2_flash_pallas.py": ['make_flash_attention'],
    "kernels/pallas/cd_layers/layers_ln.py": ['<module>', '<module>', '_require'],
    "kernels/pallas/cd_layers/layers_opm.py": ['<module>', '_require'],
    "kernels/pallas/cd_layers/layers_transition.py": ['_require'],
    "kernels/pallas/rowshared_flash_pallas.py": ['_carried_kernel', 'make_rowshared_attention'],
    "kernels/pallas/serve.py": ['_attention_row_at', '_attention_row_at', '_tokamax', "_walk", "_walk"],
    "kernels/pallas_attn_serve.py": [
        '_load_kernel',
        'kernel_impl',
        'probe',
        'probe',
        'probe',
        'probe',
        'served_attention_call',
    ],
    "kernels/rfd_layernorm.py": ['<module>'],
    "kernels/triattn/triattn_native/__init__.py": ['_module'],
    "kernels/triattn/triattn_native/pkg/v11/test_pkg.py": [
        'env_record',
        'env_record',
        'env_record',
        'env_record',
        'run_case',
        'verify',
    ],
    "kernels/triattn/triattn_native/pkg/v11/tools/build_prebuilt.py": ['_ver'],
    "kernels/triattn/triattn_native/pkg/v11/triattn_pkg/_face.py": ['_has_toolkit', '_has_toolkit', 'prebuilt_status'],
    "kernels/triattn_exact/cuda_mma/__init__.py": ['<module>', 'build', 'device_class', 'supports', 'supports'],
    "kernels/triattn_exact/_prebuilt/__init__.py": ['source_fingerprint'],
    "kernels/triattn_exact/_prebuilt/cuda_mma.py": ['supports'],
    "kernels/triattn_exact/_prebuilt/driver.py": ['_chk', '_chk2'],
    "kernels/triattn_exact/face.py": [
        '_compile_opaque',
        '_compile_opaque',
        '_route',
        '_selfcheck',
        '_selfcheck',
        'select_routes',
        'triangle_attention',
    ],
    "kernels/triattn/cuda_sm90a/__init__.py": ['install'],
    "kernels/triattn/headsplit/__init__.py": ['_install_prologue', '_narrow_head', '_write_report', 'install'],
    "kernels/trimul/__init__.py": [
        'cueq_version',
        'preload',
        'stock_preload_once',
        '_census',
        '_census_stepaside',
        '_native_token',
    ],
    "_pystack.py": ['padded_call', 'guarded_import'],
    "warm.py": ['warm_imports', 'warm_imports', 'warm_imports', 'warm_imports', '_unavailable', 'auto_warm'],
    "kernels/trimul/tx_sm90a/trimul.py": ['_report'],
    "kernels/trimul/tx_sm90a/trimul_exact.py": ['_report'],
    "kernels/trimul/esm_v61/__init__.py": ['_install'],
    "kernels/trimul/esm_v61/pkg/v6.1/python/face.py": ['describe'],
    "kernels/trimul/esm_v61/pkg/v6.1/src/ef2_trimul_v6.py": ['_jit_dir'],
    "kernels/trimul/native/__init__.py": [
        '_device_key', 'face', 'face', 'install', 'module', 'stamp_dirs', 'stamp_dirs', 'stamp_dirs',
        'stamp_facts', 'stamp_facts',
    ],
    "kernels/trimul/native/pkg/v5/python/trimul_native/_driver.py": ['error_name', 'error_name'],
    "kernels/trimul/native/pkg/v5/python/trimul_native/build.py": [
        '_naming',
        '_naming',
        'build_unit',
        'compute_serves',
    ],
    "kernels/trimul/native/pkg/v5/python/trimul_native/face.py": ['_notice', '_notice', 'check', 'serve'],
    "kernels/trimul/native/pkg/v5/python/trimul_native/manifest.py": ['elf_facts'],
    "kernels/trimul/native/pkg/v5/python/trimul_native/vectors.py": ['_cueq_fn', 'make', 'replay'],
    "lost.py": ["relay"],
    "mem/allocator.py": ['jax_state'],
    "mem/budget.py": ['device_free_bytes'],
    "mem/jax_mem.py": ['_set_child', '_set_child', '_set_child'],
    "mem/offload.py": ['cudart', 'cudart', 'cudart'],
    "mem/peak.py": [
        '_after_fork_in_child', '_after_fork_in_child', '_at_exit', '_at_exit', '_jax_backend_ready', '_loop',
        '_register_at_fork', '_register_at_fork', '_torch_cuda_ready', 'boot', 'boot', 'install_pth', 'tick', 'tick',
    ],
    "mem/registry.py": ['setting'],
    "mem/rowpair/__init__.py": ['visible_gpus'],
    "mem/rowpair/_torch.py": ['_load'],
    "mem/rowpair/census.py": ['_emit', '_emit', '_rank_world', '_top_storages', '_top_storages', 'mark', 'mark'],
    "mem/rowpair/ckpt.py": ['_save', 'body', 'list_complete', 'phase', 'rng_state', 'save_tag', 'set_rng_state'],
    "mem/rowpair/dist.py": ['_hard_exit', '_leave_at_exit', '_who', '_who', 'call', 'host_wait', 'watch'],
    "mem/rowpair/evidence.py": ['_impl'],
    "mem/rowpair/launch.py": ['_pdeathsig', '_teardown', '_teardown', '_worker', '_worker', '_worker'],
    "mem/rowpair/msa_host.py": ['is_pinned', 'sync_host_features_', 'to_host'],
    "mem/rowpair/triatt.py": ['attention_core', 'attention_core'],
    "mem/rowpair/trimul_fused.py": ['_resolve', '_resolve', '_resolve_rows', '_resolve_rows', 'describe'],
    "mem/rowpair_jax/_lazy.py": ['haiku', 'jax', 'np', 'shard_map_impl', 'sharding'],
    "mem/rowpair_jax/alphafold.py": ['install'],
    "mem/rowpair_jax/alphafold_heads.py": ['install_heads'],
    "mem/rowpair_jax/haiku.py": ['_internal_state_cm', 'wrap_method'],
    "mem/rowpair_jax/mesh.py": ['build', 'device_facts'],
    "mem/torch_alloc.py": ['effective', 'torch_state'],
    "mem/rowpair/structure_first.py": ['capture', 'naming'],
    "mem/torch_hostpair.py": ['_itemsize', 'alloc_counted', 'host_cache_trim', 'host_cached_bytes'],
    "mem/torch_rowchunk.py": ['_storage_ptr', 'release', 'torch_module'],
    "kernels/triattn/__init__.py": ['_census'],
    "kernels/apb/__init__.py": ['_census', '_rows_census'],
    "kernels/ln/__init__.py": ['_census'],
    "ops/_fallback.py": ["<module>"],
    "tools/graph_audit/audit.py": ["audit_capture_safety"],
    "ops/msa_opm/__init__.py": ["_tma_available", "device_cc"],
    "ops/msa_pwa2/__init__.py": ["<module>"],
    "kernels/pallas/__init__.py": ['_census', 'census_stepaside'],
    "kernels/triattn_xla/__init__.py": ['_census'],
    "process.py": ['pump'],
    "report.py": ['_print_exit_tally', '_print_exit_tally', 'forced_exit'],
    "cell_census.py": ['_arm_atexit', 'record', 'write', '_atexit_print'],
    "seq/det_torch.py": ['_cuda_initialised'],
    "seq/hostio.py": ['_emit', '_loop', '_loop'],
    "seq/lut.py": ['_np'],
    "seq/warm_witness.py": ['install', 'install', 'uninstall'],
    "testing.py": ['body', 'body', 'run_ranks'],
    "trimul.py": ['_cache', '_resolved_from'],
}


def _handlers():
    out = []
    for root, dirs, files in os.walk(PKG):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", "tests")]
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            path = os.path.join(root, f)
            rel = os.path.relpath(path, PKG)
            if any(g in rel for g in DEV):
                continue
            tree = ast.parse(open(path, encoding="utf-8").read())
            parents = {}
            for node in ast.walk(tree):
                for ch in ast.iter_child_nodes(node):
                    parents[ch] = node

            def encl(n):
                while n in parents:
                    n = parents[n]
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        return n.name
                return "<module>"

            for node in ast.walk(tree):
                if not isinstance(node, ast.ExceptHandler):
                    continue
                t = node.type
                names = (
                    ["<bare>"]
                    if t is None
                    else [
                        getattr(e, "id", getattr(e, "attr", "?")) for e in (t.elts if isinstance(t, ast.Tuple) else [t])
                    ]
                )
                if any(n in ("<bare>", "Exception", "BaseException") for n in names):
                    out.append((rel, encl(node), node))
    return out


def _is_oom_raise(stmt, name):
    t = getattr(stmt, "test", None)
    return (
        isinstance(stmt, ast.If)
        and isinstance(t, ast.Call)
        and getattr(t.func, "id", None) == "is_oom"
        and len(t.args) == 1
        and getattr(t.args[0], "id", None) == name
        and len(stmt.body) == 1
        and isinstance(stmt.body[0], ast.Raise)
    )


def _lazy_oom_import(stmt):
    return (
        isinstance(stmt, ast.ImportFrom)
        and (stmt.module == "opt_core.oom" or (stmt.module == "oom" and (stmt.level or 0) > 0))
        and any(a.name == "is_oom" for a in stmt.names)
    )


def _asks_first(handler):
    body = list(handler.body)
    if body and _lazy_oom_import(body[0]):
        body = body[1:]
    return bool(body) and _is_oom_raise(body[0], handler.name)


def _asks_after_cleanup(handler):
    return any(_is_oom_raise(s, handler.name) for s in handler.body)


def served_reroutes():
    """Return (path, function, line) for each handler that re-raises OOM errors."""
    return sorted(
        (rel, fn, node.lineno)
        for rel, fn, node in _handlers()
        if _asks_first(node) or ((rel, fn) in CLEANUP_THEN_RERAISE and _asks_after_cleanup(node))
    )


def test_every_broad_handler_asks_is_oom_first_or_is_a_named_non_reroute():
    seen = Counter()
    cleanup = Counter()
    asking = []
    for rel, fn, node in _handlers():
        if _asks_first(node):
            asking.append((rel, fn))
        elif (rel, fn) in CLEANUP_THEN_RERAISE and _asks_after_cleanup(node):
            cleanup[(rel, fn)] += 1
            asking.append((rel, fn))
        else:
            seen[(rel, fn)] += 1
    expected = Counter()
    for rel, fns in NOT_REROUTES.items():
        for fn in fns:
            expected[(rel, fn)] += 1
    unexpected = sorted((k, n - expected.get(k, 0)) for k, n in seen.items() if n > expected.get(k, 0))
    stale = sorted((k, n - seen.get(k, 0)) for k, n in expected.items() if n > seen.get(k, 0))
    assert unexpected == [], "broad handlers that neither call is_oom first nor are listed exceptions: %r" % unexpected
    assert stale == [], "listed handlers not found in the checkout (remove them from the table): %r" % stale
    assert dict(cleanup) == CLEANUP_THEN_RERAISE, dict(cleanup)
    assert len(asking) == 77, asking


def test_no_second_out_of_memory_classifier_in_the_package():
    hits = []
    for root, dirs, files in os.walk(PKG):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", "tests")]
        for f in files:
            if f.endswith(".py") and os.path.join(root, f) != os.path.join(PKG, "oom.py"):
                if "def is_oom" in open(os.path.join(root, f), encoding="utf-8").read():
                    hits.append(os.path.relpath(os.path.join(root, f), PKG))
    assert hits == [], hits
