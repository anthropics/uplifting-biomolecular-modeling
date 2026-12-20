"""CPU tests for source checksums, the PAE hook, the kernel probe and determinism settings."""

import importlib.util, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def _check_pins():
    spec = importlib.util.spec_from_file_location("check_pins", os.path.join(KIT, "stock", "check_pins.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_tree_digest_ignores_build_metadata_but_not_source_edits():
    cp = _check_pins()
    src = os.path.join(KIT, "stock", "src")
    d0 = cp.tree_digest(src)
    tmp = tempfile.mkdtemp(prefix="afo_src_")
    root = os.path.join(tmp, "src")
    shutil.copytree(
        src, root, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info", "build", "dist", ".eggs")
    )
    try:
        assert cp.tree_digest(root) == d0
        os.makedirs(os.path.join(root, "src", "atlasfold.egg-info"), exist_ok=True)
        open(os.path.join(root, "src", "atlasfold.egg-info", "PKG-INFO"), "w").write("Metadata-Version: 2.1\n")
        os.makedirs(os.path.join(root, "build", "lib"), exist_ok=True)
        open(os.path.join(root, "build", "lib", "x.py"), "w").write("x = 1\n")
        os.makedirs(os.path.join(root, "src", "atlasfold", "__pycache__"), exist_ok=True)
        open(os.path.join(root, "src", "atlasfold", "__pycache__", "a.cpython-311.pyc"), "wb").write(b"\0")
        assert cp.tree_digest(root) == d0, "build metadata / bytecode must not move the digest"
        py = next(
            os.path.join(dp, f)
            for dp, dn, fn in os.walk(os.path.join(root, "src", "atlasfold"))
            for f in fn
            if f.endswith(".py")
        )
        open(py, "a").write("\n# edit\n")
        assert cp.tree_digest(root) != d0, "a source edit must move the digest"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_pae_stream_is_monomer_only_and_says_na_on_multimer():
    from atlasfold.model.network import confidence_head as CH
    from atlasfold_opt.hooks import pae as P

    ins = P.install("exact", "atlasfold-opt", {})
    try:
        assert ins.applied and ins.facts.get("scope") == "monomer-only"
        assert hasattr(CH.ConfidenceHead_Multimer.forward, "__wrapped_stock__")
        assert "reason=" not in ins.lines[0]() or "no_calls" in ins.lines[0]()
        ins.facts["multimer_calls"][0] += 3  # Simulate three calls to the multimer confidence head.
        line = ins.lines[0]()
        assert "state=skipped" in line and "reason=n/a:monomer_only" in line and "x3" in line, line
    finally:
        CH.ConfidenceHead_Monomer.forward = CH.ConfidenceHead_Monomer.forward.__wrapped_stock__
        CH.ConfidenceHead_Multimer.forward = CH.ConfidenceHead_Multimer.forward.__wrapped_stock__
        from atlasfold.model.utils import confidence_metrics as CM
        import importlib

        importlib.reload(CM)


def test_check_verb_kernel_probe_routes_before_route_check():
    from atlasfold_opt.cli import kernel_probe

    rows = kernel_probe()
    assert rows and all(r["ok"] is True for r in rows if r["ok"] is not None), rows
    assert not any(r["kernel"] == "fpf_trimul_v4" for r in rows), rows
    assert any(r["kernel"] == "flash_triattn" and r.get("routed") for r in rows), rows
    assert "FPF_TRIMUL_V4_CELLS" not in os.environ or "atlasfold_opt" not in os.environ["FPF_TRIMUL_V4_CELLS"]


def test_det_adds_one_variable_to_the_stock_subprocess():
    from atlasfold_opt import det as D

    assert D.env_for_subprocess(1) == {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"} and D.env_for_subprocess(0) == {}
