"""Check that resolve() probes the `k1` dependencies only when `k1` is wanted."""

import os, sys, json, subprocess, textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
KIT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kit")


def _resolve_in_child(cls, extra_env=None, fake_torch=False):
    # Simulate this GPU class.
    env = dict(os.environ)
    env.update(extra_env or {})
    env["CHROMBPNET_FASTKIT_GPU_CLASS_OVERRIDE"] = cls
    code = textwrap.dedent("""
    import sys, json; sys.path.insert(0, %r)
    from chrombpnet_fastkit import fastdefault as fd
    assert fd.detect_gpu()[0] == %r and fd.detect_gpu()[2] == fd._CLASS_CC[%r], fd.detect_gpu()
    if %r: fd._torch_stack = lambda kit_root: (True, {"torch": "2.4.1+cu124", "triton": "3.0.0", "source": "fake", "present": True})
    r = fd.resolve(kit_root=%r)
    print("RES " + json.dumps({"forward": r["forward"], "k1_wanted": r["k1_wanted"], "probe": r["torch_stack"].get("probe"), "present": r["torch_stack"].get("present"), "fixed": r["fixed_cost_s"], "why": r["forward_reason"][:200]}))
    """) % (HERE, cls, cls, fake_torch, KIT)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env, timeout=180)
    lines = [l for l in out.stdout.split("\n") if l.startswith("RES ")]
    assert lines, out.stdout[-600:] + out.stderr[-900:]
    return json.loads(lines[-1][4:])


def test_no_probe_on_a_stock_route_class():
    r = _resolve_in_child("A100", {"TF_DETERMINISTIC_OPS": "1"})
    assert r["forward"] == "tf_function" and r["k1_wanted"] is False, r
    assert r["fixed"]["k1_stack_import_and_probe"] == 0.0 and "skipped" in str(r["probe"]), r


def test_a100_shipped_numerics_wants_k1():
    r = _resolve_in_child("A100")
    assert r["k1_wanted"] is True and r["forward"] in ("k1", "tf_function"), r


def test_probe_runs_on_a_k1_default_class():
    r = _resolve_in_child("H100")
    assert "skipped" not in str(r["probe"]), r
    assert r["forward"] in ("k1", "tf_function") and r["k1_wanted"] is True, r


def test_h100_takes_k1_when_torch_is_present():
    r = _resolve_in_child("H100", fake_torch=True)
    assert r["forward"] == "k1", r


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("PASS")
