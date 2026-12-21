"""GPU tests for the fpf_trimul_v4 numerics probe and its fallback to safe kernel settings.

Each test runs in a fresh interpreter because the kernel config is chosen once per process.
"""

import json
import os
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch", reason="needs torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)
try:
    import triton  # noqa: F401
except ImportError:
    pytest.skip("needs Triton", allow_module_level=True)

CORE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRELUDE = textwrap.dedent(
    """
    import json, os, sys, torch
    sys.path.insert(0, %r)
    from opt_core.kernels.fpf_trimul_v4 import generic as G, cells as CELLS, table as T, kernels as K
    dev = torch.device("cuda")
    def call(C=128, D=128, has_bias=False, f32=False, N=192, seed=1):
        g = torch.Generator(device="cpu").manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g)
        raw = dict(ln_in_w=1 + 0.1 * r(C), ln_in_b=0.1 * r(C), w_ag=r(D, C) * C ** -0.5, w_ap=r(D, C) * C ** -0.5, w_bg=r(D, C) * C ** -0.5, w_bp=r(D, C) * C ** -0.5,
                   ln_out_w=1 + 0.1 * r(D), ln_out_b=0.1 * r(D), w_o=r(C, D) * D ** -0.5, w_og=r(C, C) * C ** -0.5)
        if has_bias:
            raw.update(b_ag=0.1 * r(D), b_ap=0.1 * r(D), b_bg=0.1 * r(D), b_bp=0.1 * r(D), b_o=0.1 * r(C), b_og=0.1 * r(C))
        raw = {k: v.to(dev) for k, v in raw.items()}
        z = r(N, N, C).to(dev, torch.float32 if f32 else torch.bfloat16)
        return G.trimul(z, None, direction="outgoing", weights=G.pack_weights(**raw))
"""
    % CORE
)


def _run(body, env=None):
    code = PRELUDE + textwrap.dedent(body)
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=900,
        env={**os.environ, "OPT_CORE_VERDICT_DIR": "0", **(env or {})},
    )
    assert out.returncode == 0, out.stderr[-4000:]
    return json.loads(out.stdout.strip().splitlines()[-1]), out.stderr


def test_certified_key_probe_passes_once_and_first_call_names_the_cell():
    res, err = _run("""
        out = call(); out2 = call(seed=2); outb = call(has_bias=True); outf = call(C=256, D=256)
        info = CELLS.INFO[str(torch.device("cuda", torch.cuda.current_device()))] if CELLS.INFO else list(CELLS.INFO.values())[0]
        print(json.dumps({"probe": G.COUNTS["probe"], "served": G.COUNTS["generic_served"], "unsupported": G.COUNTS["unsupported"], "key": info["key"],
                          "served_by": info["served_by"], "word": CELLS.cell_word(out.device), "finite": bool(torch.isfinite(out.float()).all())}))
    """)
    assert (
        res["served"] == 4 and res["unsupported"] == {} and res["finite"] and res["served_by"] in ("core", "kit-table")
    )
    probes = {k: v for k, v in res["probe"].items() if k != "deferred"}
    assert len(probes) == 3, probes  # One probe per distinct (C, D, has_bias, dtype) configuration.
    for k, v in probes.items():
        assert v["ok"] and v["ratio_rms"] <= 1.25 and v["ratio_max"] <= 2.5, (k, v)
    assert res["word"] == "cell=%s" % res["key"] + ("" if res["served_by"] == "core" else ":" + res["served_by"])
    assert (
        err.count("[fpf_trimul_v4.generic] warm probe (") == 3 and err.count("): served") + err.count("), enabled") == 3
    )
    assert (
        "FIRST CALL:" in err and res["word"] in err and err.count("[fpf_trimul_v4] kernel configuration for cuda") == 1
    )


def test_a_capability_without_rows_engages_the_safe_cell_by_name(tmp_path):
    cc = "%d.%d" % torch.cuda.get_device_capability(0)
    from opt_core.kernels.fpf_trimul_v4 import table as T
    from opt_core.kernels import safe_settings as SAFE

    if SAFE.safe_row("pair_fused:trimul", cc) is None:
        pytest.skip(
            "no SAFE configuration for cc %s: this capability is not supported (no-cell) and is "
            "covered by the CPU tests" % cc
        )
    table = {k: v for k, v in T.load_table().items() if not k.startswith(cc + "|")}
    p = tmp_path / "table.json"
    p.write_text(json.dumps(table))
    res, err = _run(
        """
        CELLS.TABLE_PATH = %r
        out = call()
        info = list(CELLS.INFO.values())[0]
        print(json.dumps({"probe": G.COUNTS["probe"], "served": G.COUNTS["generic_served"], "word": CELLS.cell_word(out.device), "net": CELLS.NET.word(),
                          "served_by": info["served_by"], "finite": bool(torch.isfinite(out.float()).all())}))
    """
        % str(p)
    )
    mm = res["net"].split("|")[-1]
    assert (
        res["served"] == 1
        and res["served_by"] == "safe"
        and res["net"] == "safe:no_cell:%s|%s" % (cc, mm)
        and res["word"] == "cell=safe(uncertified %s|%s)" % (cc, mm)
    )
    assert all(v["ok"] for k, v in res["probe"].items() if k != "deferred") and res["finite"]
    assert (
        err.count(
            "[opt_core/pair_fused:trimul] falling back to safe settings (no_cell:%s|%s, cc %s, triton %s)"
            % (cc, mm, cc, mm)
        )
        == 1
    )


def test_a_cell_that_cannot_build_serves_safe_then_the_lever_goes_off_by_name():
    res, err = _run("""
        UNBUILDABLE = {"BM": 1024, "BN": 512, "num_warps": 64, "num_stages": 9}  # Too large to build on any GPU.
        CELLS._CFG_OVERRIDE = None
        orig = T.load_table()
        bad = dict(orig); cc = "%d.%d" % torch.cuda.get_device_capability(0)
        for k in list(T.rows(orig)):
            if k.startswith(cc + "|"):
                bad[k] = dict(orig[k], k1=dict(UNBUILDABLE), k3=dict(UNBUILDABLE), overrides={})
        import tempfile
        p = os.path.join(tempfile.mkdtemp(), "table.json"); open(p, "w").write(json.dumps(bad)); CELLS.TABLE_PATH = p
        out = call()  # The tuned config fails to build, so the safe one is used.
        rec = {"after_build_failure": {"word": CELLS.cell_word(out.device), "net": CELLS.NET.word(), "served": G.COUNTS["generic_served"], "finite": bool(torch.isfinite(out.float()).all())}}
        CELLS.safe_cfg = lambda cc: {"k1": dict(UNBUILDABLE), "k3": dict(UNBUILDABLE), "overrides": {}}  # Make the safe config fail to build too.
        CELLS._CELL_CACHE.clear(); CELLS.NET.reset(); G._PROBES.clear()
        try:
            call(C=256, D=256)
            rec["lever_off"] = "NOT RAISED"
        except G.TrimulUnsupported as e:
            rec["lever_off"] = {"reason": e.reason, "cannot_run": e.cannot_run, "off_word": CELLS.off_word(), "word": CELLS.cell_word(out.device), "supported": G.supported(torch.zeros(128, 128, 128, dtype=torch.bfloat16, device=dev))}
        print(json.dumps(rec))
    """)
    a = res["after_build_failure"]
    assert (
        a["served"] == 1
        and a["finite"]
        and a["net"].startswith("safe:build_failed:")
        and a["word"] == "cell=safe(%s)" % a["net"][len("safe:") :]
    )
    # Expect one fallback message from each of the two calls.
    assert err.count("[opt_core/pair_fused:trimul] falling back to safe settings (build_failed:") == 2, err[-3000:]
    b = res["lever_off"]
    assert (
        b != "NOT RAISED"
        and b["reason"] == "none"
        and b["cannot_run"]
        and b["off_word"].startswith("none:")
        and b["word"] == "cell=" + b["off_word"]
    )
    assert b["supported"] == [False, b["off_word"]] and err.count("[fpf_trimul_v4] cell=none: ") == 1, err[-3000:]
