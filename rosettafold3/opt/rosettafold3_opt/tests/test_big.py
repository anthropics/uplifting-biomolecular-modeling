"""CPU tests for `big` mode's configuration and its chunked and offloaded operations."""

import os
import sys
import types

import pytest

from rosettafold3_opt import _core, big, modes, registry as kit_registry


def _env(**kw):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROSETTAFOLD3_BIG_")}
    env.update(kw)
    return env


def test_mode_table_and_line():
    """Check that `big` is `fast` plus memory optimizations, without CUDA graphs."""
    assert (
        "big" in modes.MODES
        and modes.KIT_MODES["big"].switches
        == modes.BIG_SWITCHES
        == {**modes.KIT_MODES["fast"].switches, "RF3_CUDAGRAPH": "0"}
        and modes.KIT_MODES["fast"].switches == modes.KIT_MODES["exact"].switches
    )
    assert modes.KIT_MODES["big"].fpf_arm is None and modes.KIT_MODES["big"].tree_state == "patched"
    km = modes.kit_mode("big")
    assert big.BASE == "fast" and km.fpf_arm == big.fpf_arm_for(modes.KIT_MODES["fast"].fpf_arm)[0]
    arm, gone = big.fpf_arm_for(modes.FPF_ARM)
    base_parts = modes.FPF_ARM.partition("@")[0].split("+")
    assert (
        set(gone) == ({"tg"} & set(base_parts))
        and set(gone) <= set(big.DISENGAGED)
        and "gflash" not in big.DISENGAGED
        and "gflash" in arm.split("@")[0].split("+")
    ), (arm, gone)
    reword = {"msa": "msa.pwa", "fast.fast": "fast.big", "apb.fast": "apb.big"}
    assert (
        arm == "+".join(reword.get(p, p) for p in base_parts if p not in gone)
        and "ttr" in arm.split("@")[0].split("+")
        and "ttr" not in big.DISENGAGED
        and set(gone) == {"tg"}
    ), (arm, gone)
    assert big.fpf_arm_for("fast.fast+apb.fast+xln@L1")[0] == "fast.big+apb.big+xln"
    assert big.fpf_arm_for("fast.v4+apb.sdpa@L1")[0] == "fast.v4+apb.sdpa"
    assert big.fpf_arm_for(None) == (None, {}) and big.fpf_arm_for("fast+apb@L1") == ("fast+apb", {})
    table, line = big.compose(_env())
    assert table.modes == ("off", "exact", "fast", "big") and table.default == modes.DEFAULT_MODE
    assert line.base == "fast" and line.levers == big.LEVERS and line.base_rule == "fast-else-exact"
    assert big.LEVERS == (
        "triatt_chunk",
        "transition_chunk",
        "atom_pair_local",
        "opm_chunk",
        "cond_chunk",
        "confidence_offload",
        "feature_park",
    )
    assert set(big.NEUTRAL_VS_FAST) < set(big.LEVERS)
    km_exact = modes.big_mode("exact")
    assert (
        km_exact.fpf_arm == "sapb+xmul.eager+xln+smsa"
        and km_exact.switches == {**modes.KIT_MODES["exact"].switches, "RF3_CUDAGRAPH": "0"}
        and km_exact.tree_state == "patched"
    )
    assert (
        km_exact.kit_levers
        == tuple(lv for lv in modes.KIT_MODES["exact"].kit_levers if lv not in big.DISENGAGED_KIT)
        == ("confhoist", "hostlean", "prefetch", "awrite")
    )
    with pytest.raises(ValueError):
        modes.big_mode("off")


def test_modes_literal_is_validated_not_computed(monkeypatch):
    """Check that `modes.MODES` is a literal tuple and that `compose` validates it."""
    import ast, inspect

    src = inspect.getsource(modes)
    node = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, (ast.Assign, ast.AnnAssign))
        and getattr(getattr(n, "targets", [n])[0] if isinstance(n, ast.Assign) else n.target, "id", None) == "MODES"
    )
    val = node.value
    assert isinstance(val, ast.Tuple) and [ast.literal_eval(e) for e in val.elts] == ["off", "exact", "fast", "big"]
    assert not (set(big.LEVERS) & set(modes.MODES))
    monkeypatch.setattr(modes, "MODES", ("off", "exact", "fast"))
    with pytest.raises(big.BigError):
        big.compose(_env())


def test_autoload_modes_match():
    from rosettafold3_opt import _autoload

    assert tuple(_autoload.MODES) == tuple(modes.MODES)


def test_selection_is_the_whole_line_with_explicit_switches():
    arm_served = set(big.site_owned(1))
    assert arm_served == {
        lv
        for lv, (comp, _why) in big.ARM_SERVES.items()
        if comp in modes.kit_mode("big").fpf_arm.partition("@")[0].split("+")
    }
    sel = big.selection(_env())
    assert (
        sel.levers == tuple(lv for lv in big.LEVERS if lv not in arm_served)
        and not sel.refusals
        and set(sel.off_by_flag) == arm_served
        and sel.flags == big.switches_for(1) == {lv: False for lv in arm_served}
        and sel.allow_partial is False
    )
    sel = big.selection(_env(ROSETTAFOLD3_BIG_COND_CHUNK="0", ROSETTAFOLD3_BIG_OPM_CHUNK_ROWS="128"))
    assert (
        sel.levers == tuple(lv for lv in big.LEVERS if lv not in arm_served)
        and set(sel.off_by_flag) == arm_served
        and not sel.refusals
    )
    sel = big.selection(_env(), n_gpu=2)
    assert set(sel.off_by_flag) == set(big.site_owned(2)) and sel.flags == big.switches_for(2) and not sel.refusals
    assert big.selection(_env(**{big.ALLOW_PARTIAL_ENV: "1"})).allow_partial is True


def test_kit_registry_names_the_big_levers():
    for lv in big.LEVERS:
        e = kit_registry.LEVERS["big_" + lv]
        assert e.switch == f"{big.PREFIX}_BIG_{lv.upper()}" and e.probe == ("big", lv)


def test_state_before_install():
    assert big.state() is None


torch = pytest.importorskip("torch")
from rosettafold3_opt import levers  # noqa: E402


def _ref_windows(L, qbatch=32, kbatch=128):
    nq = (L + qbatch - 1) // qbatch
    Cs = torch.arange(nq) * qbatch + qbatch // 2
    iQ = torch.clamp(Cs[:, None] + (torch.arange(qbatch) - qbatch // 2)[None, :], 0, L - 1)
    iK = torch.clamp(Cs[:, None] + (torch.arange(kbatch) - kbatch // 2)[None, :], 0, L - 1)
    return iQ, iK


@pytest.mark.parametrize("L", [1, 31, 32, 33, 100, 257])
def test_windows_match_the_atom_transformer_arithmetic(L):
    iQ, iK = levers.windows(L, torch.device("cpu"))
    rQ, rK = _ref_windows(L)
    assert torch.equal(iQ, rQ) and torch.equal(iK, rK)
    assert iQ.shape == ((L + 31) // 32, 32) and iK.shape == ((L + 31) // 32, 128)
    assert torch.equal(iQ[:, :][iQ < L].unique(), torch.arange(L))


def test_derive_replaces_one_statement():
    mod = types.ModuleType("synthetic_mod")
    src = "class K:\n    def m(self, x):\n        y = x + 1\n        return y * 2\n"
    exec(src, mod.__dict__)
    mod.__file__ = __file__
    import inspect, linecache

    lines = src.splitlines(True)
    linecache.cache["<syn>"] = (len(src), None, lines, "<syn>")
    code = compile(src, "<syn>", "exec")
    ns = {}
    exec(code, ns)
    K = ns["K"]
    mod.K = K
    mod.__dict__.update(ns)
    fn = levers._derive(K, "m", "        y = x + 1\n", "        y = x + 10\n", mod)
    assert fn(None, 1) == 22 and K.m(None, 1) == 4
    assert getattr(fn, levers.DERIVED_ATTR) == {
        "cls": "K",
        "method": "m",
        "old": "        y = x + 1\n",
        "new": "        y = x + 10\n",
    }
    with pytest.raises(levers.RefusalError):
        levers._derive(K, "m", "        nothing here\n", "x", mod)
    orig_m = K.m
    K.m = fn
    try:
        with pytest.raises(levers.RefusalError, match="already patched in this process"):
            levers._derive(K, "m", "        y = x + 1\n", "        y = x + 10\n", mod)
        ns2 = {}
        exec(compile("def m(self, x):\n    return x\n", "<nowhere>", "exec"), ns2)
        K.m = ns2["m"]
        with pytest.raises(levers.RefusalError, match="cannot read the source"):
            levers._derive(K, "m", "        y = x + 1\n", "        y = x + 10\n", mod)
    finally:
        K.m = orig_m


class _OPM(torch.nn.Module):
    """Small-width module that follows OuterProductMean_AF3's statements (outer_product.py)."""

    def __init__(self, c_in=6, c_outer=3, c_out=5):
        super().__init__()
        self.norm = torch.nn.LayerNorm(c_in)
        self.proj_left = torch.nn.Linear(c_in, c_outer, bias=False)
        self.proj_right = torch.nn.Linear(c_in, c_outer, bias=False)
        self.proj_out = torch.nn.Linear(c_outer * c_outer, c_out)

    def forward(self, msa):
        B, N, L = msa.shape[:3]
        msa = self.norm(msa)
        left = self.proj_left(msa)
        right = self.proj_right(msa)
        right = right / float(N)
        out = torch.einsum("bsli,bsmj->blmij", left, right).reshape(B, L, L, -1)
        return self.proj_out(out)


@pytest.mark.parametrize("rows", [1, 3, 7, 64])
def test_opm_chunked_equals_whole(rows):
    torch.manual_seed(0)
    m = _OPM()
    msa = torch.randn(1, 4, 11, 6)
    levers.STATE["opm_rows"] = rows
    levers.STATE["chunk_entries"].clear()
    with torch.no_grad():
        whole = m(msa)
        chunked = levers.opm_forward_chunked(m, msa)
    assert chunked.shape == whole.shape and chunked.dtype == whole.dtype
    if rows >= 11:
        assert torch.equal(chunked, whole)
    else:  # Row blocks change the GEMM shape, giving ULP-level differences.
        assert torch.allclose(chunked, whole, rtol=1e-5, atol=1e-6), (chunked - whole).abs().max()
    e = levers.STATE["chunk_entries"][-1]
    assert e["lever"] == "opm_chunk" and e["n_chunks"] == (1 if rows >= 11 else -(-11 // rows))


class _Cond(torch.nn.Module):
    """Small module that follows DiffusionConditioning's pair statements."""

    def __init__(self, c_z=4, c_rel=3, c_out=5):
        super().__init__()
        self.rel = torch.nn.Linear(2, c_rel)
        self.to_zii = torch.nn.Sequential(
            torch.nn.LayerNorm(c_z + c_rel), torch.nn.Linear(c_z + c_rel, c_out, bias=False)
        )
        self.transition_1 = torch.nn.ModuleList(
            [torch.nn.Sequential(torch.nn.LayerNorm(c_out), torch.nn.Linear(c_out, c_out)) for _ in range(2)]
        )

    def relative_position_encoding(self, f):
        return self.rel(f["rel"])

    def pair(self, f, Z):
        Z_II = torch.cat([Z.float(), self.relative_position_encoding(f)], dim=-1)
        Z_II = self.to_zii(Z_II)
        for b in range(2):
            Z_II = Z_II + self.transition_1[b](Z_II)
        return Z_II


@pytest.mark.parametrize("rows", [1, 4, 5, 512])
def test_cond_chunked_equals_whole(rows):
    torch.manual_seed(1)
    m = _Cond()
    I = 9
    f = {"rel": torch.randn(I, I, 2)}
    Z = torch.randn(I, I, 4, dtype=torch.bfloat16)
    levers.STATE["cond_rows"] = rows
    with torch.no_grad():
        whole = m.pair(f, Z)
        chunked = levers.pair_chunked(m, f, Z, lambda: m.pair(f, Z))
    assert chunked.shape == whole.shape and chunked.dtype == whole.dtype
    if rows >= I:
        assert torch.equal(chunked, whole)
    else:
        assert torch.allclose(chunked, whole, rtol=1e-5, atol=1e-6), (chunked - whole).abs().max()
    with torch.no_grad():
        rec = _FakeRecord()
        levers.STATE["ctx"] = types.SimpleNamespace(record=rec)
        out = levers.pair_chunked(m, f, Z[None], lambda: "stock")
        assert out == "stock" and rec.fallbacks and rec.fallbacks[0][0] == "cond_chunk"
        levers.STATE["ctx"] = None


class _FakeRecord:
    def __init__(self):
        self.marks, self.fallbacks = [], []

    def mark(self, lever, unit=None, detail=None):
        self.marks.append((lever, detail))

    def fallback(self, lever, reason, unit=None):
        self.fallbacks.append((lever, reason))


def test_chunk_summary_shape():
    s = levers.chunk_summary()
    assert set(s) >= {"calls", "kept"} and s["calls"] >= 1


def _ref_triangle_attention(query, key, value, bias, scale):
    """Compute triangle attention in pure torch in place of cuEquivariance.

    `query`, `key` and `value` are [b, n, h, s, d], and `bias` is [b, 1, h, s, s].
    """
    torch = pytest.importorskip("torch")
    logits = torch.einsum("bnhqd,bnhkd->bnhqk", query, key) * scale + bias
    return torch.einsum("bnhqk,bnhkd->bnhqd", torch.softmax(logits, dim=-1), value)


class _TriAttn:
    """CPU version of TriangleAttention's members (attention.py)."""

    def __init__(self, torch, c=16, h=2, d=8, start_node=True):
        nn = torch.nn
        self.norm = nn.LayerNorm(c)
        self.to_q = nn.Linear(c, h * d, bias=False)
        self.to_k = nn.Linear(c, h * d, bias=False)
        self.to_v = nn.Linear(c, h * d, bias=False)
        self.to_b = nn.Linear(c, h, bias=False)
        self.to_g = nn.Linear(c, h * d)
        self.to_out = nn.Linear(h * d, c)
        for m in (self.to_q, self.to_k, self.to_v, self.to_b, self.to_g, self.to_out):
            nn.init.normal_(m.weight, std=0.3)
        self.scaling = 1 / d**0.5
        self.h = h
        self.dim = d
        self.start_node = start_node
        self.use_cuequivariance = True

    def forward_stock(self, pair):
        """Compute upstream's output as in attention.py: forward + _forward_cuequivariance, in pure torch."""
        from einops import rearrange

        torch = pytest.importorskip("torch")
        pair = self.norm(pair)
        bias = self.to_b(pair)
        if not self.start_node:
            pair = rearrange(pair, "b i j d -> b j i d")
        gate = torch.sigmoid(self.to_g(pair))
        query = rearrange(self.to_q(pair), "b i j (h d) -> b i h j d", h=self.h)
        key = rearrange(self.to_k(pair), "b i k (h d) -> b i h k d", h=self.h)
        value = rearrange(self.to_v(pair), "b i k (h d) -> b i h k d", h=self.h)
        bias_cueq = rearrange(bias, "b i j h -> b 1 h i j")
        out = rearrange(_ref_triangle_attention(query, key, value, bias_cueq, self.scaling), "b i h j d -> b i j (h d)")
        out = gate * out
        if not self.start_node:
            out = rearrange(out, "b i j d -> b j i d")
        return self.to_out(out)


@pytest.mark.parametrize("start_node", [True, False])
def test_triatt_chunked_matches_stock_statement(monkeypatch, start_node):
    """Check chunked triangle attention against upstream for both node orientations."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("einops")
    fake = types.ModuleType("rf3.model.layers.attention")
    fake.SHOULD_USE_CUEQUIVARIANCE = True
    fake.cuet = types.SimpleNamespace(
        triangle_attention=lambda q, k, v, bias, scale: _ref_triangle_attention(q, k, v, bias, scale)
    )
    monkeypatch.setitem(sys.modules, "rf3.model.layers.attention", fake)
    torch.manual_seed(0)
    mod = _TriAttn(torch, start_node=start_node)
    pair = torch.randn(1, 40, 40, 16)
    with torch.no_grad():
        ref = mod.forward_stock(pair)
        monkeypatch.setitem(levers.STATE["orig"], "tri_forward", _TriAttn.forward_stock)
        monkeypatch.setitem(levers.STATE, "tri_rows", 16)
        marks = []
        monkeypatch.setattr(levers, "mark", lambda lever, what: marks.append((lever, what)))
        monkeypatch.setattr(levers, "chunk_record", lambda *a, **k: None)
        out = levers.tri_forward_chunked(mod, pair)
        assert out.shape == ref.shape and torch.allclose(out, ref, atol=1e-5, rtol=1e-5), (out - ref).abs().max()
        assert marks and marks[-1][0] == levers.L_TRI and ("start" if start_node else "end") in marks[-1][1]
        marks.clear()
        small = torch.randn(1, 12, 12, 16)
        assert torch.equal(levers.tri_forward_chunked(mod, small), mod.forward_stock(small)) and "whole" in marks[-1][1]


def test_every_line_lever_has_a_hook_entry(monkeypatch):
    monkeypatch.setattr(big, "_mod", lambda name: None)
    hooks = big._hooks()
    for lv in big.LEVERS:
        assert lv in hooks and isinstance(hooks[lv], dict) and hooks[lv], lv


def test_triatt_apply_swaps_the_forward_and_undoes(monkeypatch):
    mem = big._mem()

    class Fake:
        def forward(self, pair):
            return "stock"

        def _forward_cuequivariance(self, pair, bias):
            return "stock"

    orig = Fake.forward
    ctx = mem.Ctx(
        prefix=big.PREFIX,
        tag="t",
        framework="torch",
        hooks={levers.L_TRI: {"module": Fake}},
        settings={levers.L_TRI: {"rows": 256}},
        environ=_env(),
        graphs=True,
        extra={},
    )
    assert levers._tri_applies(ctx) is None
    applied = levers._tri_apply(ctx)
    try:
        assert (
            Fake.forward is levers.tri_forward_chunked
            and applied.settings == {"rows": 256}
            and levers.STATE["tri_rows"] == 256
        )
    finally:
        applied.undo()
    assert Fake.forward is orig
    ctx2 = mem.Ctx(
        prefix=big.PREFIX,
        tag="t",
        framework="torch",
        hooks={levers.L_TRI: {"module": Fake}},
        settings={},
        environ=_env(),
        graphs=True,
        extra={"fpf_arm": "fast+gflash@L1"},
    )
    assert levers._tri_applies(ctx2) is None
    ctx3 = mem.Ctx(
        prefix=big.PREFIX,
        tag="t",
        framework="torch",
        hooks={levers.L_TRI: {"module": Fake}},
        settings={levers.L_TRI: {"gate": big.TRI_GFLASH_GATE}},
        environ=_env(),
        graphs=True,
        extra={"fpf_arm": "fast+gflash@L1"},
    )
    assert levers._tri_applies(ctx3) is None
    applied = levers._tri_apply(ctx3)
    try:
        assert (
            Fake.forward is levers.tri_forward_chunked
            and applied.settings == {"rows": 512, "gate": big.TRI_GFLASH_GATE, "below_gate": "gflash"}
            and levers.STATE["tri_gate"] == big.TRI_GFLASH_GATE
        )
    finally:
        applied.undo()
        levers.STATE["tri_gate"] = 0


def test_transition_chunked_matches_stock_statement(monkeypatch):
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class Transition(nn.Module):
        def __init__(self, n, c):
            super().__init__()
            self.layer_norm_1 = nn.LayerNorm(c)
            self.linear_1 = nn.Linear(c, n * c, bias=False)
            self.linear_2 = nn.Linear(c, n * c, bias=False)
            self.linear_3 = nn.Linear(n * c, c, bias=False)

        def forward(self, X):
            X = self.layer_norm_1(X)
            A = self.linear_1(X)
            B = self.linear_2(X)
            return self.linear_3(torch.nn.functional.silu(A) * B)

    torch.manual_seed(0)
    mod = Transition(4, 16)
    X = torch.randn(40, 24, 16)
    mem = big._mem()
    ctx = mem.Ctx(
        prefix=big.PREFIX,
        tag="t",
        framework="torch",
        hooks={levers.L_TRANS: {"module": Transition}},
        settings={levers.L_TRANS: {"rows": 16}},
        environ=_env(),
        graphs=True,
        extra={},
    )
    assert levers._trans_applies(ctx) is None
    with torch.no_grad():
        ref = Transition.forward(mod, X)
        applied = levers._trans_apply(ctx)
        try:
            marks = []
            monkeypatch.setattr(levers, "mark", lambda lever, what: marks.append((lever, what)))
            monkeypatch.setattr(levers, "chunk_record", lambda *a, **k: None)
            out = mod(X)
            assert (
                out.shape == ref.shape
                and torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
                and marks[-1] == (levers.L_TRANS, "rows=16")
            )
            small = torch.randn(8, 24, 16)
            assert torch.equal(mod(small), Transition.forward(mod, small)) and "whole" in marks[-1][1]
            batched = torch.randn(1, 40, 24, 16)
            assert torch.allclose(mod(batched), Transition.forward(mod, batched), atol=1e-5, rtol=1e-5)
        finally:
            applied.undo()
    assert Transition.forward.__name__ == "forward" and Transition.forward is not levers.transition_forward_chunked
    ctx2 = mem.Ctx(
        prefix=big.PREFIX,
        tag="t",
        framework="torch",
        hooks={levers.L_TRANS: {"module": Transition}},
        settings={},
        environ=_env(),
        graphs=True,
        extra={"fpf_arm": "fast+ttr@L1"},
    )
    r = levers._trans_applies(ctx2)
    assert r is not None and getattr(r, "precondition", None) == "site_owned"


def test_site_owned_is_by_arm_component_not_by_arm_presence():
    mem = big._mem()

    class Fake:
        def forward(self, pair):
            return "stock"

        def _forward_cuequivariance(self, pair, bias):
            return "stock"

    for arm, tri_refused, trans_refused in (
        ("fast+gflash+ttr+apb+tg+res@L1", False, True),
        ("fast+apb+res@L1", False, False),
        (None, False, False),
        ("fast+sapb+ttr@L1", False, True),
    ):
        ctx = mem.Ctx(
            prefix=big.PREFIX,
            tag="t",
            framework="torch",
            hooks={levers.L_TRI: {"module": Fake}, levers.L_TRANS: {"module": Fake}},
            settings={},
            environ=_env(),
            graphs=True,
            extra={"fpf_arm": arm},
        )
        r_tri = levers._tri_applies(ctx)
        r_trans = levers._trans_applies(ctx)
        assert (getattr(r_tri, "precondition", None) == "site_owned") == tri_refused, (arm, r_tri)
        assert (getattr(r_trans, "precondition", None) == "site_owned") == trans_refused, (arm, r_trans)


def test_feature_park_round_trip_on_the_cpu_line():
    torch = pytest.importorskip("torch")
    from opt_core.mem import offload as OFF

    class Trunk:
        def __init__(self):
            self.n = 0

        def trunk_forward_with_recycling(self, f, n_recycles):
            for i in range(n_recycles):
                f["msa"] = f["msa_stack"][i]
                self.n += 1
                yield {"Z": f["msa"].float().sum() + f["distogram_condition"].sum()}

    class Model(Trunk):
        def parameters(self):
            return iter([torch.zeros(1)])

        def forward(self, input):
            outs = list(self.trunk_forward_with_recycling(input["f"], 3))
            return outs[-1]["Z"]

    n = 300
    orig_stack = torch.randn(3, 8, n, 64)
    dc = torch.randn(n, n, 64) * 0 + 1.5
    keep = orig_stack
    f = {
        "msa_stack": orig_stack,
        "distogram_condition": dc,
        "has_distogram_condition": torch.ones(n, n),
        "small": torch.zeros(4),
    }
    ref = Model().forward({"f": {k: v.clone() for k, v in f.items()}})
    levers.FP_MIN_BYTES_SAVED = levers.FP_MIN_BYTES
    levers.FP_MIN_BYTES = 256 << 10
    levers.STATE["fp_settings"] = OFF.Settings(pin_max_gb=4.0, min_tokens=0, cols="rowloop", device="cpu")
    levers.STATE["fp_pool"] = OFF.PinPool(levers.STATE["fp_settings"])
    levers.STATE["fp"] = None
    levers.STATE["fp_counters"] = {
        "items": 0,
        "orig_parked": 0,
        "orig_dropped": 0,
        "step_parks": 0,
        "post_parks": 0,
        "unparks": 0,
        "refused": 0,
        "h2d_gb": 0.0,
        "d2h_gb": 0.0,
        "steps": 0,
    }
    levers.STATE["orig"]["fp_forward"] = Model.forward
    levers.STATE["orig"]["fp_trunk"] = Trunk.trunk_forward_with_recycling
    Model.forward = levers.fp_forward
    Trunk.trunk_forward_with_recycling = levers.fp_trunk
    marks = []
    unit_marks = []
    levers.STATE["ctx"] = type(
        "C",
        (),
        {
            "record": type(
                "R",
                (),
                {
                    "fallback": staticmethod(lambda *a, **k: marks.append(a)),
                    "mark": staticmethod(
                        lambda lever, detail=None, unit=None: unit_marks.append((lever, detail or ""))
                    ),
                },
            )()
        },
    )()
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = Model().forward({"f": f})
        with torch.autocast("cpu", dtype=torch.bfloat16):
            ref2 = Model().forward(
                {
                    "f": {
                        "msa_stack": keep.clone(),
                        "distogram_condition": dc.clone(),
                        "has_distogram_condition": torch.ones(n, n),
                        "small": torch.zeros(4),
                    }
                }
            )
    finally:
        Model.forward = levers.STATE["orig"]["fp_forward"]
        Trunk.trunk_forward_with_recycling = levers.STATE["orig"]["fp_trunk"]
        levers.FP_MIN_BYTES = levers.FP_MIN_BYTES_SAVED
        levers.STATE["ctx"] = None
    c = levers.STATE["fp_counters"]
    assert c["items"] == 2 and c["steps"] == 6 and c["refused"] == 0 and not marks, (c, marks)
    assert [m[0] for m in unit_marks] == [levers.L_FP, levers.L_FP] and "steps=3" in unit_marks[0][1], unit_marks
    assert set(c["feature_census"]) == {"msa_stack", "distogram_condition", "has_distogram_condition"}, c[
        "feature_census"
    ]
    assert c["step_parks"] == 6 and c["post_parks"] == 8 and c["orig_parked"] == 1 and c["orig_dropped"] == 1, c
    assert c["unparks"] == 15  # Outside RF3's inference engine, every offloaded tensor is restored.
    assert torch.equal(out, ref2)
    assert f["msa_stack"].dtype == torch.bfloat16 and torch.equal(f["distogram_condition"], dc)
    assert torch.equal(keep, orig_stack)


def test_fpf_silent_lever_on_the_big_row_is_a_named_disengagement(monkeypatch):
    from rosettafold3_opt import report, registry as kit_registry
    import sys, types

    adp = types.ModuleType("fpf_rf3_adapter")
    adp.describe = lambda: {"mode": "fast", "served": 0, "fallback": {"declined": 10}, "errors": 0}
    adp.describe_v2 = lambda: {
        "counts": {"apb": {"served:triton": 480}},
        "res": {"fused": 0, "unfused": 480},
        "trunk_graph": {"replays": 0, "fallbacks": {}},
    }
    monkeypatch.setitem(sys.modules, "fpf_rf3_adapter", adp)
    levers = ["graph", "hoist", "fpf_trimul", "fpf_apb", "fpf_res"]
    assert all(kit_registry.LEVERS[lv].probe[0].startswith("fpf_") for lv in levers if lv.startswith("fpf_"))
    rep = {"fpf": {"arm": "fast+apb+res@L1", "applied": "configured"}, "levers": levers, "mode": "big"}
    t = report.fpf_tally(rep)
    assert t["levers_acted"] == ["fpf_apb"] and t["levers_silent"] == ["fpf_trimul", "fpf_res"], t
    assert (
        t["disengaged_by_property"] == ["fpf_trimul", "fpf_res"]
        and t["ok"] is True
        and "optimization(s) that never ran" not in (t.get("reason") or "")
    ), t
    assert "disengaged_by_property=fpf_trimul,fpf_res" in report.fpf_tally_line(t)
    t2 = report.fpf_tally({**rep, "mode": "fast"})
    assert (
        t2["ok"] is False
        and "optimization(s) that never ran: fpf_trimul,fpf_res" in t2["reason"]
        and "disengaged_by_property" not in t2
    )


def test_offload_levers_settings_are_built_through_the_cores_grammar(monkeypatch):
    from .. import _core, big, levers

    mem = _core.load("mem")
    offload = _core.load("mem.offload")
    assert hasattr(offload.Settings, "from_ctx") and not hasattr(offload.Settings, "from_env")
    env = {}
    ctx = mem.Ctx(
        prefix=big.PREFIX, tag="rosettafold3-opt", framework="torch", hooks={}, settings={}, environ=env, graphs=True
    )
    s = levers._park_settings(ctx)
    assert (
        isinstance(s, offload.Settings)
        and s.pin_max_gb == float(levers.PIN_MAX_GB_DEFAULT)
        and s.min_tokens == int(levers.MIN_TOKENS_DEFAULT)
    )
    assert levers._park_settings(ctx, cols="rowloop").cols == "rowloop"
    ctx2 = mem.Ctx(
        prefix=big.PREFIX,
        tag="rosettafold3-opt",
        framework="torch",
        hooks={},
        settings={"host_park": {"min_tokens": 123}},
        environ=env,
        graphs=True,
    )
    assert levers._park_settings(ctx2).min_tokens == 123
    env[f"{big.PREFIX}_BIG_HOST_PARK_MIN_TOKENS"] = "7"
    ctx3 = mem.Ctx(
        prefix=big.PREFIX, tag="rosettafold3-opt", framework="torch", hooks={}, settings={}, environ=env, graphs=True
    )
    assert levers._park_settings(ctx3).min_tokens == int(levers.MIN_TOKENS_DEFAULT)


def test_levers_whose_site_rowpair_takes_are_off_by_property_under_n_gpu_gt_1(monkeypatch):
    from .. import big, report

    for k in [k for k in os.environ if k.startswith(big.PREFIX + "_BIG_")]:
        monkeypatch.delenv(k)
    arm_served = big.site_owned(1)
    assert set(arm_served) <= set(big.ARM_SERVES) and all(v.startswith("site_owned:fpf_") for v in arm_served.values())
    assert big.expected_levers(n_gpu=1) == [lv for lv in big.LEVERS if lv not in arm_served]
    exp2 = big.expected_levers(n_gpu=2)
    assert set(big.ROWPAIR_OWNS) == {"triatt_chunk", "opm_chunk", "cond_chunk", "confidence_offload"}
    assert set(big.LEVERS) - set(exp2) == set(big.ROWPAIR_OWNS) | set(arm_served) == set(big.site_owned(2))
    assert all(v.startswith("site_owned:rowpair — ") for lv, v in big.site_owned(2).items() if lv in big.ROWPAIR_OWNS)
    rep = {
        "levers": ["graph"] + [lv for lv in exp2] + ["rowpair"],
        "mode": "big",
        "big": {"site_owned": big.site_owned(2)},
    }
    t = {"mode": "big", "graph_flags_imported": True, "n_gpu": 2, "sharding": "rowpair"}
    st = report.lever_states(rep, t)
    for lv, why in big.site_owned(2).items():
        assert st["big_" + lv]["reason"] == why.partition(" — ")[0] and st["big_" + lv]["state"] == "off", (
            lv,
            st["big_" + lv],
        )


def test_install_passes_the_site_owned_levers_as_explicit_off_switches_under_n_gpu_gt_1(monkeypatch):
    from .. import big
    from .. import stack as _stack

    monkeypatch.setattr(_stack, "_install_watch", lambda *a, **k: None)
    monkeypatch.setattr(big.atexit, "register", lambda *a, **k: None)
    rep = {"n_gpu": 2, "mode": "big", "mem": {"policy": "capped"}}
    blk = big.install(rep, arm=True)
    assert blk["site_owned"] == big.site_owned(2) and not (set(blk["expected"]) & set(big.site_owned(2)))
    assert blk["flags"] == {lv: False for lv in big.site_owned(2)} and blk["off_by_flag"] == []
    assert not any(k.startswith(big.PREFIX + "_BIG_") for k in os.environ)
    big.STATE.update({"installed": False, "line": None, "selection": None})


@pytest.mark.parametrize("n_gpu", [1, 2])
def test_the_activation_path_reaches_a_closed_census_with_the_model_stubbed(monkeypatch, n_gpu):
    """Install and apply `big` mode on CPU with the optimizations stubbed out."""
    from .. import big, levers, report, stack as _stack

    registry = _core.load("mem.registry")
    for k in [k for k in os.environ if k.startswith(big.PREFIX + "_BIG_")]:
        monkeypatch.delenv(k)
    monkeypatch.setattr(_stack, "_install_watch", lambda *a, **k: None)
    monkeypatch.setattr(big.atexit, "register", lambda *a, **k: None)
    monkeypatch.setattr(big, "_hooks", lambda: {})
    monkeypatch.setattr(levers, "install_units", lambda ctx: None)
    big.STATE.update(
        {
            "installed": False,
            "record": None,
            "line": None,
            "ctx": None,
            "units": 0,
            "trigger_fired": False,
            "reason": None,
            "exit": None,
        }
    )
    for name in big.LEVERS:
        lv = registry.get(name)
        orig = (lv.applies, lv.apply)
        object.__setattr__(lv, "applies", lambda ctx, _n=name: None)
        monkeypatch.setattr(
            big,
            "_restore_" + name,
            lambda lv=lv, orig=orig: (
                object.__setattr__(lv, "applies", orig[0]),
                object.__setattr__(lv, "apply", orig[1]),
            ),
            raising=False,
        )
        object.__setattr__(lv, "apply", lambda ctx, _n=name: registry.Applied(lever=_n, undo=lambda: None))
    rep = {
        "n_gpu": n_gpu,
        "sharding": "rowpair" if n_gpu > 1 else "none",
        "mode": "big",
        "row": "big",
        "mem": {"policy": "capped"},
        "levers": ["graph"],
        "fpf": None,
    }
    try:
        _census_path(big, levers, report, registry, rep, n_gpu)
    finally:
        for name in big.LEVERS:
            getattr(big, "_restore_" + name)()
        big.STATE.update(
            {
                "installed": False,
                "record": None,
                "line": None,
                "ctx": None,
                "units": 0,
                "trigger_fired": False,
                "reason": None,
                "exit": None,
            }
        )


def _census_path(big, levers, report, registry, rep, n_gpu):
    blk = big.install(rep, arm=True)
    expected = list(blk["expected"])
    assert (set(big.LEVERS) - set(expected)) == (set(big.site_owned(n_gpu))) and len(expected) == len(big.LEVERS) - len(
        big.site_owned(n_gpu)
    ), (n_gpu, expected)
    trig = types.ModuleType(big.TRIGGER)
    big.apply(rep, trig)  # The applied optimizations must match `expected`.
    rec = big.STATE["record"]
    assert set(rec.levers) == set(expected), (sorted(rec.levers), sorted(expected))
    blk = big.apply(rep, trig)
    assert blk["reapply"] == "skipped:already_applied" and big.STATE["record"] is rec and blk["applied"] == "configured"
    assert big.apply(rep)["reapply"] == "skipped:already_applied" and big.STATE["record"] is rec
    with pytest.raises(big.BigError, match="ran a second time"):
        big.apply(rep, types.ModuleType(big.TRIGGER))
    assert rep["big"]["reapply"] == "refused:trigger_reexecuted" and big.STATE["record"] is rec
    big.STATE["reason"] = None
    rec.unit_begin("fold1")
    for lv in expected:
        rec.mark(lv)
    rec.unit_end("fold1")
    big.STATE["units"] = 1
    st = big.state()
    assert st["exit"]["exit_code"] == 0 and st["census"]["ok"], (st["exit"], st["census"])
    if n_gpu > 1:
        assert (
            blk["site_owned"] == big.site_owned(2)
            and blk["flags"] == big.switches_for(2)
            and not any(k.startswith(big.PREFIX + "_BIG_") for k in os.environ)
        )
        states = report.lever_states(
            {"levers": rep["levers"] + expected + ["rowpair"], "mode": "big", "big": blk},
            {"mode": "big", "graph_flags_imported": True, "n_gpu": 2, "sharding": "rowpair", "big": st},
        )
        assert (
            states["big_triatt_chunk"]["reason"] == "site_owned:rowpair"
            and states["big_opm_chunk"]["reason"] == "site_owned:rowpair"
        )
    rec.unit_begin("fold2")
    rec.unit_end("fold2")
    big.STATE["units"] = 2
    big.STATE["exit"] = None
    assert big.state()["exit"]["exit_code"] == 3
    big.STATE.update(
        {
            "installed": False,
            "record": None,
            "line": None,
            "ctx": None,
            "units": 0,
            "trigger_fired": False,
            "reason": None,
            "exit": None,
        }
    )


def test_offload_consumers_after_a_closed_unit_are_attributed_per_unit_and_never_raise(monkeypatch):
    mem = _core.load("mem")
    rec = mem.AppliedRecord(prefix="ROSETTAFOLD3", base="fast", expected=("confidence_offload",))

    class Dev:
        def __init__(self, typ):
            self.type = typ

    class T:
        def __init__(self, typ, n_tokens=8):
            self.device, self.shape = Dev(typ), (1, n_tokens, n_tokens, 4)

    class St:
        n_offloaded = 3
        n_compile_device = 0
        n_device_after_offload = 0
        n_compile = 0
        n_ptm = 0
        unit_offloaded = False

    st = St()
    calls = []
    monkeypatch.setitem(levers.STATE, "offload", st)
    monkeypatch.setitem(
        levers.STATE,
        "orig",
        {
            **levers.STATE.get("orig", {}),
            "compute_ptm": lambda pae, tc, *a, **k: calls.append("ptm") or "PTM",
            "compile": lambda pl, pae, pde, *a, batch_idx=0, **k: calls.append("compile") or {"plddt": None},
        },
    )
    monkeypatch.setitem(levers.STATE, "ctx", types.SimpleNamespace(record=rec))
    rec.unit_begin("fold1")
    rec.mark("confidence_offload", detail="head:pae_logits,pde_logits")
    rec.unit_end("fold1")
    rec.unit_begin("fold2")
    rec.mark("confidence_offload", detail="head:below_gate:N=8")
    rec.unit_end("fold2")
    assert levers.ptm_offload(T("cuda"), None) == "PTM" and calls == ["ptm"]
    assert st.n_compile_device == 1 and st.n_device_after_offload == 0
    st.unit_offloaded = True
    assert levers.ptm_offload(T("cuda"), None) == "PTM"
    assert st.n_device_after_offload == 1 and any("n_device_after_offload=1" in n for n in rec.notes)
    assert all(not u.fallback for u in rec.units.values())
