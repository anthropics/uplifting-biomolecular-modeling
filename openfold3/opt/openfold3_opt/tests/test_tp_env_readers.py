"""Test tensor-parallel environment variables and the row-splitting LayerNorm guard."""

import os
import re

import pytest

from openfold3_opt import modes
from openfold3_opt.tp_rowpair import env

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
CORE = os.path.normpath(os.path.join(PKG, "..", "..", "..", "common", "opt_core"))
TP_LINE_ENV = dict(modes.LINES[("big", "tp")].env)
RANK_SIDE = sorted(
    [os.path.join(PKG, "tp_rowpair", f) for f in os.listdir(os.path.join(PKG, "tp_rowpair")) if f.endswith(".py")]
    + [
        os.path.join(PKG, "tp_rowpair", "hook", "sitecustomize.py"),
        os.path.join(PKG, "sample_loop.py"),
        os.path.join(PKG, "tp.py"),
        os.path.join(PKG, "cli.py"),
    ]
)
READ_FORMS = re.compile(r"environ|getenv|\.get\(|_flag01\(|env_int\(|env_flag\(|^\s*[A-Z_]*ENV[A-Z_]*\s*[:=]", re.M)


def _text(rel):
    with open(os.path.join(PKG, rel), encoding="utf-8") as fh:
        return fh.read()


def test_line_exports_reach_their_readers():
    e = {k: v for k, v in TP_LINE_ENV.items() if k.startswith("OF3TP_")}
    assert e, "the tp mode exports no OF3TP_* variable"
    written = env.export_core_env(dict(e))
    for k, v in e.items():
        assert k in env.ENV_MAP, f"{k}: exported by the tp mode, not in tp_rowpair/env.py ENV_MAP"
        assert written.get(env.ENV_MAP[k]) == v.strip(), (k, env.ENV_MAP[k], written.get(env.ENV_MAP[k]))
    for k, v in env.LINE_CONSTANTS.items():
        assert written[k] == v, k
    assert written["ROWPAIR_FREE_ZTRUNK"] == "1" and written["ROWPAIR_CONF_PARK_ZTRUNK"] == "1"
    assert env.export_core_env({"ROWPAIR_CONF_PARK_ZTRUNK": "0"})["ROWPAIR_CONF_PARK_ZTRUNK"] == "1"
    core_heads = open(os.path.join(CORE, "opt_core", "mem", "rowpair", "heads.py"), encoding="utf-8").read()
    assert (
        'ENV_FREE_ZTRUNK = "ROWPAIR_FREE_ZTRUNK"' in core_heads
        and 'ENV_CONF_PARK_ZTRUNK = "ROWPAIR_CONF_PARK_ZTRUNK"' in core_heads
    )
    assert "ZTrunkPlan" in _text("tp_rowpair/confidence.py")


def test_line_constants_are_core_names_no_alias_maps_onto():
    assert env.LINE_CONSTANTS and all(k.startswith("ROWPAIR_") for k in env.LINE_CONSTANTS)
    assert not set(env.LINE_CONSTANTS) & set(env.ENV_MAP.values()), set(env.LINE_CONSTANTS) & set(env.ENV_MAP.values())


def test_every_rank_side_literal_is_in_a_table():
    """Check that OF3TP_* names in tensor-parallel modules are declared and not rejected."""
    bad = []
    for path in RANK_SIDE:
        if os.path.basename(path) == "env.py" and os.path.dirname(path).endswith("tp_rowpair"):
            continue
        with open(path, encoding="utf-8") as fh:
            for name in sorted(set(re.findall(r'"(OF3TP_[A-Z0-9_]+)"', fh.read()))):
                if not env.known(name):
                    bad.append(
                        f"{os.path.relpath(path, PKG)} reads {name}, which tp_rowpair/env.py ENV_MAP does not list"
                    )
    assert not bad, "\n".join(bad)


def test_core_names_are_rowpair():
    assert all(v.startswith("ROWPAIR_") for v in env.ENV_MAP.values())
    for k in (
        "OF3TP_LN_GUARD_ELEMS",
        "OF3TP_TEMPL_NODEDUPE",
        "OF3TP_PARK_STRICT",
        "OF3TP_TRIATT_QBLOCK",
        "OF3TP_TRIMUL_SUB",
    ):
        assert env.ENV_MAP[k] == "ROWPAIR_" + k[len("OF3TP_") :], k


def test_unknown_names_are_refused_by_name():
    with pytest.raises(env.UnknownSwitch, match="OF3TP_NOT_A_SWITCH"):
        env.export_core_env({"OF3TP_NOT_A_SWITCH": "1"})
    assert env.check_known({"OF3TP_NOT_A_SWITCH": "", "OF3TP_CHUNK": "64"}) == ["OF3TP_CHUNK"]


# LayerNorm guard tests.
try:
    import torch
    from openfold3.core.model.primitives.normalization import LayerNorm as OF3LayerNorm  # noqa: F401
    import opt_core.mem.rowpair.shard  # noqa: F401

    HAVE_STACK = True
except Exception:  # noqa: BLE001
    HAVE_STACK = False
needs_stack = pytest.mark.skipif(
    not HAVE_STACK, reason="needs torch, openfold3 and opt_core (the LayerNorm check runs OpenFold3's LayerNorm)"
)

# [rows, N, C] pair and template shard shapes.
SHARD_SHAPES = [(61, 487, 128), (61, 487, 64), (34, 273, 128), (34, 273, 64), (30, 243, 128), (15, 122, 128)]
OTHER_SHAPES = [(1, 40, 97, 64), (1, 1, 33, 211, 64), (777, 48), (5, 9, 32)]


@needs_stack
@pytest.mark.parametrize("limit", ["4096", "0"])
def test_ln_guard_forced_row_blocks_are_the_whole_launch_bytes(monkeypatch, limit):
    from opt_core.mem.patchset import PatchSet
    from openfold3.core.model.primitives.normalization import LayerNorm as OF3LayerNorm
    from openfold3_opt.tp_rowpair import model as M

    monkeypatch.setenv("ROWPAIR_LN_GUARD_ELEMS", limit)
    g = torch.Generator().manual_seed(0)
    cases = []
    for shape in SHARD_SHAPES + OTHER_SHAPES:
        C = shape[-1]
        for mod in (OF3LayerNorm(C), torch.nn.LayerNorm(C)):
            with torch.no_grad():
                for p in mod.parameters():
                    p.copy_(torch.randn(p.shape, generator=g))
            x = torch.randn(*shape, generator=g)
            with torch.no_grad():
                ref = mod(x)
            cases.append((mod, x, ref))
    patches = PatchSet("tp_test_ln_guard")
    monkeypatch.setattr(M, "PATCHES", patches)
    monkeypatch.setattr(
        M, "LN_GUARD", {"state": "not_installed", "launches": 0, "split": 0, "unsplittable": 0, "shapes": []}
    )
    try:
        state = M.install_ln_guard()
        assert (
            state.startswith("installed:")
            and set(patches.names()) == {"LayerNorm.forward"} | ({"LayerNorm.forward"})
            and len(patches) == 2
        )
        for mod, x, ref in cases:
            with torch.no_grad():
                got = mod(x)
            assert got.shape == ref.shape and torch.equal(got, ref), (
                type(mod).__name__,
                tuple(x.shape),
                float((got - ref).abs().max()),
            )
        fields = M.census_fields(None)
        assert fields["ln_guard"] == state and fields["ln_guard_launches"] == len(cases)
        big = sum(1 for _, x, _ in cases if int(limit) and x.numel() >= int(limit))
        assert fields["ln_guard_split"] == big and (big > 0) == (limit != "0"), fields
    finally:
        patches.restore()
    with torch.no_grad():
        for mod, x, ref in cases[:2]:
            assert torch.equal(mod(x), ref)


@needs_stack
def test_ln_guard_sites_forced_row_blocks(monkeypatch):
    from openfold3.core.model.primitives.normalization import LayerNorm as OF3LayerNorm
    from opt_core.mem.rowpair.shard import ln_rows_guarded

    monkeypatch.setenv("ROWPAIR_LN_GUARD_ELEMS", "2048")
    g = torch.Generator().manual_seed(1)
    for shape in ((1, 40, 97, 64), (1, 33, 211, 64)):  # [1, S, N, c_m] and [1, n_loc, N, c_t]
        ln = OF3LayerNorm(shape[-1])
        calls = [0]
        stock = ln.forward

        def counted(x, _f=stock):
            calls[0] += 1
            return _f(x)

        x = torch.randn(*shape, generator=g)
        with torch.no_grad():
            ref = stock(x)
            got = ln_rows_guarded(counted, x, rows_dim=-3)
        assert calls[0] > 1 and torch.equal(got, ref), (shape, calls[0])
