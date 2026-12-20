"""CPU tests for Chai-1 triangle attention dispatch to opt_core.kernels.triattn."""

import io
import json
import os
import re
import sys
import types
import unittest
from contextlib import redirect_stderr

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(PKG))


def _core():
    try:
        import opt_core  # noqa: F401
        from opt_core.kernels import triattn  # noqa: F401
    except ImportError:  # pragma: no cover
        raise unittest.SkipTest("opt_core (with kernels.triattn) not importable: PYTHONPATH=../common/opt_core:opt")


def _fb(led):
    f = getattr(led, "fallbacks")
    return f() if callable(f) else dict(f)


def _served(led):
    s = getattr(led, "served")
    return s() if callable(s) else int(s)


LAUNCH_RE = r"^(m\d+n\d+R\d+w\d+s\d+(o\d+)?(r\d+)?)?$"
CROPS = (256, 384, 512, 768, 1024, 1536, 2048)
STACKS = {"9.0": "H100:2.13.0+cu130/3.7.1/nocueq", "8.0": "A100:2.13.0+cu130/3.7.1/nocueq"}
# Compute capabilities to try, in order, as GPUs with no kernel table entries.
UNMEASURED_CANDIDATES = ((8, 9), (12, 0), (11, 0), (8, 6), (13, 0), (9, 5))


def _measured_columns(T):
    return sorted({k.split("|")[0] for k in T.table().get("cells", {}) if "|" in k})


def _unmeasured_ccs(T):
    cols = set(_measured_columns(T))
    return [cc for cc in UNMEASURED_CANDIDATES if f"{cc[0]}.{cc[1]}" not in cols]


def _served_re(T, dh=64):
    """Return a regex matching coverage strings for calls using a custom kernel."""
    rows = "|".join(re.escape(r) for r in T.rows() if r not in T.STOCK_ROWS)
    return (
        r"^(fast|big) -> (%s)( m\d+n\d+R\d+w\d+s\d+(o\d+)?(r\d+)?)? \(core \d+\.\d+\|bf16\|D%d\|H4\|N<=\d+\|fwd\)$"
        % (rows, dh)
    )


class Words(unittest.TestCase):
    def setUp(self):
        _core()
        from chai1_opt import triattn_core as tc

        self.tc = tc

    def test_tier_words(self):
        tc = self.tc
        lists_big = types.SimpleNamespace(TIER_WORDS=("exact", "fast", "big"))
        no_big = types.SimpleNamespace(TIER_WORDS=("exact", "fast"))
        self.assertEqual([tc.word_for(t, lists_big) for t in ("exact", "fast", "big")], ["exact", "fast", "big"])
        self.assertEqual(tc.word_for("big", no_big), "big")
        with self.assertRaises(LookupError):
            tc.word_for("turbo", no_big)
        self.assertEqual(tc.word_for("big"), "big")
        self.assertEqual(tc.FORM, "bias_only")
        self.assertEqual(tc.DTYPE_WORD, "bf16")
        self.assertEqual(tc.REFERENCE, "sdpa")
        self.assertEqual(tc.position_stride(64, 4), 1024)
        self.assertEqual(tc.position_stride(32, 4), 512)
        self.assertEqual(tc.cc_word((9, 0)), "9.0")
        self.assertEqual(tc.cc_word("8.0"), "8.0")

    def test_launch_word_format(self):
        tc = self.tc
        self.assertEqual(
            tc.launch_word(
                {"BLOCK_M": 128, "BLOCK_N": 32, "ROWS": 1, "num_warps": 4, "num_stages": 3, "ORDER": 0, "MAXNREG": 168}
            ),
            "m128n32R1w4s3r168",
        )
        self.assertEqual(
            tc.launch_word({"BLOCK_M": 64, "BLOCK_N": 64, "ROWS": 2, "num_warps": 4, "num_stages": 2, "ORDER": 1}),
            "m64n64R2w4s2o1",
        )
        self.assertEqual(tc.launch_word(None), "")
        self.assertEqual(tc.launch_word({}), "")

    def test_decide_with_stand_in_selects(self):
        tc = self.tc
        from opt_core.kernels import triattn as T

        S = lambda **kw: types.SimpleNamespace(
            **{
                "row": "k2b",
                "cell": "9.0|bf16|D64|H4|N<=800|fwd",
                "config": None,
                "cls": "fast",
                "exact_vs": "cueq",
                "measured": True,
                "reason": "test",
                **kw,
            }
        )
        seen = {}

        def spy(*a, **kw):
            seen["args"] = a
            seen.update(kw)
            return S()

        sel, fb, word = tc.decide((9, 0), 64, 4, 512, "fast", select=spy)
        self.assertEqual((fb, word, sel.row), (None, "fast", "k2b"))
        self.assertEqual(seen["args"], ("9.0", "bf16", 64, 4, 512))
        self.assertEqual(
            (seen["word"], seen["form"], seen["position_stride"], seen["stack"]), ("fast", "bias_only", 1024, None)
        )
        self.assertNotIn("prefer", seen)
        for stock in T.STOCK_ROWS:
            self.assertEqual(
                tc.decide((9, 0), 64, 4, 512, "fast", select=lambda *a, **kw: S(row=stock, cls="stock"))[:2],
                (None, "stock_statement"),
            )

        def refuse(kind):
            def f(*a, **kw):
                raise T.Refusal(kind, "k2b", "cueq", "test")

            return f

        self.assertEqual(
            tc.decide((8, 9), 64, 4, 512, "fast", select=refuse("no_cell:bf16_D64"))[1:], ("no_cell", "fast")
        )
        self.assertEqual(
            tc.decide((9, 0), 16, 4, 512, "fast", select=refuse("no_row:head_dim16"))[1:], ("no_cell", "fast")
        )
        self.assertEqual(
            tc.decide((9, 0), 64, 4, 4096, "fast", select=refuse("int32_offset:k=4194304>=2**31"))[1:],
            ("refused:int32_offset:k=4194304>=2**31", "fast"),
        )
        self.assertNotIn("refused:int32_offset:k=4194304>=2**31", tc.EXPECTED_FALLBACKS)
        self.assertIn("no_cell", tc.EXPECTED_FALLBACKS)
        self.assertIn("stock_statement", tc.EXPECTED_FALLBACKS)
        self.assertEqual(
            tc.decide(
                (9, 0), 64, 4, 512, "exact", select=lambda *a, **kw: S(row="exact_row", cls="exact", exact_vs="cueq")
            )[:2],
            (None, "stock_statement"),
        )
        self.assertEqual(
            tc.decide((9, 0), 64, 4, 512, "exact", select=lambda *a, **kw: S(row="k2b", cls="fast"))[:2],
            (None, "stock_statement"),
        )
        sel, fb, word = tc.decide(
            (9, 0), 64, 4, 512, "exact", select=lambda *a, **kw: S(row="exact_native", cls="exact", exact_vs="sdpa")
        )
        self.assertEqual((fb, word, sel.row), (None, "exact", "exact_native"))


class ProviderContracts(unittest.TestCase):
    def setUp(self):
        _core()
        from chai1_opt import triattn_core as tc
        from opt_core.kernels import triattn as T

        self.tc, self.T = tc, T

    def _assert_servable(self, sel, cc: str, dh: int, n: int):
        tc, T = self.tc, self.T
        self.assertIsNotNone(sel, (cc, dh, n))
        self.assertNotIn(sel.row, T.STOCK_ROWS, (cc, dh, n, sel.row))
        self.assertIn(sel.row, T.ROW_NAMES)
        self.assertEqual(sel.cls, "fast", (cc, dh, n))
        self.assertEqual(T.rows()[sel.row]["class"], "fast", sel.row)
        ok, why = T.admits(sel.row, cc, "bf16", dh, 4, n, position_stride=tc.position_stride(dh, 4))
        self.assertTrue(ok, f"{cc} D{dh} N={n} row {sel.row}: {why}")
        self.assertTrue(sel.cell and sel.cell.startswith(f"{cc}|bf16|D{dh}|H4|"), (cc, dh, n, sel.cell))
        self.assertTrue(sel.config is None or isinstance(sel.config, dict), sel.config)
        self.assertRegex(tc.launch_word(sel.config), LAUNCH_RE)
        row_cc = T.rows()[sel.row].get("cc")
        if isinstance(row_cc, list):
            self.assertIn(cc, row_cc, (cc, sel.row, row_cc))

    def test_fast_tier_serves_every_chai_lab_crop_on_both_cards_trunk_and_template_heads(self):
        tc = self.tc
        for cc in ("9.0", "8.0"):
            for dh in (64, 32):
                for stack in (None, STACKS[cc]):
                    for n in CROPS:
                        sel, fb, word = tc.decide(cc, dh, 4, n, "fast", stack=stack)
                        self.assertIsNone(fb, f"{cc} D{dh} N={n} stack={stack}: {fb}")
                        self.assertEqual(word, "fast")
                        self._assert_servable(sel, cc, dh, n)
                        self.assertTrue(
                            getattr(sel, "measured", False),
                            f"{cc} D{dh} N={n}: the provider cell is not a measured one ({sel.cell})",
                        )

    def test_big_asks_the_provider_word_and_is_served_like_fast(self):
        tc, T = self.tc, self.T
        word = tc.word_for("big")
        self.assertIn(word, T.TIER_WORDS)
        for cc in ("9.0", "8.0"):
            for n in (384, 768, 1200):
                sel, fb, w = tc.decide(cc, 64, 4, n, "big")
                self.assertEqual((fb, w), (None, word))
                self._assert_servable(sel, cc, 64, n)

    def test_exact_tier_keeps_the_statement_on_this_engine(self):
        """Check that exact mode keeps Chai-1's SDPA for triangle attention.

        opt_core's exact kernels are verified against the cuEquivariance op (exact_vs=cueq) or are
        the upstream op, so none is an exact replacement for SDPA.
        """
        tc = self.tc
        for cc in ("9.0", "8.0"):
            for n in CROPS:
                sel, fb, word = tc.decide(cc, 64, 4, n, "exact", stack=STACKS[cc])
                self.assertEqual(word, "exact")
                if sel is not None:
                    self.assertEqual((sel.cls, str(sel.exact_vs)), ("exact", "sdpa"), (cc, n, sel.row))
                else:
                    self.assertIn(fb, ("stock_statement", "no_cell"), (cc, n, fb))
        from chai1_opt import modes

        self.assertNotIn("triattn", modes.KIT_MODES["exact"].pairtrack)

    def test_unmeasured_card_inherits_portable_rows_for_fast_and_big(self):
        """Check that GPUs without kernel table entries reuse another GPU's entries in `fast` and `big` modes."""
        tc, T = self.tc, self.T
        unmeasured = _unmeasured_ccs(T)
        if not unmeasured:
            self.skipTest(
                f"every candidate card {UNMEASURED_CANDIDATES} has a measured column now ({_measured_columns(T)})"
            )
        cols = _measured_columns(T)
        inherited = 0
        for cc in unmeasured[:2]:
            for tier in ("fast", "big"):
                for dh in (64, 32):
                    for n in (256, 800, 1536):
                        sel, fb, word = tc.decide(cc, dh, 4, n, tier)
                        self.assertNotIn(str(fb), ("no_cell",), (cc, tier, dh, n))
                        self.assertFalse(str(fb).startswith("refused:"), (cc, tier, dh, n, fb))
                        if sel is None:
                            self.assertEqual(fb, "stock_statement", (cc, tier, dh, n, fb))
                            continue
                        inherited += 1
                        self.assertNotIn(sel.row, T.STOCK_ROWS)
                        self.assertEqual(sel.cls, "fast")
                        self.assertFalse(getattr(sel, "measured", True), (cc, tier, dh, n, sel.cell))
                        self.assertIn("inherit", str(sel.reason).lower(), sel.reason)
                        col = str(sel.cell).split("|")[0]
                        self.assertIn(col, cols, (cc, sel.cell))
                        self.assertNotEqual(col, tc.cc_word(cc))
                        row_cc = T.rows()[sel.row].get("cc")
                        if isinstance(row_cc, list):
                            self.assertTrue(tc.cc_word(cc) in row_cc or col in row_cc, (sel.row, row_cc, col))
        self.assertGreater(inherited, 0, "no inherited cell served on any unmeasured candidate")

    def test_exact_on_an_unmeasured_card_keeps_the_statement(self):
        tc = self.tc
        from opt_core.kernels import triattn as T

        for cc in list(_unmeasured_ccs(T))[:2] + [(7, 5)]:
            for n in (256, 1024, 2048):
                sel, fb, word = tc.decide(cc, 64, 4, n, "exact")
                self.assertEqual(word, "exact")
                self.assertIsNone(sel, (cc, n, getattr(sel, "row", None)))
                self.assertIn(fb, ("stock_statement", "no_cell"), (cc, n, fb))

    def test_spy_sees_form_stride_word_stack_and_no_prefer(self):
        tc, T = self.tc, self.T
        seen = {}

        def spy(*a, **kw):
            seen.update(kw)
            return T.select(*a, **kw)

        tc.decide((9, 0), 64, 4, 2048, "fast", select=spy, stack=STACKS["9.0"])
        self.assertEqual(
            (seen.get("form"), seen.get("position_stride"), seen.get("word"), seen.get("stack")),
            ("bias_only", 1024, "fast", STACKS["9.0"]),
        )
        self.assertNotIn("prefer", seen)
        tc.decide((9, 0), 32, 4, 512, "fast", select=spy)
        self.assertEqual(seen.get("position_stride"), 512)

    def test_coverage_strings(self):
        tc, T = self.tc, self.T
        served = _served_re(T, 64)
        for cc in ("9.0", (8, 0)):
            cov = tc.coverage(cc, 64, 4, "fast")
            self.assertEqual(set(cov), set(CROPS))
            for n, w in cov.items():
                self.assertRegex(w, served, (cc, n))
        cov_x = tc.coverage("9.0", 64, 4, "exact")
        self.assertTrue(
            all(w.startswith(("stock_statement", "no_cell")) or "exact -> " in w for w in cov_x.values()), cov_x
        )
        others = [c for c in _measured_columns(T) if c not in ("9.0", "8.0")] + [
            tc.cc_word(c) for c in _unmeasured_ccs(T)[:2]
        ]
        for cc in others:
            for n, w in tc.coverage(cc).items():
                self.assertTrue(re.match(served, w) or w.startswith("stock_statement"), (cc, n, w))
        for n, w in tc.coverage((7, 5)).items():
            self.assertTrue(w.startswith(("no_cell", "stock_statement")), (n, w))

    def test_contracts_hold_when_the_provider_flips_a_cell(self):
        """Check that selections stay valid after reversing the fast order of two table entries."""
        import copy

        tc, T = self.tc, self.T
        live = T.table()
        fake = copy.deepcopy(live)
        flipped = {}
        for key in ("9.0|bf16|D64|H4|N<=2048|fwd", "9.0|bf16|D64|H4|N<=1200|fwd"):
            c = fake["cells"][key]
            for blk in (
                [c]
                + ([c["strided"]] if isinstance(c.get("strided"), dict) else [])
                + [f for f in (c.get("forms") or {}).values() if isinstance(f, dict)]
            ):
                order = [r for r in blk.get("fast_order", []) if r in T.ROW_NAMES and r not in T.STOCK_ROWS]
                if len(order) >= 2:
                    blk["fast_order"] = list(reversed(order))
                    blk["fast"] = blk["fast_order"][0]
                    flipped[key] = True
        T._TABLE = fake
        T.select_cache_clear()
        try:
            for n in (1024, 2048):
                sel, fb, word = tc.decide((9, 0), 64, 4, n, "fast")
                self.assertIsNone(fb, (n, fb))
                self._assert_servable(sel, "9.0", 64, n)
            self._assert_servable(tc.decide((8, 0), 64, 4, 1024, "fast")[0], "8.0", 64, 1024)
        finally:
            T._TABLE = live
            T.select_cache_clear()
        self.assertTrue(flipped, "the live table offered no cell with two servable rows to flip (test needs a refresh)")
        self.assertEqual(
            tc.decide((9, 0), 64, 4, 2048, "fast")[0].row,
            T.select("9.0", "bf16", 64, 4, 2048, word="fast", position_stride=1024, form=tc.FORM).row,
        )


class Binding(unittest.TestCase):
    def setUp(self):
        _core()
        from chai1_opt import triattn_core as tc

        self.tc = tc
        tc._ANNOUNCED.clear()
        self.calls = []

        def line_stmt(mod, zn, mask):
            self.calls.append("line_stmt")
            return "line_stmt-out"

        line_stmt.__name__ = "line_statement"
        import torch

        self.TR = types.SimpleNamespace(
            CFG={"triattn_impl": None, "trimul_impl": None}, bfw=lambda w: w.to(torch.bfloat16)
        )
        TR = self.TR

        def line_cfg():
            TR.CFG["triattn_impl"] = line_stmt

        line_cfg.chai1_opt_lever = "tier1"
        self.tw = types.SimpleNamespace(cfg_fn=line_cfg)
        self.line_stmt = line_stmt
        self.led = tc.new_ledger()

    C = 64

    def _mod(self, H=4, dh=64):
        import torch

        g = torch.Generator().manual_seed(0)
        lin = lambda o: types.SimpleNamespace(weight=torch.randn(o, self.C, generator=g) * 0.2)
        return types.SimpleNamespace(
            H=H, dh=dh, pair2b=lin(2 * H), pair2qkvg1=lin(H * 4 * dh), pair2qkvg2=lin(H * 4 * dh)
        )

    def _mask(self, B, N):
        import torch

        m = torch.ones(B, N, N, dtype=torch.bool)
        m[:, :, N - 2 :] = False
        m[:, N - 2 :, :] = False
        return m

    def _zn(self, B=1, N=16):
        import torch

        return torch.randn(B, N, N, self.C, generator=torch.Generator().manual_seed(1))

    def test_install_wraps_cfg_fn_and_pins_the_step_aside_target(self):
        tc, TR = self.tc, self.TR
        fact = tc.install(self.tw, TR, self.led, mode="big", cc=(9, 0))
        impl = TR.CFG["triattn_impl"]
        self.assertEqual(getattr(impl, "chai1_opt_lever", None), "triattn")
        self.assertIs(impl.chai1_opt_state["prev"], self.line_stmt)
        self.assertEqual(impl.chai1_opt_state["tier"], "big")
        self.assertEqual(self.tw.cfg_fn.chai1_opt_lever, "tier1+triattn")
        self.assertIn("with kernels selected by mode (tier=big word=", fact)
        self.assertIn("fallback: line_statement", fact)
        self.assertEqual((self.led.get("tier"), self.led.get("word")), ("big", tc.word_for("big")))
        TR.CFG["triattn_impl"] = "clobbered"
        self.tw.cfg_fn()
        self.assertIs(TR.CFG["triattn_impl"], impl)
        later = lambda mod, zn, mask: "chunked"
        TR.CFG["triattn_impl"] = later
        self.tw.cfg_fn()
        self.assertIs(impl.chai1_opt_state["prev"], self.line_stmt)

    def test_install_refuses_without_plug_points_or_a_tier(self):
        tc = self.tc
        with self.assertRaises(LookupError):
            tc.install(types.SimpleNamespace(cfg_fn=None), types.SimpleNamespace(CFG={}), self.led)
        with self.assertRaises(LookupError):
            tc.install(types.SimpleNamespace(), self.TR, self.led)
        with self.assertRaises(LookupError):
            tc.install(self.tw, self.TR, self.led, mode="off")

    def _served_cc(self, dh=32, n=16):
        from opt_core.kernels import triattn as T

        for cc in list(_unmeasured_ccs(T)) + [(9, 0), (8, 0)]:
            if self.tc.decide(cc, dh, 4, n, "fast")[0] is not None:
                return cc
        self.skipTest("no supported GPU for the test shape")

    def _decide_as(self, word):
        tc = self.tc
        orig = tc.decide
        tc.decide = lambda cc, dh, H, N, tier="fast", select=None, stack=None: (None, word, tc.word_for(tier))
        self.addCleanup(setattr, tc, "decide", orig)

    def test_a_card_without_cells_steps_aside_by_name_once_on_stderr(self):
        tc, TR = self.tc, self.TR
        tc.install(self.tw, TR, self.led, mode="fast", cc=(12, 0))
        impl = TR.CFG["triattn_impl"]
        impl.chai1_opt_state["stack"] = None
        self._decide_as("no_cell")
        err = io.StringIO()
        with redirect_stderr(err):
            for _ in range(3):
                self.assertEqual(impl(self._mod(), self._zn(), self._mask(1, 512)), "line_stmt-out")
        self.assertEqual(_fb(self.led).get("no_cell"), 3)
        self.assertEqual(
            err.getvalue().count("TRIATTN tier=fast word=fast form=bias_only statement=line reason=no_cell"),
            1,
            err.getvalue(),
        )
        self.assertEqual(self.led.unexpected(), {})
        self.assertEqual(_served(self.led), 0)

    def test_the_stock_op_named_by_the_provider_is_a_declared_step_aside(self):
        tc, TR = self.tc, self.TR
        tc.install(self.tw, TR, self.led, mode="exact", cc=(9, 0))
        impl = TR.CFG["triattn_impl"]
        impl.chai1_opt_state["stack"] = None
        self._decide_as("stock_statement")
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(impl(self._mod(), self._zn(), self._mask(1, 384)), "line_stmt-out")
            self.assertEqual(impl(self._mod(), self._zn(), self._mask(1, 384)), "line_stmt-out")
        self.assertEqual(_fb(self.led).get("stock_statement"), 2)
        self.assertEqual(self.led.unexpected(), {})
        self.assertEqual(err.getvalue().count("reason=stock_statement"), 1, err.getvalue())

    def test_an_undeclared_refusal_refuses_the_gate(self):
        tc, TR = self.tc, self.TR
        from opt_core.kernels import triattn as T

        tc.install(self.tw, TR, self.led, mode="fast", cc=(9, 0))
        impl = TR.CFG["triattn_impl"]
        impl.chai1_opt_state["stack"] = None
        orig = tc.decide
        tc.decide = lambda cc, dh, H, N, tier="fast", select=None, stack=None: (
            None,
            "refused:install_failed:test",
            "fast",
        )
        try:
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(impl(self._mod(), self._zn(), self._mask(1, 512)), "line_stmt-out")
        finally:
            tc.decide = orig
        un = self.led.unexpected()
        self.assertEqual(len(un), 1)
        self.assertTrue(next(iter(un)).startswith("refused:"), un)
        self.assertIn("kernel does not support this call (install_failed:test)", err.getvalue())
        self.assertFalse(self.led.gate(require_served=True).ok)

    def test_served_path_runs_the_statement_on_the_provider_row_with_real_tensors(self):
        import torch
        import torch.nn.functional as F

        tc, TR, T = self.tc, self.TR, __import__("opt_core.kernels.triattn", fromlist=["x"])
        calls = []

        def cpu_row(q, k, v, bias, mask=None, scale=None, **kw):
            # CPU substitute for the kernel: q/k/v [B, N, H, S, D], bias [B, 1, H, S, S] fp32.
            calls.append(
                (tuple(q.shape), q.stride(), kw.get("word"), getattr(kw.get("selection"), "row", None), kw.get("form"))
            )
            self.assertEqual(q.stride(-1), 1)
            self.assertIsNone(mask)
            self.assertEqual(bias.dtype, torch.float32)
            a = torch.einsum("bnhsd,bnhtd->bnhst", q.float(), k.float()) / (q.shape[-1] ** 0.5) + bias
            return torch.einsum("bnhst,bnhtd->bnhsd", a.softmax(-1), v.float()).to(q.dtype).contiguous()

        orig = T.triangle_attention
        T.triangle_attention = cpu_row
        self.addCleanup(setattr, T, "triangle_attention", orig)
        H, dh, B, N = 4, 32, 1, 16
        tc.install(self.tw, TR, self.led, mode="fast", cc=self._served_cc(dh, N))
        impl = TR.CFG["triattn_impl"]
        impl.chai1_opt_state["stack"] = None
        mod, zn, mask = self._mod(H, dh), self._zn(B, N), self._mask(B, N)
        err = io.StringIO()
        with redirect_stderr(err):
            out = impl(mod, zn, mask)
        self.assertEqual(tuple(out.shape), (B, N, N, 2 * H * dh))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(len(calls), 2 * B)
        self.assertTrue(all(c[2] == "fast" and c[4] == "bias_only" and c[3] not in T.STOCK_ROWS for c in calls), calls)
        self.assertEqual(calls[0][0], (1, N, H, N, dh))
        self.assertEqual(calls[0][1][1], N * H * 4 * dh)
        self.assertEqual(calls[0][1][3], H * 4 * dh)
        self.assertEqual((_served(self.led), _fb(self.led)), (1, {}))
        self.assertRegex(
            err.getvalue(), r"TRIATTN tier=fast word=fast form=bias_only row=\S+ core_cell=\d+\.\d+\|bf16\|D32\|H4\|"
        )
        # Independent fp32 reference of chai1_eager.trunk.TriangleAttention between its LayerNorm and linear_out.
        zb = zn.to(torch.bfloat16).float()
        b = F.linear(zb, mod.pair2b.weight.to(torch.bfloat16).float()).masked_fill(~mask.unsqueeze(-1), -10000)
        ref = torch.empty(B, N, N, 2 * H * dh)
        for d, W in enumerate((mod.pair2qkvg1.weight, mod.pair2qkvg2.weight)):
            zin = zb if d == 0 else zb.transpose(1, 2)
            x = F.linear(zin, W.to(torch.bfloat16).float()).view(B, N, N, H, 4, dh)
            q, k, v, g = (x[..., i, :].permute(0, 3, 1, 2, 4) for i in range(4))
            bias = b[..., d * H : (d + 1) * H].permute(0, 3, 1, 2).unsqueeze(2)
            a = (torch.einsum("bhrsd,bhrtd->bhrst", q, k) / dh**0.5 + bias).softmax(-1)
            o = torch.einsum("bhrst,bhrtd->bhrsd", a, v) * torch.sigmoid(g)
            ref[..., d * H * dh : (d + 1) * H * dh] = o.permute(0, 2, 3, 1, 4).reshape(B, N, N, H * dh)
        rel = ((out.float() - ref).norm() / ref.norm()).item()
        self.assertLess(rel, 3e-2, rel)

    def test_a_row_that_raises_at_first_call_steps_aside_by_name_for_the_process(self):
        """Check that a kernel failing on first call falls back for the rest of the process."""
        import torch

        tc, TR, T = self.tc, self.TR, __import__("opt_core.kernels.triattn", fromlist=["x"])
        n_calls = []

        def broken_row(*a, **kw):
            n_calls.append(1)
            raise RuntimeError("0 active drivers ([]). There should only be one.")

        orig = T.triangle_attention
        T.triangle_attention = broken_row
        self.addCleanup(setattr, T, "triangle_attention", orig)
        tc.install(self.tw, TR, self.led, mode="fast", cc=self._served_cc(32, 16))
        impl = TR.CFG["triattn_impl"]
        impl.chai1_opt_state["stack"] = None
        mod, zn, mask = self._mod(4, 32), self._zn(1, 16), self._mask(1, 16)
        err = io.StringIO()
        with redirect_stderr(err):
            for _ in range(3):
                self.assertEqual(impl(mod, zn, mask), "line_stmt-out")
        self.assertEqual(len(n_calls), 1)
        self.assertEqual(_fb(self.led), {"row_error": 3})
        self.assertEqual(_served(self.led), 0)
        self.assertEqual(self.led.unexpected(), {})
        self.assertEqual(self.led.get("error"), "RuntimeError")
        self.assertEqual(impl.chai1_opt_state.get("row_error"), "RuntimeError")
        e = err.getvalue()
        self.assertEqual(e.count("Traceback (most recent call last)"), 1, e)
        self.assertEqual(e.count("TRIATTN tier=fast word=fast form=bias_only row="), 1, e)
        self.assertEqual(e.count(" ERROR RuntimeError: "), 1, e)
        self.assertIn("ERROR RuntimeError: 0 active drivers", e)
        self.assertIn("Falling back to the original module", e)

    def test_without_a_line_plug_the_module_statement_serves(self):
        tc = self.tc
        TR = types.SimpleNamespace(CFG={"triattn_impl": None}, bfw=lambda w: w)
        tw = types.SimpleNamespace(cfg_fn=None)
        tc.install(tw, TR, self.led, mode="fast", cc=(12, 0))
        TR.CFG["triattn_impl"].chai1_opt_state["stack"] = None
        self._decide_as("no_cell")
        with redirect_stderr(io.StringIO()):
            self.assertIs(TR.CFG["triattn_impl"](self._mod(), self._zn(), self._mask(4, 256)), NotImplemented)


class Registration(unittest.TestCase):
    def setUp(self):
        _core()

    def test_pairtrack_registry_modes_carry_the_lever(self):
        from chai1_opt import modes, pairtrack, registry, triattn_core as tc

        self.assertIn("triattn", pairtrack.LEVERS)
        self.assertEqual(tuple(pairtrack.EXPECTED_FALLBACKS["triattn"]), tuple(tc.EXPECTED_FALLBACKS))
        self.assertIn("triattn", registry.LEVERS)
        self.assertEqual(registry.LEVERS["triattn"].probe, ("pairtrack", "triattn"))
        self.assertEqual(registry.FAMILY["triattn"], "F1")
        self.assertEqual(registry.ORIGIN["triattn"], "core")
        self.assertEqual(registry.STRATEGY["triattn"], tc.STRATEGY)
        self.assertIn("triattn", modes.KIT_MODES["fast"].pairtrack)
        self.assertIn("triattn", modes.KIT_MODES["big"].pairtrack)
        self.assertNotIn("triattn", modes.KIT_MODES["exact"].pairtrack)
        self.assertEqual(tuple(modes.PAIRTRACK_LEVERS), tuple(pairtrack.LEVERS))
        self.assertIn("triattn", modes.KIT_MODES["fast"].in_process)

    def test_strategy_id_is_canonical_in_the_core_table(self):
        from chai1_opt import triattn_core as tc
        import opt_core

        tab = json.load(open(os.path.join(os.path.dirname(opt_core.__file__), "STRATEGIES.json")))
        self.assertIn(tc.STRATEGY, [c["id"] for c in tab["canonical"]])

    def test_core_floor_carries_the_provider(self):
        from chai1_opt import _core, triattn_core as tc

        sect = open(os.path.join(PKG, "..", "pyproject.toml"), encoding="utf-8").read().split("[tool.opt_core]", 1)[1]
        pin = (
            [ln for ln in sect.splitlines() if ln.strip().startswith("version")][0]
            .split("=", 1)[1]
            .split("#")[0]
            .strip()
            .strip('"')
        )
        v = lambda s: tuple(int(x) for x in s.split("."))
        self.assertGreaterEqual(v(pin), v(tc.CORE_FLOOR), pin)
        self.assertIn("opt_core.kernels.triattn", _core.REQUIRED_PRODUCERS)
        import opt_core

        self.assertGreaterEqual(v(opt_core.__version__.split("+")[0]), v(tc.CORE_FLOOR))


if __name__ == "__main__":
    unittest.main()
