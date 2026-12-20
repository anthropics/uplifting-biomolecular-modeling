"""Test graph reuse for same-shape inputs and release before recapture in scope `input`."""

import inspect
import re
import sys
import types
import unittest
from unittest import mock

from esmfold2_opt import report, stock_fold

GRAPHGEN_RE = re.compile(
    r"^\[esmfold2-opt\] GRAPHGEN item=(\S+) reuse=(\d+) rebuild=(\d+) shape=tok:(\d+),atom:(\d+),msa:(\d+),nds:(\d+)$"
)
GRAPHS_RE = re.compile(r"^\[esmfold2-opt\] GRAPHS item=(\S+) released=(\d+) reason=new_input ")


class Shape:
    def __init__(self, *shape):
        self.shape = tuple(shape)


def call(tok, atom, msa=0, nds=1):
    """Return stub model kwargs for the given token, atom and MSA sizes."""
    kw = {
        "token_attention_mask": Shape(1, tok),
        "atom_attention_mask": Shape(1, atom),
        "num_diffusion_samples": nds,
        "num_loops": 10,
    }
    kw["msa"] = Shape(1, msa, tok) if msa else None
    return kw


def fake_kit(lru_sampler=8):
    """Return a stub ef2_opt module and a log of its clear_graphs calls."""
    log = []
    m = types.ModuleType("ef2_opt")
    m.CFG = types.SimpleNamespace(lru_sampler=lru_sampler)
    trunk = types.SimpleNamespace(_ef2opt_graphs={})
    sampler = types.SimpleNamespace(_ef2opt_step_graphs={})
    m._GRAPHED_MODULES, m._GRAPHED_SAMPLERS = [trunk], [sampler]

    def clear_graphs(model=None, reason="shape"):
        log.append(
            ("clear", reason, dict(report.GENERATION), len(trunk._ef2opt_graphs) + len(sampler._ef2opt_step_graphs))
        )
        trunk._ef2opt_graphs.clear()
        sampler._ef2opt_step_graphs.clear()

    m.clear_graphs = clear_graphs

    def capture(sig):
        trunk._ef2opt_graphs.setdefault(("pair", sig[0]), object())
        sampler._ef2opt_step_graphs.setdefault((sig[0], sig[1], sig[3]), object())

    m.capture = capture
    return m, log


def fresh():
    report.GENERATION.update(sig=None, atoms=[], reuse=0, rebuild=0, armed=None, decided=None)


class Signature(unittest.TestCase):
    def test_signature_reads_token_atom_msa_and_sample_extents(self):
        self.assertEqual(report.shape_signature(call(1400, 11040)), (1400, 11040, 0, 1))
        self.assertEqual(report.shape_signature(call(1400, 11040, msa=1024, nds=5)), (1400, 11040, 1024, 5))
        # With subsampling on, the signature caps MSA depth at msa_max_depth, 1024 by default.
        self.assertEqual(report.shape_signature(call(1400, 11040, msa=7662)), (1400, 11040, 1024, 1))
        self.assertEqual(
            report.shape_signature(dict(call(1400, 11040, msa=7662), msa_max_depth=512)), (1400, 11040, 512, 1)
        )
        self.assertEqual(
            report.shape_signature(dict(call(1400, 11040, msa=7662), msa_subsample_at_inference=False)),
            (1400, 11040, 7662, 1),
        )
        self.assertEqual(report.shape_signature(call(1400, 11040, msa=700)), (1400, 11040, 700, 1))
        self.assertIsNone(report.shape_signature({"num_loops": 10}))
        self.assertEqual(report.signature_word((1400, 11040, 1024, 5)), "tok:1400,atom:11040,msa:1024,nds:5")


class Decision(unittest.TestCase):
    def setUp(self):
        fresh()

    def run_items(self, kit, items, scope="input"):
        out = []
        with mock.patch.dict(sys.modules, {"ef2_opt": kit}), mock.patch.dict(
            "os.environ", {report.ENV_CACHE_SCOPE: scope}
        ):
            for item_id, kw in items:
                report.graphgen_arm(item_id)
                lines = report.graphgen_observe(kw)
                kit.capture(report.shape_signature(kw))
                self.assertEqual(report.graphgen_observe(kw), [])
                out.append(lines)
        return out

    def test_same_shape_inputs_reuse_one_generation(self):
        kit, log = fake_kit()
        lines = self.run_items(kit, [(f"item_{i}", call(1400, 11040)) for i in range(1, 9)])
        self.assertEqual(log, [])
        for i, ls in enumerate(lines, start=1):
            self.assertEqual(len(ls), 1, ls)
            m = GRAPHGEN_RE.match(ls[0])
            self.assertIsNotNone(m, ls[0])
            self.assertEqual((m.group(1), int(m.group(2)), int(m.group(3))), (f"item_{i}", i - 1, 1))
        self.assertEqual((report.GENERATION["reuse"], report.GENERATION["rebuild"]), (7, 1))

    def test_a_new_token_count_releases_first_then_rebuilds(self):
        kit, log = fake_kit()
        lines = self.run_items(kit, [("a", call(1400, 11040)), ("b", call(1397, 11008)), ("c", call(1397, 11008))])
        self.assertEqual([l[:2] for l in log], [("clear", "new_input")])
        _, _, gen_at_clear, held_at_clear = log[0]
        self.assertEqual(gen_at_clear["sig"], (1400, 11040, 0, 1))
        self.assertEqual((gen_at_clear["rebuild"], held_at_clear), (1, 2))
        self.assertTrue(GRAPHS_RE.match(lines[1][0]) and "released=2" in lines[1][0], lines[1])
        self.assertTrue(
            GRAPHGEN_RE.match(lines[1][1]) and "reuse=0 rebuild=2 shape=tok:1397,atom:11008,msa:0,nds:1" in lines[1][1],
            lines[1],
        )
        self.assertTrue("reuse=1 rebuild=2" in lines[2][0], lines[2])
        n, _ = fake_kit()
        fresh()
        self.run_items(
            n,
            [
                ("p", call(1400, 11040, msa=512)),
                ("q", call(1400, 11040, msa=900)),
                ("r", call(1400, 11040, msa=900, nds=5)),
            ],
        )
        self.assertEqual((report.GENERATION["reuse"], report.GENERATION["rebuild"]), (0, 3))
        n, _ = fake_kit()  # MSAs deeper than msa_max_depth share one per-recycle shape.
        fresh()
        self.run_items(n, [("p", call(1400, 11040, msa=7662)), ("q", call(1400, 11040, msa=9484))])
        self.assertEqual((report.GENERATION["reuse"], report.GENERATION["rebuild"]), (1, 1))

    def test_a_new_atom_count_alone_reuses_the_generation_whatever_the_sampler_budget(self):
        kit, log = fake_kit(lru_sampler=3)
        items = [(f"d{i}", call(1400, 11040 + 32 * i)) for i in range(5)]
        lines = self.run_items(kit, items)
        words = [ls[-1].split(" reuse=")[1] for ls in lines]
        self.assertEqual(
            words,
            [
                "0 rebuild=1 shape=tok:1400,atom:11040,msa:0,nds:1",
                "1 rebuild=1 shape=tok:1400,atom:11072,msa:0,nds:1",
                "2 rebuild=1 shape=tok:1400,atom:11104,msa:0,nds:1",
                "3 rebuild=1 shape=tok:1400,atom:11136,msa:0,nds:1",
                "4 rebuild=1 shape=tok:1400,atom:11168,msa:0,nds:1",
            ],
        )
        self.assertEqual(log, [])
        fresh()
        kit1, log1 = fake_kit(lru_sampler=1)
        self.run_items(kit1, items[:3])
        self.assertEqual((report.GENERATION["reuse"], report.GENERATION["rebuild"], len(log1)), (2, 1, 0))
        fresh()
        kit2, _ = fake_kit(lru_sampler=2)
        self.run_items(kit2, [("x", call(9, 96)), ("y", call(9, 128)), ("x2", call(9, 96)), ("y2", call(9, 128))])
        self.assertEqual((report.GENERATION["reuse"], report.GENERATION["rebuild"]), (3, 1))

    def test_stock_arm_and_global_scope_are_silent(self):
        with mock.patch.dict(sys.modules):
            sys.modules.pop("ef2_opt", None)
            report.graphgen_arm("s")
            self.assertEqual(report.graphgen_observe(call(10, 96)), [])
            self.assertEqual((report.graphs_held(), report.graphs_clear()), (0, 0))
        fresh()
        kit, log = fake_kit()
        self.assertEqual(self.run_items(kit, [("g", call(10, 96)), ("h", call(20, 160))], scope="global"), [[], []])
        self.assertEqual((log, report.GENERATION["rebuild"]), ([], 0))

    def test_install_is_a_forward_pre_hook_with_kwargs(self):
        seen = {}

        class Model:
            def register_forward_pre_hook(self, fn, with_kwargs=False):
                seen.update(fn=fn, with_kwargs=with_kwargs)
                return types.SimpleNamespace(remove=lambda: seen.update(removed=True))

        h = report.graphgen_install(Model())
        self.assertTrue(seen["with_kwargs"] and callable(seen["fn"]))
        self.assertIsNone(seen["fn"](None, (), {"num_loops": 1}))
        h.remove()
        self.assertTrue(seen["removed"])
        self.assertIsNone(report.graphgen_install(object()))


class LoopOrder(unittest.TestCase):
    def test_the_loop_arms_at_the_input_boundary_and_hooks_the_model_before_the_first_fold(self):
        src = inspect.getsource(stock_fold.fold_items)
        i_install, i_items, i_scope, i_cache, i_arm, i_seeds, i_begin, i_fold, i_remove = (
            src.index(k)
            for k in (
                "report.graphgen_install(model)",
                "for item in items:",
                'report.cache_scope() == "input"',
                "report.cache_clear()",
                'report.graphgen_arm(item["id"])',
                "for seed in item_seeds:",
                "peakmem.begin()",
                "builder.fold(",
                "graphgen.remove()",
            )
        )
        self.assertTrue(i_install < i_items < i_scope < i_cache < i_arm < i_seeds < i_begin < i_fold < i_remove)
        self.assertNotIn("report.graphs_clear()", src)


if __name__ == "__main__":
    unittest.main()
